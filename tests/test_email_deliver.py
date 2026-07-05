"""Tests for Resend email delivery: payload shape, retry behavior, and key hygiene."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
import respx

from arxiv_digest.email_deliver import (
    RESEND_ENDPOINT,
    EmailDeliveryError,
    ResendEmailDeliverer,
    _subject_from,
)
from arxiv_digest.reliability import MAX_ATTEMPTS, TransientError

API_KEY = "re_test_key_do_not_log"

DIGEST = "# arXiv digest — 2026-07-05\n\nSome papers.\n"


def _deliverer(subject: str | None = None) -> ResendEmailDeliverer:
    return ResendEmailDeliverer(
        api_key=API_KEY,
        from_address="arXiv Digest <onboarding@resend.dev>",
        to_address="user@example.com",
        subject=subject,
    )


def test_subject_derived_from_first_heading():
    assert _subject_from(DIGEST) == "arXiv digest — 2026-07-05"


def test_subject_falls_back_when_digest_empty():
    assert _subject_from("") == "arXiv digest"


@respx.mock
def test_send_posts_expected_payload():
    route = respx.post(RESEND_ENDPOINT).mock(return_value=httpx.Response(200, json={"id": "x"}))
    _deliverer().send(DIGEST)

    assert route.called
    request = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {API_KEY}"
    payload = json.loads(request.content)
    assert payload["from"] == "arXiv Digest <onboarding@resend.dev>"
    assert payload["to"] == ["user@example.com"]
    assert payload["subject"] == "arXiv digest — 2026-07-05"
    assert payload["text"] == DIGEST


@respx.mock
def test_send_uses_fixed_subject_when_given():
    route = respx.post(RESEND_ENDPOINT).mock(return_value=httpx.Response(200, json={"id": "x"}))
    _deliverer(subject="arXiv digest ALERT").send("something broke")
    payload = json.loads(route.calls.last.request.content)
    assert payload["subject"] == "arXiv digest ALERT"


@respx.mock
def test_send_retries_transient_5xx_then_succeeds():
    route = respx.post(RESEND_ENDPOINT).mock(
        side_effect=[httpx.Response(500), httpx.Response(200, json={"id": "x"})]
    )
    _deliverer().send(DIGEST)
    assert route.call_count == 2


@respx.mock
def test_send_retries_429():
    route = respx.post(RESEND_ENDPOINT).mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json={"id": "x"})]
    )
    _deliverer().send(DIGEST)
    assert route.call_count == 2


@respx.mock
def test_send_gives_up_after_max_attempts():
    route = respx.post(RESEND_ENDPOINT).mock(return_value=httpx.Response(503))
    with pytest.raises(TransientError):
        _deliverer().send(DIGEST)
    assert route.call_count == MAX_ATTEMPTS


@respx.mock
def test_send_does_not_retry_client_errors():
    route = respx.post(RESEND_ENDPOINT).mock(
        return_value=httpx.Response(422, json={"message": "invalid from"})
    )
    with pytest.raises(EmailDeliveryError, match="422"):
        _deliverer().send(DIGEST)
    assert route.call_count == 1


@respx.mock
def test_timeout_normalized_to_transient():
    respx.post(RESEND_ENDPOINT).mock(side_effect=httpx.ConnectTimeout("timed out"))
    with pytest.raises(TransientError):
        _deliverer().send(DIGEST)


@respx.mock
def test_api_key_never_in_logs_or_errors(caplog):
    respx.post(RESEND_ENDPOINT).mock(return_value=httpx.Response(422, json={"message": "bad"}))
    with caplog.at_level(logging.DEBUG, logger="arxiv_digest"):
        with pytest.raises(EmailDeliveryError) as excinfo:
            _deliverer().send(DIGEST)
    assert API_KEY not in caplog.text
    assert API_KEY not in str(excinfo.value)
