"""Tests for retry/backoff and the alert hook."""

from __future__ import annotations

import pytest

from arxiv_digest.reliability import MAX_ATTEMPTS, TransientError, alert, network_retry


def test_network_retry_succeeds_after_transient_failures():
    calls = {"n": 0}

    @network_retry
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("temporary")
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 3


def test_network_retry_reraises_after_max_attempts():
    calls = {"n": 0}

    @network_retry
    def always_fails():
        calls["n"] += 1
        raise TransientError("always")

    with pytest.raises(TransientError):
        always_fails()
    assert calls["n"] == MAX_ATTEMPTS


def test_network_retry_does_not_retry_other_errors():
    calls = {"n": 0}

    @network_retry
    def boom():
        calls["n"] += 1
        raise ValueError("not transient")

    with pytest.raises(ValueError):
        boom()
    assert calls["n"] == 1


def test_alert_logs_without_raising(caplog):
    import logging

    with caplog.at_level(logging.ERROR, logger="arxiv_digest"):
        alert("something broke")
    assert "ALERT: something broke" in caplog.text
