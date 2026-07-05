"""
Email delivery via the Resend HTTP API (POST https://api.resend.com/emails).

The digest is sent as plain text (the Markdown reads fine in mail clients); HTML rendering
can layer on later without touching the pipeline. Transient failures (timeouts, 429, 5xx)
are normalized to ``TransientError`` so ``network_retry`` handles backoff.

Hard rule: the API key must never appear in logs or error messages.
"""

from __future__ import annotations

import httpx

from .reliability import TransientError, logger, network_retry

RESEND_ENDPOINT = "https://api.resend.com/emails"
SEND_TIMEOUT_SECONDS = 30.0
DEFAULT_SUBJECT = "arXiv digest"


class EmailDeliveryError(Exception):
    """A non-retryable delivery failure (bad request, auth, etc.)."""


def _subject_from(digest: str, fallback: str = DEFAULT_SUBJECT) -> str:
    """Use the digest's first Markdown heading as the subject, e.g. 'arXiv digest — 2026-07-05'."""
    first_line = digest.strip().splitlines()[0] if digest.strip() else ""
    heading = first_line.lstrip("#").strip()
    return heading or fallback


class ResendEmailDeliverer:
    """Sends the digest to one recipient through Resend. Implements the Deliverer protocol."""

    def __init__(
        self,
        api_key: str,
        from_address: str,
        to_address: str,
        subject: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._from = from_address
        self._to = to_address
        self._subject = subject

    def send(self, digest: str) -> None:
        subject = self._subject if self._subject is not None else _subject_from(digest)
        self._post(subject, digest)
        logger.info("Digest emailed to %s", self._to)

    @network_retry
    def _post(self, subject: str, body: str) -> None:
        try:
            response = httpx.post(
                RESEND_ENDPOINT,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "from": self._from,
                    "to": [self._to],
                    "subject": subject,
                    "text": body,
                },
                timeout=SEND_TIMEOUT_SECONDS,
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientError(f"Resend request failed: {type(exc).__name__}") from exc

        if response.status_code == 429 or response.status_code >= 500:
            raise TransientError(f"Resend transient failure: HTTP {response.status_code}")
        if response.status_code >= 400:
            # Response body is Resend's error JSON — safe to surface, never contains our key.
            raise EmailDeliveryError(
                f"Resend rejected the email: HTTP {response.status_code} {response.text}"
            )
