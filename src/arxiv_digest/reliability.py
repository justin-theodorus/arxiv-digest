"""
Reliability primitives

Provides:
  * ``TransientError`` — a normalized "retry me" signal (e.g. the arXiv empty-feed flake).
  * ``network_retry`` — a tenacity decorator: exponential backoff, capped attempts.
  * ``alert`` — loud failure notification hook (stub now; email/Slack swaps in with delivery).

Hard rule: never put secrets in log/alert messages.
"""

from __future__ import annotations

import logging

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger("arxiv_digest")

# Retry/backoff tuning. Kept as named constants (no magic numbers).
MAX_ATTEMPTS = 4
BACKOFF_MIN_SECONDS = 2.0
BACKOFF_MAX_SECONDS = 30.0


class TransientError(Exception):
    """A failure that is expected to be temporary and worth retrying.

    Callers normalize provider-specific flakes (arXiv empty feed, request timeouts) into
    this so the retry policy has a single, intentional trigger.
    """


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the package logger once, idempotently."""
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(level)


def network_retry(func):
    """Decorator: retry ``func`` on TransientError with capped exponential backoff."""
    wrapped = retry(
        reraise=True,
        stop=stop_after_attempt(MAX_ATTEMPTS),
        wait=wait_exponential(multiplier=1, min=BACKOFF_MIN_SECONDS, max=BACKOFF_MAX_SECONDS),
        retry=retry_if_exception_type(TransientError),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    return wrapped(func)


# Optional out-of-band notifier (e.g. an alert email), wired by the CLI after config load.
# alert() must stay dependable, so a notifier failure is swallowed after logging.
_alert_notifier = None


def set_alert_notifier(notifier) -> None:
    """Install (or clear, with None) the out-of-band alert channel."""
    global _alert_notifier
    _alert_notifier = notifier


def alert(message: str) -> None:
    """Surface a run failure loudly: always log at ERROR, and notify out-of-band if wired."""
    logger.error("ALERT: %s", message)
    if _alert_notifier is None:
        return
    try:
        _alert_notifier(message)
    except Exception as exc:  # noqa: BLE001 — alerting must never raise
        logger.error("Alert notifier failed: %s", type(exc).__name__)
