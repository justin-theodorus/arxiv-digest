"""
Digest delivery.

A `Deliverer` protocol defines the seam where email/Slack drops in later extensions. Current
implementation prints the digest and writes it to a file, so the pipeline is
end-to-end runnable without any delivery secrets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .config import Config
from .email_deliver import ResendEmailDeliverer
from .reliability import logger

DEFAULT_DIGEST_PATH = Path("digest.md")


class Deliverer(Protocol):
    def send(self, digest: str) -> None: ...


class ConsoleFileDeliverer:
    """Prints the digest and writes it to a Markdown file."""

    def __init__(self, path: Path = DEFAULT_DIGEST_PATH) -> None:
        self._path = path

    def send(self, digest: str) -> None:
        print(digest)
        self._path.write_text(digest, encoding="utf-8")
        logger.info("Digest written to %s", self._path)


def make_deliverer(config: Config) -> Deliverer:
    """Pick the deliverer from config: email when configured AND keyed, else console/file."""
    if config.delivery.method == "email":
        if config.secrets.resend_api_key:
            return ResendEmailDeliverer(
                api_key=config.secrets.resend_api_key,
                from_address=config.delivery.from_address,
                to_address=config.secrets.user_email,
            )
        logger.info("RESEND_API_KEY not set — falling back to console delivery.")
    return ConsoleFileDeliverer()
