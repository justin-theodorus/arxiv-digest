"""
Digest delivery.

A `Deliverer` protocol defines the seam where email/Slack drops in later extensions. Current
implementation prints the digest and writes it to a file, so the pipeline is
end-to-end runnable without any delivery secrets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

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
