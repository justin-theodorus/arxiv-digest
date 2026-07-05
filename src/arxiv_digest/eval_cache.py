"""
File-backed cache for eval replays, under a gitignored directory (default ``.eval_cache/``).

Embeddings and judge scores are the two expensive inputs to an offline replay; caching them
means the second replay of the same eval set costs $0 and runs in milliseconds — which is what
makes threshold sweeps and A/B ranker comparisons a tight loop instead of a paid batch job.

Judge keys include ``funnel.PROMPT_VERSION`` so editing the judge prompt invalidates scores.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def embedding_key(model: str, text: str) -> str:
    return _digest("embed", model, text)


def judge_key(model: str, interest_text: str, prompt_version: int, arxiv_id: str) -> str:
    return _digest("judge", model, interest_text, str(prompt_version), arxiv_id)


def llm_key(model: str, tool_name: str, prompt: str) -> str:
    """Prompt-hash key for whole LLM calls (planner replays): any prompt change — including
    injected author context — self-invalidates without a manual version bump."""
    return _digest("llm", model, tool_name, prompt)


def author_key(author: str, month: str) -> str:
    """Author-context lookups cached per calendar month, so replays are stable within a month
    but pick up an author's new papers eventually."""
    return _digest("author", author, month)


def _digest(*parts: str) -> str:
    joined = "\x1f".join(parts)  # unit separator: unambiguous field boundary
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


class EvalCache:
    """A tiny JSON-per-key store: ``<root>/<kind>/<sha256>.json``."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def get(self, kind: str, key: str) -> Any | None:
        path = self._path(kind, key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None  # a corrupt entry is a miss, not a crash

    def put(self, kind: str, key: str, value: Any) -> None:
        path = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def _path(self, kind: str, key: str) -> Path:
        return self._root / kind / f"{key}.json"
