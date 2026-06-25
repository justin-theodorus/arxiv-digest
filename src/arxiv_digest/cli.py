"""
CLI entrypoints: `uv run fetch` and `uv run digest`

Both wrap the run in a fatal-error guard that alerts loudly and exits non-zero, so a
scheduled (unattended) failure is visible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .arxiv_fetch import fetch_papers, upsert_papers
from .config import DEFAULT_CONFIG_PATH, load_config
from .db import make_client
from .pipeline import run_digest
from .reliability import alert, logger, setup_logging


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="arXiv digest pipeline")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap papers fetched/summarized this run (overrides [arxiv].max_papers).",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.toml."
    )
    return parser.parse_args(argv)


def fetch() -> None:
    """Phase 0 entrypoint: pull today's papers into Supabase."""
    args = _parse_args()
    setup_logging()
    try:
        config = load_config(args.config)
        papers = fetch_papers(config, limit=args.limit)
        upsert_papers(make_client(config.secrets), papers)
    except Exception as exc:
        alert(f"fetch run failed: {exc}")
        sys.exit(1)
    logger.info("fetch complete: %d paper(s) upserted", len(papers))


def digest() -> None:
    """Phase 1 entrypoint: fetch -> summarize all -> format -> deliver."""
    args = _parse_args()
    setup_logging()
    try:
        config = load_config(args.config)
        run_digest(config, limit=args.limit)
    except Exception as exc:
        alert(f"digest run failed: {exc}")
        sys.exit(1)
