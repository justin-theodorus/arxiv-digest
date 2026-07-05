"""
CLI entrypoints: `uv run fetch` and `uv run digest`

Both wrap the run in a fatal-error guard that alerts loudly and exits non-zero, so a
scheduled (unattended) failure is visible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .arxiv_fetch import fetch_papers
from .config import DEFAULT_CONFIG_PATH, load_config
from .db import make_client
from .embed import embed_and_upsert_papers, make_openai_client
from .interests import set_interest
from .memory import FEEDBACK_ACTIONS, record_feedback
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
    """Phase 0/2 entrypoint: pull today's papers into Supabase WITH Stage-1 embeddings."""
    args = _parse_args()
    setup_logging()
    try:
        config = load_config(args.config)
        papers = fetch_papers(config, limit=args.limit)
        embed_and_upsert_papers(
            make_client(config.secrets),
            make_openai_client(config.secrets),
            config.embedding,
            papers,
        )
    except Exception as exc:
        alert(f"fetch run failed: {exc}")
        sys.exit(1)
    logger.info("fetch complete: %d paper(s) upserted", len(papers))


def interests() -> None:
    """Set/replace the natural-language interest profile: `uv run interests "..."`."""
    parser = argparse.ArgumentParser(description="Set your arXiv digest interest profile")
    parser.add_argument("text", help="Plain-English description of what you want in your digest.")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.toml."
    )
    args = parser.parse_args()
    setup_logging()
    try:
        config = load_config(args.config)
        set_interest(
            make_client(config.secrets),
            make_openai_client(config.secrets),
            config.embedding,
            config.secrets.user_id,
            args.text,
        )
    except Exception as exc:
        alert(f"interests update failed: {exc}")
        sys.exit(1)
    logger.info("Interest profile saved.")


def feedback() -> None:
    """Phase 3 entrypoint: log an engagement action — `uv run feedback <arxiv_id> <action>`.

    The naive single-user feedback surface (the web buttons are Phase 6). This is the signal
    preference memory ranks on and Phase 4 will evaluate against.
    """
    parser = argparse.ArgumentParser(description="Record feedback on a digest paper")
    parser.add_argument("arxiv_id", help="The paper's arXiv id, e.g. 2606.26095 (versionless).")
    parser.add_argument(
        "action", choices=FEEDBACK_ACTIONS, help="What you did with the paper."
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.toml."
    )
    args = parser.parse_args()
    setup_logging()
    try:
        config = load_config(args.config)
        record_feedback(
            make_client(config.secrets),
            config.secrets.user_id,
            args.arxiv_id,
            args.action,
        )
    except Exception as exc:
        alert(f"feedback record failed: {exc}")
        sys.exit(1)
    logger.info("Recorded '%s' for %s.", args.action, args.arxiv_id)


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
