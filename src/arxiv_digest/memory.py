"""
Persistence layer: the per-user ``seen`` dedup ledger and the ``feedback``
engagement log.

Style mirrors ``interests.py`` — direct ``supabase.table()`` calls, a boundary error type, and
small frozen dataclasses — rather than a heavier repository abstraction we don't need yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .reliability import logger

# The only actions the feedback table accepts (mirrors the CHECK constraint in db/schema.sql).
FEEDBACK_ACTIONS = ("opened", "starred", "dismissed")


class FeedbackError(Exception):
    """Raised when a feedback action is invalid (e.g. not one of FEEDBACK_ACTIONS)."""


@dataclass(frozen=True)
class FeedbackRecord:
    """One engagement event, the signal preference learning (Phase 3) and evals (Phase 4) read."""

    arxiv_id: str
    action: str
    ts: datetime | None


@dataclass(frozen=True)
class PaperFeatures:
    """The slice of a paper preference learning needs: who wrote it and what it says."""

    arxiv_id: str
    authors: tuple[str, ...]
    title: str
    abstract: str


# --- seen ledger (dedup) ---------------------------------------------------------------------


def get_seen_ids(supabase, user_id: str) -> set[str]:
    """Load every arxiv_id this user has already been shown, so the funnel can skip them."""
    response = supabase.table("seen").select("arxiv_id").eq("user_id", user_id).execute()
    return {row["arxiv_id"] for row in (response.data or [])}


def mark_seen(supabase, user_id: str, arxiv_ids: list[str]) -> int:
    """Record that papers were shown to the user. Idempotent on the (user_id, arxiv_id) PK.

    Re-running a day is therefore safe — an already-seen paper is a no-op upsert.
    """
    if not arxiv_ids:
        return 0
    rows = [{"user_id": user_id, "arxiv_id": arxiv_id} for arxiv_id in arxiv_ids]
    supabase.table("seen").upsert(rows, on_conflict="user_id,arxiv_id").execute()
    logger.info("Marked %d paper(s) seen for user", len(rows))
    return len(rows)


# --- rendered digests (Phase 6 web surface) ---------------------------------------------------


def store_digest(supabase, user_id: str, run_date: str, content_md: str, items: list[dict]) -> None:
    """Persist the rendered digest so the web page can show it under RLS.

    Idempotent on (user_id, run_date): re-running a day overwrites that day's digest.
    """
    supabase.table("digests").upsert(
        {
            "user_id": user_id,
            "run_date": run_date,
            "content_md": content_md,
            "items_json": items,
        },
        on_conflict="user_id,run_date",
    ).execute()
    logger.info("Stored digest for %s (%d item(s))", run_date, len(items))


# --- feedback log (preference signal) --------------------------------------------------------


def record_feedback(supabase, user_id: str, arxiv_id: str, action: str) -> None:
    """Log one engagement action. Validates ``action`` at the boundary and fails fast."""
    if action not in FEEDBACK_ACTIONS:
        raise FeedbackError(
            f"Unknown feedback action '{action}'. Expected one of: {', '.join(FEEDBACK_ACTIONS)}."
        )
    supabase.table("feedback").insert(
        {"user_id": user_id, "arxiv_id": arxiv_id, "action": action}
    ).execute()
    logger.info("Recorded feedback '%s' for %s", action, arxiv_id)


def get_feedback(supabase, user_id: str) -> list[FeedbackRecord]:
    """Load the user's full engagement history (the input to building a preference profile)."""
    response = (
        supabase.table("feedback")
        .select("arxiv_id, action, ts")
        .eq("user_id", user_id)
        .execute()
    )
    return [
        FeedbackRecord(
            arxiv_id=row["arxiv_id"],
            action=row["action"],
            ts=_parse_ts(row.get("ts")),
        )
        for row in (response.data or [])
    ]


def fetch_papers_by_ids(supabase, arxiv_ids: list[str]) -> dict[str, PaperFeatures]:
    """Load the author/title/abstract features for the given papers, keyed by arxiv_id.

    Used to hydrate feedback rows (which carry only an id) with the content the preference
    profile scores over.
    """
    unique_ids = list(dict.fromkeys(arxiv_ids))  # de-dup, preserve order
    if not unique_ids:
        return {}
    response = (
        supabase.table("papers")
        .select("arxiv_id, authors, title, abstract")
        .in_("arxiv_id", unique_ids)
        .execute()
    )
    return {
        row["arxiv_id"]: PaperFeatures(
            arxiv_id=row["arxiv_id"],
            authors=tuple(row.get("authors") or ()),
            title=row.get("title") or "",
            abstract=row.get("abstract") or "",
        )
        for row in (response.data or [])
    }


def _parse_ts(value) -> datetime | None:
    """Normalize a Supabase timestamptz (ISO string) to a datetime; tolerate None/odd input."""
    if value is None or isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
