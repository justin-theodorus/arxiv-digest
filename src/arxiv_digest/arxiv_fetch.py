"""
Fetch new arXiv papers and upsert them into the global ``papers`` table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import arxiv

from .config import Config
from .reliability import TransientError, logger, network_retry

# arXiv ids look like 'http://arxiv.org/abs/2606.26095v1' — strip prefix and the trailing vN.
_ID_PREFIX_RE = re.compile(r"^https?://arxiv\.org/abs/")
_VERSION_SUFFIX_RE = re.compile(r"v\d+$")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Paper:
    """One paper, shaped to the global ``papers`` table"""

    arxiv_id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    primary_category: str | None
    categories: tuple[str, ...]
    published: datetime | None
    updated: datetime | None
    comment: str | None = None      # e.g. "Accepted at ICML 2026" — judge signal (Phase 5)
    journal_ref: str | None = None

    def to_row(self) -> dict:
        """Render to a Supabase upsert row (datetimes to ISO strings)."""
        return {
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "abstract": self.abstract,
            "authors": list(self.authors),
            "primary_category": self.primary_category,
            "categories": list(self.categories),
            "published": self.published.isoformat() if self.published else None,
            "updated": self.updated.isoformat() if self.updated else None,
            "comment": self.comment,
            "journal_ref": self.journal_ref,
        }


def parse_arxiv_id(entry_id: str) -> str:
    """Strip the URL prefix and the ``vN`` version suffix so re-submissions dedupe to one row."""
    stripped = _ID_PREFIX_RE.sub("", entry_id).strip()
    return _VERSION_SUFFIX_RE.sub("", stripped)


def collapse_whitespace(text: str) -> str:
    """Collapse internal whitespace/newlines to single spaces and trim."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def to_paper(result: arxiv.Result) -> Paper:
    """Map an ``arxiv.Result`` to our Paper, per the docs field→column table."""
    return Paper(
        arxiv_id=parse_arxiv_id(result.entry_id),
        title=collapse_whitespace(result.title),
        abstract=collapse_whitespace(result.summary),
        authors=tuple(a.name for a in result.authors),
        primary_category=result.primary_category,
        categories=tuple(result.categories),
        published=result.published,
        updated=result.updated,
        comment=result.comment,
        journal_ref=result.journal_ref,
    )


def _build_query(categories: tuple[str, ...]) -> str:
    return " OR ".join(f"cat:{c}" for c in categories)


@network_retry
def _fetch_raw(config: Config, limit: int, client: arxiv.Client | None) -> list[arxiv.Result]:
    """Run the arXiv query and return raw results. Empty/flaky responses → TransientError.

    the API intermittently returns 200 with an empty feed even for a
    known-non-empty query. In these large categories an empty result is a flake, not a
    quiet day, so we treat it as transient and let the retry policy handle it.
    """
    client = client or arxiv.Client(
        page_size=config.arxiv.page_size,
        delay_seconds=config.arxiv.request_delay_seconds,
    )
    search = arxiv.Search(
        query=_build_query(config.arxiv.categories),
        max_results=limit,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    try:
        results = list(client.results(search))
    except arxiv.ArxivError as exc:
        raise TransientError(f"arXiv request failed: {exc}") from exc
    if not results:
        raise TransientError("arXiv returned an empty feed for a known-non-empty query")
    return results


def fetch_papers(
    config: Config,
    limit: int | None = None,
    client: arxiv.Client | None = None,
) -> list[Paper]:
    """Fetch recent papers, newest first, bounded by the lookback window AND the cap.

    ``limit`` (CLI ``--limit``) overrides ``config.arxiv.max_papers`` for the run.
    """
    effective_limit = limit if limit is not None else config.arxiv.max_papers
    cutoff = datetime.now(tz=UTC) - timedelta(hours=config.arxiv.lookback_hours)

    results = _fetch_raw(config, effective_limit, client)

    papers: list[Paper] = []
    for result in results:
        if result.published and result.published < cutoff:
            break  # sorted desc → everything after this is older too
        papers.append(to_paper(result))
        if len(papers) >= effective_limit:
            break
    logger.info("Fetched %d paper(s) (cap=%d, lookback=%dh)", len(papers), effective_limit,
                config.arxiv.lookback_hours)
    return papers


def upsert_papers(client, papers: list[Paper]) -> int:
    """Idempotently upsert papers on the arxiv_id PK. Returns the count written."""
    if not papers:
        return 0
    rows = [p.to_row() for p in papers]
    client.table("papers").upsert(rows, on_conflict="arxiv_id").execute()
    logger.info("Upserted %d paper(s) into papers", len(rows))
    return len(rows)
