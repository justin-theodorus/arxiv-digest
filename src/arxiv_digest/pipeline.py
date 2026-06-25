"""
The naive pipeline: fetch -> summarize every paper -> format -> deliver.

Reliability is built in: each paper's summary is isolated (one failure is skipped, not
fatal), and the per-run cost + counts are logged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import anthropic
from supabase import Client

from .arxiv_fetch import fetch_papers, upsert_papers
from .config import Config
from .cost import estimate_cost
from .db import make_client
from .deliver import ConsoleFileDeliverer, Deliverer
from .digest_format import DigestItem, render_digest
from .reliability import logger, setup_logging
from .summarize import make_anthropic_client, summarize_paper


@dataclass(frozen=True)
class RunResult:
    fetched: int
    summarized: int
    skipped: int
    input_tokens: int
    output_tokens: int
    cost: float
    digest: str


def run_digest(
    config: Config,
    *,
    limit: int | None = None,
    deliverer: Deliverer | None = None,
    supabase: Client | None = None,
    anthropic_client: anthropic.Anthropic | None = None,
) -> RunResult:
    """Run the full pipeline. Dependencies are injectable for testing."""
    setup_logging()
    supabase = supabase or make_client(config.secrets)
    anthropic_client = anthropic_client or make_anthropic_client(config.secrets)
    deliverer = deliverer or ConsoleFileDeliverer()

    papers = fetch_papers(config, limit=limit)
    upsert_papers(supabase, papers)

    items: list[DigestItem] = []
    skipped = 0
    total_in = 0
    total_out = 0

    for paper in papers:
        try:
            result = summarize_paper(anthropic_client, config.models.summarizer, paper)
        except Exception as exc:  # graceful degradation: skip one, never crash the run
            logger.warning("Skipping %s — summary failed: %s", paper.arxiv_id, exc)
            skipped += 1
            continue
        items.append(DigestItem(paper=paper, summary=result.summary))
        total_in += result.usage.input_tokens
        total_out += result.usage.output_tokens

    date_label = datetime.now(tz=UTC).date().isoformat()
    digest = render_digest(date_label, items, skipped=skipped)
    deliverer.send(digest)

    cost = estimate_cost(config.models.summarizer, total_in, total_out)
    logger.info(
        "Run complete: fetched=%d summarized=%d skipped=%d "
        "input_tokens=%d output_tokens=%d est_cost=$%.4f",
        len(papers), len(items), skipped, total_in, total_out, cost,
    )
    return RunResult(
        fetched=len(papers),
        summarized=len(items),
        skipped=skipped,
        input_tokens=total_in,
        output_tokens=total_out,
        cost=cost,
        digest=digest,
    )
