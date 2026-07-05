"""
The two-stage funnel pipeline (Phase 2): fetch + embed -> Stage 1 cosine prefilter ->
Stage 2 cheap-LLM relevance judge -> threshold + daily cap -> summarize ONLY the survivors
-> format -> deliver.

The ordering is the whole point: cheap filter before the expensive summary call. Reliability
is built in (each paper's judge/summary is isolated — one failure is skipped, not fatal) and
the per-run cost is logged before (naive baseline) vs after (the funnel) so the saving is
numeric, not asserted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import anthropic
import openai
from supabase import Client

from .arxiv_fetch import fetch_papers
from .config import Config
from .cost import estimate_cost, estimate_embedding_cost
from .db import make_client
from .deliver import ConsoleFileDeliverer, Deliverer
from .digest_format import DigestItem, render_digest
from .embed import embed_and_upsert_papers, make_openai_client
from .funnel import apply_threshold_and_cap, stage1_prefilter, stage2_judge
from .interests import InterestError, get_interest_profile
from .memory import fetch_papers_by_ids, get_feedback, get_seen_ids, mark_seen
from .preference import apply_preference_adjustment, build_profile, count_adjusted
from .reliability import alert, logger, setup_logging
from .summarize import make_anthropic_client, summarize_paper

# Fallback per-paper summary token estimates for the naive baseline, used only when the run
# summarized nothing (so there is no measured average to scale from).
EST_SUMMARY_INPUT_TOKENS = 600
EST_SUMMARY_OUTPUT_TOKENS = 400


@dataclass(frozen=True)
class RunResult:
    fetched: int
    seen_filtered: int
    stage1_kept: int
    judged: int
    preference_adjusted: int
    survivors: int
    summarized: int
    skipped: int
    embedding_tokens: int
    judge_input_tokens: int
    judge_output_tokens: int
    summary_input_tokens: int
    summary_output_tokens: int
    embedding_cost: float
    judge_cost: float
    summary_cost: float
    actual_cost: float
    naive_baseline_cost: float
    digest: str


def run_digest(
    config: Config,
    *,
    limit: int | None = None,
    deliverer: Deliverer | None = None,
    supabase: Client | None = None,
    anthropic_client: anthropic.Anthropic | None = None,
    openai_client: openai.OpenAI | None = None,
) -> RunResult:
    """Run the full funnel pipeline. Dependencies are injectable for testing."""
    setup_logging()
    supabase = supabase or make_client(config.secrets)
    anthropic_client = anthropic_client or make_anthropic_client(config.secrets)
    openai_client = openai_client or make_openai_client(config.secrets)
    deliverer = deliverer or ConsoleFileDeliverer()

    date_label = datetime.now(tz=UTC).date().isoformat()

    papers = fetch_papers(config, limit=limit)
    embedding_tokens = embed_and_upsert_papers(supabase, openai_client, config.embedding, papers)

    try:
        profile = get_interest_profile(supabase, config.secrets.user_id)
    except InterestError as exc:
        alert(f"No interest profile — cannot filter digest: {exc}")
        digest = render_digest(date_label, [])
        deliverer.send(digest)
        return _empty_result(len(papers), embedding_tokens, config, digest)

    # Dedup (Phase 3): drop papers already shown to this user, so nothing repeats across runs.
    seen_ids = get_seen_ids(supabase, config.secrets.user_id)
    candidates = [paper for paper in papers if paper.arxiv_id not in seen_ids]
    seen_filtered = len(papers) - len(candidates)

    # Stage 1: cheap cosine prefilter (no LLM).
    stage1 = stage1_prefilter(supabase, profile.embedding, candidates, config.funnel)

    # Stage 2: cheap LLM judges each survivor; one failure is skipped, not fatal.
    judged = []
    judge_in = judge_out = 0
    for paper in stage1:
        try:
            jp = stage2_judge(
                anthropic_client, config.models.relevance_judge, profile.text, paper
            )
        except Exception as exc:  # graceful degradation
            logger.warning("Skipping %s — relevance judge failed: %s", paper.arxiv_id, exc)
            continue
        judged.append(jp)
        judge_in += jp.usage.input_tokens
        judge_out += jp.usage.output_tokens

    # Preference memory (Phase 3): nudge scores by engagement history before threshold + cap.
    profile_weights = _build_preference_profile(supabase, config)
    adjusted = apply_preference_adjustment(judged, profile_weights, config.preference)
    preference_adjusted = count_adjusted(judged, adjusted)

    survivors = apply_threshold_and_cap(adjusted, config.funnel)

    # Summary: only the survivors reach the expensive model.
    items: list[DigestItem] = []
    skipped = 0
    sum_in = sum_out = 0
    for jp in survivors:
        try:
            result = summarize_paper(anthropic_client, config.models.summarizer, jp.paper)
        except Exception as exc:  # graceful degradation
            logger.warning("Skipping %s — summary failed: %s", jp.paper.arxiv_id, exc)
            skipped += 1
            continue
        items.append(DigestItem(paper=jp.paper, summary=result.summary))
        sum_in += result.usage.input_tokens
        sum_out += result.usage.output_tokens

    digest = render_digest(date_label, items, skipped=skipped)
    deliverer.send(digest)

    # Record what was actually shown so it never repeats. A ledger-write failure must not crash
    # an otherwise-complete run (reliability: degrade, don't die).
    try:
        mark_seen(supabase, config.secrets.user_id, [item.paper.arxiv_id for item in items])
    except Exception as exc:  # noqa: BLE001
        alert(f"Failed to record seen papers (digest already delivered): {exc}")

    embedding_cost = estimate_embedding_cost(config.embedding.model, embedding_tokens)
    judge_cost = estimate_cost(config.models.relevance_judge, judge_in, judge_out)
    summary_cost = estimate_cost(config.models.summarizer, sum_in, sum_out)
    actual_cost = embedding_cost + judge_cost + summary_cost
    naive_baseline_cost = _naive_baseline_cost(config, len(papers), sum_in, sum_out, len(items))

    logger.info(
        "Run complete: fetched=%d seen_filtered=%d stage1=%d judged=%d pref_adjusted=%d "
        "survivors=%d summarized=%d skipped=%d | "
        "cost: embedding=$%.4f judge=$%.4f summary=$%.4f actual=$%.4f "
        "naive_baseline=$%.4f saved=$%.4f",
        len(papers), seen_filtered, len(stage1), len(judged), preference_adjusted,
        len(survivors), len(items), skipped,
        embedding_cost, judge_cost, summary_cost, actual_cost,
        naive_baseline_cost, naive_baseline_cost - actual_cost,
    )
    return RunResult(
        fetched=len(papers),
        seen_filtered=seen_filtered,
        stage1_kept=len(stage1),
        judged=len(judged),
        preference_adjusted=preference_adjusted,
        survivors=len(survivors),
        summarized=len(items),
        skipped=skipped,
        embedding_tokens=embedding_tokens,
        judge_input_tokens=judge_in,
        judge_output_tokens=judge_out,
        summary_input_tokens=sum_in,
        summary_output_tokens=sum_out,
        embedding_cost=embedding_cost,
        judge_cost=judge_cost,
        summary_cost=summary_cost,
        actual_cost=actual_cost,
        naive_baseline_cost=naive_baseline_cost,
        digest=digest,
    )


def _build_preference_profile(supabase, config: Config):
    """Load feedback + the papers it references, and fold them into a PreferenceProfile.

    Disabled config short-circuits to an empty profile (no DB reads), keeping the Phase-2 path
    free of preference work.
    """
    if not config.preference.enabled:
        return build_profile([], {}, config.preference)
    feedback = get_feedback(supabase, config.secrets.user_id)
    papers_by_id = fetch_papers_by_ids(supabase, [record.arxiv_id for record in feedback])
    return build_profile(feedback, papers_by_id, config.preference)


def _naive_baseline_cost(
    config: Config, fetched: int, sum_in: int, sum_out: int, summarized: int
) -> float:
    """What Phase 1 would have cost: summarize EVERY fetched paper with the summary model.

    Scale from this run's measured per-paper summary tokens; fall back to fixed estimates when
    nothing was summarized (so there is no measured average).
    """
    if summarized > 0:
        avg_in = sum_in / summarized
        avg_out = sum_out / summarized
    else:
        avg_in = EST_SUMMARY_INPUT_TOKENS
        avg_out = EST_SUMMARY_OUTPUT_TOKENS
    return estimate_cost(config.models.summarizer, round(avg_in * fetched), round(avg_out * fetched))


def _empty_result(fetched: int, embedding_tokens: int, config: Config, digest: str) -> RunResult:
    embedding_cost = estimate_embedding_cost(config.embedding.model, embedding_tokens)
    naive_baseline_cost = _naive_baseline_cost(config, fetched, 0, 0, 0)
    return RunResult(
        fetched=fetched,
        seen_filtered=0,
        stage1_kept=0,
        judged=0,
        preference_adjusted=0,
        survivors=0,
        summarized=0,
        skipped=0,
        embedding_tokens=embedding_tokens,
        judge_input_tokens=0,
        judge_output_tokens=0,
        summary_input_tokens=0,
        summary_output_tokens=0,
        embedding_cost=embedding_cost,
        judge_cost=0.0,
        summary_cost=0.0,
        actual_cost=embedding_cost,
        naive_baseline_cost=naive_baseline_cost,
        digest=digest,
    )
