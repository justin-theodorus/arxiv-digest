"""
The two-stage cost funnel. The whole point is ordering: cheap filter before the
expensive summary call.

  Stage 1 (no LLM): pgvector cosine similarity vs the interest embedding, keep the nearest
    ``stage1_top_k`` of today's papers.
  Stage 2 (cheap LLM): the relevance-judge model scores each survivor 0..1 against the stated
    interests.
  Threshold + daily cap: keep ``score >= relevance_threshold``, at most ``daily_cap``. If none
    clear the bar, the result is empty — that is correct, never padded.

Only the survivors of this funnel reach the expensive summarizer.
"""

from __future__ import annotations

from dataclasses import dataclass

import anthropic

from .arxiv_fetch import Paper
from .config import FunnelConfig
from .reliability import TransientError, network_retry
from .summarize import Usage

# A 0..1 relevance score + a short reason is tiny output.
MAX_JUDGE_TOKENS = 256

# Bump whenever the judge prompt or tool schema changes, so cached eval judge scores
# self-invalidate instead of silently comparing a new ranker against stale scores.
PROMPT_VERSION = 1

# Stage 1 is pure top-k: the real cutoff is the Stage-2 LLM score, so we floor the RPC at 0.
STAGE1_MATCH_THRESHOLD = 0.0

RELEVANCE_TOOL = {
    "name": "emit_relevance",
    "description": "Record how relevant an arXiv paper is to the user's stated interests.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "score": {
                "type": "number",
                "description": "Relevance to the stated interests, from 0.0 (irrelevant) to "
                "1.0 (a clear match the user would want in their digest).",
            },
            "reason": {
                "type": "string",
                "description": "One short sentence justifying the score.",
            },
        },
        "required": ["score", "reason"],
        "additionalProperties": False,
    },
}


@dataclass(frozen=True)
class ScoredPaper:
    """A Stage-1 survivor with its cosine similarity — the signal Phase 5 plans on."""

    paper: Paper
    similarity: float


@dataclass(frozen=True)
class JudgedPaper:
    paper: Paper
    score: float
    reason: str
    usage: Usage
    similarity: float = 0.0  # Stage-1 cosine, carried through for logging/planning


def stage1_prefilter(
    supabase,
    interest_vec: tuple[float, ...] | list[float],
    papers: list[Paper],
    funnel_cfg: FunnelConfig,
) -> list[ScoredPaper]:
    """Keep today's papers nearest the interest embedding (pgvector cosine), nearest first.

    ``match_papers`` is global over all embedded papers; we intersect with today's fetched ids
    so the funnel only considers this run's candidates (dedup against history is Phase 3).
    """
    if not papers:
        return []

    response = supabase.rpc(
        "match_papers",
        {
            "query_embedding": list(interest_vec),
            "match_threshold": STAGE1_MATCH_THRESHOLD,
            "match_count": funnel_cfg.stage1_top_k,
        },
    ).execute()

    by_id = {paper.arxiv_id: paper for paper in papers}
    kept: list[ScoredPaper] = []
    for row in response.data or []:  # RPC returns rows ordered by similarity desc
        paper = by_id.get(row["arxiv_id"])
        if paper is not None:
            kept.append(ScoredPaper(paper=paper, similarity=float(row["similarity"])))
    return kept


def _build_judge_prompt(interest_text: str, paper: Paper, extra_context: str | None = None) -> str:
    categories = ", ".join(paper.categories) if paper.categories else "n/a"
    prompt = (
        "Score how relevant this arXiv paper is to the user's research interests.\n\n"
        f"User interests:\n{interest_text}\n\n"
        f"Paper title: {paper.title}\n"
        f"Categories: {categories}\n"
    )
    # Free metadata signal when arXiv provides it (venue acceptance, journal publication).
    if paper.comment:
        prompt += f"Comment: {paper.comment}\n"
    if paper.journal_ref:
        prompt += f"Journal reference: {paper.journal_ref}\n"
    prompt += f"Abstract:\n{paper.abstract}"
    if extra_context:
        prompt += f"\n\nRecent work by the lead author:\n{extra_context}"
    return prompt


@network_retry
def stage2_judge(
    client: anthropic.Anthropic,
    model: str,
    interest_text: str,
    paper: Paper,
    *,
    similarity: float = 0.0,
    extra_context: str | None = None,
) -> JudgedPaper:
    """Judge one paper's relevance with the cheap model. Transient failures normalized for retry."""
    try:
        response = client.messages.create(
            model=model,
            max_tokens=MAX_JUDGE_TOKENS,
            tools=[RELEVANCE_TOOL],
            tool_choice={"type": "tool", "name": "emit_relevance"},
            messages=[
                {
                    "role": "user",
                    "content": _build_judge_prompt(interest_text, paper, extra_context),
                }
            ],
        )
    except (
        anthropic.RateLimitError,
        anthropic.APIConnectionError,
        anthropic.InternalServerError,
    ) as exc:
        raise TransientError(f"Anthropic API transient failure: {type(exc).__name__}") from exc

    score, reason = _extract_relevance(response)
    return JudgedPaper(
        paper=paper,
        score=score,
        reason=reason,
        usage=Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        ),
        similarity=similarity,
    )


def _extract_relevance(response) -> tuple[float, str]:
    for block in response.content:
        if block.type == "tool_use":
            return float(block.input["score"]), block.input["reason"]
    raise ValueError("Model response contained no tool_use block")


def apply_threshold_and_cap(
    judged: list[JudgedPaper], funnel_cfg: FunnelConfig
) -> list[JudgedPaper]:
    """Keep score >= threshold, highest first, capped at daily_cap. May return an empty list."""
    survivors = [j for j in judged if j.score >= funnel_cfg.relevance_threshold]
    survivors.sort(key=lambda j: j.score, reverse=True)
    return survivors[: funnel_cfg.daily_cap]
