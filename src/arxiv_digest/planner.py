"""
Phase-5 dynamic planning at the filter stage.

Up to Phase 4 the funnel is a fixed sequence — orchestration. Here the MODEL chooses a
per-paper strategy before Stage 2 runs: judge it directly, enrich with the lead author's
recent work first, or skip the judge call entirely for an obvious non-match. One cheap batch
call makes those decisions; the guardrail is a hard cost ceiling (a CostLedger charged per
call) plus a lookup cap, so planning freedom can never blow the Phase-2 cost budget.

Failure posture: the planner is an OPTIMIZATION. If the plan call fails, everything degrades
to judge-all (the fixed funnel); if an author lookup fails, that paper is judged without
context. A planner outage must never kill the digest.
"""

from __future__ import annotations

from dataclasses import dataclass

import anthropic
import arxiv

from .config import Config
from .cost import CostLedger, estimate_cost
from .funnel import JudgedPaper, ScoredPaper, stage2_judge
from .reliability import TransientError, logger, network_retry
from .summarize import Usage

ACTIONS = ("judge", "judge_with_author_context", "skip")

# Per-action cost estimates for the ceiling check, in tokens. Judge prompts are interest +
# abstract (+ optional author context); outputs are a tiny tool call.
EST_JUDGE_INPUT_TOKENS = 700
EST_JUDGE_OUTPUT_TOKENS = 60
EST_CONTEXT_EXTRA_TOKENS = 200

MAX_PLAN_TOKENS = 2048

PLAN_TOOL = {
    "name": "emit_plan",
    "description": "Record the filtering strategy for each candidate paper.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "arxiv_id": {"type": "string"},
                        "action": {"type": "string", "enum": list(ACTIONS)},
                        "reason": {
                            "type": "string",
                            "description": "One short sentence for this choice.",
                        },
                    },
                    "required": ["arxiv_id", "action", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    },
}


@dataclass(frozen=True)
class PlanDecision:
    arxiv_id: str
    action: str
    reason: str


@dataclass(frozen=True)
class PlannerStats:
    """What the planner did this run — the observable 'different papers, different paths'."""

    planned: int            # papers the plan covered
    judged_direct: int
    enriched: int           # judged with author context
    skipped: int            # planner said not worth a judge call
    downgraded: int         # enrich → judge (budget or lookup cap)
    dropped: int            # not judged at all — ceiling reached
    plan_input_tokens: int
    plan_output_tokens: int
    spent: float            # total stage-2 spend recorded by the ledger


def _plan_prompt(interest_text: str, scored: list[ScoredPaper]) -> str:
    lines = []
    for sp in scored:
        paper = sp.paper
        lead = paper.authors[0] if paper.authors else "unknown"
        comment = f" | {paper.comment}" if paper.comment else ""
        lines.append(
            f"{paper.arxiv_id} | sim={sp.similarity:.2f} | {paper.title} | {lead}{comment}"
        )
    batch = "\n".join(lines)
    return (
        "You are the filtering planner for an arXiv digest. For each candidate paper below, "
        "choose the cheapest action that still gets the relevance call right:\n"
        "- 'judge': score it directly (the default).\n"
        "- 'judge_with_author_context': fetch the lead author's recent work first — worth it "
        "only when the title + similarity leave the call genuinely borderline or the topic "
        "looks unfamiliar.\n"
        "- 'skip': title and similarity make it an obvious non-match; don't spend a call.\n\n"
        f"User interests:\n{interest_text}\n\n"
        "Candidates (arxiv_id | stage-1 similarity | title | lead author | note):\n"
        f"{batch}"
    )


@network_retry
def plan_batch(
    client: anthropic.Anthropic,
    model: str,
    interest_text: str,
    scored: list[ScoredPaper],
) -> tuple[list[PlanDecision], Usage]:
    """One batch planning call — the decision moment. Raises on failure; callers fall back."""
    try:
        response = client.messages.create(
            model=model,
            max_tokens=MAX_PLAN_TOKENS,
            tools=[PLAN_TOOL],
            tool_choice={"type": "tool", "name": "emit_plan"},
            messages=[{"role": "user", "content": _plan_prompt(interest_text, scored)}],
        )
    except (
        anthropic.RateLimitError,
        anthropic.APIConnectionError,
        anthropic.InternalServerError,
    ) as exc:
        raise TransientError(f"Anthropic API transient failure: {type(exc).__name__}") from exc

    decisions = _extract_decisions(response)
    usage = Usage(
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
    return decisions, usage


def _extract_decisions(response) -> list[PlanDecision]:
    for block in response.content:
        if block.type == "tool_use":
            decisions = []
            for raw in block.input.get("decisions", []):
                action = raw.get("action")
                if action not in ACTIONS:
                    continue  # malformed entry → the paper falls back to 'judge'
                decisions.append(
                    PlanDecision(
                        arxiv_id=str(raw.get("arxiv_id", "")),
                        action=action,
                        reason=str(raw.get("reason", "")),
                    )
                )
            return decisions
    raise ValueError("Planner response contained no tool_use block")


def fetch_author_context(
    arxiv_client: arxiv.Client, author: str, recent_count: int
) -> str | None:
    """Recent titles by the (lead) author, newline-joined — or None if the lookup fails.

    Known noise: arXiv author search matches by name string, so common names collide with
    other researchers. Acceptable for a judge hint; never treated as ground truth.
    """
    search = arxiv.Search(
        query=f'au:"{author}"',
        max_results=recent_count,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    try:
        titles = [result.title for result in arxiv_client.results(search)]
    except Exception as exc:  # noqa: BLE001 — enrichment is optional; degrade to plain judge
        logger.warning("Author lookup failed for %s: %s", author, type(exc).__name__)
        return None
    return "\n".join(f"- {title}" for title in titles) if titles else None


def plan_and_judge(
    anthropic_client: anthropic.Anthropic,
    config: Config,
    interest_text: str,
    scored: list[ScoredPaper],
    *,
    arxiv_client: arxiv.Client | None = None,
    author_context_fn=None,
) -> tuple[list[JudgedPaper], PlannerStats]:
    """The planner path for Stage 2: plan the batch, then execute per-paper actions within
    the cost ceiling. Returns judged papers (skips excluded) + stats for the run log."""
    cfg = config.planner
    ledger = CostLedger()
    lookup = author_context_fn or (
        lambda author: fetch_author_context(
            arxiv_client
            or arxiv.Client(
                page_size=config.arxiv.page_size,
                delay_seconds=config.arxiv.request_delay_seconds,
            ),
            author,
            cfg.author_recent_count,
        )
    )

    try:
        decisions, plan_usage = plan_batch(anthropic_client, cfg.model, interest_text, scored)
    except Exception as exc:  # noqa: BLE001 — planner outage → fixed funnel behavior
        logger.warning("Planner call failed (%s) — judging all papers directly", exc)
        decisions, plan_usage = [], Usage(0, 0)
    ledger.charge(cfg.model, plan_usage.input_tokens, plan_usage.output_tokens)
    # First decision per id wins; unlisted ids default to 'judge' (graceful degradation).
    by_id: dict[str, PlanDecision] = {}
    for decision in decisions:
        by_id.setdefault(decision.arxiv_id, decision)

    judge_model = config.models.relevance_judge
    est_judge = estimate_cost(judge_model, EST_JUDGE_INPUT_TOKENS, EST_JUDGE_OUTPUT_TOKENS)
    est_enriched = estimate_cost(
        judge_model,
        EST_JUDGE_INPUT_TOKENS + EST_CONTEXT_EXTRA_TOKENS,
        EST_JUDGE_OUTPUT_TOKENS,
    )

    judged: list[JudgedPaper] = []
    direct = enriched = skipped = downgraded = dropped = 0
    lookups = 0
    for index, sp in enumerate(scored):
        decision = by_id.get(sp.paper.arxiv_id)
        action = decision.action if decision else "judge"

        if action == "skip":
            skipped += 1
            logger.info("Planner: skip %s (%s)", sp.paper.arxiv_id, _reason(decision))
            continue

        if action == "judge_with_author_context" and (
            lookups >= cfg.max_author_lookups
            or not ledger.can_afford(est_enriched, cfg.cost_ceiling_usd)
        ):
            action = "judge"
            downgraded += 1

        if not ledger.can_afford(est_judge, cfg.cost_ceiling_usd):
            dropped = len(scored) - index  # this paper and everything after it
            logger.warning(
                "Planner: cost ceiling $%.2f reached — dropping %d remaining paper(s)",
                cfg.cost_ceiling_usd, dropped,
            )
            break

        extra_context = None
        if action == "judge_with_author_context":
            lookups += 1
            lead_author = sp.paper.authors[0] if sp.paper.authors else None
            extra_context = lookup(lead_author) if lead_author else None

        try:
            jp = stage2_judge(
                anthropic_client,
                judge_model,
                interest_text,
                sp.paper,
                similarity=sp.similarity,
                extra_context=extra_context,
            )
        except Exception as exc:  # graceful degradation, same as the fixed path
            logger.warning("Skipping %s — relevance judge failed: %s", sp.paper.arxiv_id, exc)
            continue
        ledger.charge(judge_model, jp.usage.input_tokens, jp.usage.output_tokens)
        judged.append(jp)
        if extra_context is not None:
            enriched += 1
            logger.info(
                "Planner: enriched %s with author context (%s)",
                sp.paper.arxiv_id, _reason(decision),
            )
        else:
            direct += 1

    stats = PlannerStats(
        planned=len(by_id),
        judged_direct=direct,
        enriched=enriched,
        skipped=skipped,
        downgraded=downgraded,
        dropped=dropped,
        plan_input_tokens=plan_usage.input_tokens,
        plan_output_tokens=plan_usage.output_tokens,
        spent=ledger.spent,
    )
    return judged, stats


def _reason(decision: PlanDecision | None) -> str:
    return decision.reason if decision else "unplanned"
