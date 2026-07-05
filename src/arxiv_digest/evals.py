"""
Phase-4 eval harness: a frozen, git-versioned eval set + an offline replay of the
production funnel + precision/recall metrics.

The replay reuses the production ranker pieces directly (``stage2_judge``,
``apply_preference_adjustment``, ``apply_threshold_and_cap``) so what you measure IS what
ships — only fetch/deliver/mark_seen side effects are absent. Stage 1 is recomputed as exact
cosine in pure Python (the eval set is ≤ a few hundred papers; pgvector adds nothing here).

Metric stance mirrors plan.md: precision is the headline (of what we showed, how much was
worth showing); recall is the watched secondary (what good papers the funnel dropped).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .planner import PlannerStats

from .arxiv_fetch import Paper
from .config import Config, FunnelConfig
from .cost import estimate_cost, estimate_embedding_cost
from .embed import embed_texts, paper_embed_input
from .eval_cache import EvalCache, author_key, embedding_key, judge_key, llm_key
from .funnel import PROMPT_VERSION, JudgedPaper, apply_threshold_and_cap, stage2_judge
from .preference import PreferenceProfile, apply_preference_adjustment
from .reliability import logger
from .summarize import Usage

EVAL_SOURCES = ("hand", "behavior")


class EvalSetError(Exception):
    """Raised on malformed eval-set files or invalid examples."""


@dataclass(frozen=True)
class EvalExample:
    """One labeled paper: would the user want this in their digest? (y/n)."""

    arxiv_id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    categories: tuple[str, ...]
    published: str | None
    label: bool
    source: str  # "hand" | "behavior"
    labeled_at: str | None = None

    def to_paper(self) -> Paper:
        """Bridge to the production funnel functions, which operate on Paper."""
        return Paper(
            arxiv_id=self.arxiv_id,
            title=self.title,
            abstract=self.abstract,
            authors=self.authors,
            primary_category=self.categories[0] if self.categories else None,
            categories=self.categories,
            published=None,
            updated=None,
        )


def load_eval_set(path: Path) -> list[EvalExample]:
    """Read the JSONL eval set. Missing file → empty set (a fresh repo has no labels yet)."""
    if not path.exists():
        return []
    examples: list[EvalExample] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            examples.append(_from_raw(raw))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise EvalSetError(f"Malformed eval set line {line_no} in {path}: {exc}") from exc
    return examples


def append_examples(path: Path, new: list[EvalExample]) -> tuple[int, int]:
    """Fold new examples into the set. Returns (added_or_replaced, skipped).

    Precedence: hand labels win. A hand example replaces an existing behavior one; anything
    else with an already-present arxiv_id is skipped (conflicting labels are reported, never
    silently overwritten). The file is rewritten atomically in id-stable order.
    """
    existing = {ex.arxiv_id: ex for ex in load_eval_set(path)}
    added = skipped = 0
    for example in new:
        if example.source not in EVAL_SOURCES:
            raise EvalSetError(f"Unknown eval source '{example.source}' for {example.arxiv_id}")
        current = existing.get(example.arxiv_id)
        if current is None:
            existing[example.arxiv_id] = example
            added += 1
        elif current.source == "behavior" and example.source == "hand":
            existing[example.arxiv_id] = example  # hand wins over behavior
            added += 1
        else:
            if current.label != example.label:
                logger.warning(
                    "Eval label conflict for %s: kept %s/%s, ignored %s/%s",
                    example.arxiv_id, current.source, current.label,
                    example.source, example.label,
                )
            skipped += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(_to_raw(ex)) for ex in existing.values()]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return added, skipped


def _from_raw(raw: dict) -> EvalExample:
    return EvalExample(
        arxiv_id=str(raw["arxiv_id"]),
        title=str(raw["title"]),
        abstract=str(raw["abstract"]),
        authors=tuple(raw.get("authors") or ()),
        categories=tuple(raw.get("categories") or ()),
        published=raw.get("published"),
        label=bool(raw["label"]),
        source=str(raw.get("source", "hand")),
        labeled_at=raw.get("labeled_at"),
    )


def _to_raw(example: EvalExample) -> dict:
    return {
        "arxiv_id": example.arxiv_id,
        "title": example.title,
        "abstract": example.abstract,
        "authors": list(example.authors),
        "categories": list(example.categories),
        "published": example.published,
        "label": example.label,
        "source": example.source,
        "labeled_at": example.labeled_at,
    }


# --- metrics ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalMetrics:
    """Precision-first digest quality. None means undefined (nothing shown / no positives)."""

    shown: int
    relevant_shown: int
    total_relevant: int
    precision: float | None  # relevant_shown / shown
    recall: float | None     # relevant_shown / total_relevant
    threshold: float
    cap: int


def compute_metrics(
    shown_ids: list[str], examples: list[EvalExample], *, threshold: float, cap: int
) -> EvalMetrics:
    labels = {ex.arxiv_id: ex.label for ex in examples}
    shown = len(shown_ids)
    relevant_shown = sum(1 for arxiv_id in shown_ids if labels.get(arxiv_id))
    total_relevant = sum(1 for ex in examples if ex.label)
    return EvalMetrics(
        shown=shown,
        relevant_shown=relevant_shown,
        total_relevant=total_relevant,
        precision=(relevant_shown / shown) if shown else None,
        recall=(relevant_shown / total_relevant) if total_relevant else None,
        threshold=threshold,
        cap=cap,
    )


# --- offline replay ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayResult:
    """One offline run of the ranker over the eval set."""

    judged: list[JudgedPaper]        # every stage-1 survivor with (adjusted) scores
    shown_ids: list[str]             # what the digest would have contained
    metrics: EvalMetrics
    cost: float                      # spend for THIS replay (cache misses only)
    judge_cache_hits: int
    judge_cache_misses: int


def replay(
    examples: list[EvalExample],
    interest_text: str,
    config: Config,
    *,
    anthropic_client,
    openai_client,
    cache: EvalCache,
    preference_profile: PreferenceProfile | None = None,
    funnel_cfg: FunnelConfig | None = None,
) -> ReplayResult:
    """Run the production ranker over the frozen set: embed → cosine top-k → judge →
    (optional) preference adjustment → threshold + cap → metrics."""
    if not examples:
        raise EvalSetError("Eval set is empty — label some papers first (`uv run evals label`).")
    funnel_cfg = funnel_cfg or config.funnel

    stage1, embed_tokens = _stage1_cosine(
        examples, interest_text, config, openai_client, cache, funnel_cfg.stage1_top_k
    )

    judged: list[JudgedPaper] = []
    hits = misses = 0
    judge_in = judge_out = 0
    model = config.models.relevance_judge
    for example, similarity in stage1:
        key = judge_key(model, interest_text, PROMPT_VERSION, example.arxiv_id)
        cached = cache.get("judge", key)
        if cached is not None:
            hits += 1
            judged.append(
                JudgedPaper(
                    paper=example.to_paper(),
                    score=float(cached["score"]),
                    reason=str(cached["reason"]),
                    usage=Usage(0, 0),
                    similarity=similarity,
                )
            )
            continue
        misses += 1
        jp = stage2_judge(
            anthropic_client, model, interest_text, example.to_paper(), similarity=similarity
        )
        cache.put("judge", key, {"score": jp.score, "reason": jp.reason})
        judge_in += jp.usage.input_tokens
        judge_out += jp.usage.output_tokens
        judged.append(jp)

    if preference_profile is not None:
        judged = apply_preference_adjustment(judged, preference_profile, config.preference)

    survivors = apply_threshold_and_cap(judged, funnel_cfg)
    shown_ids = [jp.paper.arxiv_id for jp in survivors]
    metrics = compute_metrics(
        shown_ids, examples, threshold=funnel_cfg.relevance_threshold, cap=funnel_cfg.daily_cap
    )
    cost = estimate_embedding_cost(config.embedding.model, embed_tokens) + estimate_cost(
        model, judge_in, judge_out
    )
    return ReplayResult(
        judged=judged,
        shown_ids=shown_ids,
        metrics=metrics,
        cost=cost,
        judge_cache_hits=hits,
        judge_cache_misses=misses,
    )


def sweep(
    judged: list[JudgedPaper],
    examples: list[EvalExample],
    thresholds: list[float],
    funnel_cfg: FunnelConfig,
) -> list[EvalMetrics]:
    """Metrics per candidate threshold — pure post-processing over already-judged scores,
    so a full sweep after one replay costs $0."""
    results = []
    for threshold in thresholds:
        cfg = replace(funnel_cfg, relevance_threshold=threshold)
        shown = [jp.paper.arxiv_id for jp in apply_threshold_and_cap(judged, cfg)]
        results.append(
            compute_metrics(shown, examples, threshold=threshold, cap=cfg.daily_cap)
        )
    return results


def _stage1_cosine(
    examples: list[EvalExample],
    interest_text: str,
    config: Config,
    openai_client,
    cache: EvalCache,
    top_k: int,
) -> tuple[list[tuple[EvalExample, float]], int]:
    """Cache-first embeddings + exact cosine, nearest first, capped at top_k.
    Returns (scored examples, embedding tokens spent now)."""
    interest_vec, embed_tokens = _embedding_for(
        cache, openai_client, config.embedding.model, interest_text
    )
    scored: list[tuple[EvalExample, float]] = []
    for example in examples:
        vector, tokens = _embedding_for(
            cache, openai_client, config.embedding.model, paper_embed_input(example.to_paper())
        )
        embed_tokens += tokens
        scored.append((example, _cosine(interest_vec, vector)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k], embed_tokens


def _embedding_for(
    cache: EvalCache, openai_client, model: str, text: str
) -> tuple[tuple[float, ...], int]:
    """Cache-first single-text embedding. Returns (vector, tokens_spent_now)."""
    key = embedding_key(model, text)
    cached = cache.get("embed", key)
    if cached is not None:
        return tuple(float(x) for x in cached), 0
    result = embed_texts(openai_client, model, [text])
    vector = result.vectors[0]
    cache.put("embed", key, list(vector))
    return vector, result.tokens


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return dot / norm if norm else 0.0


# --- planner replay (Phase 5) -----------------------------------------------------------------
#
# The planner path is replayed by reusing ``plan_and_judge`` VERBATIM, with the Anthropic
# client wrapped in a prompt-hash cache. Prompt-hash keying (vs the judge_key scheme above)
# means any prompt difference — injected author context included — self-invalidates, so the
# ceiling/downgrade/skip logic being measured is exactly the production code path.


@dataclass(frozen=True)
class _ToolBlock:
    input: dict
    type: str = "tool_use"


@dataclass(frozen=True)
class _CachedResponse:
    content: tuple
    usage: Usage


class _CachingAnthropic:
    """Wraps an Anthropic client: forced-tool calls are cached by (model, tool, prompt).
    Cache hits report zero usage, so CostLedger/cost math naturally see only real spend."""

    def __init__(self, client, cache: EvalCache) -> None:
        self._client = client
        self._cache = cache
        self.hits = 0
        self.misses = 0
        self.miss_cost = 0.0
        self.messages = self  # expose .messages.create like the real client

    def create(self, **kwargs):
        model = kwargs["model"]
        tool_name = kwargs["tools"][0]["name"]
        prompt = kwargs["messages"][0]["content"]
        key = llm_key(model, tool_name, prompt)
        cached = self._cache.get("llm", key)
        if cached is not None:
            self.hits += 1
            return _CachedResponse(content=(_ToolBlock(input=cached),), usage=Usage(0, 0))

        self.misses += 1
        response = self._client.messages.create(**kwargs)
        for block in response.content:
            if block.type == "tool_use":
                self._cache.put("llm", key, block.input)
                break
        self.miss_cost += estimate_cost(
            model, response.usage.input_tokens, response.usage.output_tokens
        )
        return response


def cached_author_context_fn(cache: EvalCache, arxiv_client, recent_count: int, month: str):
    """Author lookups cached per (author, month): deterministic replays, bounded staleness."""
    from .planner import fetch_author_context

    def lookup(author: str) -> str | None:
        key = author_key(author, month)
        cached = cache.get("author", key)
        if cached is not None:
            return cached or None  # "" encodes a cached empty/failed lookup
        context = fetch_author_context(arxiv_client, author, recent_count)
        cache.put("author", key, context or "")
        return context

    return lookup


def replay_planner(
    examples: list[EvalExample],
    interest_text: str,
    config: Config,
    *,
    anthropic_client,
    openai_client,
    cache: EvalCache,
    author_context_fn=None,
    preference_profile: PreferenceProfile | None = None,
    funnel_cfg: FunnelConfig | None = None,
) -> tuple[ReplayResult, PlannerStats]:
    """Offline replay of the Phase-5 planner path over the frozen set."""
    from .funnel import ScoredPaper
    from .planner import plan_and_judge

    if not examples:
        raise EvalSetError("Eval set is empty — label some papers first (`uv run evals label`).")
    funnel_cfg = funnel_cfg or config.funnel

    stage1, embed_tokens = _stage1_cosine(
        examples, interest_text, config, openai_client, cache, funnel_cfg.stage1_top_k
    )
    scored = [ScoredPaper(paper=ex.to_paper(), similarity=sim) for ex, sim in stage1]

    caching_client = _CachingAnthropic(anthropic_client, cache)
    lookup = author_context_fn or (lambda _author: None)  # offline default: no live lookups
    judged, stats = plan_and_judge(
        caching_client, config, interest_text, scored, author_context_fn=lookup
    )

    if preference_profile is not None:
        judged = apply_preference_adjustment(judged, preference_profile, config.preference)

    survivors = apply_threshold_and_cap(judged, funnel_cfg)
    shown_ids = [jp.paper.arxiv_id for jp in survivors]
    metrics = compute_metrics(
        shown_ids, examples, threshold=funnel_cfg.relevance_threshold, cap=funnel_cfg.daily_cap
    )
    cost = estimate_embedding_cost(config.embedding.model, embed_tokens) + caching_client.miss_cost
    result = ReplayResult(
        judged=judged,
        shown_ids=shown_ids,
        metrics=metrics,
        cost=cost,
        judge_cache_hits=caching_client.hits,
        judge_cache_misses=caching_client.misses,
    )
    return result, stats
