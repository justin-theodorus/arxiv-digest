"""
Preference memory: turn engagement history into an adjustment on the
relevance score, so the ranking adapts to behavior over time.

The signal is deliberately interpretable (the user chose this over an embedding-centroid or
in-prompt approach): a profile of weighted authors and keywords drawn from what was starred,
opened, or dismissed. A candidate paper's adjustment is the (clamped) sum of an author
component and a keyword component, added to its LLM score *before* the threshold + cap. Empty
feedback yields a zero adjustment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .config import PreferenceConfig
from .funnel import JudgedPaper
from .memory import FeedbackRecord, PaperFeatures
from .reliability import logger

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MIN_TOKEN_LEN = 3

# A tiny stopword set — just the high-frequency words that would otherwise dominate the
# keyword profile with no signal. Kept small on purpose (KISS); this is not real NLP.
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "our", "their", "have",
        "has", "was", "were", "can", "which", "use", "using", "used", "based", "via", "such",
        "these", "those", "into", "than", "then", "but", "not", "all", "any", "may", "more",
        "most", "other", "also", "new", "approach", "method", "methods", "model", "models",
        "results", "paper", "propose", "proposed", "show", "present", "study",
    }
)

# A relevance score is bounded [0, 1]; the adjusted score must stay in range too.
_SCORE_MIN = 0.0
_SCORE_MAX = 1.0


@dataclass(frozen=True)
class PreferenceProfile:
    """Learned weights: positive where the user engages, negative where they dismiss."""

    author_weights: dict[str, float]
    keyword_weights: dict[str, float]

    @property
    def is_empty(self) -> bool:
        return not self.author_weights and not self.keyword_weights


def _tokenize(text: str) -> set[str]:
    """Lowercase content tokens, minus stopwords and very short tokens. Shared by build+score."""
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= _MIN_TOKEN_LEN and tok not in _STOPWORDS
    }


def _action_weight(action: str, cfg: PreferenceConfig) -> float:
    """Signed weight for one engagement action: stars/opens lift, dismissals subtract."""
    if action == "starred":
        return cfg.w_star
    if action == "opened":
        return cfg.w_open
    if action == "dismissed":
        return -cfg.w_dismiss
    return 0.0  # unknown actions contribute nothing (validated upstream anyway)


def build_profile(
    feedback: list[FeedbackRecord],
    papers_by_id: dict[str, PaperFeatures],
    cfg: PreferenceConfig,
) -> PreferenceProfile:
    """Accumulate per-author and per-keyword weights from the user's engagement history."""
    author_weights: dict[str, float] = {}
    keyword_weights: dict[str, float] = {}

    for record in feedback:
        paper = papers_by_id.get(record.arxiv_id)
        if paper is None:  # feedback on a paper we no longer have features for — skip it
            continue
        weight = _action_weight(record.action, cfg)
        if weight == 0.0:
            continue
        for author in paper.authors:
            author_weights[author] = author_weights.get(author, 0.0) + weight
        for token in _tokenize(f"{paper.title} {paper.abstract}"):
            keyword_weights[token] = keyword_weights.get(token, 0.0) + weight

    return PreferenceProfile(author_weights=author_weights, keyword_weights=keyword_weights)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def compute_adjustment(
    judged: JudgedPaper, profile: PreferenceProfile, cfg: PreferenceConfig
) -> float:
    """The signed nudge for one paper: author component + keyword component, then clamped.

    The keyword component is the *average* weight of matched tokens (not the sum) so a long
    abstract with many weak matches can't dominate a short one with a strong match.
    """
    paper = judged.paper
    author_component = sum(profile.author_weights.get(author, 0.0) for author in paper.authors)

    matched = [
        profile.keyword_weights[token]
        for token in _tokenize(f"{paper.title} {paper.abstract}")
        if token in profile.keyword_weights
    ]
    keyword_component = sum(matched) / len(matched) if matched else 0.0

    raw = cfg.w_author * author_component + cfg.w_keyword * keyword_component
    return _clamp(raw, -cfg.max_adjustment, cfg.max_adjustment)


def apply_preference_adjustment(
    judged: list[JudgedPaper], profile: PreferenceProfile, cfg: PreferenceConfig
) -> list[JudgedPaper]:
    """Return new JudgedPapers with preference-adjusted scores, in the same order.

    A disabled config or an empty profile is a no-op (returns the input unchanged), which is the
    clean Phase-2 baseline. Order is preserved; the caller re-sorts in threshold + cap.
    """
    if not cfg.enabled or profile.is_empty:
        return judged

    adjusted: list[JudgedPaper] = []
    for jp in judged:
        delta = compute_adjustment(jp, profile, cfg)
        if delta == 0.0:
            adjusted.append(jp)
            continue
        new_score = _clamp(jp.score + delta, _SCORE_MIN, _SCORE_MAX)
        logger.info(
            "Preference: %s score %.3f -> %.3f (delta %+.3f)",
            jp.paper.arxiv_id, jp.score, new_score, delta,
        )
        adjusted.append(replace(jp, score=new_score))
    return adjusted


def count_adjusted(before: list[JudgedPaper], after: list[JudgedPaper]) -> int:
    """How many papers had their score moved by the adjustment (a memory-effect metric)."""
    return sum(1 for b, a in zip(before, after, strict=True) if b.score != a.score)
