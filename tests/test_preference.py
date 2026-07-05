"""Tests for preference memory: building the profile and adjusting Stage-2 scores."""

from __future__ import annotations

from arxiv_digest.config import PreferenceConfig
from arxiv_digest.funnel import JudgedPaper
from arxiv_digest.memory import FeedbackRecord, PaperFeatures
from arxiv_digest.preference import (
    apply_preference_adjustment,
    build_profile,
    compute_adjustment,
    count_adjusted,
)
from arxiv_digest.summarize import Usage

_CFG = PreferenceConfig(
    enabled=True,
    w_star=1.0,
    w_open=0.3,
    w_dismiss=1.0,
    w_author=0.15,
    w_keyword=0.10,
    max_adjustment=0.30,
)


def _features(arxiv_id, authors, title="", abstract=""):
    return PaperFeatures(arxiv_id=arxiv_id, authors=authors, title=title, abstract=abstract)


def _judged(paper, score):
    return JudgedPaper(paper=paper, score=score, reason="r", usage=Usage(1, 1))


# --- build_profile ---------------------------------------------------------------------------


def test_starred_paper_lifts_authors_and_keywords():
    feedback = [FeedbackRecord("p1", "starred", None)]
    papers = {"p1": _features("p1", ("Alice",), title="Sparse Attention", abstract="kernels")}
    profile = build_profile(feedback, papers, _CFG)
    assert profile.author_weights["Alice"] == 1.0
    assert profile.keyword_weights["sparse"] == 1.0
    assert profile.keyword_weights["attention"] == 1.0


def test_dismissed_paper_subtracts():
    feedback = [FeedbackRecord("p1", "dismissed", None)]
    papers = {"p1": _features("p1", ("Bob",), title="Blockchain Voting")}
    profile = build_profile(feedback, papers, _CFG)
    assert profile.author_weights["Bob"] == -1.0
    assert profile.keyword_weights["blockchain"] == -1.0


def test_opposite_signals_cancel():
    feedback = [
        FeedbackRecord("p1", "starred", None),
        FeedbackRecord("p2", "dismissed", None),
    ]
    papers = {
        "p1": _features("p1", ("Alice",), title="Graph Networks"),
        "p2": _features("p2", ("Alice",), title="Graph Networks"),
    }
    profile = build_profile(feedback, papers, _CFG)
    assert profile.author_weights["Alice"] == 0.0
    assert profile.keyword_weights["graph"] == 0.0


def test_empty_feedback_yields_empty_profile():
    profile = build_profile([], {}, _CFG)
    assert profile.is_empty


def test_feedback_without_paper_features_is_skipped():
    profile = build_profile([FeedbackRecord("missing", "starred", None)], {}, _CFG)
    assert profile.is_empty


# --- compute_adjustment ----------------------------------------------------------------------


def test_author_match_boosts_score(paper):
    # paper.authors == ("Dong Jing", "Tianqi Zhang")
    profile = build_profile(
        [FeedbackRecord("p1", "starred", None)],
        {"p1": _features("p1", paper.authors)},
        _CFG,
    )
    # author_component = 1.0 + 1.0 = 2.0; raw = 0.15 * 2.0 = 0.30 (at the clamp).
    assert compute_adjustment(_judged(paper, 0.5), profile, _CFG) == 0.30


def test_adjustment_is_clamped_to_max(paper):
    profile = build_profile(
        [FeedbackRecord("p1", "starred", None)] * 50,  # huge accumulated author weight
        {"p1": _features("p1", paper.authors)},
        _CFG,
    )
    assert compute_adjustment(_judged(paper, 0.5), profile, _CFG) == _CFG.max_adjustment


def test_keyword_component_is_averaged_not_summed(paper):
    # Two matched keywords each weight 1.0 → average 1.0 → 0.10 * 1.0 = 0.10 (no author match).
    profile = build_profile(
        [FeedbackRecord("p1", "starred", None)],
        {"p1": _features("p1", (), title="action priors")},  # matches paper's title tokens
        _CFG,
    )
    adj = compute_adjustment(_judged(paper, 0.5), profile, _CFG)
    assert adj == round(0.10 * 1.0, 10)


# --- apply_preference_adjustment -------------------------------------------------------------


def test_apply_boosts_and_clamps_to_one(paper):
    profile = build_profile(
        [FeedbackRecord("p1", "starred", None)],
        {"p1": _features("p1", paper.authors)},
        _CFG,
    )
    out = apply_preference_adjustment([_judged(paper, 0.9)], profile, _CFG)
    assert out[0].score == 1.0  # 0.9 + 0.30 clamped to the score ceiling


def test_apply_penalizes_and_clamps_to_zero(paper):
    profile = build_profile(
        [FeedbackRecord("p1", "dismissed", None)],
        {"p1": _features("p1", paper.authors)},
        _CFG,
    )
    out = apply_preference_adjustment([_judged(paper, 0.1)], profile, _CFG)
    assert out[0].score == 0.0  # 0.1 - 0.30 clamped to the floor


def test_disabled_config_is_noop(paper):
    judged = [_judged(paper, 0.5)]
    profile = build_profile(
        [FeedbackRecord("p1", "starred", None)],
        {"p1": _features("p1", paper.authors)},
        _CFG,
    )
    disabled = PreferenceConfig(**{**_CFG.__dict__, "enabled": False})
    assert apply_preference_adjustment(judged, profile, disabled) is judged


def test_empty_profile_is_noop(paper):
    judged = [_judged(paper, 0.5)]
    assert apply_preference_adjustment(judged, build_profile([], {}, _CFG), _CFG) is judged


def test_count_adjusted_counts_moved_scores(paper):
    before = [_judged(paper, 0.5), _judged(paper, 0.5)]
    after = [_judged(paper, 0.8), _judged(paper, 0.5)]
    assert count_adjusted(before, after) == 1
