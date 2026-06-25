"""Tests for per-run cost estimation."""

from __future__ import annotations

from arxiv_digest.cost import estimate_cost


def test_estimate_cost_known_model():
    # 1M input @ $3 + 1M output @ $15 = $18.00 for sonnet-4-6
    assert estimate_cost("claude-sonnet-4-6", 1_000_000, 1_000_000) == 18.0


def test_estimate_cost_scales_with_tokens():
    assert estimate_cost("claude-haiku-4-5", 500_000, 0) == 0.5


def test_estimate_cost_unknown_model_returns_zero():
    assert estimate_cost("made-up-model", 1_000_000, 1_000_000) == 0.0
