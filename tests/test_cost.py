"""Tests for per-run cost estimation."""

from __future__ import annotations

from arxiv_digest.cost import estimate_cost, estimate_embedding_cost


def test_estimate_cost_known_model():
    # 1M input @ $3 + 1M output @ $15 = $18.00 for sonnet-4-6
    assert estimate_cost("claude-sonnet-4-6", 1_000_000, 1_000_000) == 18.0


def test_estimate_cost_scales_with_tokens():
    assert estimate_cost("claude-haiku-4-5", 500_000, 0) == 0.5


def test_estimate_cost_unknown_model_returns_zero():
    assert estimate_cost("made-up-model", 1_000_000, 1_000_000) == 0.0


def test_estimate_embedding_cost_known_model():
    # 1M tokens @ $0.02 / Mtok = $0.02 for text-embedding-3-small
    assert estimate_embedding_cost("text-embedding-3-small", 1_000_000) == 0.02


def test_estimate_embedding_cost_unknown_model_returns_zero():
    assert estimate_embedding_cost("made-up-embedder", 1_000_000) == 0.0
