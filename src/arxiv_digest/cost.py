"""
Per-run cost estimation.
Prices are USD per million tokens (input, output), matching the model comments in config.toml.
"""

from __future__ import annotations

from .reliability import logger

TOKENS_PER_MILLION = 1_000_000

# (input $/Mtok, output $/Mtok)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-fable-5": (10.0, 50.0),
}

# Embedding models are billed per token with no input/output split. $/Mtok.
EMBEDDING_PRICING: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for the given token counts. Unknown model → 0.0 with a warning."""
    pricing = MODEL_PRICING.get(model)
    if pricing is None:
        logger.warning("No pricing for model '%s'; reporting cost as 0.0", model)
        return 0.0
    input_price, output_price = pricing
    return (input_tokens * input_price + output_tokens * output_price) / TOKENS_PER_MILLION


def estimate_embedding_cost(model: str, tokens: int) -> float:
    """Estimate USD cost for embedding tokens. Unknown model → 0.0 with a warning."""
    price = EMBEDDING_PRICING.get(model)
    if price is None:
        logger.warning("No embedding pricing for model '%s'; reporting cost as 0.0", model)
        return 0.0
    return tokens * price / TOKENS_PER_MILLION


class CostLedger:
    """Running spend for one pipeline stage — the Phase-5 guardrail that keeps planning
    freedom inside the cost budget. Deliberately mutable: it accumulates as calls happen;
    scope one ledger per run and never share it across runs."""

    def __init__(self) -> None:
        self._spent = 0.0

    @property
    def spent(self) -> float:
        return self._spent

    def charge(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Record an LLM call's cost. Returns the amount charged."""
        amount = estimate_cost(model, input_tokens, output_tokens)
        self._spent += amount
        return amount

    def can_afford(self, estimated_next: float, ceiling: float) -> bool:
        return self._spent + estimated_next <= ceiling
