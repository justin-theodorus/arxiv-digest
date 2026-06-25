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


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for the given token counts. Unknown model → 0.0 with a warning."""
    pricing = MODEL_PRICING.get(model)
    if pricing is None:
        logger.warning("No pricing for model '%s'; reporting cost as 0.0", model)
        return 0.0
    input_price, output_price = pricing
    return (input_tokens * input_price + output_tokens * output_price) / TOKENS_PER_MILLION
