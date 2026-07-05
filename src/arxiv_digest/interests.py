"""
The natural-language interest profile: the user's stated interests, embedded once and stored
so the Stage-1 pre-filter has something to compare papers against.
"""

from __future__ import annotations

from dataclasses import dataclass

import openai

from .config import EmbeddingConfig
from .embed import embed_text
from .reliability import logger


class InterestError(Exception):
    """Raised when a user has no usable interest profile (e.g. none set yet)."""


@dataclass(frozen=True)
class InterestProfile:
    text: str
    embedding: tuple[float, ...]


def set_interest(
    supabase,
    openai_client: openai.OpenAI,
    embed_cfg: EmbeddingConfig,
    user_id: str,
    text: str,
) -> None:
    """Embed ``text`` and store it as the user's sole interest profile (replacing any prior)."""
    cleaned = text.strip()
    if not cleaned:
        raise InterestError("Interest text is empty — describe what you want in your digest.")

    vector, tokens = embed_text(openai_client, embed_cfg.model, cleaned)
    supabase.table("interests").delete().eq("user_id", user_id).execute()
    supabase.table("interests").insert(
        {"user_id": user_id, "text": cleaned, "embedding": list(vector)}
    ).execute()
    logger.info("Interest profile updated for user (embedding_tokens=%d)", tokens)


def ensure_interest_embeddings(
    supabase,
    openai_client: openai.OpenAI,
    embed_cfg: EmbeddingConfig,
    user_id: str,
) -> int:
    """Backfill embeddings for interest rows saved without one (the web form stores text
    only — the browser has no embedding key). Returns how many rows were repaired."""
    response = (
        supabase.table("interests")
        .select("id, text")
        .eq("user_id", user_id)
        .is_("embedding", "null")
        .execute()
    )
    rows = response.data or []
    for row in rows:
        vector, tokens = embed_text(openai_client, embed_cfg.model, row["text"])
        supabase.table("interests").update({"embedding": list(vector)}).eq(
            "id", row["id"]
        ).execute()
        logger.info("Backfilled interest embedding (embedding_tokens=%d)", tokens)
    return len(rows)


def get_interest_profile(supabase, user_id: str) -> InterestProfile:
    """Load the user's interest profile. Raises InterestError if none is set."""
    response = (
        supabase.table("interests")
        .select("text, embedding")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    rows = response.data or []
    if not rows:
        raise InterestError(
            "No interest profile set. Run `uv run interests \"...\"` before generating a digest."
        )

    row = rows[0]
    embedding = row.get("embedding")
    if embedding is None:
        raise InterestError('Interest profile has no embedding — re-run `uv run interests "..."`.')
    # Supabase may return a pgvector value as a JSON string; normalize to floats.
    if isinstance(embedding, str):
        embedding = _parse_vector_literal(embedding)
    return InterestProfile(text=row["text"], embedding=tuple(float(x) for x in embedding))


def _parse_vector_literal(literal: str) -> list[float]:
    """Parse a pgvector text literal like '[0.1,0.2,0.3]' into a list of floats."""
    return [float(part) for part in literal.strip().strip("[]").split(",") if part]
