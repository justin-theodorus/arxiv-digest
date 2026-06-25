"""
Stage-1 embeddings via the OpenAI API.

Papers are embedded at fetch/upsert time so the digest run is a pure
pgvector query and re-runs never re-embed. Token usage is returned so the funnel's Stage-1
cost is logged alongside the LLM costs.
"""

from __future__ import annotations

from dataclasses import dataclass

import openai

from .arxiv_fetch import Paper
from .config import EmbeddingConfig, Secrets
from .reliability import TransientError, logger, network_retry


@dataclass(frozen=True)
class EmbedResult:
    """Embeddings for a batch of texts, in input order, plus total token usage."""

    vectors: tuple[tuple[float, ...], ...]
    tokens: int


def make_openai_client(secrets: Secrets) -> openai.OpenAI:
    return openai.OpenAI(api_key=secrets.openai_api_key)


def paper_embed_input(paper: Paper) -> str:
    """Canonical text embedded for a paper. Same shape for interests, so they are comparable."""
    return f"{paper.title}\n\n{paper.abstract}"


@network_retry
def embed_texts(client: openai.OpenAI, model: str, texts: list[str]) -> EmbedResult:
    """Embed a batch of texts in one API call. Transient failures are normalized for retry."""
    if not texts:
        return EmbedResult(vectors=(), tokens=0)
    try:
        response = client.embeddings.create(model=model, input=texts)
    except (
        openai.RateLimitError,
        openai.APIConnectionError,
        openai.InternalServerError,
    ) as exc:
        raise TransientError(f"OpenAI embeddings transient failure: {type(exc).__name__}") from exc

    vectors = tuple(tuple(item.embedding) for item in response.data)
    return EmbedResult(vectors=vectors, tokens=response.usage.total_tokens)


def embed_text(client: openai.OpenAI, model: str, text: str) -> tuple[tuple[float, ...], int]:
    """Embed a single text (the interest profile). Returns (vector, tokens)."""
    result = embed_texts(client, model, [text])
    return result.vectors[0], result.tokens


def embed_and_upsert_papers(
    supabase,
    openai_client: openai.OpenAI,
    embed_cfg: EmbeddingConfig,
    papers: list[Paper],
) -> int:
    """Embed papers (title + abstract) and upsert them WITH embeddings. Returns tokens used.

    Graceful degradation: if the embedding call fails after retries, papers are still stored
    (embedding NULL) so the fetch never crashes — Stage 1 simply won't surface them.
    """
    if not papers:
        return 0

    tokens = 0
    try:
        result = embed_texts(openai_client, embed_cfg.model, [paper_embed_input(p) for p in papers])
        rows = [
            {**paper.to_row(), "embedding": list(vector)}
            for paper, vector in zip(papers, result.vectors, strict=True)
        ]
        tokens = result.tokens
    except Exception as exc:  # noqa: BLE001 — degrade, don't crash the fetch
        logger.warning("Embedding failed; storing %d paper(s) without embeddings: %s",
                       len(papers), exc)
        rows = [paper.to_row() for paper in papers]

    supabase.table("papers").upsert(rows, on_conflict="arxiv_id").execute()
    logger.info("Upserted %d paper(s) (embedding_tokens=%d)", len(rows), tokens)
    return tokens
