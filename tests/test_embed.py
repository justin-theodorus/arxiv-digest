"""Tests for the OpenAI embedding client and embed-and-upsert helper (OpenAI faked)."""

from __future__ import annotations

from types import SimpleNamespace

import openai
import httpx
import pytest

from arxiv_digest.config import EmbeddingConfig
from arxiv_digest.embed import (
    embed_and_upsert_papers,
    embed_texts,
    paper_embed_input,
)
from arxiv_digest.reliability import MAX_ATTEMPTS, TransientError

_EMBED_CFG = EmbeddingConfig(provider="openai", model="text-embedding-3-small", dimension=1536)


def _embed_response(vectors, total_tokens=42):
    data = [SimpleNamespace(embedding=list(v)) for v in vectors]
    return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=total_tokens))


class FakeOpenAI:
    def __init__(self, response=None, exc=None):
        self._response = response
        self._exc = exc
        self.calls = 0
        self.last_input = None
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, *, model, input):  # noqa: A002 — mirrors the SDK kwarg
        self.calls += 1
        self.last_input = input
        if self._exc is not None:
            raise self._exc
        return self._response


class FakeTable:
    def __init__(self):
        self.upserted_rows = None
        self.on_conflict = None

    def upsert(self, rows, on_conflict=None):
        self.upserted_rows = rows
        self.on_conflict = on_conflict
        return self

    def execute(self):
        return SimpleNamespace(data=self.upserted_rows)


class FakeSupabase:
    def __init__(self):
        self.papers_table = FakeTable()

    def table(self, _name):
        return self.papers_table


def test_paper_embed_input_combines_title_and_abstract(paper):
    text = paper_embed_input(paper)
    assert paper.title in text
    assert paper.abstract in text


def test_embed_texts_returns_vectors_and_tokens():
    client = FakeOpenAI(response=_embed_response([(0.1, 0.2), (0.3, 0.4)], total_tokens=10))
    result = embed_texts(client, "text-embedding-3-small", ["a", "b"])
    assert result.vectors == ((0.1, 0.2), (0.3, 0.4))
    assert result.tokens == 10
    assert client.calls == 1


def test_embed_texts_empty_input_skips_api_call():
    client = FakeOpenAI()
    result = embed_texts(client, "text-embedding-3-small", [])
    assert result.vectors == ()
    assert result.tokens == 0
    assert client.calls == 0


def test_embed_texts_retries_transient_errors():
    exc = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
    client = FakeOpenAI(exc=exc)
    with pytest.raises(TransientError):
        embed_texts(client, "text-embedding-3-small", ["a"])
    assert client.calls == MAX_ATTEMPTS


def test_embed_and_upsert_attaches_embeddings(paper):
    client = FakeOpenAI(response=_embed_response([(0.5, 0.6)], total_tokens=7))
    supabase = FakeSupabase()
    tokens = embed_and_upsert_papers(supabase, client, _EMBED_CFG, [paper])
    assert tokens == 7
    rows = supabase.papers_table.upserted_rows
    assert rows[0]["embedding"] == [0.5, 0.6]
    assert rows[0]["arxiv_id"] == paper.arxiv_id
    assert supabase.papers_table.on_conflict == "arxiv_id"


def test_embed_and_upsert_degrades_when_embedding_fails(paper):
    exc = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
    client = FakeOpenAI(exc=exc)
    supabase = FakeSupabase()
    tokens = embed_and_upsert_papers(supabase, client, _EMBED_CFG, [paper])
    assert tokens == 0
    rows = supabase.papers_table.upserted_rows
    assert "embedding" not in rows[0]  # stored without an embedding, run survives


def test_embed_and_upsert_empty_is_noop():
    client = FakeOpenAI()
    supabase = FakeSupabase()
    assert embed_and_upsert_papers(supabase, client, _EMBED_CFG, []) == 0
    assert supabase.papers_table.upserted_rows is None
