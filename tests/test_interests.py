"""Tests for the interest profile module (OpenAI + Supabase faked)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from arxiv_digest.config import EmbeddingConfig
from arxiv_digest.interests import (
    InterestError,
    get_interest_profile,
    set_interest,
)

_EMBED_CFG = EmbeddingConfig(provider="openai", model="text-embedding-3-small", dimension=1536)
_USER = "11111111-1111-1111-1111-111111111111"


class FakeOpenAI:
    def __init__(self, vector=(0.1, 0.2)):
        self._vector = vector
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, *, model, input):  # noqa: A002 — mirrors the SDK kwarg
        data = [SimpleNamespace(embedding=list(self._vector))]
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=5))


class FakeQuery:
    """Chainable stand-in for a supabase-py query builder; records calls."""

    def __init__(self, table):
        self._table = table

    def delete(self):
        self._table.deleted = True
        return self

    def insert(self, row):
        self._table.inserted = row
        return self

    def select(self, _cols):
        return self

    def eq(self, _col, _val):
        return self

    def order(self, _col, desc=False):
        return self

    def limit(self, _n):
        return self

    def execute(self):
        return SimpleNamespace(data=self._table.select_rows)


class FakeTable:
    def __init__(self, select_rows=None):
        self.select_rows = select_rows or []
        self.deleted = False
        self.inserted = None

    def _q(self):
        return FakeQuery(self)


class FakeSupabase:
    def __init__(self, select_rows=None):
        self.interests = FakeTable(select_rows=select_rows)

    def table(self, _name):
        return self.interests._q()


def test_set_interest_replaces_prior_profile():
    supabase = FakeSupabase()
    set_interest(supabase, FakeOpenAI(vector=(0.3, 0.4)), _EMBED_CFG, _USER, "  LLM agents  ")
    assert supabase.interests.deleted is True            # old profile cleared
    assert supabase.interests.inserted["text"] == "LLM agents"  # trimmed
    assert supabase.interests.inserted["embedding"] == [0.3, 0.4]
    assert supabase.interests.inserted["user_id"] == _USER


def test_set_interest_rejects_empty_text():
    supabase = FakeSupabase()
    with pytest.raises(InterestError, match="empty"):
        set_interest(supabase, FakeOpenAI(), _EMBED_CFG, _USER, "   ")


def test_get_interest_profile_returns_text_and_embedding():
    rows = [{"text": "RAG evals", "embedding": [0.5, 0.6]}]
    profile = get_interest_profile(FakeSupabase(select_rows=rows), _USER)
    assert profile.text == "RAG evals"
    assert profile.embedding == (0.5, 0.6)


def test_get_interest_profile_parses_pgvector_string():
    rows = [{"text": "RAG evals", "embedding": "[0.5,0.6,0.7]"}]
    profile = get_interest_profile(FakeSupabase(select_rows=rows), _USER)
    assert profile.embedding == (0.5, 0.6, 0.7)


def test_get_interest_profile_raises_when_unset():
    with pytest.raises(InterestError, match="No interest profile"):
        get_interest_profile(FakeSupabase(select_rows=[]), _USER)
