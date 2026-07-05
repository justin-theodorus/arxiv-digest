"""Tests for the Phase-3 persistence layer: the seen ledger and the feedback log."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from arxiv_digest.memory import (
    FeedbackError,
    FeedbackRecord,
    PaperFeatures,
    fetch_papers_by_ids,
    get_feedback,
    get_seen_ids,
    mark_seen,
    record_feedback,
)

_USER = "11111111-1111-1111-1111-111111111111"


class FakeTable:
    """A chainable stand-in for supabase.table(name): builder methods return self."""

    def __init__(self, rows=None):
        self.rows = rows or []
        self.inserted = []
        self.upserted = []
        self.in_values = None

    def select(self, *_a, **_k):
        return self

    def eq(self, *_a, **_k):
        return self

    def in_(self, _col, values):
        self.in_values = list(values)
        return self

    def insert(self, row):
        self.inserted.append(row)
        return self

    def upsert(self, rows, on_conflict=None):
        self.upserted.append((rows, on_conflict))
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


class FakeSupabase:
    def __init__(self, tables=None):
        self.tables = tables or {}

    def table(self, name):
        return self.tables.setdefault(name, FakeTable())


# --- seen ------------------------------------------------------------------------------------


def test_get_seen_ids_returns_id_set():
    supabase = FakeSupabase({"seen": FakeTable([{"arxiv_id": "a"}, {"arxiv_id": "b"}])})
    assert get_seen_ids(supabase, _USER) == {"a", "b"}


def test_get_seen_ids_empty_when_no_rows():
    assert get_seen_ids(FakeSupabase(), _USER) == set()


def test_mark_seen_upserts_with_composite_conflict_key():
    supabase = FakeSupabase()
    written = mark_seen(supabase, _USER, ["a", "b"])
    rows, on_conflict = supabase.table("seen").upserted[0]
    assert written == 2
    assert on_conflict == "user_id,arxiv_id"
    assert rows == [
        {"user_id": _USER, "arxiv_id": "a"},
        {"user_id": _USER, "arxiv_id": "b"},
    ]


def test_mark_seen_empty_is_noop():
    supabase = FakeSupabase()
    assert mark_seen(supabase, _USER, []) == 0
    assert supabase.table("seen").upserted == []


# --- feedback --------------------------------------------------------------------------------


def test_record_feedback_inserts_row():
    supabase = FakeSupabase()
    record_feedback(supabase, _USER, "2606.1", "starred")
    assert supabase.table("feedback").inserted == [
        {"user_id": _USER, "arxiv_id": "2606.1", "action": "starred"}
    ]


def test_record_feedback_rejects_unknown_action():
    supabase = FakeSupabase()
    with pytest.raises(FeedbackError, match="bookmarked"):
        record_feedback(supabase, _USER, "2606.1", "bookmarked")
    assert supabase.table("feedback").inserted == []  # nothing written on validation failure


def test_get_feedback_parses_records_and_timestamp():
    rows = [
        {"arxiv_id": "2606.1", "action": "opened", "ts": "2026-06-25T08:00:00+00:00"},
        {"arxiv_id": "2606.2", "action": "dismissed", "ts": None},
    ]
    supabase = FakeSupabase({"feedback": FakeTable(rows)})
    records = get_feedback(supabase, _USER)
    assert records[0] == FeedbackRecord(
        arxiv_id="2606.1", action="opened", ts=datetime(2026, 6, 25, 8, tzinfo=UTC)
    )
    assert records[1].ts is None


# --- paper features --------------------------------------------------------------------------


def test_fetch_papers_by_ids_keys_by_arxiv_id():
    rows = [
        {"arxiv_id": "2606.1", "authors": ["Alice", "Bob"], "title": "T", "abstract": "A"},
    ]
    supabase = FakeSupabase({"papers": FakeTable(rows)})
    features = fetch_papers_by_ids(supabase, ["2606.1", "2606.1"])  # duplicate id
    assert supabase.table("papers").in_values == ["2606.1"]  # de-duped before query
    assert features["2606.1"] == PaperFeatures(
        arxiv_id="2606.1", authors=("Alice", "Bob"), title="T", abstract="A"
    )


def test_fetch_papers_by_ids_empty_skips_query():
    supabase = FakeSupabase()
    assert fetch_papers_by_ids(supabase, []) == {}
    assert "papers" not in supabase.tables  # no table call at all
