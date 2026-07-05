"""Tests for arXiv fetch: id parsing, mapping, windowing, cap, and upsert."""

from __future__ import annotations

import pytest

from arxiv_digest.arxiv_fetch import (
    collapse_whitespace,
    fetch_papers,
    parse_arxiv_id,
    to_paper,
    upsert_papers,
)
from arxiv_digest.reliability import TransientError

from .conftest import FakeArxivClient, make_result, now_minus


@pytest.mark.parametrize(
    "entry_id,expected",
    [
        ("http://arxiv.org/abs/2606.26095v1", "2606.26095"),
        ("https://arxiv.org/abs/2606.26095v12", "2606.26095"),
        ("http://arxiv.org/abs/2606.26095", "2606.26095"),
    ],
)
def test_parse_arxiv_id_strips_prefix_and_version(entry_id, expected):
    assert parse_arxiv_id(entry_id) == expected


def test_collapse_whitespace_normalizes_newlines_and_runs():
    assert collapse_whitespace("A   Title\n with\tspaces ") == "A Title with spaces"


def test_to_paper_maps_all_fields():
    result = make_result(comment="Accepted at ICML 2026", journal_ref="JMLR 2026")
    paper = to_paper(result)
    assert paper.arxiv_id == "2606.26095"
    assert paper.title == "A Title with spaces"
    assert paper.authors == ("Alice", "Bob")
    assert paper.primary_category == "cs.LG"
    assert paper.categories == ("cs.LG", "cs.AI")
    assert paper.comment == "Accepted at ICML 2026"
    assert paper.journal_ref == "JMLR 2026"


def test_to_row_includes_metadata_fields(paper):
    from dataclasses import replace

    row = replace(paper, comment="Accepted at ICML 2026").to_row()
    assert row["comment"] == "Accepted at ICML 2026"
    assert row["journal_ref"] is None


def test_fetch_papers_respects_limit_override(config):
    client = FakeArxivClient([make_result() for _ in range(5)])
    papers = fetch_papers(config, limit=2, client=client)
    assert len(papers) == 2


def test_fetch_papers_stops_at_cutoff(config):
    recent = make_result(published=now_minus(1))
    old = make_result(published=now_minus(72))  # outside the 48h lookback
    client = FakeArxivClient([recent, old])
    papers = fetch_papers(config, client=client)
    assert len(papers) == 1


def test_fetch_papers_treats_empty_feed_as_transient(config):
    client = FakeArxivClient([])
    with pytest.raises(TransientError):
        fetch_papers(config, client=client)


def test_to_row_serializes_datetimes(paper):
    row = paper.to_row()
    assert row["arxiv_id"] == "2606.26095"
    assert row["authors"] == ["Dong Jing", "Tianqi Zhang"]
    assert row["published"].startswith("2026-06-24")


class _RecordingTable:
    def __init__(self):
        self.rows = None
        self.on_conflict = None

    def upsert(self, rows, on_conflict=None):
        self.rows = rows
        self.on_conflict = on_conflict
        return self

    def execute(self):
        return self


class _RecordingClient:
    def __init__(self):
        self.table_obj = _RecordingTable()

    def table(self, _name):
        return self.table_obj


def test_upsert_papers_is_idempotent_on_arxiv_id(paper):
    client = _RecordingClient()
    count = upsert_papers(client, [paper])
    assert count == 1
    assert client.table_obj.on_conflict == "arxiv_id"
    assert client.table_obj.rows[0]["arxiv_id"] == "2606.26095"


def test_upsert_papers_empty_is_noop():
    client = _RecordingClient()
    assert upsert_papers(client, []) == 0
    assert client.table_obj.rows is None
