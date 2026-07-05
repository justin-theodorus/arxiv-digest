"""Tests for the two-stage funnel: Stage 1 prefilter, Stage 2 judge, threshold + cap."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from arxiv_digest.config import FunnelConfig
from arxiv_digest.funnel import (
    JudgedPaper,
    apply_threshold_and_cap,
    stage1_prefilter,
    stage2_judge,
)
from arxiv_digest.reliability import MAX_ATTEMPTS, TransientError
from arxiv_digest.summarize import Usage

_FUNNEL = FunnelConfig(relevance_threshold=0.5, daily_cap=3, stage1_top_k=30)


def _judged(paper, score):
    return JudgedPaper(paper=paper, score=score, reason="r", usage=Usage(1, 1))


# --- Stage 1 ---------------------------------------------------------------------------------

class FakeRpc:
    def __init__(self, rows):
        self._rows = rows
        self.called_with = None

    def __call__(self, name, params):
        self.called_with = (name, params)
        return self

    def execute(self):
        return SimpleNamespace(data=self._rows)


class FakeSupabase:
    def __init__(self, rows):
        self._rpc = FakeRpc(rows)

    def rpc(self, name, params):
        return self._rpc(name, params)


def test_stage1_keeps_only_todays_papers_in_similarity_order(paper):
    p1 = replace(paper, arxiv_id="2606.00001")
    p2 = replace(paper, arxiv_id="2606.00002")
    # RPC returns p2 first (more similar), plus an id not in today's set (must be dropped).
    rows = [
        {"arxiv_id": "2606.00002", "similarity": 0.9},
        {"arxiv_id": "9999.99999", "similarity": 0.8},
        {"arxiv_id": "2606.00001", "similarity": 0.7},
    ]
    kept = stage1_prefilter(FakeSupabase(rows), [0.1, 0.2], [p1, p2], _FUNNEL)
    assert [sp.paper.arxiv_id for sp in kept] == ["2606.00002", "2606.00001"]
    assert [sp.similarity for sp in kept] == [0.9, 0.7]  # cosine carried through for Phase 5


def test_stage1_passes_top_k_and_floor_to_rpc(paper):
    supabase = FakeSupabase([])
    stage1_prefilter(supabase, [0.1], [paper], _FUNNEL)
    name, params = supabase._rpc.called_with
    assert name == "match_papers"
    assert params["match_count"] == 30
    assert params["match_threshold"] == 0.0


def test_stage1_empty_papers_skips_rpc():
    supabase = FakeSupabase([{"arxiv_id": "x", "similarity": 1.0}])
    assert stage1_prefilter(supabase, [0.1], [], _FUNNEL) == []


# --- Stage 2 ---------------------------------------------------------------------------------

def _relevance_response(score, reason="because"):
    block = SimpleNamespace(type="tool_use", input={"score": score, "reason": reason})
    usage = SimpleNamespace(input_tokens=30, output_tokens=10)
    return SimpleNamespace(content=[block], usage=usage)


class FakeAnthropic:
    def __init__(self, response=None, exc=None):
        self._response = response
        self._exc = exc
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **_kwargs):
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return self._response


def test_stage2_judge_returns_score_reason_and_usage(paper):
    client = FakeAnthropic(response=_relevance_response(0.8, "on topic"))
    judged = stage2_judge(client, "claude-haiku-4-5", "LLM agents", paper, similarity=0.42)
    assert judged.score == 0.8
    assert judged.reason == "on topic"
    assert judged.paper is paper
    assert judged.similarity == 0.42
    assert judged.usage.input_tokens == 30
    assert judged.usage.output_tokens == 10


def test_stage2_judge_retries_transient_errors(paper):
    exc = anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))
    client = FakeAnthropic(exc=exc)
    with pytest.raises(TransientError):
        stage2_judge(client, "claude-haiku-4-5", "LLM agents", paper)
    assert client.calls == MAX_ATTEMPTS


# --- Threshold + cap -------------------------------------------------------------------------

def test_threshold_drops_below_cutoff_and_sorts_desc(paper):
    judged = [_judged(paper, 0.4), _judged(paper, 0.9), _judged(paper, 0.6)]
    kept = apply_threshold_and_cap(judged, _FUNNEL)
    assert [j.score for j in kept] == [0.9, 0.6]  # 0.4 dropped, sorted high→low


def test_daily_cap_limits_count(paper):
    judged = [_judged(paper, s) for s in (0.9, 0.8, 0.7, 0.6, 0.55)]
    kept = apply_threshold_and_cap(judged, _FUNNEL)  # daily_cap = 3
    assert [j.score for j in kept] == [0.9, 0.8, 0.7]


def test_all_below_threshold_yields_empty_digest(paper):
    """The core quality stance: nothing clears the bar → empty, never padded."""
    judged = [_judged(paper, 0.1), _judged(paper, 0.49)]
    assert apply_threshold_and_cap(judged, _FUNNEL) == []
