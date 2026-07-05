"""Tests for the Phase-5 planner: decisions, cost ceiling, lookup cap, and fallbacks."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from types import SimpleNamespace

import pytest

import arxiv_digest.planner as planner_module
from arxiv_digest.cost import CostLedger
from arxiv_digest.funnel import ScoredPaper
from arxiv_digest.planner import PlanDecision, _extract_decisions, plan_and_judge

# --- fakes ------------------------------------------------------------------------------------


class FakePlannerAnthropic:
    """Routes emit_plan → decisions, emit_relevance → a fixed score."""

    def __init__(self, decisions=None, plan_exc=None, judge_score=0.8):
        self._decisions = decisions or []
        self._plan_exc = plan_exc
        self._judge_score = judge_score
        self.plan_calls = 0
        self.judge_calls = 0
        self.judge_prompts: list[str] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        tool = kwargs["tools"][0]["name"]
        if tool == "emit_plan":
            self.plan_calls += 1
            if self._plan_exc is not None:
                raise self._plan_exc
            block = SimpleNamespace(
                type="tool_use",
                input={"decisions": [d.__dict__ for d in self._decisions]},
            )
            return SimpleNamespace(
                content=[block], usage=SimpleNamespace(input_tokens=200, output_tokens=50)
            )
        self.judge_calls += 1
        self.judge_prompts.append(kwargs["messages"][0]["content"])
        block = SimpleNamespace(
            type="tool_use", input={"score": self._judge_score, "reason": "r"}
        )
        return SimpleNamespace(
            content=[block], usage=SimpleNamespace(input_tokens=30, output_tokens=10)
        )


def _scored(paper, *arxiv_ids):
    return [
        ScoredPaper(paper=dc_replace(paper, arxiv_id=arxiv_id), similarity=0.5)
        for arxiv_id in arxiv_ids
    ]


def _decision(arxiv_id, action):
    return PlanDecision(arxiv_id=arxiv_id, action=action, reason="because")


# --- decision extraction ----------------------------------------------------------------------


def test_extract_decisions_drops_malformed_entries():
    block = SimpleNamespace(
        type="tool_use",
        input={
            "decisions": [
                {"arxiv_id": "1", "action": "judge", "reason": "ok"},
                {"arxiv_id": "2", "action": "summon_demon", "reason": "bad action"},
                {"arxiv_id": "3", "action": "skip", "reason": "ok"},
            ]
        },
    )
    decisions = _extract_decisions(SimpleNamespace(content=[block]))
    assert [d.arxiv_id for d in decisions] == ["1", "3"]


def test_extract_decisions_no_tool_use_raises():
    with pytest.raises(ValueError, match="tool_use"):
        _extract_decisions(SimpleNamespace(content=[]))


# --- plan_and_judge ---------------------------------------------------------------------------


def test_actions_route_papers_differently(config, paper):
    """The observable Phase-5 behavior: different papers take different paths."""
    scored = _scored(paper, "1", "2", "3")
    client = FakePlannerAnthropic(
        decisions=[
            _decision("1", "judge"),
            _decision("2", "judge_with_author_context"),
            _decision("3", "skip"),
        ]
    )
    judged, stats = plan_and_judge(
        client, config, "LLM agents", scored, author_context_fn=lambda _a: "- Prior work"
    )
    assert [jp.paper.arxiv_id for jp in judged] == ["1", "2"]
    assert stats.judged_direct == 1
    assert stats.enriched == 1
    assert stats.skipped == 1
    assert "Recent work by the lead author" in client.judge_prompts[1]
    assert "Recent work" not in client.judge_prompts[0]


def test_unlisted_papers_default_to_judge(config, paper):
    scored = _scored(paper, "1", "2")
    client = FakePlannerAnthropic(decisions=[_decision("1", "skip")])  # "2" unlisted
    judged, stats = plan_and_judge(client, config, "LLM agents", scored)
    assert [jp.paper.arxiv_id for jp in judged] == ["2"]
    assert stats.skipped == 1


def test_planner_failure_falls_back_to_judge_all(config, paper):
    scored = _scored(paper, "1", "2")
    client = FakePlannerAnthropic(plan_exc=ValueError("planner exploded"))
    judged, stats = plan_and_judge(client, config, "LLM agents", scored)
    assert len(judged) == 2  # fixed-funnel behavior
    assert stats.planned == 0
    assert stats.skipped == 0


def test_lookup_cap_downgrades_enrichment(config, paper):
    config = dc_replace(config, planner=dc_replace(config.planner, max_author_lookups=1))
    scored = _scored(paper, "1", "2")
    lookups = []
    client = FakePlannerAnthropic(
        decisions=[
            _decision("1", "judge_with_author_context"),
            _decision("2", "judge_with_author_context"),
        ]
    )
    judged, stats = plan_and_judge(
        client, config, "LLM agents", scored,
        author_context_fn=lambda a: lookups.append(a) or "- t",
    )
    assert len(judged) == 2
    assert stats.enriched == 1
    assert stats.downgraded == 1
    assert len(lookups) == 1


def test_cost_ceiling_drops_remaining_papers(config, paper, monkeypatch):
    """Force a tiny ceiling: the plan call alone exhausts it, so every paper is dropped."""
    config = dc_replace(config, planner=dc_replace(config.planner, cost_ceiling_usd=0.000001))
    scored = _scored(paper, "1", "2", "3")
    client = FakePlannerAnthropic(decisions=[_decision("1", "judge")])
    judged, stats = plan_and_judge(client, config, "LLM agents", scored)
    assert judged == []
    assert stats.dropped == 3
    assert client.judge_calls == 0


def test_failed_author_lookup_judges_without_context(config, paper):
    scored = _scored(paper, "1")
    client = FakePlannerAnthropic(decisions=[_decision("1", "judge_with_author_context")])
    judged, stats = plan_and_judge(
        client, config, "LLM agents", scored, author_context_fn=lambda _a: None
    )
    assert len(judged) == 1
    assert stats.judged_direct == 1  # no context → counted as direct
    assert "Recent work" not in client.judge_prompts[0]


def test_judge_failure_is_skipped_not_fatal(config, paper, monkeypatch):
    scored = _scored(paper, "1", "2")
    client = FakePlannerAnthropic(decisions=[_decision("1", "judge"), _decision("2", "judge")])
    original = planner_module.stage2_judge
    calls = {"n": 0}

    def flaky_judge(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("boom")
        return original(*args, **kwargs)

    monkeypatch.setattr(planner_module, "stage2_judge", flaky_judge)
    judged, _stats = plan_and_judge(client, config, "LLM agents", scored)
    assert [jp.paper.arxiv_id for jp in judged] == ["2"]


def test_fetch_author_context_formats_titles(monkeypatch):
    fake_client = SimpleNamespace(
        results=lambda _search: iter(
            [SimpleNamespace(title="Paper A"), SimpleNamespace(title="Paper B")]
        )
    )
    context = planner_module.fetch_author_context(fake_client, "Alice", 5)
    assert context == "- Paper A\n- Paper B"


def test_fetch_author_context_failure_returns_none():
    def _boom(_search):
        raise RuntimeError("arxiv down")

    assert planner_module.fetch_author_context(SimpleNamespace(results=_boom), "Alice", 5) is None


# --- CostLedger -------------------------------------------------------------------------------


def test_cost_ledger_accumulates_and_gates():
    ledger = CostLedger()
    assert ledger.spent == 0.0
    ledger.charge("claude-haiku-4-5", 1_000_000, 0)  # $1.00 input
    assert ledger.spent == pytest.approx(1.0)
    assert ledger.can_afford(0.5, ceiling=2.0)
    assert not ledger.can_afford(1.5, ceiling=2.0)
