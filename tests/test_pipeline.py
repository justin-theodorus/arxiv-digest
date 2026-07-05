"""End-to-end funnel pipeline tests with all externals faked."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import arxiv_digest.pipeline as pipeline_module
from arxiv_digest.interests import InterestError, InterestProfile
from arxiv_digest.memory import FeedbackRecord, PaperFeatures
from arxiv_digest.pipeline import run_digest

from .test_summarize import _tool_use_response


class CapturingDeliverer:
    def __init__(self):
        self.digest = None

    def send(self, digest):
        self.digest = digest


class FakeAnthropicRouter:
    """Routes by tool name: emit_relevance -> a score, emit_summary -> a summary."""

    def __init__(self, score=0.9, summary_exc=None):
        self._score = score
        self._summary_exc = summary_exc
        self.judge_calls = 0
        self.summary_calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        tool = kwargs["tools"][0]["name"]
        if tool == "emit_relevance":
            self.judge_calls += 1
            block = SimpleNamespace(
                type="tool_use", input={"score": self._score, "reason": "r"}
            )
            return SimpleNamespace(
                content=[block], usage=SimpleNamespace(input_tokens=30, output_tokens=10)
            )
        self.summary_calls += 1
        if self._summary_exc is not None:
            raise self._summary_exc
        return _tool_use_response()


_PROFILE = InterestProfile(text="LLM agents", embedding=(0.1, 0.2))


def _wire(monkeypatch, *, papers, stage1=None, profile=_PROFILE, profile_exc=None):
    """Patch the pipeline's collaborators; stage1 defaults to all fetched papers."""
    monkeypatch.setattr(pipeline_module, "fetch_papers", lambda *a, **k: papers)
    monkeypatch.setattr(pipeline_module, "embed_and_upsert_papers", lambda *a, **k: 100)
    monkeypatch.setattr(
        pipeline_module, "stage1_prefilter",
        lambda *a, **k: papers if stage1 is None else stage1,
    )

    def _get_profile(*_a, **_k):
        if profile_exc is not None:
            raise profile_exc
        return profile

    monkeypatch.setattr(pipeline_module, "get_interest_profile", _get_profile)

    # Phase-3 collaborators default to "no memory": no seen ids, no feedback, writes are no-ops.
    monkeypatch.setattr(pipeline_module, "get_seen_ids", lambda *a, **k: set())
    monkeypatch.setattr(pipeline_module, "mark_seen", lambda *a, **k: 0)
    monkeypatch.setattr(pipeline_module, "get_feedback", lambda *a, **k: [])
    monkeypatch.setattr(pipeline_module, "fetch_papers_by_ids", lambda *a, **k: {})


def _run(monkeypatch, **kwargs):
    deliverer = CapturingDeliverer()
    client = kwargs.pop("client", FakeAnthropicRouter())
    result = run_digest(
        kwargs.pop("config"),
        deliverer=deliverer,
        supabase=object(),
        anthropic_client=client,
        openai_client=object(),
    )
    return result, deliverer, client


def test_funnel_summarizes_only_survivors(config, paper, monkeypatch):
    _wire(monkeypatch, papers=[paper, paper])
    result, deliverer, client = _run(monkeypatch, config=config)
    assert result.fetched == 2
    assert result.stage1_kept == 2
    assert result.judged == 2
    assert result.survivors == 2
    assert result.summarized == 2
    assert client.judge_calls == 2
    assert client.summary_calls == 2
    assert "Learning Action Priors" in deliverer.digest


def test_low_relevance_yields_empty_digest(config, paper, monkeypatch):
    """Below-threshold papers never reach the summarizer — empty digest, no padding."""
    _wire(monkeypatch, papers=[paper, paper])
    result, deliverer, client = _run(monkeypatch, config=config, client=FakeAnthropicRouter(score=0.1))
    assert result.judged == 2
    assert result.survivors == 0
    assert result.summarized == 0
    assert client.summary_calls == 0  # expensive model never called
    assert "No papers today" in deliverer.digest


def test_no_interest_profile_short_circuits(config, paper, monkeypatch):
    _wire(monkeypatch, papers=[paper], profile_exc=InterestError("none set"))
    result, deliverer, client = _run(monkeypatch, config=config)
    assert result.fetched == 1
    assert result.survivors == 0
    assert client.judge_calls == 0  # funnel never ran
    assert "No papers today" in deliverer.digest


def test_summary_failure_is_skipped_not_fatal(config, paper, monkeypatch):
    _wire(monkeypatch, papers=[paper, paper])
    client = FakeAnthropicRouter(summary_exc=ValueError("boom"))
    result, deliverer, _ = _run(monkeypatch, config=config, client=client)
    assert result.survivors == 2
    assert result.summarized == 0
    assert result.skipped == 2
    assert "No papers today" in deliverer.digest


def test_empty_fetch_produces_empty_digest(config, monkeypatch):
    _wire(monkeypatch, papers=[])
    result, deliverer, _ = _run(monkeypatch, config=config)
    assert result.fetched == 0
    assert result.survivors == 0
    assert "No papers today" in deliverer.digest


def test_dedup_excludes_seen_papers(config, paper, monkeypatch):
    """A paper already in the seen ledger is filtered out before the funnel runs."""
    p1 = replace(paper, arxiv_id="2606.00001")
    p2 = replace(paper, arxiv_id="2606.00002")
    _wire(monkeypatch, papers=[p1, p2])
    monkeypatch.setattr(pipeline_module, "get_seen_ids", lambda *a, **k: {"2606.00001"})
    # Stage 1 echoes its candidates so the filter effect is observable.
    monkeypatch.setattr(
        pipeline_module, "stage1_prefilter", lambda _sb, _vec, candidates, _cfg: candidates
    )
    result, _, client = _run(monkeypatch, config=config)
    assert result.seen_filtered == 1
    assert result.stage1_kept == 1  # only the unseen paper survived dedup
    assert client.judge_calls == 1


def test_delivered_papers_are_marked_seen(config, paper, monkeypatch):
    _wire(monkeypatch, papers=[paper])
    captured = {}
    monkeypatch.setattr(
        pipeline_module, "mark_seen", lambda _sb, _uid, ids: captured.update(ids=ids)
    )
    result, _, _ = _run(monkeypatch, config=config)
    assert result.summarized == 1
    assert captured["ids"] == [paper.arxiv_id]


def test_seen_write_failure_does_not_crash_completed_run(config, paper, monkeypatch):
    _wire(monkeypatch, papers=[paper])

    def _boom(*_a, **_k):
        raise RuntimeError("ledger down")

    monkeypatch.setattr(pipeline_module, "mark_seen", _boom)
    result, deliverer, _ = _run(monkeypatch, config=config)
    assert result.summarized == 1  # digest still delivered despite the ledger failure
    assert "Learning Action Priors" in deliverer.digest


def test_preference_history_adjusts_scores(config, paper, monkeypatch):
    """Starred history for the candidate's author boosts its score (memory shaping ranking)."""
    _wire(monkeypatch, papers=[paper])
    monkeypatch.setattr(
        pipeline_module, "get_feedback",
        lambda *a, **k: [FeedbackRecord(paper.arxiv_id, "starred", None)],
    )
    monkeypatch.setattr(
        pipeline_module, "fetch_papers_by_ids",
        lambda *a, **k: {
            paper.arxiv_id: PaperFeatures(
                paper.arxiv_id, paper.authors, paper.title, paper.abstract
            )
        },
    )
    result, _, _ = _run(monkeypatch, config=config, client=FakeAnthropicRouter(score=0.5))
    assert result.preference_adjusted == 1


def test_cost_log_reports_naive_baseline_and_actual(config, paper, monkeypatch):
    # fetch 3, prefilter keeps 2 → naive baseline (summarize all 3) exceeds actual work.
    _wire(monkeypatch, papers=[paper, paper, paper], stage1=[paper, paper])
    result, _, _ = _run(monkeypatch, config=config)
    assert result.stage1_kept == 2
    assert result.summarized == 2
    assert result.embedding_cost > 0
    assert result.actual_cost > 0
    assert result.naive_baseline_cost > 0
