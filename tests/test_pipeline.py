"""End-to-end pipeline tests with all externals faked."""

from __future__ import annotations

from types import SimpleNamespace

import arxiv_digest.pipeline as pipeline_module
from arxiv_digest.pipeline import run_digest

from .test_summarize import FakeAnthropic, _tool_use_response


class CapturingDeliverer:
    def __init__(self):
        self.digest = None

    def send(self, digest):
        self.digest = digest


class FailingAnthropic:
    """Always fails with a non-transient error (graceful-degradation path)."""

    def __init__(self):
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **_kwargs):
        self.calls += 1
        raise ValueError("model boom")


def _patch_fetch(monkeypatch, papers):
    monkeypatch.setattr(pipeline_module, "fetch_papers", lambda *a, **k: papers)
    monkeypatch.setattr(pipeline_module, "upsert_papers", lambda *a, **k: len(papers))


def test_run_digest_summarizes_all_and_reports_cost(config, paper, monkeypatch):
    _patch_fetch(monkeypatch, [paper, paper])
    deliverer = CapturingDeliverer()
    result = run_digest(
        config,
        deliverer=deliverer,
        supabase=object(),
        anthropic_client=FakeAnthropic(response=_tool_use_response()),
    )
    assert result.fetched == 2
    assert result.summarized == 2
    assert result.skipped == 0
    assert result.input_tokens == 240
    assert result.cost > 0
    assert "Learning Action Priors" in deliverer.digest


def test_run_digest_skips_failed_summaries_without_crashing(config, paper, monkeypatch):
    _patch_fetch(monkeypatch, [paper, paper])
    deliverer = CapturingDeliverer()
    result = run_digest(
        config,
        deliverer=deliverer,
        supabase=object(),
        anthropic_client=FailingAnthropic(),
    )
    assert result.summarized == 0
    assert result.skipped == 2
    assert "No papers today" in deliverer.digest


def test_run_digest_empty_fetch_produces_empty_digest(config, monkeypatch):
    _patch_fetch(monkeypatch, [])
    deliverer = CapturingDeliverer()
    result = run_digest(
        config,
        deliverer=deliverer,
        supabase=object(),
        anthropic_client=FakeAnthropic(response=_tool_use_response()),
    )
    assert result.fetched == 0
    assert "No papers today" in deliverer.digest
