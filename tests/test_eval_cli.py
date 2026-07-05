"""Tests for the evals CLI: labeling loop, feedback merge, and knob overrides."""

from __future__ import annotations

from types import SimpleNamespace

import arxiv_digest.eval_cli as eval_cli
from arxiv_digest.eval_cli import _cmd_label, _cmd_merge, _frange, _funnel_overrides
from arxiv_digest.evals import load_eval_set
from arxiv_digest.memory import FeedbackRecord

_ROWS = [
    {
        "arxiv_id": "2606.00001",
        "title": "Paper One",
        "abstract": "About agents.",
        "authors": ["Alice"],
        "categories": ["cs.LG"],
        "published": "2026-06-24T00:00:00+00:00",
    },
    {
        "arxiv_id": "2606.00002",
        "title": "Paper Two",
        "abstract": "About biology.",
        "authors": ["Bob"],
        "categories": ["q-bio.BM"],
        "published": "2026-06-24T00:00:00+00:00",
    },
]


class FakeQuery:
    """Chainable stand-in for supabase.table(...).select(...)... .execute()."""

    def __init__(self, rows):
        self._rows = rows

    def __getattr__(self, _name):
        return lambda *a, **k: self

    def execute(self):
        return SimpleNamespace(data=self._rows)


class FakeSupabase:
    def __init__(self, rows_by_table):
        self._rows_by_table = rows_by_table

    def table(self, name):
        return FakeQuery(self._rows_by_table.get(name, []))


def _args(**overrides):
    defaults = {
        "recent": 40, "no_preference": True,
        "threshold": None, "top_k": None, "cap": None,
    }
    return SimpleNamespace(**{**defaults, **overrides})


def _point_config_at(monkeypatch, config, tmp_path, supabase):
    monkeypatch.setattr(eval_cli, "make_client", lambda _secrets: supabase)
    from dataclasses import replace as dc_replace

    evals_cfg = dc_replace(
        config.evals,
        set_path=tmp_path / "eval_set.jsonl",
        interest_path=tmp_path / "interest.txt",
        cache_dir=tmp_path / "cache",
    )
    return dc_replace(config, evals=evals_cfg)


def test_label_records_answers_and_stops_on_quit(config, tmp_path, monkeypatch, capsys):
    supabase = FakeSupabase({"papers": _ROWS})
    config = _point_config_at(monkeypatch, config, tmp_path, supabase)
    answers = iter(["y", "q"])  # label first paper yes, then quit
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    _cmd_label(_args(), config)

    saved = load_eval_set(config.evals.set_path)
    assert [ex.arxiv_id for ex in saved] == ["2606.00001"]
    assert saved[0].label is True
    assert saved[0].source == "hand"


def test_label_skip_leaves_paper_unlabeled(config, tmp_path, monkeypatch):
    supabase = FakeSupabase({"papers": _ROWS})
    config = _point_config_at(monkeypatch, config, tmp_path, supabase)
    answers = iter(["s", "n"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    _cmd_label(_args(), config)

    saved = load_eval_set(config.evals.set_path)
    assert [ex.arxiv_id for ex in saved] == ["2606.00002"]
    assert saved[0].label is False


def test_label_excludes_already_labeled(config, tmp_path, monkeypatch):
    supabase = FakeSupabase({"papers": _ROWS})
    config = _point_config_at(monkeypatch, config, tmp_path, supabase)
    answers = iter(["y", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    _cmd_label(_args(), config)  # labels both papers

    monkeypatch.setattr(
        "builtins.input", lambda _prompt: (_ for _ in ()).throw(AssertionError("re-prompted"))
    )
    _cmd_label(_args(), config)  # nothing left to label → input never called


def test_merge_uses_latest_action_and_respects_hand_labels(config, tmp_path, monkeypatch):
    feedback = [
        FeedbackRecord("2606.00001", "dismissed", None),
        FeedbackRecord("2606.00001", "starred", None),  # later action wins → label True
        FeedbackRecord("2606.00002", "dismissed", None),
    ]
    supabase = FakeSupabase({"papers": _ROWS})
    config = _point_config_at(monkeypatch, config, tmp_path, supabase)
    monkeypatch.setattr(eval_cli, "get_feedback", lambda *_a: feedback)

    _cmd_merge(_args(), config)

    saved = {ex.arxiv_id: ex for ex in load_eval_set(config.evals.set_path)}
    assert saved["2606.00001"].label is True
    assert saved["2606.00001"].source == "behavior"
    assert saved["2606.00002"].label is False


def test_funnel_overrides_replace_only_given_knobs(config):
    cfg = _funnel_overrides(_args(threshold=0.7, cap=3), config)
    assert cfg.relevance_threshold == 0.7
    assert cfg.daily_cap == 3
    assert cfg.stage1_top_k == config.funnel.stage1_top_k  # untouched


def test_frange_inclusive_of_stop():
    assert _frange(0.3, 0.5, 0.1) == [0.3, 0.4, 0.5]
