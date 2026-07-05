"""Tests for the CLI entrypoints, including the fatal-error non-zero exit."""

from __future__ import annotations

import pytest

import arxiv_digest.cli as cli


def test_digest_success(monkeypatch, config):
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    called = {}
    monkeypatch.setattr(cli, "run_digest", lambda cfg, **kw: called.update(kw))
    monkeypatch.setattr("sys.argv", ["digest", "--limit", "3"])
    cli.digest()
    assert called["limit"] == 3


def test_digest_fatal_error_exits_nonzero_and_alerts(monkeypatch, caplog):
    import logging

    def boom(_path):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "load_config", boom)
    monkeypatch.setattr("sys.argv", ["digest"])
    with caplog.at_level(logging.ERROR, logger="arxiv_digest"):
        with pytest.raises(SystemExit) as exc:
            cli.digest()
    assert exc.value.code == 1
    assert "digest run failed" in caplog.text


def test_fetch_success(monkeypatch, config, paper):
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(cli, "fetch_papers", lambda cfg, limit=None: [paper])
    monkeypatch.setattr(cli, "make_client", lambda _secrets: object())
    monkeypatch.setattr(cli, "make_openai_client", lambda _secrets: object())
    captured = {}
    monkeypatch.setattr(
        cli, "embed_and_upsert_papers",
        lambda supabase, oa, embed_cfg, papers: captured.update(n=len(papers)) or 0,
    )
    monkeypatch.setattr("sys.argv", ["fetch"])
    cli.fetch()
    assert captured["n"] == 1


def test_interests_success(monkeypatch, config):
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(cli, "make_client", lambda _secrets: object())
    monkeypatch.setattr(cli, "make_openai_client", lambda _secrets: object())
    captured = {}
    monkeypatch.setattr(
        cli, "set_interest",
        lambda supabase, oa, embed_cfg, user_id, text: captured.update(text=text),
    )
    monkeypatch.setattr("sys.argv", ["interests", "LLM agents and evals"])
    cli.interests()
    assert captured["text"] == "LLM agents and evals"


def test_feedback_success(monkeypatch, config):
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(cli, "make_client", lambda _secrets: object())
    captured = {}
    monkeypatch.setattr(
        cli, "record_feedback",
        lambda supabase, user_id, arxiv_id, action: captured.update(id=arxiv_id, action=action),
    )
    monkeypatch.setattr("sys.argv", ["feedback", "2606.26095", "starred"])
    cli.feedback()
    assert captured == {"id": "2606.26095", "action": "starred"}


def test_feedback_rejects_unknown_action(monkeypatch, config):
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr("sys.argv", ["feedback", "2606.26095", "bookmarked"])
    with pytest.raises(SystemExit) as exc:
        cli.feedback()
    assert exc.value.code == 2  # argparse rejects the invalid choice before the run


def test_feedback_fatal_error_exits_nonzero(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(cli, "load_config", lambda _path: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr("sys.argv", ["feedback", "2606.26095", "opened"])
    with caplog.at_level(logging.ERROR, logger="arxiv_digest"):
        with pytest.raises(SystemExit) as exc:
            cli.feedback()
    assert exc.value.code == 1
    assert "feedback record failed" in caplog.text


def test_interests_fatal_error_exits_nonzero(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(cli, "load_config", lambda _path: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr("sys.argv", ["interests", "something"])
    with caplog.at_level(logging.ERROR, logger="arxiv_digest"):
        with pytest.raises(SystemExit) as exc:
            cli.interests()
    assert exc.value.code == 1
    assert "interests update failed" in caplog.text
