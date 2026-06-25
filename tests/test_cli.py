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
    captured = {}
    monkeypatch.setattr(cli, "upsert_papers", lambda client, papers: captured.update(n=len(papers)))
    monkeypatch.setattr("sys.argv", ["fetch"])
    cli.fetch()
    assert captured["n"] == 1
