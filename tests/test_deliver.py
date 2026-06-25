"""Tests for the Phase 1 console+file deliverer and the db client factory."""

from __future__ import annotations

import arxiv_digest.db as db_module
from arxiv_digest.deliver import ConsoleFileDeliverer


def test_console_file_deliverer_writes_and_prints(tmp_path, capsys):
    path = tmp_path / "digest.md"
    ConsoleFileDeliverer(path=path).send("# Hello\n")
    assert path.read_text(encoding="utf-8") == "# Hello\n"
    assert "# Hello" in capsys.readouterr().out


def test_make_client_uses_secret_key(monkeypatch, config):
    captured = {}
    monkeypatch.setattr(db_module, "create_client", lambda url, key: captured.update(url=url, key=key))
    db_module.make_client(config.secrets)
    assert captured["url"] == config.secrets.supabase_url
    assert captured["key"] == config.secrets.supabase_secret_key
