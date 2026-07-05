"""Tests for the deliverers, the deliverer factory, and the db client factory."""

from __future__ import annotations

from dataclasses import replace

import arxiv_digest.db as db_module
from arxiv_digest.deliver import ConsoleFileDeliverer, make_deliverer
from arxiv_digest.email_deliver import ResendEmailDeliverer


def test_console_file_deliverer_writes_and_prints(tmp_path, capsys):
    path = tmp_path / "digest.md"
    ConsoleFileDeliverer(path=path).send("# Hello\n")
    assert path.read_text(encoding="utf-8") == "# Hello\n"
    assert "# Hello" in capsys.readouterr().out


def test_make_deliverer_email_with_key(config):
    email_config = replace(
        config,
        delivery=replace(config.delivery, method="email"),
        secrets=replace(config.secrets, resend_api_key="re_test"),
    )
    assert isinstance(make_deliverer(email_config), ResendEmailDeliverer)


def test_make_deliverer_email_without_key_falls_back_to_console(config):
    email_config = replace(config, delivery=replace(config.delivery, method="email"))
    assert isinstance(make_deliverer(email_config), ConsoleFileDeliverer)


def test_make_deliverer_console_even_with_key(config):
    console_config = replace(config, secrets=replace(config.secrets, resend_api_key="re_test"))
    assert isinstance(make_deliverer(console_config), ConsoleFileDeliverer)


def test_make_client_uses_secret_key(monkeypatch, config):
    captured = {}
    monkeypatch.setattr(
        db_module, "create_client", lambda url, key: captured.update(url=url, key=key)
    )
    db_module.make_client(config.secrets)
    assert captured["url"] == config.secrets.supabase_url
    assert captured["key"] == config.secrets.supabase_secret_key
