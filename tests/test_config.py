"""Tests for config + secret loading and validation at the boundary."""

from __future__ import annotations

import pytest

from arxiv_digest.config import ConfigError, load_config

_ENV = {
    "SUPABASE_URL": "https://example.supabase.co",
    "SUPABASE_SECRET_KEY": "sb_secret_x",
    "ANTHROPIC_API_KEY": "sk-ant-x",
    "USER_ID": "uid",
    "USER_EMAIL": "e@x.com",
}

_TOML = """
[models]
relevance_judge = "claude-haiku-4-5"
summarizer = "claude-sonnet-4-6"

[arxiv]
categories = ["cs.LG"]
page_size = 100
request_delay_seconds = 3
lookback_hours = 48
max_papers = 5
"""


def _write(tmp_path, text=_TOML):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def _set_env(monkeypatch, **overrides):
    monkeypatch.setattr("arxiv_digest.config.load_dotenv", lambda: None)
    env = {**_ENV, **overrides}
    for key in (*_ENV, "MAX_PAPERS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_load_config_happy_path(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    config = load_config(_write(tmp_path))
    assert config.models.summarizer == "claude-sonnet-4-6"
    assert config.arxiv.max_papers == 5
    assert config.secrets.user_email == "e@x.com"


def test_missing_config_file_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    with pytest.raises(ConfigError, match="Config file not found"):
        load_config(tmp_path / "nope.toml")


def test_missing_secret_raises_with_name(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        load_config(_write(tmp_path))


def test_max_papers_env_override(tmp_path, monkeypatch):
    _set_env(monkeypatch, MAX_PAPERS="2")
    config = load_config(_write(tmp_path))
    assert config.arxiv.max_papers == 2


def test_invalid_max_papers_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch, MAX_PAPERS="0")
    with pytest.raises(ConfigError, match="max_papers"):
        load_config(_write(tmp_path))
