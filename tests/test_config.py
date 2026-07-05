"""Tests for config + secret loading and validation at the boundary."""

from __future__ import annotations

import pytest

from arxiv_digest.config import ConfigError, load_config

_ENV = {
    "SUPABASE_URL": "https://example.supabase.co",
    "SUPABASE_SECRET_KEY": "sb_secret_x",
    "ANTHROPIC_API_KEY": "sk-ant-x",
    "OPENAI_API_KEY": "sk-openai-x",
    "USER_ID": "uid",
    "USER_EMAIL": "e@x.com",
}

_TOML = """
[models]
relevance_judge = "claude-haiku-4-5"
summarizer = "claude-sonnet-4-6"

[embedding]
provider = "openai"
model = "text-embedding-3-small"
dimension = 1536

[funnel]
relevance_threshold = 0.5
daily_cap = 10
stage1_top_k = 30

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
    for key in (*_ENV, "MAX_PAPERS", "RESEND_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_load_config_happy_path(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    config = load_config(_write(tmp_path))
    assert config.models.summarizer == "claude-sonnet-4-6"
    assert config.arxiv.max_papers == 5
    assert config.secrets.user_email == "e@x.com"


def test_load_config_parses_embedding_and_funnel(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    config = load_config(_write(tmp_path))
    assert config.embedding.provider == "openai"
    assert config.embedding.model == "text-embedding-3-small"
    assert config.embedding.dimension == 1536
    assert config.funnel.relevance_threshold == 0.5
    assert config.funnel.daily_cap == 10
    assert config.funnel.stage1_top_k == 30


def test_preference_defaults_when_section_absent(tmp_path, monkeypatch):
    """[preference] is optional — a Phase-2 config (no section) keeps working with defaults."""
    _set_env(monkeypatch)
    config = load_config(_write(tmp_path))
    assert config.preference.enabled is True
    assert config.preference.w_star == 1.0
    assert config.preference.max_adjustment == 0.30


def test_preference_parsed_from_toml(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    toml = _TOML + '\n[preference]\nenabled = false\nw_star = 2.0\nmax_adjustment = 0.5\n'
    config = load_config(_write(tmp_path, toml))
    assert config.preference.enabled is False
    assert config.preference.w_star == 2.0
    assert config.preference.max_adjustment == 0.5


def test_negative_preference_weight_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    toml = _TOML + '\n[preference]\nw_keyword = -0.1\n'
    with pytest.raises(ConfigError, match="w_keyword"):
        load_config(_write(tmp_path, toml))


def test_preference_max_adjustment_out_of_range_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    toml = _TOML + '\n[preference]\nmax_adjustment = 1.5\n'
    with pytest.raises(ConfigError, match="max_adjustment"):
        load_config(_write(tmp_path, toml))


def test_delivery_defaults_when_section_absent(tmp_path, monkeypatch):
    """[delivery] is optional — defaults to email, which degrades to console without a key."""
    _set_env(monkeypatch)
    config = load_config(_write(tmp_path))
    assert config.delivery.method == "email"
    assert "resend.dev" in config.delivery.from_address
    assert config.secrets.resend_api_key is None


def test_delivery_parsed_from_toml_with_key(tmp_path, monkeypatch):
    _set_env(monkeypatch, RESEND_API_KEY="re_test")
    toml = _TOML + '\n[delivery]\nmethod = "console"\nfrom_address = "Me <a@b.com>"\n'
    config = load_config(_write(tmp_path, toml))
    assert config.delivery.method == "console"
    assert config.delivery.from_address == "Me <a@b.com>"
    assert config.secrets.resend_api_key == "re_test"


def test_invalid_delivery_method_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    toml = _TOML + '\n[delivery]\nmethod = "pigeon"\n'
    with pytest.raises(ConfigError, match="delivery"):
        load_config(_write(tmp_path, toml))


def test_missing_openai_key_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        load_config(_write(tmp_path))


def test_relevance_threshold_out_of_range_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    bad = _TOML.replace("relevance_threshold = 0.5", "relevance_threshold = 1.5")
    with pytest.raises(ConfigError, match="relevance_threshold"):
        load_config(_write(tmp_path, bad))


def test_invalid_stage1_top_k_raises(tmp_path, monkeypatch):
    _set_env(monkeypatch)
    bad = _TOML.replace("stage1_top_k = 30", "stage1_top_k = 0")
    with pytest.raises(ConfigError, match="stage1_top_k"):
        load_config(_write(tmp_path, bad))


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
