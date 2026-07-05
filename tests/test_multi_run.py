"""Tests for the multi-user runner: per-user isolation, key handling, and key hygiene."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import arxiv_digest.multi_run as multi_run_module
from arxiv_digest.multi_run import list_active_users, run_all
from arxiv_digest.pipeline import RunResult
from arxiv_digest.user_keys import UserKeys, UserKeysError, get_user_keys

USER_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
USER_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
SECRET_KEY_A = "sk-ant-user-a-secret"
SECRET_KEY_B = "sk-ant-user-b-secret"


class FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def __getattr__(self, _name):
        return lambda *a, **k: self

    def execute(self):
        return SimpleNamespace(data=self._rows)


class FakeSupabase:
    def __init__(self, rows_by_table, keys_by_user=None):
        self._rows_by_table = rows_by_table
        self._keys_by_user = keys_by_user or {}

    def table(self, name):
        return FakeQuery(self._rows_by_table.get(name, []))

    def rpc(self, name, params):
        assert name == "get_user_keys"
        return FakeQuery(self._keys_by_user.get(params["p_user_id"], []))


def _two_user_db():
    return FakeSupabase(
        rows_by_table={
            "interests": [{"user_id": USER_A}, {"user_id": USER_B}],
            "user_secrets": [{"user_id": USER_A}, {"user_id": USER_B}],
            "users": [
                {"id": USER_A, "email": "a@example.com"},
                {"id": USER_B, "email": "b@example.com"},
            ],
        },
        keys_by_user={
            USER_A: [{"anthropic_key": SECRET_KEY_A, "openai_key": None}],
            USER_B: [{"anthropic_key": SECRET_KEY_B, "openai_key": "sk-openai-b"}],
        },
    )


def _fake_result():
    return RunResult(
        fetched=1, seen_filtered=0, stage1_kept=1, judged=1, preference_adjusted=0,
        survivors=1, summarized=1, skipped=0, embedding_tokens=10,
        judge_input_tokens=1, judge_output_tokens=1,
        summary_input_tokens=1, summary_output_tokens=1,
        embedding_cost=0.0, judge_cost=0.0, summary_cost=0.0,
        actual_cost=0.0, naive_baseline_cost=0.0, digest="# d",
    )


def _wire(monkeypatch, *, user_digest_fn):
    monkeypatch.setattr(multi_run_module, "fetch_and_embed", lambda *a, **k: ([], 0))
    monkeypatch.setattr(multi_run_module, "run_user_digest", user_digest_fn)


# --- list_active_users ------------------------------------------------------------------------


def test_active_users_require_interests_and_keys():
    supabase = FakeSupabase(
        rows_by_table={
            "interests": [{"user_id": USER_A}, {"user_id": USER_B}],
            "user_secrets": [{"user_id": USER_A}],  # B has no keys
            "users": [{"id": USER_A, "email": "a@example.com"}],
        }
    )
    users = list_active_users(supabase)
    assert [u.id for u in users] == [USER_A]


# --- get_user_keys ----------------------------------------------------------------------------


def test_get_user_keys_returns_frozen_keys():
    supabase = _two_user_db()
    keys = get_user_keys(supabase, USER_B)
    assert keys == UserKeys(anthropic_api_key=SECRET_KEY_B, openai_api_key="sk-openai-b")


def test_get_user_keys_missing_raises_with_id_only():
    supabase = FakeSupabase(rows_by_table={}, keys_by_user={})
    try:
        get_user_keys(supabase, USER_A)
        raise AssertionError("expected UserKeysError")
    except UserKeysError as exc:
        assert USER_A in str(exc)


# --- run_all isolation ------------------------------------------------------------------------


def test_one_user_failure_does_not_break_others(config, monkeypatch, caplog):
    """The core Phase-6 reliability contract."""
    calls = []

    def user_digest(_papers, _tokens, user_config, **_kwargs):
        calls.append(user_config.secrets.user_id)
        if user_config.secrets.user_id == USER_A:
            raise RuntimeError("user A's key is bad")
        return _fake_result()

    _wire(monkeypatch, user_digest_fn=user_digest)
    with caplog.at_level(logging.ERROR, logger="arxiv_digest"):
        summary = run_all(config, supabase=_two_user_db())

    assert calls == [USER_A, USER_B]
    assert summary.total == 2
    assert summary.succeeded == 1
    assert summary.failed == 1
    assert USER_B in summary.results
    assert f"digest failed for user {USER_A}" in caplog.text


def test_each_user_runs_with_own_key_and_email(config, monkeypatch):
    seen_configs = {}

    def user_digest(_papers, _tokens, user_config, **_kwargs):
        seen_configs[user_config.secrets.user_id] = user_config
        return _fake_result()

    _wire(monkeypatch, user_digest_fn=user_digest)
    run_all(config, supabase=_two_user_db())

    assert seen_configs[USER_A].secrets.anthropic_api_key == SECRET_KEY_A
    assert seen_configs[USER_A].secrets.user_email == "a@example.com"
    # User A stored no OpenAI key → falls back to the operator's.
    assert seen_configs[USER_A].secrets.openai_api_key == config.secrets.openai_api_key
    assert seen_configs[USER_B].secrets.anthropic_api_key == SECRET_KEY_B
    assert seen_configs[USER_B].secrets.openai_api_key == "sk-openai-b"


def test_keys_never_appear_in_logs(config, monkeypatch, caplog):
    def user_digest(_papers, _tokens, user_config, **_kwargs):
        raise RuntimeError("boom")  # force the alert path for every user

    _wire(monkeypatch, user_digest_fn=user_digest)
    with caplog.at_level(logging.DEBUG, logger="arxiv_digest"):
        summary = run_all(config, supabase=_two_user_db())

    assert summary.failed == 2
    assert SECRET_KEY_A not in caplog.text
    assert SECRET_KEY_B not in caplog.text


def test_no_active_users_is_a_clean_noop(config, monkeypatch):
    fetched = {"called": False}
    monkeypatch.setattr(
        multi_run_module, "fetch_and_embed",
        lambda *a, **k: fetched.update(called=True) or ([], 0),
    )
    summary = run_all(config, supabase=FakeSupabase(rows_by_table={}))
    assert summary.total == 0
    assert fetched["called"] is False  # don't burn arXiv quota for nobody
