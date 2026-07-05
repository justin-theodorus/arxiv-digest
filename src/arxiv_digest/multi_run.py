"""
Phase-6 multi-user runner: fetch + embed the global paper pool ONCE, then run each user's
funnel independently with their own decrypted LLM key.

Reliability contract: one user's failure must not break the others. Each user runs in their
own try/except; failures alert PER USER (id only — never email or key material) and the loop
continues. The run as a whole fails only if every user failed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from supabase import Client

from .config import Config
from .db import make_client
from .deliver import make_deliverer
from .pipeline import RunResult, fetch_and_embed, run_user_digest
from .reliability import alert, logger, setup_logging
from .user_keys import get_user_keys


@dataclass(frozen=True)
class ActiveUser:
    id: str
    email: str


@dataclass(frozen=True)
class MultiRunSummary:
    total: int
    succeeded: int
    failed: int
    results: dict[str, RunResult]  # by user id, successes only


def list_active_users(supabase) -> list[ActiveUser]:
    """Users who can actually run: they have an interest profile AND stored keys."""
    interested = {
        row["user_id"]
        for row in (supabase.table("interests").select("user_id").execute().data or [])
    }
    keyed = {
        row["user_id"]
        for row in (supabase.table("user_secrets").select("user_id").execute().data or [])
    }
    runnable = interested & keyed
    if not runnable:
        return []
    rows = (
        supabase.table("users")
        .select("id, email")
        .in_("id", sorted(runnable))
        .execute()
        .data
        or []
    )
    return [ActiveUser(id=row["id"], email=row["email"]) for row in rows]


def run_all(
    config: Config,
    *,
    limit: int | None = None,
    supabase: Client | None = None,
) -> MultiRunSummary:
    """Run every active user's digest over one shared fetch. Operator credentials (env) pay
    for fetch/embed; each user's own key pays for their judging + summaries."""
    setup_logging()
    supabase = supabase or make_client(config.secrets)

    users = list_active_users(supabase)
    if not users:
        logger.info("No active users (need an interest profile AND stored keys) — nothing to do.")
        return MultiRunSummary(total=0, succeeded=0, failed=0, results={})

    papers, embedding_tokens = fetch_and_embed(config, limit=limit, supabase=supabase)

    results: dict[str, RunResult] = {}
    failed = 0
    for user in users:
        try:
            keys = get_user_keys(supabase, user.id)
            user_config = replace(
                config,
                secrets=replace(
                    config.secrets,
                    user_id=user.id,
                    user_email=user.email,
                    anthropic_api_key=keys.anthropic_api_key,
                    openai_api_key=keys.openai_api_key or config.secrets.openai_api_key,
                ),
            )
            results[user.id] = run_user_digest(
                papers,
                embedding_tokens,
                user_config,
                deliverer=make_deliverer(user_config),
                supabase=supabase,
            )
        except Exception as exc:  # noqa: BLE001 — isolation: this user only
            failed += 1
            alert(f"digest failed for user {user.id}: {type(exc).__name__}: {exc}")

    summary = MultiRunSummary(
        total=len(users), succeeded=len(results), failed=failed, results=results
    )
    logger.info(
        "Multi-user run complete: %d user(s), %d ok, %d failed",
        summary.total, summary.succeeded, summary.failed,
    )
    return summary
