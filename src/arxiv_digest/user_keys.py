"""
Per-user LLM API keys, decrypted in-memory at run time via the ``get_user_keys`` RPC
(security definer, callable only through the secret-key connection; backed by Supabase Vault).

Hard rule: key material exists only inside the returned frozen dataclass and the per-user
``Secrets`` built from it. Never log it, never put it in error messages.
"""

from __future__ import annotations

from dataclasses import dataclass


class UserKeysError(Exception):
    """Raised when a user has no usable stored keys. Message carries the user id ONLY."""


@dataclass(frozen=True)
class UserKeys:
    anthropic_api_key: str
    openai_api_key: str | None  # optional: embedding runs on the operator's key


def get_user_keys(supabase, user_id: str) -> UserKeys:
    """Fetch + decrypt this user's keys. Raises UserKeysError if absent/incomplete."""
    response = supabase.rpc("get_user_keys", {"p_user_id": user_id}).execute()
    rows = response.data or []
    if not rows:
        raise UserKeysError(f"No stored keys for user {user_id}")
    row = rows[0]
    anthropic_key = row.get("anthropic_key")
    if not anthropic_key:
        raise UserKeysError(f"User {user_id} has no Anthropic key stored")
    return UserKeys(
        anthropic_api_key=anthropic_key,
        openai_api_key=row.get("openai_key") or None,
    )
