"""
Supabase client factory.

The unattended pipeline writes the global ``papers`` table with the SECRET key
"""

from __future__ import annotations

from supabase import Client, create_client

from .config import Secrets


def make_client(secrets: Secrets) -> Client:
    """Build a Supabase client using the secret (service) key."""
    return create_client(secrets.supabase_url, secrets.supabase_secret_key)
