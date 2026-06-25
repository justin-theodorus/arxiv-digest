"""
Configuration loading and validation.

Boundary module: reads ``config.toml`` (non-secret knobs) and ``.env`` (secrets), validates
both, and fails fast with a clear message if anything required is missing. Secrets live only
on the returned object and are NEVER logged.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path("config.toml")

REQUIRED_SECRETS = (
    "SUPABASE_URL",
    "SUPABASE_SECRET_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "USER_ID",
    "USER_EMAIL",
)


class ConfigError(Exception):
    """Raised when configuration or required secrets are missing or invalid."""


@dataclass(frozen=True)
class ModelsConfig:
    relevance_judge: str
    summarizer: str


@dataclass(frozen=True)
class EmbeddingConfig:
    """Stage-1 pre-filter embeddings. ``dimension`` MUST match vector(N) in db/schema.sql."""

    provider: str        # "openai"
    model: str           # "text-embedding-3-small"
    dimension: int       # 1536


@dataclass(frozen=True)
class FunnelConfig:
    """The quality-over-quantity stance: a score threshold + a hard daily cap (Phase 2)."""

    relevance_threshold: float   # Stage-2 score cutoff, 0..1
    daily_cap: int               # hard max papers in a digest
    stage1_top_k: int            # embedding-nearest papers sent to the Stage-2 judge


@dataclass(frozen=True)
class ArxivConfig:
    categories: tuple[str, ...]
    page_size: int
    request_delay_seconds: float
    lookback_hours: int
    max_papers: int


@dataclass(frozen=True)
class Secrets:
    """Sensitive values. Never log or stringify these in errors."""

    supabase_url: str
    supabase_secret_key: str
    anthropic_api_key: str
    openai_api_key: str
    user_id: str
    user_email: str


@dataclass(frozen=True)
class Config:
    models: ModelsConfig
    embedding: EmbeddingConfig
    funnel: FunnelConfig
    arxiv: ArxivConfig
    secrets: Secrets


def _require(table: dict, key: str, where: str):
    if key not in table:
        raise ConfigError(f"Missing required config key '{key}' in [{where}] of config.toml")
    return table[key]


def _load_toml(config_path: Path) -> dict:
    if not config_path.exists():
        raise ConfigError(
            f"Config file not found at '{config_path}'. Copy config.example.toml to config.toml."
        )
    with config_path.open("rb") as fh:
        return tomllib.load(fh)


def _load_secrets() -> Secrets:
    missing = [name for name in REQUIRED_SECRETS if not os.environ.get(name)]
    if missing:
        raise ConfigError(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + ". Set them in .env (see .env.example). Never commit real values."
        )
    return Secrets(
        supabase_url=os.environ["SUPABASE_URL"],
        supabase_secret_key=os.environ["SUPABASE_SECRET_KEY"],
        anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
        openai_api_key=os.environ["OPENAI_API_KEY"],
        user_id=os.environ["USER_ID"],
        user_email=os.environ["USER_EMAIL"],
    )


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate config + secrets. Raises ConfigError on any problem.

    The ``MAX_PAPERS`` env var, if set, overrides ``[arxiv].max_papers`` for ad-hoc runs.
    """
    load_dotenv()
    raw = _load_toml(config_path)

    models_raw = _require(raw, "models", "root")
    embedding_raw = _require(raw, "embedding", "root")
    funnel_raw = _require(raw, "funnel", "root")
    arxiv_raw = _require(raw, "arxiv", "root")

    max_papers = int(os.environ.get("MAX_PAPERS") or _require(arxiv_raw, "max_papers", "arxiv"))
    if max_papers < 1:
        raise ConfigError(f"[arxiv].max_papers must be >= 1, got {max_papers}")

    models = ModelsConfig(
        relevance_judge=_require(models_raw, "relevance_judge", "models"),
        summarizer=_require(models_raw, "summarizer", "models"),
    )
    embedding = EmbeddingConfig(
        provider=_require(embedding_raw, "provider", "embedding"),
        model=_require(embedding_raw, "model", "embedding"),
        dimension=int(_require(embedding_raw, "dimension", "embedding")),
    )
    funnel = _build_funnel_config(funnel_raw)
    arxiv = ArxivConfig(
        categories=tuple(_require(arxiv_raw, "categories", "arxiv")),
        page_size=int(_require(arxiv_raw, "page_size", "arxiv")),
        request_delay_seconds=float(_require(arxiv_raw, "request_delay_seconds", "arxiv")),
        lookback_hours=int(_require(arxiv_raw, "lookback_hours", "arxiv")),
        max_papers=max_papers,
    )
    return Config(
        models=models,
        embedding=embedding,
        funnel=funnel,
        arxiv=arxiv,
        secrets=_load_secrets(),
    )


def _build_funnel_config(funnel_raw: dict) -> FunnelConfig:
    """Parse + bound-check the [funnel] section (the Phase 2 quality knobs)."""
    threshold = float(_require(funnel_raw, "relevance_threshold", "funnel"))
    if not 0 <= threshold <= 1:
        raise ConfigError(f"[funnel].relevance_threshold must be in [0, 1], got {threshold}")
    daily_cap = int(_require(funnel_raw, "daily_cap", "funnel"))
    if daily_cap < 1:
        raise ConfigError(f"[funnel].daily_cap must be >= 1, got {daily_cap}")
    stage1_top_k = int(_require(funnel_raw, "stage1_top_k", "funnel"))
    if stage1_top_k < 1:
        raise ConfigError(f"[funnel].stage1_top_k must be >= 1, got {stage1_top_k}")
    return FunnelConfig(
        relevance_threshold=threshold,
        daily_cap=daily_cap,
        stage1_top_k=stage1_top_k,
    )
