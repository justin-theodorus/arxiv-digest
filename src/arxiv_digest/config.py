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
class PreferenceConfig:
    """Phase-3 preference memory: how feedback reshapes the Stage-2 relevance score.

    ``enabled = false`` makes the adjustment a no-op (the Phase-2 baseline), which is the
    clean A/B switch the Phase-4 eval harness will flip.
    """

    enabled: bool          # master switch for the preference adjustment
    w_star: float          # action weights folded into the preference profile
    w_open: float
    w_dismiss: float
    w_author: float        # component weights folded into the score adjustment
    w_keyword: float
    max_adjustment: float  # clamp on the total per-paper boost/penalty


@dataclass(frozen=True)
class PlannerConfig:
    """Phase-5 dynamic planning at the filter stage. ``enabled = false`` (the default) keeps
    the fixed Phase-2 funnel — the A/B baseline the Phase-4 evals compare against. Flip it
    only after `uv run evals compare` shows the planner wins."""

    enabled: bool
    model: str                 # the batch-planning model (cheap tier)
    cost_ceiling_usd: float    # hard cap on stage-2 spend (plan + judges + enrichment)
    max_author_lookups: int    # cap on author-context fetches regardless of budget
    author_recent_count: int   # recent papers pulled per author lookup


@dataclass(frozen=True)
class ArxivConfig:
    categories: tuple[str, ...]
    page_size: int
    request_delay_seconds: float
    lookback_hours: int
    max_papers: int


@dataclass(frozen=True)
class EvalConfig:
    """Phase-4 eval harness paths. The eval set is a frozen, git-versioned JSONL file; the
    cache holds embeddings/judge scores so offline replays are fast and near-free."""

    set_path: Path
    interest_path: Path
    cache_dir: Path


@dataclass(frozen=True)
class DeliveryConfig:
    """How the digest leaves the pipeline. ``email`` needs RESEND_API_KEY; without it the
    factory falls back to console/file so local runs never require delivery secrets."""

    method: str          # "email" or "console"
    from_address: str    # Resend sender, e.g. 'arXiv Digest <onboarding@resend.dev>'


@dataclass(frozen=True)
class Secrets:
    """Sensitive values. Never log or stringify these in errors."""

    supabase_url: str
    supabase_secret_key: str
    anthropic_api_key: str
    openai_api_key: str
    user_id: str
    user_email: str
    resend_api_key: str | None = None  # optional: absent -> console delivery, log-only alerts


@dataclass(frozen=True)
class Config:
    models: ModelsConfig
    embedding: EmbeddingConfig
    funnel: FunnelConfig
    preference: PreferenceConfig
    planner: PlannerConfig
    arxiv: ArxivConfig
    delivery: DeliveryConfig
    evals: EvalConfig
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
        resend_api_key=os.environ.get("RESEND_API_KEY") or None,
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
    preference = _build_preference_config(raw.get("preference", {}))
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
        preference=preference,
        planner=_build_planner_config(raw.get("planner", {})),
        arxiv=arxiv,
        delivery=_build_delivery_config(raw.get("delivery", {})),
        evals=_build_eval_config(raw.get("eval", {})),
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


# [planner] is optional and DISABLED by default — absent section = the fixed Phase-2 funnel.
_PLANNER_DEFAULTS = {
    "enabled": False,
    "model": "claude-haiku-4-5",
    "cost_ceiling_usd": 0.25,
    "max_author_lookups": 5,
    "author_recent_count": 5,
}


def _build_planner_config(planner_raw: dict) -> PlannerConfig:
    merged = {**_PLANNER_DEFAULTS, **planner_raw}
    ceiling = float(merged["cost_ceiling_usd"])
    if ceiling <= 0:
        raise ConfigError(f"[planner].cost_ceiling_usd must be > 0, got {ceiling}")
    max_lookups = int(merged["max_author_lookups"])
    if max_lookups < 0:
        raise ConfigError(f"[planner].max_author_lookups must be >= 0, got {max_lookups}")
    recent_count = int(merged["author_recent_count"])
    if recent_count < 1:
        raise ConfigError(f"[planner].author_recent_count must be >= 1, got {recent_count}")
    return PlannerConfig(
        enabled=bool(merged["enabled"]),
        model=str(merged["model"]),
        cost_ceiling_usd=ceiling,
        max_author_lookups=max_lookups,
        author_recent_count=recent_count,
    )


# [eval] is optional: defaults cover the in-repo layout (eval/ committed, .eval_cache/ ignored).
_EVAL_DEFAULTS = {
    "set_path": "eval/eval_set.jsonl",
    "interest_path": "eval/interest.txt",
    "cache_dir": ".eval_cache",
}


def _build_eval_config(eval_raw: dict) -> EvalConfig:
    merged = {**_EVAL_DEFAULTS, **eval_raw}
    return EvalConfig(
        set_path=Path(str(merged["set_path"])),
        interest_path=Path(str(merged["interest_path"])),
        cache_dir=Path(str(merged["cache_dir"])),
    )


# [delivery] is optional: absent section defaults to email, which itself degrades to console
# when RESEND_API_KEY is not set — so adding the key is the only step to go live.
DELIVERY_METHODS = ("email", "console")

_DELIVERY_DEFAULTS = {
    "method": "email",
    "from_address": "arXiv Digest <onboarding@resend.dev>",
}


def _build_delivery_config(delivery_raw: dict) -> DeliveryConfig:
    merged = {**_DELIVERY_DEFAULTS, **delivery_raw}
    method = str(merged["method"])
    if method not in DELIVERY_METHODS:
        raise ConfigError(
            f"[delivery].method must be one of {DELIVERY_METHODS}, got '{method}'"
        )
    return DeliveryConfig(method=method, from_address=str(merged["from_address"]))


# [preference] is additive (Phase 3) and optional: an absent section keeps the defaults below,
# so a Phase-2 config keeps working unchanged.
_PREFERENCE_DEFAULTS = {
    "enabled": True,
    "w_star": 1.0,
    "w_open": 0.3,
    "w_dismiss": 1.0,
    "w_author": 0.15,
    "w_keyword": 0.10,
    "max_adjustment": 0.30,
}

_PREFERENCE_WEIGHTS = ("w_star", "w_open", "w_dismiss", "w_author", "w_keyword")


def _build_preference_config(preference_raw: dict) -> PreferenceConfig:
    """Parse + bound-check the optional [preference] section (the Phase 3 memory knobs)."""
    merged = {**_PREFERENCE_DEFAULTS, **preference_raw}
    weights = {key: float(merged[key]) for key in _PREFERENCE_WEIGHTS}
    for key, value in weights.items():
        if value < 0:
            raise ConfigError(f"[preference].{key} must be >= 0, got {value}")
    max_adjustment = float(merged["max_adjustment"])
    if not 0 <= max_adjustment <= 1:
        raise ConfigError(f"[preference].max_adjustment must be in [0, 1], got {max_adjustment}")
    return PreferenceConfig(
        enabled=bool(merged["enabled"]),
        max_adjustment=max_adjustment,
        **weights,
    )
