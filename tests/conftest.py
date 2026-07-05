"""Shared test fixtures and lightweight fakes for external services."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from arxiv_digest.arxiv_fetch import Paper
from arxiv_digest.config import (
    ArxivConfig,
    Config,
    DeliveryConfig,
    EmbeddingConfig,
    EvalConfig,
    FunnelConfig,
    ModelsConfig,
    PlannerConfig,
    PreferenceConfig,
    Secrets,
)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Make tenacity retries instant so retry/backoff tests don't actually sleep."""
    import tenacity.nap

    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda _seconds: None)


@pytest.fixture
def config() -> Config:
    return Config(
        models=ModelsConfig(relevance_judge="claude-haiku-4-5", summarizer="claude-sonnet-4-6"),
        embedding=EmbeddingConfig(
            provider="openai", model="text-embedding-3-small", dimension=1536
        ),
        funnel=FunnelConfig(relevance_threshold=0.5, daily_cap=10, stage1_top_k=30),
        preference=PreferenceConfig(
            enabled=True,
            w_star=1.0,
            w_open=0.3,
            w_dismiss=1.0,
            w_author=0.15,
            w_keyword=0.10,
            max_adjustment=0.30,
        ),
        planner=PlannerConfig(
            enabled=False,
            model="claude-haiku-4-5",
            cost_ceiling_usd=0.25,
            max_author_lookups=5,
            author_recent_count=5,
        ),
        arxiv=ArxivConfig(
            categories=("cs.LG", "cs.CL", "cs.AI"),
            page_size=100,
            request_delay_seconds=0,
            lookback_hours=48,
            max_papers=5,
        ),
        delivery=DeliveryConfig(
            method="console",
            from_address="arXiv Digest <onboarding@resend.dev>",
        ),
        evals=EvalConfig(
            set_path=Path("eval/eval_set.jsonl"),
            interest_path=Path("eval/interest.txt"),
            cache_dir=Path(".eval_cache"),
        ),
        secrets=Secrets(
            supabase_url="https://example.supabase.co",
            supabase_secret_key="sb_secret_test",
            anthropic_api_key="sk-ant-test",
            openai_api_key="sk-openai-test",
            user_id="11111111-1111-1111-1111-111111111111",
            user_email="test@example.com",
        ),
    )


@pytest.fixture
def paper() -> Paper:
    return Paper(
        arxiv_id="2606.26095",
        title="Learning Action Priors",
        abstract="We study action priors.",
        authors=("Dong Jing", "Tianqi Zhang"),
        primary_category="cs.RO",
        categories=("cs.RO", "cs.AI"),
        published=datetime(2026, 6, 24, tzinfo=UTC),
        updated=datetime(2026, 6, 24, tzinfo=UTC),
    )


def make_result(
    *,
    entry_id: str = "http://arxiv.org/abs/2606.26095v1",
    title: str = "A   Title\nwith  spaces",
    summary: str = "An  abstract.",
    author_names: tuple[str, ...] = ("Alice", "Bob"),
    primary_category: str = "cs.LG",
    categories: tuple[str, ...] = ("cs.LG", "cs.AI"),
    published: datetime | None = None,
    comment: str | None = None,
    journal_ref: str | None = None,
) -> SimpleNamespace:
    """Build a stand-in for an arxiv.Result with the attributes our mapper reads."""
    published = published or datetime.now(tz=UTC)
    return SimpleNamespace(
        entry_id=entry_id,
        title=title,
        summary=summary,
        authors=[SimpleNamespace(name=n) for n in author_names],
        primary_category=primary_category,
        categories=list(categories),
        published=published,
        updated=published,
        comment=comment,
        journal_ref=journal_ref,
    )


class FakeArxivClient:
    """Returns a fixed result list from .results(), ignoring the search."""

    def __init__(self, results: list[SimpleNamespace]) -> None:
        self._results = results

    def results(self, _search):
        return iter(self._results)


def now_minus(hours: float) -> datetime:
    return datetime.now(tz=UTC) - timedelta(hours=hours)
