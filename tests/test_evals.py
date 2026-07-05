"""Tests for the eval harness: set persistence, metrics, replay, and threshold sweep."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from arxiv_digest.eval_cache import EvalCache
from arxiv_digest.evals import (
    EvalExample,
    EvalSetError,
    append_examples,
    cached_author_context_fn,
    compute_metrics,
    load_eval_set,
    replay,
    replay_planner,
    sweep,
)


def _example(arxiv_id, label=True, source="hand", title="A Paper"):
    return EvalExample(
        arxiv_id=arxiv_id,
        title=title,
        abstract=f"Abstract of {arxiv_id}",
        authors=("Alice",),
        categories=("cs.LG",),
        published="2026-06-24T00:00:00+00:00",
        label=label,
        source=source,
    )


# --- persistence ------------------------------------------------------------------------------


def test_load_missing_file_returns_empty(tmp_path):
    assert load_eval_set(tmp_path / "eval_set.jsonl") == []


def test_append_and_load_roundtrip(tmp_path):
    path = tmp_path / "eval_set.jsonl"
    added, skipped = append_examples(path, [_example("1"), _example("2", label=False)])
    assert (added, skipped) == (2, 0)
    loaded = load_eval_set(path)
    assert [ex.arxiv_id for ex in loaded] == ["1", "2"]
    assert [ex.label for ex in loaded] == [True, False]


def test_append_skips_existing_hand_labels(tmp_path):
    path = tmp_path / "eval_set.jsonl"
    append_examples(path, [_example("1", label=True, source="hand")])
    added, skipped = append_examples(path, [_example("1", label=False, source="behavior")])
    assert (added, skipped) == (0, 1)
    assert load_eval_set(path)[0].label is True  # hand label untouched


def test_hand_label_replaces_behavior_label(tmp_path):
    path = tmp_path / "eval_set.jsonl"
    append_examples(path, [_example("1", label=True, source="behavior")])
    added, skipped = append_examples(path, [_example("1", label=False, source="hand")])
    assert (added, skipped) == (1, 0)
    kept = load_eval_set(path)[0]
    assert kept.source == "hand"
    assert kept.label is False


def test_unknown_source_raises(tmp_path):
    with pytest.raises(EvalSetError, match="source"):
        append_examples(tmp_path / "e.jsonl", [_example("1", source="vibes")])


def test_malformed_line_raises_with_line_number(tmp_path):
    path = tmp_path / "eval_set.jsonl"
    path.write_text('{"arxiv_id": "1"}\n', encoding="utf-8")  # missing required fields
    with pytest.raises(EvalSetError, match="line 1"):
        load_eval_set(path)


# --- metrics ----------------------------------------------------------------------------------


def test_precision_and_recall():
    examples = [_example("1"), _example("2"), _example("3", label=False)]
    metrics = compute_metrics(["1", "3"], examples, threshold=0.5, cap=10)
    assert metrics.shown == 2
    assert metrics.relevant_shown == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5  # 1 of 2 relevant papers shown


def test_empty_shown_has_undefined_precision():
    """An empty digest is not zero-precision — precision is simply undefined."""
    metrics = compute_metrics([], [_example("1")], threshold=0.9, cap=10)
    assert metrics.shown == 0
    assert metrics.precision is None
    assert metrics.recall == 0.0


def test_no_positive_labels_has_undefined_recall():
    metrics = compute_metrics(["1"], [_example("1", label=False)], threshold=0.5, cap=10)
    assert metrics.recall is None
    assert metrics.precision == 0.0


# --- replay -----------------------------------------------------------------------------------


class FakeOpenAI:
    """Deterministic embeddings: id-derived direction so similarities are stable."""

    def __init__(self, vectors_by_text):
        self._by_text = vectors_by_text
        self.calls = 0
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model, input):  # noqa: A002 — OpenAI's kwarg name
        self.calls += 1
        data = [SimpleNamespace(embedding=self._by_text[text]) for text in input]
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=7 * len(input)))


class FakeJudge:
    """Anthropic stand-in: emit_relevance score keyed by paper title in the prompt."""

    def __init__(self, scores_by_id):
        self._scores = scores_by_id
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls += 1
        prompt = kwargs["messages"][0]["content"]
        score = next(s for key, s in self._scores.items() if f"Abstract of {key}" in prompt)
        block = SimpleNamespace(type="tool_use", input={"score": score, "reason": "r"})
        return SimpleNamespace(
            content=[block], usage=SimpleNamespace(input_tokens=30, output_tokens=10)
        )


def _embed_texts_for(examples, interest_vec=(1.0, 0.0)):
    from arxiv_digest.embed import paper_embed_input

    vectors = {"interests": list(interest_vec)}
    # Give each paper a distinct, deterministic similarity to the interest vector.
    for index, example in enumerate(examples):
        angle = 0.1 * (index + 1)
        vectors[paper_embed_input(example.to_paper())] = [1.0, angle]
    return vectors


def test_replay_judges_topk_and_computes_metrics(tmp_path, config):
    examples = [_example("1"), _example("2", label=False), _example("3")]
    cache = EvalCache(tmp_path)
    openai_client = FakeOpenAI(_embed_texts_for(examples))
    judge = FakeJudge({"1": 0.9, "2": 0.8, "3": 0.2})

    result = replay(
        examples, "interests", config,
        anthropic_client=judge, openai_client=openai_client, cache=cache,
    )
    assert judge.calls == 3
    assert result.judge_cache_misses == 3
    # threshold 0.5: papers 1 (label True) and 2 (label False) shown, 3 dropped.
    assert sorted(result.shown_ids) == ["1", "2"]
    assert result.metrics.precision == 0.5
    assert result.metrics.recall == 0.5
    assert result.cost > 0


def test_replay_uses_cache_on_second_run(tmp_path, config):
    examples = [_example("1"), _example("2")]
    cache = EvalCache(tmp_path)
    openai_client = FakeOpenAI(_embed_texts_for(examples))
    judge = FakeJudge({"1": 0.9, "2": 0.8})

    first = replay(
        examples, "interests", config,
        anthropic_client=judge, openai_client=openai_client, cache=cache,
    )
    second = replay(
        examples, "interests", config,
        anthropic_client=judge, openai_client=openai_client, cache=cache,
    )
    assert judge.calls == 2  # no new judge calls on the second replay
    assert second.judge_cache_hits == 2
    assert second.cost == 0.0
    assert second.shown_ids == first.shown_ids


def test_replay_empty_set_raises(tmp_path, config):
    with pytest.raises(EvalSetError, match="empty"):
        replay(
            [], "interests", config,
            anthropic_client=object(), openai_client=object(), cache=EvalCache(tmp_path),
        )


# --- planner replay ---------------------------------------------------------------------------


class FakePlannerRouter:
    """Routes emit_plan (skip one paper) and emit_relevance (fixed high score)."""

    def __init__(self, skip_id):
        self._skip_id = skip_id
        self.plan_calls = 0
        self.judge_calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        tool = kwargs["tools"][0]["name"]
        usage = SimpleNamespace(input_tokens=100, output_tokens=20)
        if tool == "emit_plan":
            self.plan_calls += 1
            decisions = [{"arxiv_id": self._skip_id, "action": "skip", "reason": "off-topic"}]
            block = SimpleNamespace(type="tool_use", input={"decisions": decisions})
            return SimpleNamespace(content=[block], usage=usage)
        self.judge_calls += 1
        block = SimpleNamespace(type="tool_use", input={"score": 0.9, "reason": "r"})
        return SimpleNamespace(content=[block], usage=usage)


def test_replay_planner_skips_and_judges_with_cache(tmp_path, config):
    examples = [_example("1"), _example("2", label=False)]
    cache = EvalCache(tmp_path)
    openai_client = FakeOpenAI(_embed_texts_for(examples))
    client = FakePlannerRouter(skip_id="2")

    result, stats = replay_planner(
        examples, "interests", config,
        anthropic_client=client, openai_client=openai_client, cache=cache,
    )
    assert stats.skipped == 1
    assert stats.judged_direct == 1
    assert result.shown_ids == ["1"]
    assert result.metrics.precision == 1.0
    assert client.plan_calls == 1 and client.judge_calls == 1

    second, _ = replay_planner(
        examples, "interests", config,
        anthropic_client=client, openai_client=openai_client, cache=cache,
    )
    assert client.plan_calls == 1 and client.judge_calls == 1  # fully cached
    assert second.judge_cache_hits == 2  # plan + judge both served from cache
    assert second.cost == 0.0


def test_cached_author_context_fn_caches_per_month(tmp_path):
    calls = {"n": 0}

    class FakeArxiv:
        def results(self, _search):
            calls["n"] += 1
            return iter([SimpleNamespace(title="Old Paper")])

    cache = EvalCache(tmp_path)
    lookup = cached_author_context_fn(cache, FakeArxiv(), 5, "2026-07")
    assert lookup("Alice") == "- Old Paper"
    assert lookup("Alice") == "- Old Paper"
    assert calls["n"] == 1  # second call served from cache


# --- sweep ------------------------------------------------------------------------------------


def test_sweep_is_monotone_in_shown_count(tmp_path, config):
    examples = [_example("1"), _example("2", label=False), _example("3")]
    cache = EvalCache(tmp_path)
    openai_client = FakeOpenAI(_embed_texts_for(examples))
    judge = FakeJudge({"1": 0.9, "2": 0.6, "3": 0.3})
    result = replay(
        examples, "interests", config,
        anthropic_client=judge, openai_client=openai_client, cache=cache,
    )

    metrics = sweep(result.judged, examples, [0.2, 0.5, 0.7, 0.95], config.funnel)
    shown_counts = [m.shown for m in metrics]
    assert shown_counts == sorted(shown_counts, reverse=True)  # higher bar → fewer shown
    assert metrics[0].shown == 3
    assert metrics[-1].shown == 0
    assert metrics[-1].precision is None
