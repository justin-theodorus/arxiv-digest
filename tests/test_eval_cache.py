"""Tests for the file-backed eval cache: hit/miss, key separation, corruption tolerance."""

from __future__ import annotations

from arxiv_digest.eval_cache import EvalCache, embedding_key, judge_key


def test_miss_then_hit_roundtrip(tmp_path):
    cache = EvalCache(tmp_path)
    key = embedding_key("model-a", "some text")
    assert cache.get("embed", key) is None
    cache.put("embed", key, [0.1, 0.2])
    assert cache.get("embed", key) == [0.1, 0.2]


def test_embedding_key_varies_by_model_and_text():
    assert embedding_key("m1", "t") != embedding_key("m2", "t")
    assert embedding_key("m1", "t1") != embedding_key("m1", "t2")


def test_judge_key_varies_by_prompt_version():
    """Bumping PROMPT_VERSION must invalidate every cached judge score."""
    k1 = judge_key("m", "interests", 1, "2606.00001")
    k2 = judge_key("m", "interests", 2, "2606.00001")
    assert k1 != k2


def test_judge_key_varies_by_interest_text():
    assert judge_key("m", "agents", 1, "x") != judge_key("m", "biology", 1, "x")


def test_corrupt_entry_is_a_miss(tmp_path):
    cache = EvalCache(tmp_path)
    key = judge_key("m", "i", 1, "x")
    cache.put("judge", key, {"score": 0.5})
    (tmp_path / "judge" / f"{key}.json").write_text("{not json", encoding="utf-8")
    assert cache.get("judge", key) is None
