"""Tests for the structured LLM summarizer (Anthropic client faked)."""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import httpx
import pytest

from arxiv_digest.reliability import MAX_ATTEMPTS, TransientError
from arxiv_digest.summarize import summarize_paper


def _tool_use_response():
    block = SimpleNamespace(
        type="tool_use",
        input={
            "tldr": "It does X.",
            "why_it_matters": "Because Y.",
            "key_points": ["a", "b"],
            "content": {
                "background": "ctx",
                "methodology": "method",
                "architecture": "",
                "implementation": "impl",
                "results": "res",
                "conclusion": "concl",
            },
        },
    )
    usage = SimpleNamespace(input_tokens=120, output_tokens=40)
    return SimpleNamespace(content=[block], usage=usage)


class FakeAnthropic:
    def __init__(self, response=None, exc=None):
        self._response = response
        self._exc = exc
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **_kwargs):
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return self._response


def test_summarize_paper_returns_structured_summary_and_usage(paper):
    client = FakeAnthropic(response=_tool_use_response())
    result = summarize_paper(client, "claude-sonnet-4-6", paper)
    assert result.summary.tldr == "It does X."
    assert result.summary.key_points == ("a", "b")
    assert result.summary.content.background == "ctx"
    assert result.summary.content.conclusion == "concl"
    assert result.usage.input_tokens == 120
    assert result.usage.output_tokens == 40
    assert client.calls == 1


def test_summarize_paper_raises_when_no_tool_use(paper):
    response = SimpleNamespace(content=[SimpleNamespace(type="text", text="hi")],
                              usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    client = FakeAnthropic(response=response)
    with pytest.raises(ValueError, match="no tool_use block"):
        summarize_paper(client, "claude-sonnet-4-6", paper)


def test_summarize_paper_retries_transient_api_errors(paper):
    exc = anthropic.APIConnectionError(message="conn", request=httpx.Request("POST", "https://x"))
    client = FakeAnthropic(exc=exc)
    with pytest.raises(TransientError):
        summarize_paper(client, "claude-sonnet-4-6", paper)
    assert client.calls == MAX_ATTEMPTS
