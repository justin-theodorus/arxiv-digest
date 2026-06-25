"""Per-paper LLM summarization via the Anthropic SDK.

Current implementation summarizes EVERY paper (no filter), the intentionally expensive baseline. The
summary is produced as a typed object using strict tool use (the function-calling lesson at
the call level), and token usage is returned so the pipeline can total per-run cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import anthropic

from .arxiv_fetch import Paper
from .config import Secrets
from .reliability import TransientError, network_retry

# Small, structured output → 1024 tokens is plenty.
MAX_SUMMARY_TOKENS = 1024

# Strict tool use guarantees the input validates exactly against this schema.
SUMMARY_TOOL = {
    "name": "emit_summary",
    "description": "Record a concise, structured summary of an arXiv paper for a daily "
    "research digest.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "tldr": {
                "type": "string",
                "description": "One-sentence, plain-language summary of what the paper does.",
            },
            "why_it_matters": {
                "type": "string",
                "description": "Why the work is interesting or significant, in 1-2 sentences.",
            },
            "key_points": {
                "type": "array",
                "items": {"type": "string"},
                "description": "2-4 concrete takeaways or contributions.",
            },
            "content": {
                "type": "object",
                "description": "A structured walkthrough of the paper. Keep each field "
                "to 1-2 sentences for now.",
                "properties": {
                    "background": {
                        "type": "string",
                        "description": "The problem/context the paper addresses.",
                    },
                    "methodology": {
                        "type": "string",
                        "description": "The approach or method used.",
                    },
                    "architecture": {
                        "type": "string",
                        "description": "The model/system architecture, if applicable. "
                        "Empty string if not applicable.",
                    },
                    "implementation": {
                        "type": "string",
                        "description": "Notable implementation details (data, training, setup).",
                    },
                    "results": {
                        "type": "string",
                        "description": "Key results or findings.",
                    },
                    "conclusion": {
                        "type": "string",
                        "description": "The paper's takeaway or conclusion.",
                    },
                },
                "required": [
                    "background",
                    "methodology",
                    "architecture",
                    "implementation",
                    "results",
                    "conclusion",
                ],
                "additionalProperties": False,
            },
        },
        "required": ["tldr", "why_it_matters", "key_points", "content"],
        "additionalProperties": False,
    },
}


@dataclass(frozen=True)
class Content:
    """A structured walkthrough of the paper. ``architecture`` may be empty when N/A."""

    background: str
    methodology: str
    architecture: str
    implementation: str
    results: str
    conclusion: str


@dataclass(frozen=True)
class Summary:
    tldr: str
    why_it_matters: str
    key_points: tuple[str, ...]
    content: Content


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class SummaryResult:
    summary: Summary
    usage: Usage


def make_anthropic_client(secrets: Secrets) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=secrets.anthropic_api_key)


def _build_prompt(paper: Paper) -> str:
    authors = ", ".join(paper.authors) if paper.authors else "Unknown"
    categories = ", ".join(paper.categories) if paper.categories else "n/a"
    return (
        f"Summarize this arXiv paper for a daily research digest.\n\n"
        f"Title: {paper.title}\n"
        f"Authors: {authors}\n"
        f"Categories: {categories}\n\n"
        f"Abstract:\n{paper.abstract}"
    )


def _extract_summary(response) -> Summary:
    for block in response.content:
        if block.type == "tool_use":
            data = block.input
            content = data["content"]
            return Summary(
                tldr=data["tldr"],
                why_it_matters=data["why_it_matters"],
                key_points=tuple(data["key_points"]),
                content=Content(
                    background=content["background"],
                    methodology=content["methodology"],
                    architecture=content["architecture"],
                    implementation=content["implementation"],
                    results=content["results"],
                    conclusion=content["conclusion"],
                ),
            )
    raise ValueError("Model response contained no tool_use block")


@network_retry
def summarize_paper(
    client: anthropic.Anthropic, model: str, paper: Paper
) -> SummaryResult:
    """Summarize one paper. Transient API failures are normalized for retry/backoff."""
    try:
        response = client.messages.create(
            model=model,
            max_tokens=MAX_SUMMARY_TOKENS,
            tools=[SUMMARY_TOOL],
            tool_choice={"type": "tool", "name": "emit_summary"},
            messages=[{"role": "user", "content": _build_prompt(paper)}],
        )
    except (
        anthropic.RateLimitError,
        anthropic.APIConnectionError,
        anthropic.InternalServerError,
    ) as exc:
        raise TransientError(f"Anthropic API transient failure: {type(exc).__name__}") from exc

    return SummaryResult(
        summary=_extract_summary(response),
        usage=Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        ),
    )
