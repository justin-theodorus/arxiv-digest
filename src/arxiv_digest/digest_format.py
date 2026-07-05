"""
Render papers + their summaries into a Markdown digest.

Pure functions (no I/O) so the formatting is trivially unit-testable, including the
empty-digest case, which is a valid, expected output, never something to pad.
"""

from __future__ import annotations

from dataclasses import dataclass

from .arxiv_fetch import Paper
from .summarize import Summary

ARXIV_ABS_URL = "https://arxiv.org/abs/"


@dataclass(frozen=True)
class DigestItem:
    paper: Paper
    summary: Summary


def _render_content(content) -> str:
    """Render the structured walkthrough. Architecture is skipped when not applicable."""
    fields = [
        ("Background", content.background),
        ("Methodology", content.methodology),
        ("Architecture", content.architecture),
        ("Implementation", content.implementation),
        ("Results", content.results),
        ("Conclusion", content.conclusion),
    ]
    lines = [f"- **{label}:** {value}" for label, value in fields if value.strip()]
    return "**Content:**\n" + "\n".join(lines)


def _render_item(index: int, item: DigestItem) -> str:
    paper = item.paper
    summary = item.summary
    authors = ", ".join(paper.authors) if paper.authors else "Unknown"
    categories = ", ".join(paper.categories) if paper.categories else "n/a"
    key_points = "\n".join(f"- {point}" for point in summary.key_points)
    return (
        f"## {index}. {paper.title}\n\n"
        f"**Authors:** {authors}\n\n"
        f"**Categories:** {categories}\n\n"
        f"**Link:** {ARXIV_ABS_URL}{paper.arxiv_id}\n\n"
        f"**TL;DR:** {summary.tldr}\n\n"
        f"**Why it matters:** {summary.why_it_matters}\n\n"
        f"{key_points}\n\n"
        f"{_render_content(summary.content)}\n"
    )


def items_to_json(items: list[DigestItem]) -> list[dict]:
    """The structured form stored in digests.items_json — what the web page renders,
    with per-paper ids so the open/star/dismiss buttons can write feedback rows."""
    return [
        {
            "arxiv_id": item.paper.arxiv_id,
            "title": item.paper.title,
            "authors": list(item.paper.authors),
            "categories": list(item.paper.categories),
            "link": f"{ARXIV_ABS_URL}{item.paper.arxiv_id}",
            "tldr": item.summary.tldr,
            "why_it_matters": item.summary.why_it_matters,
            "key_points": list(item.summary.key_points),
        }
        for item in items
    ]


def render_digest(date_label: str, items: list[DigestItem], skipped: int = 0) -> str:
    """Render the full digest. With no items, emits a clean 'nothing today' digest."""
    header = f"# arXiv Digest — {date_label}\n"
    if not items:
        return f"{header}\n_No papers today._\n"

    counts = f"_{len(items)} paper(s) summarized · {skipped} skipped_\n"
    body = "\n---\n\n".join(_render_item(i, item) for i, item in enumerate(items, start=1))
    return f"{header}\n{counts}\n{body}"
