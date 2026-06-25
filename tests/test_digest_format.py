"""Tests for the pure Markdown digest renderer."""

from __future__ import annotations

from arxiv_digest.digest_format import DigestItem, render_digest
from arxiv_digest.summarize import Content, Summary


def _content(architecture: str = "A transformer.") -> Content:
    return Content(
        background="Some context.",
        methodology="A method.",
        architecture=architecture,
        implementation="Trained on data.",
        results="It works.",
        conclusion="Done.",
    )


def _summary(architecture: str = "A transformer.") -> Summary:
    return Summary(
        tldr="A short summary.",
        why_it_matters="It matters because reasons.",
        key_points=("Point one", "Point two"),
        content=_content(architecture),
    )


def test_empty_digest_is_clean_not_padded():
    out = render_digest("2026-06-25", [])
    assert "No papers today" in out
    assert "##" not in out


def test_digest_renders_item_fields(paper):
    out = render_digest("2026-06-25", [DigestItem(paper=paper, summary=_summary())], skipped=1)
    assert "# arXiv Digest — 2026-06-25" in out
    assert "1 paper(s) summarized · 1 skipped" in out
    assert "Learning Action Priors" in out
    assert "https://arxiv.org/abs/2606.26095" in out
    assert "**TL;DR:** A short summary." in out
    assert "- Point one" in out
    assert "**Content:**" in out
    assert "- **Background:** Some context." in out
    assert "- **Architecture:** A transformer." in out
    assert "- **Conclusion:** Done." in out


def test_content_skips_architecture_when_empty(paper):
    item = DigestItem(paper=paper, summary=_summary(architecture=""))
    out = render_digest("2026-06-25", [item])
    assert "**Architecture:**" not in out
    assert "- **Methodology:** A method." in out


def test_digest_numbers_multiple_items(paper):
    items = [DigestItem(paper=paper, summary=_summary()) for _ in range(3)]
    out = render_digest("2026-06-25", items)
    assert "## 1." in out and "## 2." in out and "## 3." in out
    assert out.count("---") == 2  # separators between three items
