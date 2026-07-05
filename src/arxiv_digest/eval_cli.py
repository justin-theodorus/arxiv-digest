"""
`uv run evals ...` — the Phase-4 eval harness CLI.

Subcommands:
  label   interactively hand-label recent papers into the frozen eval set
  merge   fold behavioral feedback (opened/starred/dismissed) into the set; hand labels win
  run     one offline replay of the production ranker over the set, with per-paper detail
  sweep   precision/recall per candidate threshold — the eval-backed tuning knob
  report  ONLINE precision from the live DB (shown = seen ledger, engaged = feedback)

Named `evals` (not `eval`) to avoid the shell builtin.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, Config, load_config
from .db import make_client
from .embed import make_openai_client
from .eval_cache import EvalCache
from .evals import (
    EvalExample,
    EvalMetrics,
    append_examples,
    cached_author_context_fn,
    load_eval_set,
    replay,
    replay_planner,
    sweep,
)
from .interests import get_interest_profile
from .memory import get_feedback
from .pipeline import build_preference_profile
from .reliability import alert, logger, setup_logging
from .summarize import make_anthropic_client

ABSTRACT_PREVIEW_CHARS = 400

# Behavioral label mapping: engagement (starred/opened) is a yes, dismissal a no.
_ACTION_TO_LABEL = {"starred": True, "opened": True, "dismissed": False}


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    setup_logging()
    try:
        config = load_config(args.config)
        args.func(args, config)
    except Exception as exc:
        alert(f"evals {getattr(args, 'command', '?')} failed: {exc}")
        sys.exit(1)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals", description="arXiv digest eval harness")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.toml."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    label = sub.add_parser("label", help="Interactively hand-label recent papers.")
    label.add_argument("--recent", type=int, default=40, help="Recent papers to offer.")
    label.set_defaults(func=_cmd_label)

    merge = sub.add_parser("merge", help="Fold behavioral feedback into the eval set.")
    merge.set_defaults(func=_cmd_merge)

    run = sub.add_parser("run", help="One offline replay over the eval set.")
    _add_replay_args(run)
    run.set_defaults(func=_cmd_run)

    sweep_cmd = sub.add_parser("sweep", help="Metrics per candidate threshold.")
    _add_replay_args(sweep_cmd)
    sweep_cmd.add_argument("--min", type=float, default=0.3, dest="sweep_min")
    sweep_cmd.add_argument("--max", type=float, default=0.9, dest="sweep_max")
    sweep_cmd.add_argument("--step", type=float, default=0.05, dest="sweep_step")
    sweep_cmd.set_defaults(func=_cmd_sweep)

    compare = sub.add_parser(
        "compare", help="Fixed funnel vs Phase-5 planner, side by side (the go/no-go table)."
    )
    _add_replay_args(compare)
    compare.set_defaults(func=_cmd_compare)

    report = sub.add_parser("report", help="Online precision from the live DB.")
    report.add_argument("--days", type=int, default=28, help="Trailing window in days.")
    report.set_defaults(func=_cmd_report)
    return parser


def _add_replay_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-preference", action="store_true",
        help="Replay the Phase-2 baseline (no preference memory adjustment).",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override the threshold.")
    parser.add_argument("--top-k", type=int, default=None, help="Override stage1_top_k.")
    parser.add_argument("--cap", type=int, default=None, help="Override the daily cap.")
    parser.add_argument(
        "--planner", action="store_true",
        help="Replay the Phase-5 planner path instead of the fixed funnel (run only).",
    )


# --- label ------------------------------------------------------------------------------------


def _cmd_label(args, config: Config) -> None:
    supabase = make_client(config.secrets)
    already = {ex.arxiv_id for ex in load_eval_set(config.evals.set_path)}
    candidates = _recent_papers(supabase, limit=args.recent, exclude=already)
    if not candidates:
        print("No unlabeled recent papers found — run `uv run fetch` first.")
        return

    labeled: list[EvalExample] = []
    print(f"{len(candidates)} paper(s) to label. y = want in digest, n = not, s = skip, q = quit")
    for row in candidates:
        answer = _prompt_label(row)
        if answer == "q":
            break
        if answer == "s":
            continue
        labeled.append(_example_from_row(row, label=answer == "y", source="hand"))

    added, skipped = append_examples(config.evals.set_path, labeled)
    print(f"Saved {added} label(s) to {config.evals.set_path} ({skipped} skipped).")


def _prompt_label(row: dict) -> str:
    print(f"\n[{row['arxiv_id']}] {row['title']}")
    print(f"  {', '.join(row.get('authors') or [])} — {', '.join(row.get('categories') or [])}")
    abstract = row.get("abstract") or ""
    ellipsis = "…" if len(abstract) > ABSTRACT_PREVIEW_CHARS else ""
    print(f"  {abstract[:ABSTRACT_PREVIEW_CHARS]}{ellipsis}")
    while True:
        answer = input("Include in digest? [y/n/s/q] ").strip().lower()
        if answer in ("y", "n", "s", "q"):
            return answer


def _recent_papers(supabase, *, limit: int, exclude: set[str]) -> list[dict]:
    response = (
        supabase.table("papers")
        .select("arxiv_id, title, abstract, authors, categories, published")
        .order("fetched_at", desc=True)
        .limit(limit + len(exclude))
        .execute()
    )
    rows = [row for row in (response.data or []) if row["arxiv_id"] not in exclude]
    return rows[:limit]


def _example_from_row(row: dict, *, label: bool, source: str) -> EvalExample:
    return EvalExample(
        arxiv_id=row["arxiv_id"],
        title=row.get("title") or "",
        abstract=row.get("abstract") or "",
        authors=tuple(row.get("authors") or ()),
        categories=tuple(row.get("categories") or ()),
        published=row.get("published"),
        label=label,
        source=source,
        labeled_at=datetime.now(tz=UTC).isoformat(),
    )


# --- merge ------------------------------------------------------------------------------------


def _cmd_merge(args, config: Config) -> None:
    supabase = make_client(config.secrets)
    feedback = get_feedback(supabase, config.secrets.user_id)
    if not feedback:
        print("No feedback recorded yet — nothing to merge.")
        return

    # Latest action per paper wins (a star after a dismiss means engaged).
    latest: dict[str, str] = {}
    for record in feedback:
        latest[record.arxiv_id] = record.action

    rows = _papers_by_ids(supabase, list(latest))
    examples = [
        _example_from_row(rows[arxiv_id], label=_ACTION_TO_LABEL[action], source="behavior")
        for arxiv_id, action in latest.items()
        if arxiv_id in rows and action in _ACTION_TO_LABEL
    ]
    added, skipped = append_examples(config.evals.set_path, examples)
    print(
        f"Merged {added} behavioral label(s) into {config.evals.set_path} "
        f"({skipped} already labeled — hand labels win). Review + commit the diff."
    )


def _papers_by_ids(supabase, arxiv_ids: list[str]) -> dict[str, dict]:
    if not arxiv_ids:
        return {}
    response = (
        supabase.table("papers")
        .select("arxiv_id, title, abstract, authors, categories, published")
        .in_("arxiv_id", arxiv_ids)
        .execute()
    )
    return {row["arxiv_id"]: row for row in (response.data or [])}


# --- run / sweep ------------------------------------------------------------------------------


def _cmd_run(args, config: Config) -> None:
    if args.planner:
        result, examples, stats = _replay_planner_path(args, config)
        print(
            f"planner: planned={stats.planned} direct={stats.judged_direct} "
            f"enriched={stats.enriched} skipped={stats.skipped} "
            f"downgraded={stats.downgraded} dropped={stats.dropped}"
        )
    else:
        result, examples = _replay(args, config)
    labels = {ex.arxiv_id: ex.label for ex in examples}
    shown = set(result.shown_ids)

    print(f"\n{'id':<14} {'sim':>5} {'score':>5}  {'shown':<5} {'label':<5}")
    for jp in sorted(result.judged, key=lambda j: j.score, reverse=True):
        arxiv_id = jp.paper.arxiv_id
        label = labels.get(arxiv_id)
        print(
            f"{arxiv_id:<14} {jp.similarity:>5.2f} {jp.score:>5.2f}  "
            f"{'yes' if arxiv_id in shown else '—':<5} "
            f"{('y' if label else 'n') if label is not None else '?':<5}"
        )
    _print_metrics_row(result.metrics, header=True)
    print(
        f"\nreplay cost=${result.cost:.4f} "
        f"(judge cache: {result.judge_cache_hits} hit / {result.judge_cache_misses} miss)"
    )


def _cmd_sweep(args, config: Config) -> None:
    result, examples = _replay(args, config)
    thresholds = _frange(args.sweep_min, args.sweep_max, args.sweep_step)
    funnel_cfg = _funnel_overrides(args, config)
    print(f"\n{'threshold':>9} {'shown':>5} {'precision':>9} {'recall':>7}")
    for metrics in sweep(result.judged, examples, thresholds, funnel_cfg):
        _print_metrics_row(metrics)
    print(
        f"\nreplay cost=${result.cost:.4f} — sweep itself is free (cached judge scores). "
        "Set [funnel].relevance_threshold from this table."
    )


def _replay(args, config: Config):
    examples, interest_text, profile = _replay_inputs(args, config)
    result = replay(
        examples,
        interest_text,
        config,
        anthropic_client=make_anthropic_client(config.secrets),
        openai_client=make_openai_client(config.secrets),
        cache=EvalCache(config.evals.cache_dir),
        preference_profile=profile,
        funnel_cfg=_funnel_overrides(args, config),
    )
    return result, examples


def _replay_planner_path(args, config: Config):
    import arxiv

    examples, interest_text, profile = _replay_inputs(args, config)
    cache = EvalCache(config.evals.cache_dir)
    arxiv_client = arxiv.Client(
        page_size=config.arxiv.page_size,
        delay_seconds=config.arxiv.request_delay_seconds,
    )
    month = datetime.now(tz=UTC).strftime("%Y-%m")
    result, stats = replay_planner(
        examples,
        interest_text,
        config,
        anthropic_client=make_anthropic_client(config.secrets),
        openai_client=make_openai_client(config.secrets),
        cache=cache,
        author_context_fn=cached_author_context_fn(
            cache, arxiv_client, config.planner.author_recent_count, month
        ),
        preference_profile=profile,
        funnel_cfg=_funnel_overrides(args, config),
    )
    return result, examples, stats


def _replay_inputs(args, config: Config):
    examples = load_eval_set(config.evals.set_path)
    interest_text = _frozen_interest_text(config)
    profile = None
    if not args.no_preference and config.preference.enabled:
        profile = build_preference_profile(make_client(config.secrets), config)
    return examples, interest_text, profile


def _cmd_compare(args, config: Config) -> None:
    """The Phase-5 go/no-go: same frozen set, fixed funnel vs planner, side by side."""
    fixed, examples = _replay(args, config)
    planner, _, stats = _replay_planner_path(args, config)

    def _fmt(value):
        return f"{value:.2f}" if value is not None else "—"

    print(f"\n{'':<12} {'shown':>5} {'precision':>9} {'recall':>7} {'cost':>9}")
    print(
        f"{'fixed':<12} {fixed.metrics.shown:>5} {_fmt(fixed.metrics.precision):>9} "
        f"{_fmt(fixed.metrics.recall):>7} {f'${fixed.cost:.4f}':>9}"
    )
    print(
        f"{'planner':<12} {planner.metrics.shown:>5} {_fmt(planner.metrics.precision):>9} "
        f"{_fmt(planner.metrics.recall):>7} {f'${planner.cost:.4f}':>9}"
    )
    print(
        f"\nplanner actions: direct={stats.judged_direct} enriched={stats.enriched} "
        f"skipped={stats.skipped} downgraded={stats.downgraded} dropped={stats.dropped} "
        f"stage2_spend=${stats.spent:.4f} (ceiling=${config.planner.cost_ceiling_usd:.2f})"
    )
    print(
        "Flip [planner].enabled = true only if planner precision ≥ fixed at comparable cost.\n"
        "If it does not win, leaving it disabled is the correct, documented outcome."
    )


def _funnel_overrides(args, config: Config):
    funnel_cfg = config.funnel
    if args.threshold is not None:
        funnel_cfg = replace(funnel_cfg, relevance_threshold=args.threshold)
    if args.cap is not None:
        funnel_cfg = replace(funnel_cfg, daily_cap=args.cap)
    if args.top_k is not None:
        funnel_cfg = replace(funnel_cfg, stage1_top_k=args.top_k)
    return funnel_cfg


def _frozen_interest_text(config: Config) -> str:
    """The eval set replays against a FROZEN interest statement so results don't drift when
    the live profile is edited. First use snapshots the live profile into the file."""
    path = config.evals.interest_path
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    profile = get_interest_profile(make_client(config.secrets), config.secrets.user_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.text + "\n", encoding="utf-8")
    logger.info("Froze live interest profile into %s — commit it with the eval set.", path)
    return profile.text


def _print_metrics_row(metrics: EvalMetrics, *, header: bool = False) -> None:
    if header:
        print(f"\n{'threshold':>9} {'shown':>5} {'precision':>9} {'recall':>7}")
    precision = f"{metrics.precision:.2f}" if metrics.precision is not None else "—"
    recall = f"{metrics.recall:.2f}" if metrics.recall is not None else "—"
    print(f"{metrics.threshold:>9.2f} {metrics.shown:>5} {precision:>9} {recall:>7}")


def _frange(start: float, stop: float, step: float) -> list[float]:
    values = []
    current = start
    while current <= stop + 1e-9:
        values.append(round(current, 4))
        current += step
    return values


# --- report -----------------------------------------------------------------------------------


def _cmd_report(args, config: Config) -> None:
    """Online behavioral precision: of the papers actually shown (seen ledger) in the window,
    what fraction got positive engagement (opened/starred)?"""
    supabase = make_client(config.secrets)
    cutoff = (datetime.now(tz=UTC) - timedelta(days=args.days)).isoformat()
    seen_response = (
        supabase.table("seen")
        .select("arxiv_id, first_shown_at")
        .eq("user_id", config.secrets.user_id)
        .gte("first_shown_at", cutoff)
        .execute()
    )
    shown_ids = [row["arxiv_id"] for row in (seen_response.data or [])]
    if not shown_ids:
        print(f"Nothing shown in the last {args.days} day(s).")
        return

    feedback = get_feedback(supabase, config.secrets.user_id)
    engaged = {r.arxiv_id for r in feedback if r.action in ("opened", "starred")}
    dismissed = {r.arxiv_id for r in feedback if r.action == "dismissed"} - engaged
    engaged_shown = sum(1 for arxiv_id in shown_ids if arxiv_id in engaged)

    print(f"Last {args.days} day(s): shown={len(shown_ids)} engaged={engaged_shown} "
          f"dismissed={sum(1 for i in shown_ids if i in dismissed)}")
    print(f"Online precision (engaged/shown): {engaged_shown / len(shown_ids):.2f}")
