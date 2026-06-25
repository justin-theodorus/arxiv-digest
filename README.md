# arXiv Digest

A daily agent that fetches new arXiv papers (cs.LG / cs.CL / cs.AI), summarizes them, and
delivers a short digest. See `plan.md` for the phased build plan and `CLAUDE.md` for the
operational summary.

## Setup

```bash
uv sync
cp config.example.toml config.toml   # adjust knobs (models, [arxiv].max_papers, ...)
cp .env.example .env                 # fill in secrets (never commit)
```

Apply the database schema (`db/schema.sql`) to Supabase before the first run.

## Usage

```bash
uv run fetch              # Phase 0: pull today's papers into Supabase
uv run digest            # Phase 1: fetch -> summarize all -> format -> deliver (digest.md)
uv run digest --limit 3  # ad-hoc cap for testing (or set MAX_PAPERS=3)
```

## Tests

```bash
uv run pytest
```

## Phase 1 notes

This is the intentionally naive baseline: it summarizes **every** fetched paper (no
relevance filter — that's Phase 2) and logs a per-run cost number. The `[arxiv].max_papers`
cap (default 5) keeps test runs cheap; raise or remove it once the pipeline is proven.
Delivery currently prints to the console and writes `digest.md`; email/Slack drops in behind
the `Deliverer` protocol later.
