# arXiv Digest

A daily agent that fetches new arXiv papers (cs.LG / cs.CL / cs.AI), filters them against
your natural-language interests through a two-stage cost funnel, learns from your engagement
over time, and emails a short ranked digest. All six phases of `plan.md` are implemented;
`CLAUDE.md` is the operational summary.

## Setup

```bash
uv sync
cp config.example.toml config.toml   # adjust knobs (models, funnel thresholds, planner, ...)
cp .env.example .env                 # fill in secrets (never commit)
```

The database schema lives in `db/schema.sql` (baseline) plus `db/migrations/` (numbered
changes); both are already applied to the live Supabase project.

## Usage

```bash
uv run interests "LLM agents, evals; not computer vision"   # set your interest profile
uv run fetch                    # pull + embed today's papers into Supabase
uv run digest                   # full funnel -> email (or digest.md without RESEND_API_KEY)
uv run digest --limit 3         # ad-hoc cap for testing (or set MAX_PAPERS=3)
uv run feedback <arxiv_id> starred|opened|dismissed   # engagement signal (memory + evals)
uv run digest-all               # multi-user: one fetch, every active user's digest
```

## Eval harness (Phase 4)

The frozen eval set lives in `eval/eval_set.jsonl` (+ `eval/interest.txt`); replays cache
embeddings/judge scores under `.eval_cache/` so re-runs are free.

```bash
uv run evals label --recent 40   # hand-label recent papers (y/n/s/q)
uv run evals merge               # fold live feedback into the set (hand labels win)
uv run evals run                 # one offline replay: per-paper table + precision/recall
uv run evals sweep               # metrics per threshold — set [funnel].relevance_threshold
uv run evals compare             # fixed funnel vs Phase-5 planner (the go/no-go table)
uv run evals report              # online precision from the live seen/feedback tables
```

## Dynamic planning (Phase 5)

`[planner]` in config.toml is **disabled by default**. The planner lets the model choose a
per-paper strategy (judge / enrich with author context / skip) inside a hard cost ceiling.
Flip `enabled = true` only after `uv run evals compare` shows it beats the fixed funnel.

## Multi-user & web (Phase 6)

- `web/` is a static page (GitHub Pages) using supabase-js with the publishable key — all
  reads/writes go through row-level security. Magic-link sign-in, digest view with
  open/star/dismiss feedback buttons, interests form, and an API-key form.
- Keys are stored encrypted in Supabase Vault via the `store-key` edge function
  (`supabase/functions/store-key/`); the pipeline decrypts them in-memory per run.
- `.github/workflows/digest.yml` runs `digest-all` daily; one user's failure alerts
  individually and never breaks the others.

## Tests

```bash
uv run pytest        # unit tests (fakes for all externals)
uv run ruff check .  # lint
```
