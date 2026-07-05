-- arXiv Digest — Phase 0 schema (Supabase / Postgres + pgvector)
--
-- Design rules locked in Phase 0 (see plan.md / CLAUDE.md):
--   * Multi-tenant from day one: every per-user table carries user_id and is RLS-ready
--     NOW, even though there is one user until Phase 6. Retrofitting user_id later is the
--     exact migration this schema exists to prevent.
--   * papers is GLOBAL (shared across users); relevance/seen/feedback are PER-USER.
--   * Exact cosine search at ~200 papers/day/user — NO approximate indexes (HNSW/IVFFlat).
--     That is deliberate right-sizing, not an omission.
--
-- EMBED_DIM: the pgvector column width below MUST equal your embedding model's output
-- dimension. It is currently set to 1536 (OpenAI text-embedding-3-small). If you pick a
-- different model, change every `vector(1536)` here:
--   * OpenAI text-embedding-3-small ............ 1536   <-- current choice
--   * OpenAI text-embedding-3-large ............ 3072
--   * Voyage voyage-3.5 / voyage-3-large ....... 1024
--   * sentence-transformers all-MiniLM-L6-v2 ... 384
-- interests.embedding and papers.embedding MUST share one model/dimension to be comparable.

create extension if not exists vector;

-- ---------------------------------------------------------------------------
-- users — just you until the auth phase. Mirrors Supabase auth.users by id.
-- ---------------------------------------------------------------------------
create table if not exists users (
  id          uuid primary key,                    -- = auth.users.id once Supabase Auth is wired
  email       text not null unique,
  created_at  timestamptz not null default now()
);

-- ---------------------------------------------------------------------------
-- papers — GLOBAL. arxiv_id is the versionless id (e.g. '2606.26095'), see docs/arxiv-api.md.
-- Embedding is global too (one model, shared) and is populated in Phase 2; nullable now.
-- ---------------------------------------------------------------------------
create table if not exists papers (
  arxiv_id          text primary key,              -- versionless: strip the trailing vN
  title             text not null,
  abstract          text not null,
  authors           text[] not null default '{}',
  primary_category  text,
  categories        text[] not null default '{}',
  published         timestamptz,
  updated           timestamptz,
  comment           text,                          -- Phase 5: arXiv comment ("Accepted at ICML")
  journal_ref       text,                          -- Phase 5: journal reference, if any
  embedding         vector(1536),                  -- Phase 2: embed(title + abstract)
  fetched_at        timestamptz not null default now()
);

create index if not exists papers_published_idx on papers (published desc);

-- ---------------------------------------------------------------------------
-- seen — per-user dedup ledger. Never show a paper to a user twice.
-- ---------------------------------------------------------------------------
create table if not exists seen (
  user_id         uuid not null references users(id) on delete cascade,
  arxiv_id        text not null references papers(arxiv_id) on delete cascade,
  first_shown_at  timestamptz not null default now(),
  primary key (user_id, arxiv_id)
);

-- ---------------------------------------------------------------------------
-- interests — natural-language interest profile, one or more rows per user.
-- ---------------------------------------------------------------------------
create table if not exists interests (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null references users(id) on delete cascade,
  text        text not null,
  embedding   vector(1536),                        -- Phase 2: embed(text), same model as papers
  created_at  timestamptz not null default now()
);

create index if not exists interests_user_idx on interests (user_id);

-- ---------------------------------------------------------------------------
-- feedback — engagement signal (Phase 3 memory) AND eval signal (Phase 4).
-- ---------------------------------------------------------------------------
create table if not exists feedback (
  id        uuid primary key default gen_random_uuid(),
  user_id   uuid not null references users(id) on delete cascade,
  arxiv_id  text not null references papers(arxiv_id) on delete cascade,
  action    text not null check (action in ('opened', 'starred', 'dismissed')),
  ts        timestamptz not null default now()
);

create index if not exists feedback_user_idx on feedback (user_id);

-- ---------------------------------------------------------------------------
-- Row-Level Security — written now, enforced from Phase 6 when Supabase Auth lands.
-- The Supabase SECRET key (sb_secret_..., the elevated replacement for the legacy
-- service_role key — see docs/supabase.md) used by the scheduled job BYPASSES RLS, so
-- single-user runs are unaffected today. These policies make data isolation a database
-- guarantee, not app code you might forget. papers is global → readable by any authenticated
-- user, writable by the pipeline (secret key) only.
-- ---------------------------------------------------------------------------
alter table users     enable row level security;
alter table seen      enable row level security;
alter table interests enable row level security;
alter table feedback  enable row level security;
alter table papers    enable row level security;

-- Per-user tables: a row is visible/mutable only by its owner.
create policy users_self      on users     for all using (auth.uid() = id)      with check (auth.uid() = id);
create policy seen_owner      on seen      for all using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy interests_owner on interests for all using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy feedback_owner  on feedback  for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Global papers: any authenticated user may read; writes come from the service role only.
create policy papers_read on papers for select using (auth.role() = 'authenticated');

-- ---------------------------------------------------------------------------
-- match_papers — Stage-1 pre-filter (Phase 2). Exact cosine similarity search over the
-- global papers embeddings. NO approximate index (see header) — a sequential scan is correct
-- at ~200 papers/day/user. The app passes match_threshold = 0.0 (pure top-k by similarity)
-- and intersects the result with today's fetched ids; the real cutoff is the Stage-2 LLM.
-- ---------------------------------------------------------------------------
create or replace function match_papers (
  query_embedding vector(1536),
  match_threshold float,
  match_count int
) returns table (arxiv_id text, similarity float)
language sql stable
set search_path = public
as $$
  select p.arxiv_id, 1 - (p.embedding <=> query_embedding) as similarity
  from papers p
  where p.embedding is not null
    and 1 - (p.embedding <=> query_embedding) >= match_threshold
  order by p.embedding <=> query_embedding
  limit match_count;
$$;

-- ---------------------------------------------------------------------------
-- Phase 6 objects live in db/migrations/ (the schema history moved to numbered migrations
-- once the live project gained state):
--   0002_paper_metadata.sql      papers.comment / papers.journal_ref
--   0003_auth_and_tenancy.sql    handle_new_user() auth trigger + digests table (RLS select)
--   0004_user_secrets.sql        user_secrets (Vault secret ids) + store_user_key /
--                                get_user_keys security-definer RPCs (revoked from web roles)
--   0005_security_hardening.sql  match_papers search_path pin, trigger fn revoke
-- Per-user LLM keys are encrypted at rest in Supabase Vault; user_secrets stores Vault ids
-- only and has RLS enabled with NO policies — key material is reachable exclusively through
-- the secret-key (service) connection.
-- ---------------------------------------------------------------------------
