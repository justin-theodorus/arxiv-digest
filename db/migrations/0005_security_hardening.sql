-- Advisor findings: pin search_path on match_papers; make the auth trigger function
-- uncallable from browser-facing roles (it only ever runs as a trigger).
-- Applied to the live project as migration `0005_security_hardening`.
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

revoke all on function handle_new_user() from public, anon, authenticated;
