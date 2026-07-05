-- Phase 6: Supabase Auth wiring + per-user rendered digests for the web surface.
-- Applied to the live project as migration `0003_auth_and_tenancy`.

-- Mirror auth signups into public.users so FKs and RLS policies keyed on users(id) work.
create or replace function handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  insert into public.users (id, email) values (new.id, new.email)
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function handle_new_user();

-- Rendered digests, one per user per day. content_md for email/debugging; items_json is the
-- structured form the web page renders (id/title/link/summary per paper).
create table if not exists digests (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null references users(id) on delete cascade,
  run_date    date not null,
  content_md  text not null,
  items_json  jsonb not null default '[]'::jsonb,
  created_at  timestamptz not null default now(),
  unique (user_id, run_date)
);

alter table digests enable row level security;

-- Web reads are user-scoped; writes come from the pipeline (secret key, bypasses RLS).
create policy digests_owner_select on digests for select using ((select auth.uid()) = user_id);
