-- Phase 6: per-user LLM API keys, encrypted at rest via Supabase Vault.
-- Applied to the live project as migration `0004_user_secrets`.
--
-- This table stores Vault secret IDS only — never key material. RLS is enabled with NO
-- policies, so publishable-key clients can never touch it; access goes exclusively through
-- the security-definer RPCs below, which are revoked from anon/authenticated and callable
-- only via the service (secret-key) connection.

create table if not exists user_secrets (
  user_id              uuid primary key references users(id) on delete cascade,
  anthropic_secret_id  uuid,
  openai_secret_id     uuid,
  updated_at           timestamptz not null default now()
);

alter table user_secrets enable row level security;

create or replace function store_user_key(p_user_id uuid, p_provider text, p_key text)
returns void
language plpgsql
security definer
set search_path = public
as $$
declare
  v_existing uuid;
  v_secret_id uuid;
begin
  if p_provider not in ('anthropic', 'openai') then
    raise exception 'Unknown provider: %', p_provider;
  end if;
  if p_key is null or length(p_key) < 8 then
    raise exception 'Key for % looks invalid', p_provider;
  end if;

  insert into user_secrets (user_id) values (p_user_id)
  on conflict (user_id) do nothing;

  select case p_provider when 'anthropic' then anthropic_secret_id else openai_secret_id end
    into v_existing
    from user_secrets where user_id = p_user_id;

  if v_existing is not null then
    perform vault.update_secret(v_existing, p_key);
    v_secret_id := v_existing;
  else
    v_secret_id := vault.create_secret(p_key, p_user_id || ':' || p_provider);
  end if;

  if p_provider = 'anthropic' then
    update user_secrets
      set anthropic_secret_id = v_secret_id, updated_at = now()
      where user_id = p_user_id;
  else
    update user_secrets
      set openai_secret_id = v_secret_id, updated_at = now()
      where user_id = p_user_id;
  end if;
end;
$$;

create or replace function get_user_keys(p_user_id uuid)
returns table (anthropic_key text, openai_key text)
language sql
security definer
set search_path = public
as $$
  select
    (select ds.decrypted_secret from vault.decrypted_secrets ds
      where ds.id = us.anthropic_secret_id),
    (select ds.decrypted_secret from vault.decrypted_secrets ds
      where ds.id = us.openai_secret_id)
  from user_secrets us
  where us.user_id = p_user_id;
$$;

-- Key material must be unreachable from browser-facing roles.
revoke all on function store_user_key(uuid, text, text) from public, anon, authenticated;
revoke all on function get_user_keys(uuid) from public, anon, authenticated;
