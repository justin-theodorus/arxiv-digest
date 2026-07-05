// store-key: accepts a user's LLM API key from the web page and stores it encrypted in
// Supabase Vault via the store_user_key security-definer RPC.
//
// Security posture:
//   * verify_jwt is ON — only signed-in users reach this function.
//   * The caller's identity comes from their JWT (auth.getUser()), never from the body,
//     so a user can only ever store keys under their OWN user_id.
//   * The Vault write uses the service-role connection, which the browser never holds.
//   * The key is never logged and never echoed back.

import { createClient } from "npm:@supabase/supabase-js@2";

const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...corsHeaders, "Content-Type": "application/json" },
  });
}

const ALLOWED_PROVIDERS = ["anthropic", "openai"];
const MIN_KEY_LENGTH = 8;

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") {
    return new Response("ok", { headers: corsHeaders });
  }
  if (req.method !== "POST") {
    return json({ error: "Method not allowed" }, 405);
  }

  try {
    const authHeader = req.headers.get("Authorization");
    if (!authHeader) return json({ error: "Unauthorized" }, 401);

    const userClient = createClient(
      Deno.env.get("SUPABASE_URL")!,
      Deno.env.get("SUPABASE_ANON_KEY")!,
      { global: { headers: { Authorization: authHeader } } },
    );
    const { data: { user }, error: authError } = await userClient.auth.getUser();
    if (authError || !user) return json({ error: "Unauthorized" }, 401);

    const { provider, key } = await req.json();
    if (
      !ALLOWED_PROVIDERS.includes(provider) ||
      typeof key !== "string" ||
      key.trim().length < MIN_KEY_LENGTH
    ) {
      return json({ error: "Invalid provider or key" }, 400);
    }

    const admin = createClient(
      Deno.env.get("SUPABASE_URL")!,
      Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!,
    );
    const { error: rpcError } = await admin.rpc("store_user_key", {
      p_user_id: user.id,
      p_provider: provider,
      p_key: key.trim(),
    });
    if (rpcError) {
      console.error("store_user_key failed:", rpcError.code); // code only — never the key
      return json({ error: "Failed to store key" }, 500);
    }
    return json({ ok: true });
  } catch (_err) {
    return json({ error: "Bad request" }, 400);
  }
});
