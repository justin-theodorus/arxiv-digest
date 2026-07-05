// arXiv Digest web surface (Phase 6).
//
// Everything here runs with the PUBLISHABLE key + the signed-in user's JWT, so every read
// and write is enforced by row-level security at the database — this page cannot see another
// user's digests/feedback even if the code were buggy. API keys never touch this client's
// storage: they go straight to the store-key edge function over TLS.

import { createClient } from "https://esm.sh/@supabase/supabase-js@2";

const SUPABASE_URL = "https://qzgwhgypiuqifuomwwjz.supabase.co";
const SUPABASE_PUBLISHABLE_KEY = "sb_publishable_eGKApXPdIZQ5cjiWKuq8Tg_hYf8R7eu";
const STORE_KEY_URL = `${SUPABASE_URL}/functions/v1/store-key`;
const DIGEST_DAYS_SHOWN = 14;

const supabase = createClient(SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY);

const $ = (id) => document.getElementById(id);
const setStatus = (message, isError = false) => {
  $("status").textContent = message;
  $("status").style.color = isError ? "#b31b1b" : "";
};

// --- auth -------------------------------------------------------------------------------------

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const email = $("login-email").value.trim();
  setStatus("Sending magic link…");
  const { error } = await supabase.auth.signInWithOtp({
    email,
    options: { emailRedirectTo: window.location.href },
  });
  setStatus(error ? `Could not send link: ${error.message}` : "Check your email for the sign-in link.", !!error);
});

$("signout").addEventListener("click", async () => {
  await supabase.auth.signOut();
  window.location.reload();
});

supabase.auth.onAuthStateChange((_event, session) => render(session));
const { data: { session } } = await supabase.auth.getSession();
await render(session);

async function render(session) {
  const signedIn = !!session?.user;
  $("auth-section").classList.toggle("hidden", signedIn);
  $("app-section").classList.toggle("hidden", !signedIn);
  if (!signedIn) return;
  $("whoami").textContent = session.user.email;
  setStatus("");
  await Promise.all([loadInterests(), loadDigests()]);
}

// --- interests --------------------------------------------------------------------------------

async function loadInterests() {
  const { data } = await supabase
    .from("interests")
    .select("text")
    .order("created_at", { ascending: false })
    .limit(1);
  if (data?.length) $("interests-text").value = data[0].text;
}

$("interests-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("interests-text").value.trim();
  if (!text) return;
  const { data: { user } } = await supabase.auth.getUser();
  // Replace-not-append, mirroring the CLI. Embedding is backfilled by the pipeline at run
  // time (the browser holds no embedding key).
  await supabase.from("interests").delete().eq("user_id", user.id);
  const { error } = await supabase.from("interests").insert({ user_id: user.id, text });
  setStatus(error ? `Could not save interests: ${error.message}` : "Interests saved.", !!error);
});

// --- API keys ---------------------------------------------------------------------------------

$("key-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const provider = $("key-provider").value;
  const key = $("key-value").value.trim();
  if (!key) return;
  setStatus("Storing key…");
  const { data: { session } } = await supabase.auth.getSession();
  try {
    const response = await fetch(STORE_KEY_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${session.access_token}`,
        apikey: SUPABASE_PUBLISHABLE_KEY,
      },
      body: JSON.stringify({ provider, key }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
    $("key-value").value = "";
    setStatus(`${provider} key stored (encrypted).`);
  } catch (err) {
    setStatus(`Could not store key: ${err.message}`, true);
  }
});

// --- digests + feedback -----------------------------------------------------------------------

async function loadDigests() {
  const { data, error } = await supabase
    .from("digests")
    .select("run_date, items_json")
    .order("run_date", { ascending: false })
    .limit(DIGEST_DAYS_SHOWN);
  if (error) {
    setStatus(`Could not load digests: ${error.message}`, true);
    return;
  }
  const container = $("digests");
  container.replaceChildren();
  if (!data?.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent =
      "No digests yet. Save your interests and API key above — your first digest arrives with the next scheduled run.";
    container.appendChild(p);
    return;
  }
  for (const digest of data) {
    container.appendChild(renderDigest(digest));
  }
}

function renderDigest({ run_date: runDate, items_json: items }) {
  const section = document.createElement("section");
  const heading = document.createElement("h2");
  heading.textContent = runDate;
  section.appendChild(heading);

  if (!items?.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No papers cleared the bar this day — that's the system working.";
    section.appendChild(p);
    return section;
  }
  for (const item of items) {
    section.appendChild(renderPaper(item));
  }
  return section;
}

function renderPaper(item) {
  const card = document.createElement("div");
  card.className = "card";

  const title = document.createElement("a");
  title.className = "paper-title";
  title.href = item.link;
  title.target = "_blank";
  title.rel = "noopener";
  title.textContent = item.title;
  // Following the link IS the engagement signal — capture 'opened' automatically.
  title.addEventListener("click", () => recordFeedback(item.arxiv_id, "opened"));

  const meta = document.createElement("p");
  meta.className = "muted";
  meta.textContent = (item.authors || []).join(", ");

  const tldr = document.createElement("p");
  tldr.textContent = item.tldr;

  const why = document.createElement("p");
  why.className = "muted";
  why.textContent = item.why_it_matters;

  const points = document.createElement("ul");
  for (const point of item.key_points || []) {
    const li = document.createElement("li");
    li.textContent = point;
    points.appendChild(li);
  }

  const actions = document.createElement("div");
  actions.className = "actions";
  for (const action of ["starred", "dismissed"]) {
    const button = document.createElement("button");
    button.textContent = action === "starred" ? "★ Star" : "✕ Dismiss";
    button.addEventListener("click", async () => {
      await recordFeedback(item.arxiv_id, action);
      button.classList.add("acted");
      button.textContent = action === "starred" ? "★ Starred" : "✕ Dismissed";
    });
    actions.appendChild(button);
  }

  card.append(title, meta, tldr, why, points, actions);
  return card;
}

async function recordFeedback(arxivId, action) {
  const { data: { user } } = await supabase.auth.getUser();
  const { error } = await supabase
    .from("feedback")
    .insert({ user_id: user.id, arxiv_id: arxivId, action });
  if (error) setStatus(`Could not record feedback: ${error.message}`, true);
}
