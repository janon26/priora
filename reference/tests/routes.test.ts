import { test } from "node:test";
import assert from "node:assert/strict";
import { POST as chat } from "../app/api/chat/route.ts";

test("chat route: passcode gate, env check, and JSON contract", async () => {
  process.env.APP_PASSCODE = "secret";
  const req = (h: Record<string, string>, body: unknown) =>
    new Request("http://x/api/chat", { method: "POST", headers: { "content-type": "application/json", ...h }, body: JSON.stringify(body) });

  assert.equal((await chat(req({}, { question: "q" }))).status, 401);
  assert.equal((await chat(req({ "x-app-passcode": "wrong!" }, { question: "q" }))).status, 401);

  delete process.env.GEMINI_API_KEY;
  assert.equal((await chat(req({ "x-app-passcode": "secret" }, { question: "q" }))).status, 500);

  Object.assign(process.env, { GEMINI_API_KEY: "k", GEMINI_MODEL: "m", SUPABASE_URL: "https://db", SUPABASE_SERVICE_ROLE_KEY: "s" });
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string) => {
    const json = (v: unknown) => new Response(JSON.stringify(v));
    if (url.endsWith("consume_budget")) return json(true);
    if (url.endsWith(":embedContent")) return json({ embedding: { values: [1, 0] } });
    if (url.endsWith("match_chunks")) return json([]);
    throw new Error(url);
  }) as typeof fetch;
  try {
    const r = await chat(req({ "x-app-passcode": "secret" }, { question: "q" }));
    assert.equal(r.status, 200);
    const j: any = await r.json();
    assert.equal(j.grounded, false);
    assert.ok(!("status" in j));
  } finally {
    globalThis.fetch = realFetch;
  }
});
