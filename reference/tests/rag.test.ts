import { test } from "node:test";
import assert from "node:assert/strict";
import { checkCitations } from "../lib/citations.ts";
import { answerQuestion } from "../lib/rag.ts";
import type { Deps } from "../lib/rag.ts";

test("citation checker keeps retrieved ids, strips invented ones and DOIs", () => {
  const r = checkCitations(
    "Accrual was slow [NCT01234567]. Another trial agreed [PMID: 999] [nct 01234567, PMID:111]. See [DOI:10.1/x]. Rate was 40% [STATS]. Note [1].",
    ["NCT01234567", "PMID:111", "STATS"],
  );
  assert.deepEqual(r.cited, ["NCT01234567", "PMID:111", "STATS"]);
  assert.deepEqual(r.removed, ["PMID:999", "DOI:10.1/X"]);
  assert.ok(!r.text.includes("999") && !r.text.includes("DOI"));
  assert.ok(r.text.includes("[NCT01234567, PMID:111]") && r.text.includes("[1]"));
  assert.equal(r.grounded, true);
  assert.equal(checkCitations("Made up [PMID:5].", ["PMID:6"]).grounded, false);
});

function mockDeps(opts: { llmBudget?: boolean; chunks?: any[]; answer?: string }) {
  const calls: string[] = [];
  const env = { GEMINI_API_KEY: "k", GEMINI_MODEL: "m", SUPABASE_URL: "https://db", SUPABASE_SERVICE_ROLE_KEY: "s" };
  const f = (async (url: string, init: any) => {
    const body = JSON.parse(init.body);
    calls.push(url.replace(/^https:\/\/[^/]+/, ""));
    const json = (v: unknown) => new Response(JSON.stringify(v), { status: 200 });
    if (url.endsWith("/rpc/consume_budget")) return json(body.p_kind === "llm" ? opts.llmBudget ?? true : true);
    if (url.endsWith(":embedContent")) return json({ embedding: { values: [3, 4] } });
    if (url.endsWith("/rpc/match_chunks")) {
      assert.equal(body.query_embedding, "[0.6,0.8]"); // unit-normalised, sent as pgvector text
      return json(opts.chunks ?? []);
    }
    if (url.endsWith("/rpc/termination_stats")) return json([{ bucket: "TERMINATED:accrual", n: 3, example_ncts: ["NCT00000003"] }, { bucket: "COMPLETED", n: 7, example_ncts: [] }]);
    if (url.endsWith(":generateContent")) return json({ candidates: [{ content: { parts: [{ text: "thinking", thought: true }, { text: opts.answer ?? "" }] } }] });
    throw new Error("unexpected " + url);
  }) as unknown as typeof fetch;
  return { deps: { fetch: f, env } as Deps, calls };
}

const chunk = { doc_id: "NCT01234567", doc_type: "TRIAL", title: "T", content: "slow accrual", metadata: {} };

test("happy path: one generation call, citations validated, stats included", async () => {
  const { deps, calls } = mockDeps({ chunks: [chunk], answer: "30% stopped for accrual [STATS] e.g. [NCT00000003]; one was slow [NCT01234567] [PMID:42]." });
  const r = await answerQuestion(deps, { question: "Why do phase 2 EGFR trials stop?", filters: { query: "EGFR", phase: "PHASE2" } });
  assert.equal(r.status, 200);
  assert.equal(r.grounded, true);
  assert.deepEqual(r.removedCitations, ["PMID:42"]);
  assert.equal(calls.filter((c) => c.includes("generateContent")).length, 1);
  assert.equal(r.sources![0].url, "https://clinicaltrials.gov/study/NCT01234567");
});

test("no retrieval hits: refuses without spending generation quota", async () => {
  const { deps, calls } = mockDeps({ chunks: [] });
  const r = await answerQuestion(deps, { question: "anything" });
  assert.equal(r.grounded, false);
  assert.ok(!calls.some((c) => c.includes("generateContent")));
});

test("budget exhausted: 429 but sources still returned", async () => {
  const { deps, calls } = mockDeps({ chunks: [chunk], llmBudget: false });
  const r = await answerQuestion(deps, { question: "q" });
  assert.equal(r.status, 429);
  assert.equal(r.sources!.length, 1);
  assert.ok(!calls.some((c) => c.includes("generateContent")));
});

test("rejects empty question", async () => {
  const { deps } = mockDeps({});
  assert.equal((await answerQuestion(deps, { question: " " })).status, 400);
});
