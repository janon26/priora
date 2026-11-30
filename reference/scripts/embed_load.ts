// Load documents, trial_facts and embedded chunks into Supabase. Resumable: re-run after a quota
// stop and it skips chunks already done (tracked in data/embedded.keys).
//   node --experimental-strip-types scripts/embed_load.ts [--max-docs 4000] [--dry-run]
// Env: GEMINI_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, optional EMBED_TPM (default 25000)
import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { EMBED_DIM, EMBED_MODEL, unit } from "../lib/rag.ts";

const { values: a } = parseArgs({
  options: {
    "max-docs": { type: "string", default: "4000" },   // RAG subset; training uses all trials anyway
    "pubmed-share": { type: "string", default: "0.5" },
    "dry-run": { type: "boolean", default: false },
  },
});
const env = process.env;
const need = (k: string) => { if (!env[k]) throw new Error(`set ${k}`); return env[k]!; };
const read = (p: string) => (existsSync(p) ? readFileSync(p, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)) : []);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// ---- choose the RAG subset: prefer stopped trials (they carry the why_stopped signal) ----
const maxDocs = Number(a["max-docs"]);
const pub = read("data/docs_pubmed.jsonl");
const trials = read("data/docs_trials.jsonl").sort((x: any, y: any) =>
  Number(y.metadata.status !== "COMPLETED") - Number(x.metadata.status !== "COMPLETED") || (y.metadata.start_year ?? 0) - (x.metadata.start_year ?? 0));
const nPub = Math.min(pub.length, Math.round(maxDocs * Number(a["pubmed-share"])));
const docs = [...pub.slice(0, nPub), ...trials.slice(0, maxDocs - nPub)];
const facts = read("data/trial_facts.jsonl");
const allChunks = docs.flatMap((d: any) => d.chunks.map((content: string, i: number) => ({ doc_id: d.doc_id, doc_type: d.doc_type, chunk_idx: i, content })));
const done = new Set(existsSync("data/embedded.keys") ? readFileSync("data/embedded.keys", "utf8").split("\n").filter(Boolean) : []);
const todo = allChunks.filter((c) => !done.has(`${c.doc_id}#${c.chunk_idx}`));
const estTokens = todo.reduce((s, c) => s + c.content.length / 4, 0);
const tpm = Number(env.EMBED_TPM ?? 25000);
console.log(`docs ${docs.length} (pubmed ${nPub}), facts ${facts.length}, chunks ${allChunks.length}, to embed ${todo.length} (~${Math.round(estTokens / 1000)}k tokens, ~${Math.ceil(estTokens / tpm)} min at ${tpm} TPM)`);
if (a["dry-run"]) process.exit(0);

const SB = need("SUPABASE_URL"), SK = need("SUPABASE_SERVICE_ROLE_KEY"), GK = need("GEMINI_API_KEY");
async function upsert(table: string, rows: unknown[], onConflict: string) {
  for (let i = 0; i < rows.length; i += 500) {
    const r = await fetch(`${SB}/rest/v1/${table}?on_conflict=${onConflict}`, {
      method: "POST",
      headers: { apikey: SK, Authorization: `Bearer ${SK}`, "Content-Type": "application/json", Prefer: "resolution=merge-duplicates,return=minimal" },
      body: JSON.stringify(rows.slice(i, i + 500)),
    });
    if (!r.ok) throw new Error(`${table} upsert ${r.status}: ${(await r.text()).slice(0, 300)}`);
  }
}

await upsert("documents", docs.map(({ chunks, ...d }: any) => d), "doc_id");
await upsert("trial_facts", facts, "nct_id");
console.log("documents + trial_facts loaded");

async function embedBatch(texts: string[]): Promise<number[][]> {
  for (let attempt = 0; ; attempt++) {
    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${EMBED_MODEL}:batchEmbedContents`, {
      method: "POST",
      headers: { "x-goog-api-key": GK, "Content-Type": "application/json" },
      body: JSON.stringify({ requests: texts.map((text) => ({ model: `models/${EMBED_MODEL}`, content: { parts: [{ text }] }, taskType: "RETRIEVAL_DOCUMENT", outputDimensionality: EMBED_DIM })) }),
    });
    if (r.ok) return ((await r.json()) as any).embeddings.map((e: any) => unit(e.values));
    if (r.status === 429 && attempt < 4) { console.warn(`\n429, backing off ${30 * (attempt + 1)}s`); await sleep(30000 * (attempt + 1)); continue; }
    throw Object.assign(new Error(`embed ${r.status}: ${(await r.text()).slice(0, 300)}`), { status: r.status });
  }
}

let windowStart = Date.now(), windowTokens = 0, n = 0;
for (let i = 0; i < todo.length; i += 50) {
  const batch = todo.slice(i, i + 50);
  const tokens = batch.reduce((s, c) => s + c.content.length / 4, 0);
  if (windowTokens + tokens > tpm) { await sleep(Math.max(0, 61000 - (Date.now() - windowStart))); windowStart = Date.now(); windowTokens = 0; }
  windowTokens += tokens;
  let vecs: number[][];
  try { vecs = await embedBatch(batch.map((c) => c.content)); }
  catch (e: any) {
    if (e.status === 429) { console.log(`\nquota exhausted after ${n} chunks; re-run later to resume.`); process.exit(0); }
    throw e;
  }
  await upsert("chunks", batch.map((c, j) => ({ ...c, embedding: JSON.stringify(vecs[j]) })), "doc_id,chunk_idx");
  appendFileSync("data/embedded.keys", batch.map((c) => `${c.doc_id}#${c.chunk_idx}`).join("\n") + "\n");
  n += batch.length;
  process.stdout.write(`\rembedded ${n}/${todo.length}`);
}
console.log("\ndone");
