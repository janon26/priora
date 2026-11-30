// RAG core, written against injected `fetch` + env so it is unit-testable and has no SDK deps.
// One Gemini generation call per question (free tier is ~20 requests/day/project), gated by a
// shared daily budget in Postgres. Answers are non-streamed so citations can be checked first.
import { checkCitations } from "./citations.ts";

export type Env = {
  GEMINI_API_KEY: string;
  GEMINI_MODEL: string;              // copy the exact ID from AI Studio; IDs get deprecated often
  SUPABASE_URL: string;
  SUPABASE_SERVICE_ROLE_KEY: string;
  LLM_DAILY_LIMIT?: string;          // default 18 (headroom under a 20 RPD free tier)
  EMBED_DAILY_LIMIT?: string;        // default 500
};
export type Deps = { fetch: typeof fetch; env: Env };

export type ChatRequest = { question: string; filters?: { query?: string; phase?: string } };
export type Source = { id: string; type: string; title: string; url: string; snippet: string };
export type StatsRow = { bucket: string; n: number; example_ncts: string[] };
export type ChatResponse = {
  status: number;
  answer?: string;
  sources?: Source[];
  stats?: StatsRow[];
  removedCitations?: string[];
  grounded?: boolean;
  error?: string;
};

const GEMINI = "https://generativelanguage.googleapis.com/v1beta";
export const EMBED_MODEL = "gemini-embedding-001";
export const EMBED_DIM = 768;

export function unit(v: number[]): number[] {
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}

async function rpc<T>(d: Deps, fn: string, args: unknown): Promise<T> {
  const r = await d.fetch(`${d.env.SUPABASE_URL}/rest/v1/rpc/${fn}`, {
    method: "POST",
    headers: { apikey: d.env.SUPABASE_SERVICE_ROLE_KEY, Authorization: `Bearer ${d.env.SUPABASE_SERVICE_ROLE_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify(args),
  });
  if (!r.ok) throw new Error(`supabase ${fn} ${r.status}: ${(await r.text()).slice(0, 300)}`);
  return r.json() as Promise<T>;
}

export async function embedQuery(d: Deps, text: string): Promise<number[]> {
  const r = await d.fetch(`${GEMINI}/models/${EMBED_MODEL}:embedContent`, {
    method: "POST",
    headers: { "x-goog-api-key": d.env.GEMINI_API_KEY, "Content-Type": "application/json" },
    body: JSON.stringify({ model: `models/${EMBED_MODEL}`, content: { parts: [{ text }] }, taskType: "RETRIEVAL_QUERY", outputDimensionality: EMBED_DIM }),
  });
  if (!r.ok) throw new Error(`embed ${r.status}: ${(await r.text()).slice(0, 300)}`);
  const j: any = await r.json();
  return unit(j.embedding.values);
}

async function generate(d: Deps, system: string, user: string): Promise<string> {
  const r = await d.fetch(`${GEMINI}/models/${d.env.GEMINI_MODEL}:generateContent`, {
    method: "POST",
    headers: { "x-goog-api-key": d.env.GEMINI_API_KEY, "Content-Type": "application/json" },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: system }] },
      contents: [{ role: "user", parts: [{ text: user }] }],
      generationConfig: { temperature: 0.2, maxOutputTokens: 1500 },
    }),
  });
  if (r.status === 429) throw Object.assign(new Error("Gemini quota exhausted"), { status: 429 });
  if (!r.ok) throw new Error(`generate ${r.status}: ${(await r.text()).slice(0, 300)}`);
  const j: any = await r.json();
  return (j.candidates?.[0]?.content?.parts ?? []).filter((p: any) => !p.thought && p.text).map((p: any) => p.text).join("");
}

const SYSTEM = `You are a research assistant for clinical-trial feasibility. Answer ONLY from the numbered sources and the STATS table provided.
Rules:
- Cite every factual sentence with the source id in square brackets exactly as given, e.g. [NCT01234567] or [PMID:12345678]. Cite counts from the STATS table as [STATS].
- Never cite anything that is not in the list. Never write DOIs or URLs.
- If the sources do not answer the question, say so plainly and stop. Do not use outside knowledge.
- STATS counts only cover the indexed trials; say this when you use them. Do not turn counts into causal claims.
- Be concise: at most ~250 words, bullet points welcome.`;

function urlFor(id: string, meta: any): string {
  if (id.startsWith("NCT")) return `https://clinicaltrials.gov/study/${id}`;
  if (meta?.doi) return `https://doi.org/${meta.doi}`;
  return `https://pubmed.ncbi.nlm.nih.gov/${id.replace("PMID:", "")}/`;
}

export async function answerQuestion(d: Deps, req: ChatRequest): Promise<ChatResponse> {
  const q = (req?.question ?? "").trim();
  if (!q || q.length > 2000) return { status: 400, error: "question must be 1–2000 characters" };
  const llmLimit = Number(d.env.LLM_DAILY_LIMIT ?? 18);
  const embedLimit = Number(d.env.EMBED_DAILY_LIMIT ?? 500);

  if (!(await rpc<boolean>(d, "consume_budget", { p_kind: "embed", p_limit: embedLimit }))) {
    return { status: 429, error: "Daily embedding budget used up; resets at midnight Pacific." };
  }
  const emb = await embedQuery(d, q);
  const chunks = await rpc<any[]>(d, "match_chunks", { query_text: q, query_embedding: JSON.stringify(emb), match_count: 6 });

  let stats: StatsRow[] = [];
  const f = req.filters;
  if (f && (f.query || f.phase)) {
    stats = (await rpc<any[]>(d, "termination_stats", { p_query: f.query || null, p_phase: f.phase || null }))
      .map((r) => ({ bucket: r.bucket, n: Number(r.n), example_ncts: r.example_ncts ?? [] }));
  }

  const sources: Source[] = chunks.map((c) => ({
    id: c.doc_id, type: c.doc_type, title: c.title, url: urlFor(c.doc_id, c.metadata), snippet: String(c.content).slice(0, 300),
  }));
  if (!chunks.length && !stats.length) {
    return { status: 200, answer: "No indexed trials or abstracts matched this question, so I can't answer it from the evidence base.", sources: [], stats, grounded: false };
  }

  // Only spend the scarce generation quota once there is something to ground on.
  if (!(await rpc<boolean>(d, "consume_budget", { p_kind: "llm", p_limit: llmLimit }))) {
    return { status: 429, error: "Daily answer budget used up (free Gemini tier); resets at midnight Pacific. Retrieved sources are still shown.", sources, stats };
  }

  const ctx = chunks.map((c) => `[${c.doc_id}] ${c.title}\n${c.content}`).join("\n\n---\n\n");
  const total = stats.reduce((s, r) => s + r.n, 0);
  const statsTxt = stats.length
    ? `STATS (indexed trials matching "${f?.query ?? ""}" ${f?.phase ?? ""}; total ${total}):\n` +
      stats.map((r) => `- ${r.bucket}: ${r.n} (${((100 * r.n) / total).toFixed(0)}%), e.g. ${r.example_ncts.join(", ")}`).join("\n")
    : "STATS: none requested.";
  const user = `Question: ${q}\n\n${statsTxt}\n\nSources:\n${ctx || "(none)"}`;

  let raw: string;
  try {
    raw = await generate(d, SYSTEM, user);
  } catch (e: any) {
    if (e.status === 429) return { status: 429, error: "Gemini quota exhausted for today.", sources, stats };
    throw e;
  }
  const allowed = [...chunks.map((c) => c.doc_id), ...stats.flatMap((r) => r.example_ncts), ...(stats.length ? ["STATS"] : [])];
  const check = checkCitations(raw, allowed);
  return {
    status: 200,
    answer: check.grounded ? check.text : `${check.text}\n\n(Note: this answer contains no verifiable citations; treat it as unsupported.)`,
    sources, stats, removedCitations: check.removed, grounded: check.grounded,
  };
}
