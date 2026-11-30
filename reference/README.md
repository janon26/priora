# Trial Risk & Evidence — prototype fixes

Drop-in replacements for the parts of the MVP plan that would not have worked. Scoped for a
personal prototype on free tiers (Vercel Hobby, Supabase Free, Gemini free tier).

## What changed

| Problem in the plan | Fix | Where |
|---|---|---|
| RRF function errors on every call (`numeric` vs `float8`) | Cast score; tested in Postgres 16 | `sql/001_schema.sql` |
| Keyword branch returns 0 hits for natural-language questions (AND of every word) | OR the terms, keep phrases/negations | `sql/001_schema.sql` |
| `doc_id UNIQUE` table can't hold chunks | `documents` + `chunks` tables; chunks capped under the 2,048-token embedding limit | `sql/`, `lib/chunk.ts` |
| Table/RPC callable with the public anon key | RLS on, functions granted to `service_role` only | `sql/001_schema.sql` |
| "Common reasons for termination…" can't be answered from top-5 chunks | `trial_facts` + `termination_stats()` structured path, cited as `[STATS]` | `sql/`, `lib/rag.ts` |
| Label leakage (enrollment → ACTUAL, completion dates, site lists rewritten after the trial ends) | Only registration-time design fields are features; test enforces it | `lib/features.ts` |
| Target mixed withdrawn/suspended/efficacy/business stops | Default label = *terminated for poor accrual* vs completed (`--label any` for the old one) | `lib/whyStopped.ts` |
| 1,000/1,000 balanced sample → meaningless probabilities | Natural prevalence, temporal split, censoring cut-off, Platt calibration, baselines + CIs | `train/train.py` |
| `onnxruntime-node` ≈ 300 MB unpacked (over Vercel's limit); ONNX gives no SHAP | Pure-TS tree evaluator + exact TreeSHAP (verified vs brute-force Shapley); model is a small JSON | `lib/gbdt.ts` |
| Training and serving features computed by different code | One TS module used by the dataset builder *and* the API; parity test vs LightGBM | `lib/features.ts`, `tests/parity.test.ts` |
| Draft form didn't collect the model's inputs | Draft schema = model inputs; missing ones are reported, not silently guessed | `lib/trial.ts` |
| SHAP shown as "+14% risk" (log-odds ≠ percentage points, and not causal) | Odds multipliers grouped by factor, with association-not-cause warning | `lib/score.ts` |
| "Eliminates hallucinated references" by prompt only | Citations checked after generation; uncited/invented IDs and all DOIs stripped | `lib/citations.ts` |
| Rate limiting client-side / in-memory per instance | Shared daily budget in Postgres, reset at midnight Pacific like Gemini; no generation call when retrieval is empty | `sql/`, `lib/rag.ts` |
| Public URL lets anyone burn the ~20/day free quota | `APP_PASSCODE` header gate | `lib/auth.ts` |
| Hard-coded, already-deprecated model ID | `GEMINI_MODEL` env var (copy the exact ID from AI Studio) | `lib/rag.ts` |
| Undocumented HF PubMed dataset (no dates/journals) | PubMed E-utilities: PMID, title, abstract, journal, year, DOI, linked NCT IDs | `scripts/fetch_pubmed.ts` |
| Week-1 embedding of 20k chunks on a ~1k/day free quota | Token-paced, resumable loader; RAG subset size is a flag (training still uses all trials) | `scripts/embed_load.ts` |

## Run order

```bash
# 0. Supabase: paste sql/001_schema.sql into the SQL editor.
# 1. Data (no keys needed)
npm run fetch:trials -- --max 40000      # ClinicalTrials.gov API v2, ~1 req/s
npm run fetch:pubmed -- --max 3000 --email you@example.org
npm run build:data                       # -> data/train.csv, docs_*.jsonl, trial_facts.jsonl
# 2. Model
pip install -r train/requirements.txt
npm run train                            # prints test metrics vs baselines; writes model/risk_model.json
npm test                                 # includes TS-vs-LightGBM parity check
# 3. Index (resumable; re-run after a quota stop)
npm run load -- --dry-run                # shows chunk count + time estimate
GEMINI_API_KEY=... SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... npm run load -- --max-docs 3000
```

Check the `train` output before trusting the score: if the model's ROC-AUC CI overlaps the
phase+sponsor baseline, the extra features aren't adding anything yet.

## Wiring into your Next.js app

Copy `lib/`, `app/api/*`, `model/`, `vercel.json`. In `tsconfig.json` set
`"allowImportingTsExtensions": true` (imports use `.ts` so the same files run under plain Node for
scripts/tests). Env vars in Vercel:

| Var | Notes |
|---|---|
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Model ID from AI Studio (Flash-tier) |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | Server-only; never expose to the browser |
| `APP_PASSCODE` | UI sends it as `x-app-passcode` |
| `LLM_DAILY_LIMIT` (18), `EMBED_DAILY_LIMIT` (500) | Keep under your free-tier daily caps |

API: `POST /api/predict` `{ nctId }` or `{ draft: {...TrialInput fields} }` ·
`POST /api/chat` `{ question, filters?: { query: "EGFR lung", phase: "PHASE2" } }` ·
`GET /api/health` (daily cron keeps Supabase from pausing).

## Tests

`npm test` (Node ≥ 22.6) — TreeSHAP vs brute-force Shapley on random ensembles, LightGBM
missing-value routing, feature extraction, label rules, citation checker, RAG flow with mocked
Gemini/Supabase, chat route auth. `npm run test:sql` — schema + functions against a local Postgres
(pgvector replaced by a stand-in; HNSW not exercised).

Not verified here (no network in the build sandbox): live ClinicalTrials.gov / PubMed / Gemini /
Supabase calls. Field paths follow the documented API v2 structure; `fetch_trials.ts` checks the
first page and falls back to full records if the field filter misbehaves.

## Still true for a prototype

- Free Gemini tier ≈ 20 answers/day per project; one question = 1 embedding + 1 generation call.
- Free-tier prompts may be used by Google and read by human reviewers. Don't paste confidential
  protocol drafts until you switch that key to paid billing (Flash-tier costs are very low).
- Vercel Hobby is non-commercial; move to Pro + paid Gemini before anyone else relies on it.
- No UI included — the two POST endpoints are what your shadcn form/chat components call.
