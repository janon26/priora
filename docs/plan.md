# Plan — Priora (6 weeks × 5 one-hour sittings)

## Goal
A public, $0, well-evaluated RAG/ML demo: enter an NSCLC trial (NCT ID or form) → earlier similar
trials, their recruitment-failure rate and other stop reasons, linked papers, and a cited summary —
computed **as of** the trial's registration date so older trials can be tested honestly.

## Success targets (measured in step 5.5, written in docs/results.md)
1. **Risk signal:** in the 2014–2019 backtest, trials in the top risk quintile stopped for poor
   recruitment at **≥ 2×** the base rate (report the 95% CI).
2. **Grounding:** **100%** of citations in shown summaries point to retrieved sources (report how many
   the validator removed).
3. **Speed:** assessment p50 < 30 s (cached repeat < 2 s).

## Architecture
```
ClinicalTrials.gov API v2 ─┐                            ┌─ Streamlit (Community Cloud, public)
PubMed E-utilities ────────┼─ scripts/ (run by you) ─▶ Supabase Postgres + pgvector ─┤  Demo: cached assessments
Gemini embeddings ─────────┘                            │   trials, papers, chunks,     │  Live: passcode, 1 Gemini call
                                                        │   assessments, usage_budget   └─ priora/ core package
GitHub Actions: CI (pytest + pgvector container) · keep-alive ping every 3 days
```

## Gemini quota calendar (free tier, check AI Studio for your real limits)
| When | Uses | Plan |
|---|---|---|
| Wk 3 (3.2 →) | Embeddings for papers + trial summaries | Resumable script; re-run each evening until done |
| Wk 3 (3.4) | Query embeddings for retrieval eval | Cached to disk; ~200 queries |
| Wk 4 (4.4) | ~10 generations for demo | Over 1–2 days |
| Wk 5 (5.5) | ~30 generations for end-to-end eval | Over 2 days; start on day 1 of week 5 if possible |
Retrieval-only and backtest steps use **no** generation quota.

## Nightly routine
```
/clear
Do step X.Y in docs/plan.md. Stop when its check passes.
```
Then answer that step's **Explain** questions in `LEARNING.md` (5 min, in your own words). Commit.

## Decisions log (from planning)
- NSCLC first; `indication` column + `config/indications/*.yaml` so breast cancer is a config + data run.
- Headline risk = **terminated for poor recruitment**. Other stop reasons are counted, not scored.
- as_of default = `studyFirstSubmitDate`. `outcome_known_date` = actual completion date → actual primary
  completion → last update submit date (flagged as approximate).
- **Tune on 2008–2013, test once on 2014–2019.** Never tune on the test window.
- **Censoring guard:** recent precedents with known outcomes skew toward fast failures (successful
  peers are still running). Every report shows the all-precedents rate *and* a **mature** rate (trials
  first submitted ≥ `mature_years` = 5 years before as_of), and flags when they disagree.
- New drafts are assessed as of **today**; every assessment shows "data as of <last refresh date>".
- Precedent rate is the baseline the ML model must beat; ship the simpler model if it ties.
- Known residual leak: registry design fields can be edited after registration and ClinicalTrials.gov
  has no documented history API. Documented as a limitation, not fixed.
- After week 6 (not planned): PDF upload, second indication, FastAPI + Next.js, user accounts.

---

## Week 1 — Data foundation

### 1.1 Repo, tooling, CI
**Why:** A reproducible setup and CI from day one is the cheapest "production-grade" signal.
**Files:** `pyproject.toml`, `priora/__init__.py`, `priora/config.py`, `tests/test_smoke.py`,
`docker-compose.yml`, `.github/workflows/ci.yml`, `.env.example`, `.gitignore`, `LEARNING.md`, `README.md` (stub)
**Do:**
- uv project, Python 3.12; deps from AGENTS.md (shap/jupyter as dev group).
- `config.py`: pydantic-settings for `DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `EMBED_MODEL`,
  `APP_PASSCODE`, `LLM_DAILY_LIMIT=18`, `EMBED_DAILY_LIMIT=900`.
- docker-compose `db` service: `pgvector/pgvector:pg16`, port 5432.
- CI: ruff + pytest with a pgvector service container. `.gitignore` includes `data/`, `.env`.
**Check:** `uv run pytest -q` passes locally; CI green on first push.
**Explain:** Why run tests against a real Postgres container instead of mocking the DB? What does
pydantic-settings give you over `os.getenv`?

### 1.2 Database schema + migrations
**Why:** One schema for trials, papers, vectors and cached results keeps the stack to a single service.
**Files:** `sql/001_schema.sql`, `scripts/migrate.py`, `priora/db.py`, `tests/test_db.py`
**Do:**
- Tables: `trials` (nct_id PK, indication, title, phases text[], design jsonb, conditions text[],
  interventions jsonb, eligibility text, sponsor_class, overall_status, why_stopped, stop_category,
  first_submit_date, start_date, outcome_known_date, outcome_date_approx bool, raw jsonb),
  `papers` (pmid PK, title, abstract, journal, pub_date, doi), `trial_papers` (nct_id, pmid, ref_type),
  `chunks` (id, source_type, source_id, chunk_idx, content, embedding vector(768), fts tsvector generated,
  pub_date), `assessments` (id, created_at, input_hash, input jsonb null, as_of, data_as_of, result jsonb, is_demo bool),
  `usage_budget` (day, kind, used), `meta` (key PK, value — e.g. `trials_refreshed_at`). Indexes: HNSW on embedding, GIN on fts, btree on dates/indication.
- Enable RLS on all tables (no policies) so Supabase's public Data API exposes nothing.
- `migrate.py`: applies `sql/NNN_*.sql` in order, records applied files in a `_migrations` table.
- Create the Supabase project; put its **pooler** URL in `.env`; run migrate against local and Supabase.
**Check:** `uv run pytest tests/test_db.py` (insert/select a trial on local DB); migrate is idempotent (run twice).
**Explain:** Why `outcome_known_date` as its own column? What does RLS-with-no-policies do here?

### 1.3 ClinicalTrials.gov fetcher
**Why:** Raw data cached once means every later step is fast and reproducible offline.
**Files:** `priora/ctgov.py`, `scripts/fetch_trials.py`, `config/indications/nsclc.yaml`
**Do:**
- `nsclc.yaml`: `query_cond: "non-small cell lung cancer"`, biomarker list (EGFR, ALK, ROS1, KRAS, BRAF,
  MET, RET, HER2, NTRK, PD-L1), setting keywords (first-line, second-line, adjuvant, neoadjuvant,
  metastatic, locally advanced, maintenance), intervention classes (checkpoint inhibitor, TKI,
  chemotherapy, ADC, radiotherapy, surgery) with name patterns.
- Fetch **all statuses** (concurrency needs still-running trials), `query.term=AREA[StudyType]INTERVENTIONAL`,
  pageSize 1000, `nextPageToken`, retries with backoff, ~1 req/s. Include identification, status,
  sponsor, conditions, design, arms/interventions, eligibility, outcomes, references, description modules.
- Write `data/raw/nsclc_YYYYMMDD.jsonl`; print totalCount and lines written.
**Check:** lines written ≈ totalCount; spot-print one record's keys.
**Explain:** Why fetch all statuses when only finished trials have outcomes?

### 1.4 Normalise, classify, load
**Why:** One normaliser used everywhere prevents train/serve drift.
**Files:** `priora/models.py`, `priora/ctgov.py`, `priora/stop_reasons.py`, `scripts/load_trials.py`,
`tests/test_ctgov.py`, `tests/test_stop_reasons.py`
**Do:**
- `Trial` (full record) and `DesignInput` (design-only subset — Rule 2) Pydantic models; `to_design()`.
- Parse dates (`YYYY` / `YYYY-MM` / `YYYY-MM-DD` → date, keep precision); compute `outcome_known_date`
  and `outcome_date_approx` per Decisions log.
- Stop-reason rules (ordered, first match wins): accrual, safety, efficacy_futility, business_funding,
  investigator_site, regulatory, other, unknown (port from `reference/` if present).
- Upsert into `trials` in batches; set `meta.trials_refreshed_at` to the raw file's fetch date.
**Check:** tests pass (fixture record, partial dates, 8+ classifier cases); SQL:
`select overall_status, stop_category, count(*) from trials group by 1,2 order by 3 desc;`
**Explain:** Why does `DesignInput` exist as a separate type? Name one stop reason the rules might misfile.

### 1.5 Data check (you, with the coding agent's help)
**Why:** Understanding the data is the first thing a reviewer looks for.
**Files:** `scripts/data_report.py`, `docs/data_notes.md`, `data/label_check.csv`
**Do:**
- Report: trials by status and by first-submit year; % finished with exact vs approximate outcome dates;
  % `why_stopped` missing/vague; accrual-termination rate by year; trials with ≥1 reference PMID.
- Export 50 random terminated trials (why_stopped + predicted category) to `label_check.csv`;
  **you** mark correct/incorrect; record accuracy in data_notes.
- Count finished trials (and accrual terminations) per window: ≤ 2007, 2008–2013, 2014–2019.
- Decide: if < ~1,500 finished trials, note fallback (widen query or switch to breast cancer).
**Check:** `docs/data_notes.md` has the numbers, label accuracy, and a one-line go/no-go.
**Explain:** What's the base rate of recruitment failure, and why does it matter for every metric later?

## Week 2 — Precedents and backtest (no LLM)

### 2.1 As-of filters + leakage tests
**Why:** This is the project's core integrity guarantee; tests make it provable.
**Files:** `priora/asof.py`, `tests/test_asof.py`
**Do:**
- `knowable_trials(conn, as_of, indication, exclude)` → SQL filter per Rule 1.
- `concurrent_trials(conn, as_of, indication, exclude)`.
- `papers_before(as_of)` filter fragment for retrieval.
**Check:** tests with synthetic rows: never returns the assessed trial; never returns a trial whose
outcome is known after as_of; concurrent set correct at boundary dates.
**Explain:** Walk through the three leaks (self-match, hindsight, evidence) and which test catches each.

### 2.2 Similarity
**Why:** "Trials like this" must be explainable, not a black box.
**Files:** `priora/similarity.py`, `tests/test_similarity.py`
**Do:**
- Extract from `DesignInput` using the indication YAML: phases, biomarkers, setting, intervention classes,
  randomised, sponsor class.
- Candidates = knowable trials in same indication with overlapping phase. Score = weighted matches
  (biomarker 3, intervention class 2, setting 2, randomised 1, sponsor class 0.5) + scaled Postgres
  `ts_rank` on title/conditions/interventions. Return top-k with `reasons` ("same biomarker: EGFR").
- Weights live in YAML so they can be tuned in 2.5.
**Check:** tests on fixtures; print top-10 for 3 real trials and eyeball that reasons make sense.
**Explain:** Why structured matching + keywords instead of embeddings for trial similarity here?

### 2.3 Precedent report
**Why:** A transparent rate with uncertainty is the honest headline.
**Files:** `priora/precedents.py`, `priora/models.py`, `tests/test_precedents.py`
**Do:**
- **Rate definition (used here, in 2.4 and in 5.1):** denominator = knowable precedents that are
  completed or terminated-for-accrual; numerator = terminated-for-accrual. Other terminations
  (safety, funding, …) and withdrawn-before-enrolment trials are **excluded** from the rate and shown
  only as separate counts. `n_precedents` below means this denominator.
- `PrecedentReport`: n_precedents, accrual_terminations, rate + **Wilson 95% CI**, indication base rate
  as of the same date, counts by stop category (+ completed, withdrawn), n_concurrent,
  `too_few` flag (n < 20), top-k precedent list with outcome and reasons.
- **Mature view:** the same rate + CI using only precedents first submitted ≥ `mature_years` (YAML,
  default 5) before as_of; `n_mature`; `censoring_flag` when the two CIs don't overlap or n_mature < 20.
- `data_as_of` = `meta.trials_refreshed_at`.
**Check:** tests: Wilson CI against known values; n=0 and n<20 handled; a fixture where recent fast
failures inflate the all-precedents rate sets `censoring_flag`.
**Explain:** Why Wilson instead of ±1.96·√(p(1−p)/n)? Why show the base rate next to the rate?
Explain the censoring trap in one sentence and how the mature view addresses it.

### 2.4 Backtest harness
**Why:** Turns "it seems to work" into numbers, at zero quota cost.
**Files:** `scripts/backtest.py`, `priora/metrics.py`, `docs/results.md`
**Do:**
- For every finished trial (completed or terminated-for-accrual; exclude other terminations and
  withdrawn from the label, matching the 2.3 rate definition) with first_submit in a given window:
  precedent rate as of its first-submit date.
- Metrics: ROC-AUC, PR-AUC (with base rate), accrual rate in top quintile ÷ base rate (bootstrap CI),
  calibration by quintile — computed for **both** the all-precedents and the mature rate.
  Save per-trial rows to `data/backtest_<window>.parquet`.
- `--window 2008-2013` (tuning) and `--window 2014-2019` (test) flags.
**Check:** runs on tuning window; prints metrics table; < 10 min.
**Explain:** Why exclude trials terminated for non-recruitment reasons from the label?

### 2.5 Tune on 2008–2013, freeze, test once
**Why:** Tuning on your test set is the most common way evaluations lie.
**Files:** `config/indications/nsclc.yaml`, `docs/results.md`
**Do:**
- Try ≤ 4 variants on the tuning window (e.g., k=20 vs 50; with/without ts_rank; biomarker weight 3 vs 5;
  headline = all vs mature rate).
- Freeze the best in YAML; run the 2014–2019 window **once**; record both tables in results.md.
**Check:** results.md has variant table (tuning) + one test-window row, with target 1 status.
**Explain:** What would go wrong if you picked the variant using the 2014–2019 numbers?

## Week 3 — Evidence (RAG)

### 3.1 Linked papers
**Why:** Evidence tied to the precedent trials beats open-ended literature search for relevance and cost.
**Files:** `priora/pubmed.py`, `scripts/fetch_papers.py`, `tests/test_pubmed.py`
**Do:**
- PMIDs from each trial's `referencesModule` (keep type RESULT/BACKGROUND/DERIVED) + PubMed search
  for NCT IDs in `[si]` (batched OR queries). efetch XML in batches of 200: title, abstract (with labels),
  journal, pub date, DOI. Respect 3 req/s (10 with `NCBI_API_KEY`). Upsert `papers`, `trial_papers`.
**Check:** tests on a saved XML fixture; data_notes gets "% trials with ≥1 paper", papers count.
**Explain:** Why must papers also obey the as-of rule?

### 3.2 Chunk + embed (resumable)
**Why:** Embeddings power semantic retrieval; the free quota means it must resume cleanly.
**Files:** `priora/chunking.py`, `scripts/embed.py`, `tests/test_chunking.py`
**Do:**
- Chunks: one per abstract (split > ~5,000 chars), one summary chunk per trial (title, design, conditions,
  interventions — **no status/why_stopped**). Prefix each with its ID and title.
- Embed with `EMBED_MODEL`, `output_dimensionality=768`, task type document; L2-normalise; batch;
  pace to TPM; stop cleanly on daily quota; skip already-embedded chunks (query DB). Count against
  `usage_budget`.
- **Start the run tonight** and re-run each evening until done.
- `--dry-run` also estimates database size in MB (vectors ≈ 3 KB each + HNSW index + text + `trials.raw`)
  against the Supabase 500 MB cap; if over ~400 MB, shrink before embedding (fewer papers, shorter
  chunks, drop `raw`).
**Check:** `--dry-run` prints chunk count, estimated days and estimated MB; kill mid-run and re-run → no duplicates.
**Explain:** Why must trial summary chunks exclude status and stop reason?

### 3.3 Hybrid retrieval
**Why:** Keywords catch exact drug/gene names; vectors catch paraphrase; fusion gets both.
**Files:** `sql/002_retrieval.sql`, `priora/retrieval.py`, `tests/test_retrieval.py`
**Do:**
- SQL `match_chunks(query_text, query_embedding, as_of, source_ids, k, mode)`: vector top-40,
  keyword top-40 using websearch_to_tsquery with `&`→`|` (keep phrases/negations), RRF k=60, score
  cast to float8, `pub_date < as_of`, optional restriction to papers linked to given NCT IDs.
  `set hnsw.ef_search = 100`. Modes: keyword / vector / hybrid.
- `retrieval.py`: embed query (task type query), call function, return typed results.
**Check:** tests on local pgvector with tiny fixtures: NL question gets keyword hits; as-of excludes
future paper; each mode returns results.
**Explain:** Explain RRF in two sentences. Why OR instead of AND for the keyword branch?

### 3.4 Retrieval evaluation
**Why:** Evaluating retrieval separately is what separates RAG engineering from prompt tinkering.
**Files:** `scripts/eval_retrieval.py`, `docs/results.md`
**Do:**
- Auto ground truth: for ~200 trials with a RESULT paper, query = trial title + key design terms;
  relevant = its own RESULT paper(s). (Retriever test only — as-of not applied here.)
- Recall@5, Recall@10, MRR for keyword / vector / hybrid. Cache query embeddings to `data/`.
**Check:** results.md has the 3-mode table and the chosen default mode.
**Explain:** What does this eval *not* tell you about answer quality?

### 3.5 Grounded synthesis
**Why:** Generation is the last, smallest step — constrained to verified sources.
**Files:** `priora/synthesis.py`, `priora/citations.py`, `priora/budget.py`, `tests/test_synthesis.py`
**Do:**
- Context = PrecedentReport (as a small table cited `[STATS]`) + top retrieved chunks from papers linked
  to the top precedents, all as-of filtered. System prompt: cite `[NCT…]`/`[PMID:…]` only from the list,
  say so if evidence is thin, ≤ 250 words, no causal claims.
- If no chunks and too_few → return a template message, **no Gemini call**.
- `budget.consume(kind, limit)` (atomic upsert, resets midnight Pacific) before each call.
- `citations.py`: strip any ID not in sources and all DOIs; return removed list; grounded flag.
**Check:** tests with mocked Gemini (invented PMID removed; budget exhausted path; empty-evidence path);
one real call on a demo trial prints a cited summary.
**Explain:** Why validate citations in code instead of trusting the prompt?

## Week 4 — App and deploy

### 4.1 `assess()` orchestration
**Why:** One typed entry point = the future API endpoint.
**Files:** `priora/assess.py`, `priora/models.py`, `tests/test_assess.py`
**Do:** `assess(design: DesignInput, as_of, indication, live: bool) -> Assessment`: precedents →
retrieval → synthesis (if live) → (model score slot, filled in 5.4) → save to `assessments` → return with id.
Cache: identical input+as_of (keyed by `input_hash`) returns stored result. **Privacy:** the `input`
column is saved only when the design came from a public NCT record; blank-form runs store `input_hash`
only (`input` null) and keep free text (title, eligibility) out of `result`. CLI: `python -m priora.assess NCT… [--as-of]`.
**Check:** test with mocks; CLI on one real NCT prints JSON summary and an id.
**Explain:** Where in this flow could a leak sneak back in, and what stops it?

### 4.2 Input page
**Files:** `app/Home.py`, `app/pages/1_Assess.py`, `app/ui.py`
**Do:** NCT lookup (fetch → show **design fields only**, editable) or blank form; as-of date (default
first-submit date, or today for new drafts; warn if as-of is after the last data refresh); live run requires `APP_PASSCODE`; notice on the blank form: "Don't enter confidential protocol details — form text is not stored, but treat this as a public demo"; spinner; errors shown plainly.
**Check:** run locally; assess one trial via NCT and one via form.
**Explain:** Why show the fetched fields as editable instead of using them silently?

### 4.3 Assessment page
**Files:** `app/pages/2_Result.py`, `app/ui.py`
**Do:** headline "X of N earlier similar trials stopped for poor recruitment (rate, CI) vs base rate";
mature rate beside it with a short note when `censoring_flag` is set; "data as of <date>" label;
too-few warning; stop-reason breakdown; concurrent count; precedent table (outcome, reasons, links);
summary with clickable citations and snippets; "associations, not causes" note; for past trials a
**Reveal actual outcome** toggle. URL param `?id=`.
**Check:** screenshot of one high-risk and one low-risk trial.
**Explain:** Which number on this page would you defend first in an interview, and how?

### 4.4 Demo mode
**Files:** `scripts/build_demo.py`, `app/pages/0_Demo.py`
**Do:** choose 8–10 test-window trials (mix: terminated-for-accrual, completed, a too-few case);
build live assessments over 1–2 days of quota with `is_demo=true`; demo page lists them with outcome
revealed; zero Gemini calls when viewing.
**Check:** demo page works with `GEMINI_API_KEY` unset.
**Explain:** Why is a cached demo more honest *and* cheaper than a live public demo?

### 4.5 Deploy
**Files:** `requirements.txt` (exported by uv), `.streamlit/config.toml`, `.github/workflows/keepalive.yml`, `README.md`
**Do:** Streamlit Community Cloud (public), secrets in its UI; Supabase pooler URL; keep-alive workflow
runs `select 1` every 3 days (note: GitHub disables scheduled workflows after 60 days without repo
activity — any commit re-enables). Smoke-test demo + passcode live run.
**Check:** public URL loads demo; live run works; keep-alive manual dispatch succeeds.
**Explain:** List every free-tier limit this deployment depends on.

## Week 5 — ML model

### 5.1 Feature table
**Files:** `priora/features.py`, `scripts/build_features.py`, `tests/test_features.py`
**Do:** design-only features (phase, randomised, masking, model, sponsor class, biomarker flags,
setting, intervention classes, n arms, eligibility length, inclusion/exclusion counts, age limits) +
as-of features (precedent rate, n precedents, n concurrent) computed at each trial's first-submit date.
Same label as 2.4. Save `data/features.parquet` with `split` column (train ≤ 2011, tune 2012–2013,
test 2014–2019; adjust if 1.5 showed a window is too thin, and note it).
**Check:** test asserts no forbidden columns (Rule 2) and that as-of features for a trial ignore later trials.
**Explain:** Why is "precedent rate" a legitimate feature only because of the as-of rule?

### 5.2 Logistic regression
**Files:** `scripts/train.py`, `docs/results.md`
**Do:** standardised LR (class_weight balanced *or* not — compare on tune split), fit on train+tune
after choosing, evaluate on test: ROC-AUC, PR-AUC, Brier, top-quintile lift, calibration; coefficient
table. Compare with precedent-rate-only baseline.
**Check:** results.md row for LR vs baseline with CIs.
**Explain:** Interpret your two largest coefficients — and say why they're not causal.

### 5.3 LightGBM challenger
**Files:** `scripts/train.py`, `notebooks/shap.ipynb` (dev), `docs/results.md`
**Do:** small LightGBM (early stopping on tune split), same test metrics; SHAP summary plot (dev only).
Decision rule written **before** looking: keep LightGBM only if test PR-AUC beats LR and CIs don't overlap
heavily; otherwise ship LR.
**Check:** results.md has both rows + the decision sentence.
**Explain:** Why pre-register the decision rule?

### 5.4 Serve the winner
**Files:** `priora/model.py`, `priora/assess.py`, `app/pages/2_Result.py`, `models/` (artifact), `tests/test_model.py`
**Do:** export (LR → JSON weights + scaler; LightGBM → model file, drivers via `pred_contrib`);
`score(design, as_of)` → probability + top drivers as odds multipliers; show beside the precedent rate
with the association note. App deps stay small (no shap in requirements.txt).
**Check:** test reproduces a training-time prediction exactly; result page shows score + drivers.
**Explain:** What does an odds multiplier of 1.4 mean for a driver?

### 5.5 End-to-end evaluation
**Files:** `scripts/eval_e2e.py`, `docs/results.md`
**Do:** 30 test-window trials (stratified by outcome): full live assessment over ~2 days; record target 1
(from 2.5/5.2), target 2 (citations removed / total, grounded %), target 3 (latency p50/p90, cached).
Manually read 10 summaries: does each cited source say what the summary claims? Note failures.
**Check:** results.md "Targets" table filled with pass/fail.
**Explain:** Which target was hardest to meet, and what would you change first?

## Week 6 — Write-up, hardening, buffer

### 6.1 README + model/data card
**Files:** `README.md`, `docs/model_card.md`
**Do:** problem; architecture (mermaid); the as-of design with the worked example; results tables;
limitations (registry edits, vague stop reasons, free-tier sleep, NSCLC only); how to run; screenshots/GIF.
**Check:** a stranger could run the demo and understand the results from README alone.

### 6.2 Hardening
**Files:** as needed in `priora/`, `app/`
**Do:** friendly errors (CT.gov down, quota exhausted, invalid NCT); input validation; logging; pin deps;
research-use disclaimer; `ruff` clean; coverage of `asof`, `citations`, `precedents` ≥ 90%.
**Check:** CI green; manual run of each error path.

### 6.3 Buffer
Catch up on any slipped step. If none slipped, do 6.4 early.

### 6.4 Stretch (pick one)
- **FastAPI wrapper:** `api/main.py` exposing `POST /assess` → proves the core is UI-agnostic.
- **Second-indication dry run:** `config/indications/breast.yaml`, fetch + load + `data_report.py` only.

### 6.5 Retrospective
**Files:** `docs/next.md`, `LEARNING.md`
**Do:** what worked, what didn't, numbers vs targets; decide on next options (second indication, PDF
upload, FastAPI + Next.js, accounts) with rough effort each.
**Explain:** Give your 2-minute interview pitch for this project.
