// data/trials.jsonl -> training CSV + RAG docs + trial_facts, all via the SAME lib/ code the API uses.
//   node --experimental-strip-types scripts/build_dataset.ts [--label accrual|any]
import { createReadStream, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";
import { fromCtgov } from "../lib/trial.ts";
import { FEATURE_NAMES, featurize } from "../lib/features.ts";
import { categorizeWhyStopped, labelFor } from "../lib/whyStopped.ts";
import { trialChunks } from "../lib/chunk.ts";

const { values: a } = parseArgs({ options: { in: { type: "string", default: "data/trials.jsonl" }, label: { type: "string", default: "accrual" } } });
const mode = a.label === "any" ? "any" : "accrual";

const csv: string[] = [["nct_id", "split_year", "label", ...FEATURE_NAMES].join(",")];
const facts: string[] = [];
const docs: string[] = [];
const counts: Record<string, number> = {};
const bump = (k: string) => (counts[k] = (counts[k] ?? 0) + 1);

for await (const line of createInterface({ input: createReadStream(a.in!) })) {
  if (!line.trim()) continue;
  const t = fromCtgov(JSON.parse(line));
  if (!t.nctId || !t.overallStatus) continue;
  const cat = t.overallStatus === "COMPLETED" ? null : categorizeWhyStopped(t.whyStopped);
  bump(`status:${t.overallStatus}${cat ? `:${cat}` : ""}`);

  facts.push(JSON.stringify({
    nct_id: t.nctId, overall_status: t.overallStatus, why_stopped: t.whyStopped ?? null, stop_category: cat,
    phases: t.phases, sponsor_class: t.sponsorClass ?? null, start_year: t.startYear ?? null,
    search_text: [t.title, ...t.conditions, ...t.interventionNames, featurize(t).display.biomarker_selected].join(" | ").slice(0, 4000),
  }));
  docs.push(JSON.stringify({
    doc_id: t.nctId, doc_type: "TRIAL", title: t.title ?? t.nctId, url: `https://clinicaltrials.gov/study/${t.nctId}`,
    metadata: { status: t.overallStatus, phases: t.phases, why_stopped: t.whyStopped, stop_category: cat, start_year: t.startYear },
    chunks: trialChunks(t),
  }));

  const y = labelFor(t.overallStatus, t.whyStopped, mode);
  if (y === null || !t.startYear) continue;
  bump(`label:${y}`);
  const { x } = featurize(t);
  csv.push([t.nctId, t.startYear, y, ...x.map((v) => (Number.isNaN(v) ? "" : String(v)))].join(","));
}

writeFileSync("data/train.csv", csv.join("\n") + "\n");
writeFileSync("data/feature_names.json", JSON.stringify(FEATURE_NAMES));
writeFileSync("data/trial_facts.jsonl", facts.join("\n") + "\n");
writeFileSync("data/docs_trials.jsonl", docs.join("\n") + "\n");
console.log(`label mode: ${mode}`);
console.table(Object.fromEntries(Object.entries(counts).sort()));
console.log(`train rows: ${csv.length - 1}; docs: ${docs.length}`);
