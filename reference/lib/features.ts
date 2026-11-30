// Feature extraction shared by training and serving.
// Only fields fixed at registration are used. Deliberately EXCLUDED because ClinicalTrials.gov
// rewrites them after a trial ends (they leak the outcome): enrollment (becomes ACTUAL),
// completion/primary-completion dates and duration, number of sites, results fields.
import type { TrialInput } from "./trial.ts";

type Spec = { name: string; group: string };

const PHASES = ["EARLY_PHASE1", "PHASE1", "PHASE2", "PHASE3", "PHASE4"];
const MODELS = ["SINGLE_GROUP", "PARALLEL", "CROSSOVER", "SEQUENTIAL", "FACTORIAL"];
const PURPOSES = ["TREATMENT", "SUPPORTIVE_CARE", "PREVENTION", "DIAGNOSTIC"];
const ITYPES = ["DRUG", "BIOLOGICAL", "RADIATION", "PROCEDURE", "DEVICE", "BEHAVIORAL", "GENETIC", "DIETARY_SUPPLEMENT"];
const MASKING: Record<string, number> = { NONE: 0, SINGLE: 1, DOUBLE: 2, TRIPLE: 3, QUADRUPLE: 4 };

const CONDITION_GROUPS: [string, RegExp][] = [
  ["lung", /lung|nsclc|sclc|mesothelioma/i],
  ["breast", /breast/i],
  ["heme", /leuk|lymphom|myelom|myelodysplas|hodgkin|hematolog|myeloprolif/i],
  ["gi", /colorect|colon|rectal|gastr|esophag|oesophag|pancrea|liver|hepatocell|biliar|cholangio|anal/i],
  ["gu", /prostat|bladder|urothel|renal|kidney|testic/i],
  ["gyn", /ovar|cervi|endometri|uter|vulv/i],
  ["cns", /glioma|glioblastoma|brain|astrocytom|medulloblastom|cns/i],
  ["skin", /melanom|skin|basal cell|merkel/i],
  ["sarcoma", /sarcom|gist|osteosarc|ewing/i],
  ["head_neck", /head and neck|oral|laryn|pharyn|nasopharyn|thyroid|salivary/i],
];
const ADVANCED = /metasta|advanced|refractory|relapsed|recurren|unresectable|stage iv/i;
// Case-sensitive on purpose: gene symbols are upper case, and /i would match the word "met".
const BIOMARKER = /\b(EGFR|ALK|ROS1|BRAF|KRAS|NRAS|HER2|ERBB2|BRCA[12]?|MSI-H|dMMR|PD-L1|NTRK|RET|MET|FGFR\d?|IDH[12]?|FLT3|NPM1|PIK3CA|ESR1|CLDN18|TROP2|KIT|PDGFRA)\b/;
const IMMUNO_CHECKPOINT = /pembrolizumab|nivolumab|atezolizumab|durvalumab|ipilimumab|cemiplimab|avelumab|tislelizumab|toripalimab|sintilimab|camrelizumab|dostarlimab|retifanlimab|tremelimumab|anti-?PD-?L?1|CTLA-?4/i;
const CELL_THERAPY = /CAR[- ]?T|chimeric antigen|cell therapy|TIL\b|tumor[- ]infiltrating lymph|NK cell|dendritic cell vaccine/i;

export const FEATURES: Spec[] = [
  ...PHASES.map((p) => ({ name: `phase_${p.toLowerCase()}`, group: "phase" })),
  { name: "alloc_randomized", group: "allocation" },
  ...MODELS.map((m) => ({ name: `model_${m.toLowerCase()}`, group: "design_model" })),
  { name: "masking_level", group: "masking" },
  ...PURPOSES.map((p) => ({ name: `purpose_${p.toLowerCase()}`, group: "purpose" })),
  { name: "sponsor_industry", group: "sponsor" },
  { name: "sponsor_nih_fed", group: "sponsor" },
  { name: "sponsor_academic_other", group: "sponsor" },
  ...ITYPES.map((t) => ({ name: `itype_${t.toLowerCase()}`, group: "intervention_type" })),
  { name: "n_interventions", group: "n_interventions" },
  { name: "checkpoint_inhibitor", group: "checkpoint_inhibitor" },
  { name: "cell_therapy", group: "cell_therapy" },
  { name: "n_arms", group: "n_arms" },
  { name: "n_primary_outcomes", group: "n_primary_outcomes" },
  { name: "elig_log_chars", group: "eligibility_length" },
  { name: "elig_n_inclusion", group: "inclusion_count" },
  { name: "elig_n_exclusion", group: "exclusion_count" },
  { name: "biomarker_selected", group: "biomarker_selected" },
  { name: "healthy_volunteers", group: "healthy_volunteers" },
  { name: "min_age", group: "age_range" },
  { name: "max_age", group: "age_range" },
  ...CONDITION_GROUPS.map(([g]) => ({ name: `cond_${g}`, group: "tumour_type" })),
  { name: "cond_advanced", group: "disease_setting" },
  { name: "n_conditions", group: "n_conditions" },
  { name: "start_year", group: "start_year" },
];
export const FEATURE_NAMES = FEATURES.map((f) => f.name);

export const GROUP_LABELS: Record<string, string> = {
  phase: "Phase", allocation: "Randomisation", design_model: "Design model", masking: "Masking",
  purpose: "Primary purpose", sponsor: "Lead sponsor class", intervention_type: "Intervention types",
  n_interventions: "Number of interventions", checkpoint_inhibitor: "Checkpoint inhibitor",
  cell_therapy: "Cell therapy", n_arms: "Number of arms", n_primary_outcomes: "Primary outcomes",
  eligibility_length: "Eligibility text length", inclusion_count: "Inclusion criteria count",
  exclusion_count: "Exclusion criteria count", biomarker_selected: "Biomarker-selected population",
  healthy_volunteers: "Healthy volunteers", age_range: "Age range", tumour_type: "Tumour type",
  disease_setting: "Advanced/relapsed setting", n_conditions: "Number of conditions", start_year: "Start year",
};

/** Count bulleted/numbered items in each section of CT.gov-style eligibility text. */
export function countCriteria(text: string | undefined): { inc: number; exc: number } {
  if (!text) return { inc: NaN, exc: NaN };
  const parts = text.split(/exclusion criteria\s*:?/i);
  const count = (s: string | undefined) => {
    if (!s) return 0;
    const lines = s.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const bullets = lines.filter((l) => /^(\*|-|•|·|\d+[.)]|[a-z][.)])\s+/i.test(l));
    const body = lines.filter((l) => !/inclusion criteria\s*:?$/i.test(l));
    return bullets.length > 0 ? bullets.length : body.length;
  };
  return { inc: count(parts[0]), exc: parts.length > 1 ? count(parts.slice(1).join(" ")) : 0 };
}

export type Featurized = { x: number[]; missing: string[]; display: Record<string, string> };

export function featurize(t: TrialInput): Featurized {
  const v: Record<string, number> = {};
  const missing: string[] = [];
  const display: Record<string, string> = {};
  const oneHot = (group: string, prefix: string, options: string[], value: string | undefined) => {
    for (const o of options) v[`${prefix}_${o.toLowerCase()}`] = value === o ? 1 : 0;
    if (!value) missing.push(group);
    display[group] = value ?? "not provided";
  };

  for (const p of PHASES) v[`phase_${p.toLowerCase()}`] = t.phases.includes(p) ? 1 : 0;
  if (!t.phases.length) missing.push("phase");
  display.phase = t.phases.join("/") || "not provided";

  v.alloc_randomized = t.allocation === undefined ? NaN : t.allocation === "RANDOMIZED" ? 1 : 0;
  if (t.allocation === undefined) missing.push("allocation");
  display.allocation = t.allocation ?? "not provided";

  oneHot("design_model", "model", MODELS, t.interventionModel);
  v.masking_level = t.masking !== undefined && t.masking in MASKING ? MASKING[t.masking] : NaN;
  if (Number.isNaN(v.masking_level)) missing.push("masking");
  display.masking = t.masking ?? "not provided";
  oneHot("purpose", "purpose", PURPOSES, t.primaryPurpose);

  const sc = t.sponsorClass;
  v.sponsor_industry = sc === "INDUSTRY" ? 1 : 0;
  v.sponsor_nih_fed = sc === "NIH" || sc === "FED" ? 1 : 0;
  v.sponsor_academic_other = sc === "OTHER" ? 1 : 0;
  if (!sc) missing.push("sponsor");
  display.sponsor = sc ?? "not provided";

  for (const it of ITYPES) v[`itype_${it.toLowerCase()}`] = t.interventionTypes.includes(it) ? 1 : 0;
  display.intervention_type = t.interventionTypes.join(", ") || "not provided";
  if (!t.interventionTypes.length) missing.push("intervention_type");
  const nInt = Math.max(t.interventionNames.length, t.interventionTypes.length);
  v.n_interventions = nInt || NaN;
  display.n_interventions = nInt ? String(nInt) : "not provided";
  const names = t.interventionNames.join(" | ");
  v.checkpoint_inhibitor = IMMUNO_CHECKPOINT.test(names) ? 1 : 0;
  v.cell_therapy = CELL_THERAPY.test(names) ? 1 : 0;
  display.checkpoint_inhibitor = v.checkpoint_inhibitor ? "yes" : "no";
  display.cell_therapy = v.cell_therapy ? "yes" : "no";

  v.n_arms = t.nArms ?? NaN;
  display.n_arms = t.nArms !== undefined ? String(t.nArms) : "not provided";
  v.n_primary_outcomes = t.nPrimaryOutcomes ?? NaN;
  display.n_primary_outcomes = t.nPrimaryOutcomes !== undefined ? String(t.nPrimaryOutcomes) : "not provided";

  const el = t.eligibilityCriteria;
  const { inc, exc } = countCriteria(el);
  v.elig_log_chars = el ? Math.log1p(el.length) : NaN;
  v.elig_n_inclusion = inc;
  v.elig_n_exclusion = exc;
  if (!el) missing.push("eligibility");
  display.eligibility_length = el ? `${el.length} chars` : "not provided";
  display.inclusion_count = Number.isNaN(inc) ? "not provided" : String(inc);
  display.exclusion_count = Number.isNaN(exc) ? "not provided" : String(exc);
  const bm = `${t.conditions.join(" ")} ${t.title ?? ""} ${el ?? ""}`.match(BIOMARKER);
  v.biomarker_selected = bm ? 1 : 0;
  display.biomarker_selected = bm ? `yes (${bm[1]})` : "no";
  v.healthy_volunteers = t.healthyVolunteers === undefined ? NaN : t.healthyVolunteers ? 1 : 0;
  display.healthy_volunteers = t.healthyVolunteers === undefined ? "not provided" : String(t.healthyVolunteers);
  v.min_age = t.minAgeYears ?? NaN;
  v.max_age = t.maxAgeYears ?? NaN;
  display.age_range = `${t.minAgeYears ?? "?"}–${t.maxAgeYears ?? "no max"} years`;

  const condText = `${t.conditions.join(" | ")} ${t.title ?? ""}`;
  const hits: string[] = [];
  for (const [g, re] of CONDITION_GROUPS) {
    v[`cond_${g}`] = re.test(condText) ? 1 : 0;
    if (v[`cond_${g}`]) hits.push(g);
  }
  if (!t.conditions.length) missing.push("conditions");
  display.tumour_type = hits.join(", ") || "other/unspecified";
  v.cond_advanced = ADVANCED.test(condText) ? 1 : 0;
  display.disease_setting = v.cond_advanced ? "advanced/relapsed" : "not stated";
  v.n_conditions = t.conditions.length || NaN;
  display.n_conditions = String(t.conditions.length);
  v.start_year = t.startYear ?? NaN;
  display.start_year = t.startYear ? String(t.startYear) : "not provided";

  const x = FEATURE_NAMES.map((n) => {
    if (!(n in v)) throw new Error(`feature ${n} not computed`);
    return v[n];
  });
  return { x, missing: [...new Set(missing)], display };
}
