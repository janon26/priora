// One input shape for both a ClinicalTrials.gov record and a draft protocol form.
// Training (scripts/build_dataset.ts) and serving (/api/predict) both go through this file,
// so features cannot drift between the two.

export type TrialInput = {
  nctId?: string;
  title?: string;
  overallStatus?: string;          // COMPLETED | TERMINATED | WITHDRAWN | SUSPENDED | RECRUITING ...
  whyStopped?: string;
  // ---- registration-time design fields (used as model features) ----
  phases: string[];                // EARLY_PHASE1 | PHASE1 | PHASE2 | PHASE3 | PHASE4 | NA
  allocation?: string;             // RANDOMIZED | NON_RANDOMIZED | NA
  interventionModel?: string;      // SINGLE_GROUP | PARALLEL | CROSSOVER | SEQUENTIAL | FACTORIAL
  masking?: string;                // NONE | SINGLE | DOUBLE | TRIPLE | QUADRUPLE
  primaryPurpose?: string;         // TREATMENT | SUPPORTIVE_CARE | PREVENTION | DIAGNOSTIC | ...
  sponsorClass?: string;           // INDUSTRY | NIH | FED | OTHER | OTHER_GOV | NETWORK | INDIV ...
  conditions: string[];
  interventionTypes: string[];     // DRUG | BIOLOGICAL | RADIATION | PROCEDURE | DEVICE | BEHAVIORAL | ...
  interventionNames: string[];
  nArms?: number;
  nPrimaryOutcomes?: number;
  eligibilityCriteria?: string;
  healthyVolunteers?: boolean;
  minAgeYears?: number;
  maxAgeYears?: number;
  startYear?: number;
  // ---- display only: rewritten after a trial ends, so NEVER used as features ----
  enrollment?: { count?: number; type?: string };
  briefSummary?: string;
};

export function parseAgeYears(s: unknown): number | undefined {
  if (typeof s !== "string") return undefined;
  const m = s.match(/([\d.]+)\s*(year|month|week|day|hour|minute)/i);
  if (!m) return undefined;
  const v = Number(m[1]);
  const unit = m[2].toLowerCase();
  const per: Record<string, number> = { year: 1, month: 1 / 12, week: 1 / 52, day: 1 / 365, hour: 1 / 8760, minute: 1 / 525600 };
  return Math.round(v * per[unit] * 100) / 100;
}

const arr = (v: unknown): any[] => (Array.isArray(v) ? v : []);
const year = (d: unknown) => (typeof d === "string" && /^\d{4}/.test(d) ? Number(d.slice(0, 4)) : undefined);

/** Normalise a ClinicalTrials.gov API v2 study object. */
export function fromCtgov(study: any): TrialInput {
  const ps = study?.protocolSection ?? {};
  const id = ps.identificationModule ?? {};
  const st = ps.statusModule ?? {};
  const de = ps.designModule ?? {};
  const di = de.designInfo ?? {};
  const ai = ps.armsInterventionsModule ?? {};
  const el = ps.eligibilityModule ?? {};
  const interventions = arr(ai.interventions);
  return {
    nctId: id.nctId,
    title: id.officialTitle ?? id.briefTitle,
    overallStatus: st.overallStatus,
    whyStopped: st.whyStopped,
    phases: arr(de.phases).map(String),
    allocation: di.allocation,
    interventionModel: di.interventionModel,
    masking: di.maskingInfo?.masking,
    primaryPurpose: di.primaryPurpose,
    sponsorClass: ps.sponsorCollaboratorsModule?.leadSponsor?.class,
    conditions: arr(ps.conditionsModule?.conditions).map(String),
    interventionTypes: [...new Set(interventions.map((i) => String(i.type ?? "")).filter(Boolean))],
    interventionNames: interventions.map((i) => String(i.name ?? "")).filter(Boolean),
    nArms: ai.armGroups ? arr(ai.armGroups).length : undefined,
    nPrimaryOutcomes: ps.outcomesModule?.primaryOutcomes ? arr(ps.outcomesModule.primaryOutcomes).length : undefined,
    eligibilityCriteria: el.eligibilityCriteria,
    healthyVolunteers: typeof el.healthyVolunteers === "boolean" ? el.healthyVolunteers : undefined,
    minAgeYears: parseAgeYears(el.minimumAge),
    maxAgeYears: parseAgeYears(el.maximumAge),
    startYear: year(st.startDateStruct?.date),
    enrollment: de.enrollmentInfo ? { count: de.enrollmentInfo.count, type: de.enrollmentInfo.type } : undefined,
    briefSummary: ps.descriptionModule?.briefSummary,
  };
}

/** Validate a draft-protocol form submission into a TrialInput. Throws on bad input. */
export function fromDraft(body: any): TrialInput {
  if (!body || typeof body !== "object") throw new Error("draft must be an object");
  const strArr = (v: unknown, name: string) => {
    if (v === undefined) return [];
    if (!Array.isArray(v) || !v.every((s) => typeof s === "string")) throw new Error(`${name} must be a string array`);
    return v.slice(0, 50) as string[];
  };
  const optStr = (v: unknown, name: string) => {
    if (v === undefined || v === null || v === "") return undefined;
    if (typeof v !== "string") throw new Error(`${name} must be a string`);
    return v.trim().toUpperCase();
  };
  const optNum = (v: unknown, name: string) => {
    if (v === undefined || v === null || v === "") return undefined;
    const n = Number(v);
    if (!Number.isFinite(n)) throw new Error(`${name} must be a number`);
    return n;
  };
  const elig = body.eligibilityCriteria;
  if (elig !== undefined && (typeof elig !== "string" || elig.length > 40000)) throw new Error("eligibilityCriteria must be text under 40k chars");
  return {
    title: typeof body.title === "string" ? body.title.slice(0, 500) : undefined,
    phases: strArr(body.phases, "phases").map((s) => s.toUpperCase()),
    allocation: optStr(body.allocation, "allocation"),
    interventionModel: optStr(body.interventionModel, "interventionModel"),
    masking: optStr(body.masking, "masking"),
    primaryPurpose: optStr(body.primaryPurpose, "primaryPurpose"),
    sponsorClass: optStr(body.sponsorClass, "sponsorClass"),
    conditions: strArr(body.conditions, "conditions"),
    interventionTypes: strArr(body.interventionTypes, "interventionTypes").map((s) => s.toUpperCase()),
    interventionNames: strArr(body.interventionNames, "interventionNames"),
    nArms: optNum(body.nArms, "nArms"),
    nPrimaryOutcomes: optNum(body.nPrimaryOutcomes, "nPrimaryOutcomes"),
    eligibilityCriteria: elig,
    healthyVolunteers: typeof body.healthyVolunteers === "boolean" ? body.healthyVolunteers : undefined,
    minAgeYears: optNum(body.minAgeYears, "minAgeYears"),
    maxAgeYears: optNum(body.maxAgeYears, "maxAgeYears"),
    startYear: optNum(body.startYear, "startYear") ?? new Date().getFullYear(),
  };
}
