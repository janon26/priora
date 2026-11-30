// Classify ClinicalTrials.gov `whyStopped` free text. Rules are ordered: first match wins,
// so "slow accrual due to lack of funding" counts as accrual.

export type StopCategory =
  | "accrual" | "safety" | "efficacy_futility" | "business_funding"
  | "investigator_site" | "regulatory" | "other" | "unknown";

const RULES: [StopCategory, RegExp][] = [
  ["accrual", /accru|enrol|recruit|slow|low (participant|patient|subject)|(insufficient|lack of|few|no) (number of )?(eligible )?(participant|patient|subject|candidate)|poor (accrual|enrol|recruit)/i],
  ["safety", /toxicit|safety|adverse|death|side[- ]effect/i],
  ["efficacy_futility", /futil|efficacy|lack of (benefit|response|activity|effect)|interim analysis|ineffective|no benefit|endpoint|DSMB|data (and )?safety monitoring/i],
  ["business_funding", /fund|sponsor|business|commercial|company|financ|portfolio|strateg|supply|budget|acquisition|merger/i],
  ["investigator_site", /investigator|\bPI\b|staff|site (closed|closure)|institution|logistic|left the/i],
  ["regulatory", /\bFDA\b|regulator|\bIRB\b|ethic|approval|clinical hold/i],
];

export function categorizeWhyStopped(text: string | undefined | null): StopCategory {
  const t = (text ?? "").trim();
  if (!t) return "unknown";
  for (const [cat, re] of RULES) if (re.test(t)) return cat;
  return "other";
}

/**
 * Training label. Default target = "terminated because of poor accrual", the failure a PI can act on.
 *  1 = TERMINATED with accrual reason; 0 = COMPLETED; null = excluded
 *  (withdrawn, suspended, still running, or terminated for non-accrual reasons).
 * mode "any" reproduces the original plan's broader target (any termination) for comparison.
 */
export function labelFor(status: string | undefined, whyStopped: string | undefined, mode: "accrual" | "any" = "accrual"): 0 | 1 | null {
  if (status === "COMPLETED") return 0;
  if (status !== "TERMINATED") return null;
  if (mode === "any") return 1;
  return categorizeWhyStopped(whyStopped) === "accrual" ? 1 : null;
}
