// Chunking for retrieval. gemini-embedding-001 reads at most 2,048 tokens per input and silently
// truncates the rest, so chunks are capped well below that (~6,000 chars ≈ 1,500 tokens).
import type { TrialInput } from "./trial.ts";
import { categorizeWhyStopped } from "./whyStopped.ts";

export function splitText(text: string, maxChars = 6000, overlap = 300): string[] {
  const t = text.trim();
  if (t.length <= maxChars) return t ? [t] : [];
  const out: string[] = [];
  let start = 0;
  while (start < t.length) {
    let end = Math.min(start + maxChars, t.length);
    if (end < t.length) {
      const para = t.lastIndexOf("\n", end);
      const sent = t.lastIndexOf(". ", end);
      const cut = Math.max(para, sent);
      if (cut > start + maxChars / 2) end = cut + 1;
    }
    out.push(t.slice(start, end).trim());
    if (end >= t.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return out;
}

export function trialChunks(t: TrialInput): string[] {
  const head = `[${t.nctId}] ${t.title ?? ""}`.trim();
  const stop = t.overallStatus === "TERMINATED" || t.overallStatus === "WITHDRAWN" || t.overallStatus === "SUSPENDED"
    ? ` — why stopped: ${t.whyStopped ?? "not stated"} (category: ${categorizeWhyStopped(t.whyStopped)})` : "";
  const summary = [
    head,
    `Status: ${t.overallStatus ?? "?"}${stop}`,
    `Phase: ${t.phases.join("/") || "NA"}; allocation: ${t.allocation ?? "?"}; model: ${t.interventionModel ?? "?"}; masking: ${t.masking ?? "?"}; sponsor class: ${t.sponsorClass ?? "?"}; start: ${t.startYear ?? "?"}`,
    `Conditions: ${t.conditions.join("; ")}`,
    `Interventions: ${t.interventionNames.join("; ")}`,
    t.briefSummary ? `Summary: ${t.briefSummary}` : "",
  ].filter(Boolean).join("\n");
  const chunks = splitText(summary);
  if (t.eligibilityCriteria) {
    for (const part of splitText(t.eligibilityCriteria, 5500)) chunks.push(`${head} — eligibility criteria\n${part}`);
  }
  return chunks;
}
