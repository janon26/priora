// Download interventional oncology trials with a final status from ClinicalTrials.gov API v2.
//   node --experimental-strip-types scripts/fetch_trials.ts --cond cancer --max 40000
// Writes data/trials.jsonl (one study per line). No API key needed. ~1 request/second.
import { createWriteStream, mkdirSync } from "node:fs";
import { parseArgs } from "node:util";

const { values: a } = parseArgs({
  options: {
    cond: { type: "string", default: "cancer" },
    statuses: { type: "string", default: "COMPLETED,TERMINATED,WITHDRAWN,SUSPENDED" },
    max: { type: "string", default: "40000" },
    out: { type: "string", default: "data/trials.jsonl" },
  },
});

const FIELDS = [
  "protocolSection.identificationModule", "protocolSection.statusModule",
  "protocolSection.sponsorCollaboratorsModule", "protocolSection.conditionsModule",
  "protocolSection.designModule", "protocolSection.armsInterventionsModule",
  "protocolSection.outcomesModule", "protocolSection.eligibilityModule",
  "protocolSection.descriptionModule.briefSummary",
].join(",");

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function getPage(token: string | undefined, useFields: boolean): Promise<any> {
  const p = new URLSearchParams({
    "query.cond": a.cond!, "query.term": "AREA[StudyType]INTERVENTIONAL",
    "filter.overallStatus": a.statuses!, pageSize: "1000", format: "json", countTotal: "true",
  });
  if (useFields) p.set("fields", FIELDS);
  if (token) p.set("pageToken", token);
  for (let attempt = 0; ; attempt++) {
    const r = await fetch(`https://clinicaltrials.gov/api/v2/studies?${p}`, { headers: { Accept: "application/json" } });
    if (r.ok) return r.json();
    if (r.status === 400 && useFields) {
      console.warn("API rejected the fields list; retrying with full records (larger download).");
      return getPage(token, false);
    }
    if (attempt >= 5 || (r.status < 500 && r.status !== 429)) throw new Error(`CT.gov ${r.status}: ${(await r.text()).slice(0, 300)}`);
    await sleep(2000 * 2 ** attempt);
  }
}

mkdirSync("data", { recursive: true });
const out = createWriteStream(a.out!);
const max = Number(a.max);
let token: string | undefined, n = 0, useFields = true;
do {
  let page = await getPage(token, useFields);
  if (n === 0) {
    if (page.totalCount !== undefined) console.log(`matching studies: ${page.totalCount}`);
    // contract check: if the field filter silently dropped modules, refetch full records
    if (page.studies?.length && !page.studies[0].protocolSection?.designModule) {
      console.warn("fields filter returned incomplete records; switching to full records");
      useFields = false;
      page = await getPage(token, false);
    }
  }
  for (const s of page.studies ?? []) {
    if (n >= max) break;
    out.write(JSON.stringify(s) + "\n");
    n++;
  }
  token = page.nextPageToken;
  process.stdout.write(`\rfetched ${n}`);
  await sleep(1000);
} while (token && n < max);
out.end();
console.log(`\nwrote ${n} studies to ${a.out}`);
