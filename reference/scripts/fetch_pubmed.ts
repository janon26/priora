// Oncology trial abstracts straight from PubMed E-utilities (replaces the undocumented HF dataset,
// which lacked dates/journals). Keeps PMID, title, abstract, journal, year, DOI and linked NCT ids.
//   node --experimental-strip-types scripts/fetch_pubmed.ts --max 3000 [--email you@x.org]
// Optional NCBI_API_KEY env raises the rate limit from 3 to 10 requests/second.
import { writeFileSync, mkdirSync } from "node:fs";
import { parseArgs } from "node:util";
import { splitText } from "../lib/chunk.ts";

const { values: a } = parseArgs({
  options: {
    term: { type: "string", default: '(neoplasms[mh]) AND (clinical trial[pt] OR "early termination"[tiab] OR accrual[tiab] OR "trial feasibility"[tiab]) AND hasabstract AND 2010:3000[dp] AND english[la]' },
    max: { type: "string", default: "3000" },
    email: { type: "string", default: "" },
    out: { type: "string", default: "data/docs_pubmed.jsonl" },
  },
});
const EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils";
const key = process.env.NCBI_API_KEY;
const common = { tool: "trialrisk-prototype", ...(a.email ? { email: a.email } : {}), ...(key ? { api_key: key } : {}) };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const gap = key ? 120 : 400;

async function post(path: string, params: Record<string, string>): Promise<string> {
  for (let attempt = 0; ; attempt++) {
    const r = await fetch(`${EU}/${path}`, { method: "POST", body: new URLSearchParams({ ...common, ...params }) });
    if (r.ok) return r.text();
    if (attempt >= 4) throw new Error(`${path} ${r.status}`);
    await sleep(1500 * 2 ** attempt);
  }
}

const decode = (s: string) => s.replace(/<[^>]+>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#x?[0-9a-f]+;/gi, " ").replace(/&amp;/g, "&").replace(/\s+/g, " ").trim();
const first = (xml: string, re: RegExp) => { const m = xml.match(re); return m ? decode(m[1]) : undefined; };

const search = JSON.parse(await post("esearch.fcgi", { db: "pubmed", term: a.term!, retmax: a.max!, retmode: "json", sort: "relevance" }));
const ids: string[] = search.esearchresult?.idlist ?? [];
console.log(`PubMed matches: ${search.esearchresult?.count}; fetching ${ids.length}`);

mkdirSync("data", { recursive: true });
const docs: string[] = [];
for (let i = 0; i < ids.length; i += 200) {
  await sleep(gap);
  const xml = await post("efetch.fcgi", { db: "pubmed", id: ids.slice(i, i + 200).join(","), retmode: "xml" });
  for (const art of xml.split("<PubmedArticle>").slice(1)) {
    const pmid = first(art, /<PMID[^>]*>(\d+)<\/PMID>/);
    const title = first(art, /<ArticleTitle[^>]*>([\s\S]*?)<\/ArticleTitle>/);
    const abs = [...art.matchAll(/<AbstractText([^>]*)>([\s\S]*?)<\/AbstractText>/g)]
      .map((m) => { const label = m[1].match(/Label="([^"]+)"/)?.[1]; return (label ? `${label}: ` : "") + decode(m[2]); })
      .join("\n");
    if (!pmid || !title || !abs) continue;
    const journal = first(art, /<Journal>[\s\S]*?<Title>([\s\S]*?)<\/Title>/);
    const yearStr = first(art, /<PubDate>[\s\S]*?<Year>(\d{4})<\/Year>/) ?? first(art, /<MedlineDate>(\d{4})/);
    const doi = first(art, /<ArticleId IdType="doi">([\s\S]*?)<\/ArticleId>/) ?? first(art, /<ELocationID EIdType="doi"[^>]*>([\s\S]*?)<\/ELocationID>/);
    const ncts = [...new Set([...art.matchAll(/NCT\d{8}/g)].map((m) => m[0]))];
    const head = `[PMID:${pmid}] ${title} (${journal ?? "?"}, ${yearStr ?? "?"})`;
    docs.push(JSON.stringify({
      doc_id: `PMID:${pmid}`, doc_type: "PUBMED", title, url: `https://pubmed.ncbi.nlm.nih.gov/${pmid}/`,
      metadata: { journal, year: yearStr ? Number(yearStr) : null, doi, linked_ncts: ncts },
      chunks: splitText(abs, 5500).map((c) => `${head}\n${c}`),
    }));
  }
  process.stdout.write(`\rparsed ${docs.length}`);
}
writeFileSync(a.out!, docs.join("\n") + "\n");
console.log(`\nwrote ${docs.length} abstracts to ${a.out}`);
