// Post-generation citation check. Prompting reduces invented references; this removes the rest.
// Any [NCT…]/[PMID…] not among the retrieved sources is stripped; [DOI…] is always stripped
// (DOIs are shown from stored metadata instead, never from model output).

export type CitationCheck = {
  text: string;
  cited: string[];      // canonical ids actually cited and allowed, in order of first use
  removed: string[];    // ids the model cited that were not in the sources
  grounded: boolean;    // at least one valid citation
};

const TOKEN = /\b(NCT)\s*:?\s*(\d{8})\b|\bPMID\s*:?\s*(\d{1,9})\b|\bDOI\s*:?\s*\S+|\bSTATS\b/gi;

export function canonical(id: string): string {
  const nct = id.match(/NCT\s*:?\s*(\d{8})/i);
  if (nct) return `NCT${nct[1]}`;
  const pm = id.match(/PMID\s*:?\s*(\d+)/i);
  if (pm) return `PMID:${pm[1]}`;
  return id.toUpperCase();
}

export function checkCitations(answer: string, allowedIds: Iterable<string>): CitationCheck {
  const allowed = new Set([...allowedIds].map(canonical));
  const cited: string[] = [];
  const removed: string[] = [];
  const text = answer.replace(/\[([^\[\]]{1,300})\]/g, (whole, inner: string) => {
    const tokens = [...inner.matchAll(TOKEN)].map((m) => m[0]);
    if (tokens.length === 0) return whole;                 // ordinary bracketed text: leave it
    const keep: string[] = [];
    for (const tok of tokens) {
      const id = canonical(tok);
      if (/^DOI/i.test(tok) || !allowed.has(id)) { removed.push(id); continue; }
      keep.push(id);
      if (!cited.includes(id)) cited.push(id);
    }
    return keep.length ? `[${keep.join(", ")}]` : "";
  });
  return { text: text.replace(/[ \t]+([.,;:])/g, "$1").replace(/[ \t]{2,}/g, " "), cited, removed, grounded: cited.length > 0 };
}
