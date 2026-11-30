// POST { nctId: "NCT01234567" } or { draft: { phases: [...], ... } }
import model from "../../../model/risk_model.json";
import { checkPasscode } from "../../../lib/auth.ts";
import { scoreTrial } from "../../../lib/score.ts";
import type { RiskModelFile } from "../../../lib/score.ts";
import { fromCtgov, fromDraft } from "../../../lib/trial.ts";

export const runtime = "nodejs";

export async function POST(req: Request) {
  const denied = checkPasscode(req);
  if (denied) return denied;
  let body: any;
  try { body = await req.json(); } catch { return Response.json({ error: "invalid JSON" }, { status: 400 }); }

  try {
    let trial;
    if (typeof body?.nctId === "string") {
      const id = body.nctId.trim().toUpperCase();
      if (!/^NCT\d{8}$/.test(id)) return Response.json({ error: "nctId must look like NCT01234567" }, { status: 400 });
      const r = await fetch(`https://clinicaltrials.gov/api/v2/studies/${id}?format=json`, { headers: { Accept: "application/json" } });
      if (r.status === 404) return Response.json({ error: "trial not found" }, { status: 404 });
      if (!r.ok) return Response.json({ error: `ClinicalTrials.gov returned ${r.status}` }, { status: 502 });
      trial = fromCtgov(await r.json());
    } else if (body?.draft) {
      trial = fromDraft(body.draft);
    } else {
      return Response.json({ error: "send { nctId } or { draft }" }, { status: 400 });
    }
    const result = scoreTrial(model as unknown as RiskModelFile, trial);
    return Response.json({ trial: { nctId: trial.nctId, title: trial.title, status: trial.overallStatus }, ...result });
  } catch (e: any) {
    return Response.json({ error: e.message ?? "scoring failed" }, { status: 400 });
  }
}
