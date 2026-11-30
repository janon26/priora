// POST { question: string, filters?: { query?: "EGFR lung", phase?: "PHASE2" } }
import { checkPasscode } from "../../../lib/auth.ts";
import { answerQuestion } from "../../../lib/rag.ts";
import type { Env } from "../../../lib/rag.ts";

export const runtime = "nodejs";

export async function POST(req: Request) {
  const denied = checkPasscode(req);
  if (denied) return denied;
  let body: any;
  try { body = await req.json(); } catch { return Response.json({ error: "invalid JSON" }, { status: 400 }); }
  for (const k of ["GEMINI_API_KEY", "GEMINI_MODEL", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY"]) {
    if (!process.env[k]) return Response.json({ error: `server missing ${k}` }, { status: 500 });
  }
  try {
    const { status, ...rest } = await answerQuestion({ fetch, env: process.env as unknown as Env }, body);
    return Response.json(rest, { status });
  } catch (e: any) {
    console.error(e);
    return Response.json({ error: "answer failed" }, { status: 502 });
  }
}
