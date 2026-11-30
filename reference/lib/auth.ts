// Personal-use gate: the deployment URL is public, so without this anyone could burn the
// ~20/day free Gemini quota. Set APP_PASSCODE in Vercel env; the UI sends it as a header.
import { timingSafeEqual } from "node:crypto";

export function checkPasscode(req: Request): Response | null {
  const expected = process.env.APP_PASSCODE;
  if (!expected) return null; // not configured: open (local dev)
  const got = req.headers.get("x-app-passcode") ?? "";
  const a = Buffer.from(got), b = Buffer.from(expected);
  if (a.length === b.length && timingSafeEqual(a, b)) return null;
  return Response.json({ error: "unauthorised" }, { status: 401 });
}
