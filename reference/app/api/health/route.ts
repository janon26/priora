// Daily Vercel cron hits this so the free Supabase project sees database activity
// (free projects pause after ~7 days of low activity). Cheap, read-only.
export const runtime = "nodejs";

export async function GET() {
  const url = process.env.SUPABASE_URL, key = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url || !key) return Response.json({ ok: false, error: "not configured" }, { status: 500 });
  const r = await fetch(`${url}/rest/v1/documents?select=doc_id&limit=1`, { headers: { apikey: key, Authorization: `Bearer ${key}` } });
  return Response.json({ ok: r.ok }, { status: r.ok ? 200 : 502 });
}
