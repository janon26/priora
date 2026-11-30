-- Trial Risk & Evidence prototype — Supabase schema (replaces plan §4)
-- Changes vs. the original plan:
--   * documents + chunks split (the old doc_id UNIQUE table could not hold chunks)
--   * match_chunks: score cast to float8 (old function errored on every call),
--     keyword branch uses OR instead of AND (old one returned 0 hits for questions),
--     index-friendly vector subquery, hnsw.ef_search raised above the candidate pool
--   * trial_facts + termination_stats(): structured path for "how often / why" questions
--   * usage_budget + consume_budget(): shared daily quota guard (resets at midnight Pacific,
--     matching Gemini RPD reset)
--   * RLS on, functions callable by service_role only (no anon access via PostgREST)

create extension if not exists vector;

-- ---------- Tables ----------
create table if not exists public.documents (
  doc_id     text primary key,                 -- 'NCT02756364' | 'PMID:34567890'
  doc_type   text not null check (doc_type in ('TRIAL','PUBMED')),
  title      text not null,
  url        text,
  metadata   jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create table if not exists public.chunks (
  id        bigint generated always as identity primary key,
  doc_id    text not null references public.documents(doc_id) on delete cascade,
  doc_type  text not null,                     -- denormalised so the HNSW scan can filter cheaply
  chunk_idx int  not null,
  content   text not null,
  embedding vector(768),
  fts       tsvector generated always as (to_tsvector('english', content)) stored,
  unique (doc_id, chunk_idx)
);

create index if not exists chunks_embedding_hnsw on public.chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_fts_gin        on public.chunks using gin (fts);

create table if not exists public.trial_facts (
  nct_id         text primary key,
  overall_status text not null,                -- COMPLETED | TERMINATED | WITHDRAWN | SUSPENDED
  why_stopped    text,
  stop_category  text,                         -- accrual | safety | efficacy_futility | business_funding | ...
  phases         text[] not null default '{}',
  search_text    text not null default '',     -- title + conditions + interventions + biomarkers
  sponsor_class  text,
  start_year     int
);

create table if not exists public.usage_budget (
  day  date not null,
  kind text not null,
  used int  not null default 0,
  primary key (day, kind)
);

-- ---------- Lock down: nothing is reachable with the public anon key ----------
alter table public.documents    enable row level security;
alter table public.chunks       enable row level security;
alter table public.trial_facts  enable row level security;
alter table public.usage_budget enable row level security;
revoke all on public.documents, public.chunks, public.trial_facts, public.usage_budget from anon, authenticated;

-- ---------- Hybrid retrieval (RRF) ----------
create or replace function public.match_chunks(
  query_text      text,
  query_embedding vector(768),
  match_count     int    default 6,
  rrf_k           int    default 60,
  pool            int    default 40,
  doc_types       text[] default array['TRIAL','PUBMED']
)
returns table (chunk_id bigint, doc_id text, doc_type text, title text, content text, metadata jsonb, score float8)
language sql stable
set hnsw.ef_search = 100
as $$
  with q as (
    -- websearch_to_tsquery ANDs every word; turn & into | (but keep "& !" negations and <-> phrases)
    select nullif(regexp_replace(websearch_to_tsquery('english', query_text)::text,
                                 ' & (?!!)', ' | ', 'g'), '')::tsquery as tsq
  ),
  vec as (
    select v.id, row_number() over (order by v.dist) as rnk
    from (
      select c.id, c.embedding <=> query_embedding as dist
      from public.chunks c
      where c.doc_type = any(doc_types) and c.embedding is not null
      order by c.embedding <=> query_embedding
      limit pool
    ) v
  ),
  kw as (
    select k.id, row_number() over (order by k.r desc) as rnk
    from (
      select c.id, ts_rank_cd(c.fts, q.tsq) as r
      from public.chunks c, q
      where c.doc_type = any(doc_types) and c.fts @@ q.tsq
      order by r desc
      limit pool
    ) k
  )
  select c.id, c.doc_id, c.doc_type, d.title, c.content, d.metadata,
         (coalesce(1.0 / (rrf_k + v.rnk), 0) + coalesce(1.0 / (rrf_k + k.rnk), 0))::float8 as score
  from (select id from vec union select id from kw) ids
  join public.chunks c    on c.id = ids.id
  join public.documents d on d.doc_id = c.doc_id
  left join vec v on v.id = c.id
  left join kw  k on k.id = c.id
  order by score desc
  limit match_count;
$$;

-- ---------- Structured path: termination counts & reasons for a slice of trials ----------
create or replace function public.termination_stats(
  p_query text default null,   -- matched against title/conditions/interventions/biomarkers, all words required
  p_phase text default null    -- e.g. 'PHASE2'
)
returns table (bucket text, n bigint, example_ncts text[])
language sql stable
as $$
  with t as (
    select * from public.trial_facts f
    where (p_phase is null or p_phase = any(f.phases))
      and (p_query is null or not exists (
            select 1 from regexp_split_to_table(trim(p_query), '\s+') w
            where f.search_text not ilike '%' || replace(replace(w, '%', ''), '_', '') || '%'))
  )
  select case when overall_status = 'TERMINATED'
              then 'TERMINATED:' || coalesce(stop_category, 'unknown')
              else overall_status end as bucket,
         count(*) as n,
         (array_agg(nct_id order by start_year desc nulls last))[1:5] as example_ncts
  from t
  group by 1
  order by 2 desc;
$$;

-- ---------- Daily quota guard (atomic; returns false once the limit is reached) ----------
create or replace function public.consume_budget(p_kind text, p_limit int)
returns boolean
language sql volatile
as $$
  with u as (
    insert into public.usage_budget as b (day, kind, used)
    values ((now() at time zone 'America/Los_Angeles')::date, p_kind, 1)
    on conflict (day, kind) do update set used = b.used + 1
      where b.used < p_limit
    returning 1
  )
  select exists (select 1 from u);
$$;

-- ---------- Only the server (service_role key) may call these ----------
revoke all on function public.match_chunks(text, vector, int, int, int, text[]) from public, anon, authenticated;
revoke all on function public.termination_stats(text, text)                      from public, anon, authenticated;
revoke all on function public.consume_budget(text, int)                          from public, anon, authenticated;
grant execute on function public.match_chunks(text, vector, int, int, int, text[]) to service_role;
grant execute on function public.termination_stats(text, text)                      to service_role;
grant execute on function public.consume_budget(text, int)                          to service_role;
