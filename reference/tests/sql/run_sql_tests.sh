#!/usr/bin/env bash
# Runs sql/001_schema.sql against a throwaway local Postgres, with pgvector replaced by a
# float8[] stand-in (same <=> cosine-distance semantics, no HNSW index). Needs PG >= 14.
# Usage: PGHOST=... PGPORT=... PGUSER=postgres tests/sql/run_sql_tests.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
schema="$here/../../sql/001_schema.sql"

{
  cat <<'EOF'
\set ON_ERROR_STOP on
drop schema public cascade; create schema public;
do $$ begin
  if not exists (select from pg_roles where rolname='anon') then create role anon nologin; end if;
  if not exists (select from pg_roles where rolname='authenticated') then create role authenticated nologin; end if;
  if not exists (select from pg_roles where rolname='service_role') then create role service_role nologin bypassrls; end if;
end $$;
grant usage on schema public to anon, authenticated, service_role;
create function public.cos_dist(a float8[], b float8[]) returns float8 language sql immutable as $f$
  select 1 - (select sum(x*y) from unnest(a,b) t(x,y)) /
         (sqrt((select sum(x*x) from unnest(a) x)) * sqrt((select sum(y*y) from unnest(b) y))) $f$;
create operator public.<=> (leftarg=float8[], rightarg=float8[], function=public.cos_dist);
EOF
  sed -e 's/^create extension if not exists vector;/-- (pgvector stubbed)/' \
      -e 's/vector(768)/float8[]/g' \
      -e 's/text, vector, int/text, float8[], int/g' \
      -e '/using hnsw/d' "$schema"
  cat "$here/assertions.sql"
} | psql -v ON_ERROR_STOP=1 -q -X
echo "SQL tests passed"
