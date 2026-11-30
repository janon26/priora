grant select, insert, update on public.usage_budget to service_role;
grant select on public.chunks, public.documents, public.trial_facts to service_role;

insert into documents (doc_id, doc_type, title) values
 ('NCT00000001','TRIAL','Phase 2 pembrolizumab in EGFR-mutant NSCLC'),
 ('PMID:11111111','PUBMED','Osimertinib resistance via EGFR T790M'),
 ('PMID:22222222','PUBMED','Bone metastasis imaging');
insert into chunks (doc_id, doc_type, chunk_idx, content, embedding) values
 ('NCT00000001','TRIAL',0,'Anti-PD-1 therapy in EGFR+ non-small cell lung cancer. Terminated early due to slow accrual.', array[1,0,0]::float8[]),
 ('PMID:11111111','PUBMED',0,'EGFR T790M mutation mediates resistance in lung cancer.', array[0,1,0]::float8[]),
 ('PMID:22222222','PUBMED',0,'PET imaging of bone metastases.', array[0,0,1]::float8[]);
insert into trial_facts (nct_id, overall_status, why_stopped, stop_category, phases, search_text, start_year) values
 ('NCT00000001','TERMINATED','slow accrual','accrual','{PHASE2}','pembrolizumab EGFR NSCLC lung', 2016),
 ('NCT00000002','TERMINATED','sponsor decision','business_funding','{PHASE2}','nivolumab EGFR lung', 2015),
 ('NCT00000003','COMPLETED',null,null,'{PHASE2}','pembrolizumab EGFR lung', 2014),
 ('NCT00000004','COMPLETED',null,null,'{PHASE3}','breast HER2', 2014);

set role service_role;

-- 1. The function returns rows (old version raised "numeric does not match double precision")
do $$ declare n int; begin
  select count(*) into n from match_chunks('EGFR T790M', array[0,1,0]::float8[]);
  assert n = 3, format('expected 3 rows (pool covers all), got %s', n);
end $$;

-- 2. A natural-language question now hits the keyword branch (old AND query returned 0)
do $$ declare top text; kwhits int; begin
  select count(*) into kwhits from chunks c
   where c.fts @@ regexp_replace(websearch_to_tsquery('english',
     'What are common reasons for early termination in Phase 2 anti-PD-1 trials with EGFR+ non-small cell lung cancer?')::text,
     ' & (?!!)', ' | ', 'g')::tsquery;
  assert kwhits >= 2, format('keyword branch should match, got %s', kwhits);
  -- with an uninformative embedding, the keyword branch alone should put the trial first
  select doc_id into top from match_chunks(
    'What are common reasons for early termination in Phase 2 anti-PD-1 trials with EGFR+ non-small cell lung cancer?',
    array[0,0,1]::float8[]) order by score desc limit 1;
  assert top = 'NCT00000001', format('expected the trial ranked by keywords, got %s', top);
end $$;

-- 3. doc_types filter
do $$ declare n int; begin
  select count(*) into n from match_chunks('lung', array[1,0,0]::float8[], 6, 60, 40, array['TRIAL']);
  assert n = 1, format('TRIAL filter: expected 1, got %s', n);
end $$;

-- 4. Stats path: phase 2 EGFR trials -> 1 accrual, 1 business, 1 completed
do $$ declare r record; got text := ''; begin
  for r in select * from termination_stats('EGFR', 'PHASE2') order by bucket loop
    got := got || r.bucket || '=' || r.n || ';';
  end loop;
  assert got = 'COMPLETED=1;TERMINATED:accrual=1;TERMINATED:business_funding=1;', got;
  assert (select count(*) from termination_stats('EGFR lung pembrolizumab', null)) = 2, 'multi-word AND filter';
end $$;

-- 5. Budget guard stops at the limit
do $$ declare a bool; b bool; c bool; begin
  a := consume_budget('llm', 2); b := consume_budget('llm', 2); c := consume_budget('llm', 2);
  assert a and b and not c, format('budget: %s %s %s', a, b, c);
end $$;

reset role;

-- 6. Public anon key cannot reach data or functions
set role anon;
do $$ begin
  begin perform * from match_chunks('x', array[1,0,0]::float8[]); raise exception 'anon could call match_chunks';
  exception when insufficient_privilege then null; end;
  begin perform consume_budget('llm', 100); raise exception 'anon could call consume_budget';
  exception when insufficient_privilege then null; end;
  begin perform * from chunks; raise exception 'anon could read chunks';
  exception when insufficient_privilege then null; end;
end $$;
reset role;
\echo 'all SQL assertions passed'
