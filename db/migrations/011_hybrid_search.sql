-- 011: opt-in hybrid keyword + vector search (ADR 0009).
--
-- Adds a generated tsvector column, a GIN index and match_chunks_hybrid().
-- match_chunks() and the RLS policies are unchanged. The column is filled for
-- existing rows, so no re-ingestion is needed.
--
-- The text is indexed twice: as written, and with '.' and '_' replaced by spaces
-- and camelCase split, so "torch" can match torch.no_grad.
--
-- Rollback:
--   drop function if exists match_chunks_hybrid(vector, text, int);
--   alter table chunks drop column if exists content_tsv;  -- drops the index too

alter table chunks add column if not exists content_tsv tsvector
  generated always as (
    to_tsvector('english', content) ||
    to_tsvector('english', regexp_replace(
      regexp_replace(content, '[._]', ' ', 'g'),
      '([a-z0-9])([A-Z])', '\1 \2', 'g'))
  ) stored;

create index if not exists chunks_content_tsv_idx on chunks using gin (content_tsv);

-- SECURITY INVOKER, like match_chunks (ADR 0001): both candidate lists read
-- chunks as the caller, so RLS applies to each of them.
-- Reciprocal rank fusion: top 20 per list, k = 60, fixed before measuring.
create or replace function match_chunks_hybrid(
  query_embedding vector(384),
  query_text text,
  match_count int default 5
)
returns table (
  id uuid,
  document_id uuid,
  content text,
  required_scope text,
  similarity float
)
language sql
security invoker
stable
as $$
  with q as materialized (
    -- The question is split the same way as the text, then its words are OR-ed.
    select replace(
      plainto_tsquery('english', query_text || ' ' || regexp_replace(
        regexp_replace(query_text, '[._]', ' ', 'g'),
        '([a-z0-9])([A-Z])', '\1 \2', 'g'))::text,
      ' & ', ' | ')::tsquery as query
  ),
  vector_list as (
    select c.id,
           row_number() over (order by c.embedding <=> query_embedding, c.id) as position
    from chunks c
    order by position
    limit 20
  ),
  keyword_list as (
    select c.id,
           row_number() over (order by ts_rank(c.content_tsv, q.query) desc, c.id) as position
    from chunks c, q
    where c.content_tsv @@ q.query
    order by position
    limit 20
  ),
  fused as (
    select l.id, sum(1.0 / (60 + l.position)) as score
    from (select * from vector_list union all select * from keyword_list) l
    group by l.id
  )
  select
    c.id,
    c.document_id,
    c.content,
    c.required_scope,
    1 - (c.embedding <=> query_embedding) as similarity
  from fused f
  join chunks c on c.id = f.id
  order by f.score desc, c.id
  limit match_count;
$$;
