# ADR 0009: Hybrid keyword and vector search

Status: Proposed
Date: 2026-12-27

## Context

Retrieval uses vector similarity only. On the v2 question set, hit@5 is 0.80
(contractor) and 0.83 (senior), and 16 (question, role) rows find the right file
but not the chunk with the answer phrase. On v1, q005 and q010 need better
candidates, so reranking alone would not fix them. Keyword search can match exact
words that an embedding blurs.

## Decision

Add an opt-in hybrid search next to `match_chunks`, which stays unchanged.

- **Keyword engine:** Postgres full-text search with the `english` config, a
  generated `tsvector` column on `chunks` and a GIN index. Ranking uses `ts_rank`.
  This is not BM25: it does not weight words by how rare they are in the corpus.
- **Identifiers:** index the original text plus a copy where `.` and `_` become
  spaces and camelCase is split. Questions get the same treatment.
- **Query:** words are OR-ed. `plainto_tsquery` alone would require every word.
- **Fusion:** reciprocal rank fusion, top 20 from each list, k = 60. These values
  are fixed before measuring and are not tuned on v2.
- **Security:** a new `SECURITY INVOKER` SQL function. Both lists read `chunks` as
  the caller, so the existing RLS policy applies. No scope filter in Python.
- **Rollout:** additive migration 011, default off. No re-ingestion, because the
  generated column is filled for existing rows.

## Evidence

Checked on the local stack on 2026-12-27:

- `torch.no_grad()` is indexed as `torch.no` and `grad`.
- 53 chunks contain `torch.no_grad`. A search for `torch` found 0 of them, and a
  search for `grad` found all 53.
- `useState` is indexed as `usest`, so the words "use state" would not match it.

No retrieval quality has been measured for this change yet.

## Alternatives considered

- **Python keyword index (such as `rank_bm25`):** it would be built from one
  role's visible chunks, and a cached copy could be served to another role.
- **A BM25 Postgres extension:** a possible follow-up if one is available. Its
  corpus-wide word statistics would need a check for leaks across roles.
- **`simple` config:** keeps `useState` readable but does no stemming, so
  "epoch" would not match "epochs".
- **Reranker first:** it only reorders candidates that vector search already found.

## Consequences

- The new function needs adversarial RLS tests before any measurement counts.
- Migration 011 must be added to the CI migration list in the same commit.
- The column and index add storage and some work at ingestion.
- Results are ordered by the fused rank, so `similarity` (still the vector
  similarity) may no longer be in descending order.
- Whether hybrid search is kept is decided by the rule written in
  `docs/experiment_02_hybrid.md` before the run.
