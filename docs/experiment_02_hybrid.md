# Experiment 2: hybrid keyword and vector search (pre-registration)

Written Mon 2026-12-28, before any code change for this experiment and before
any measurement.

## Question

Does adding keyword search to vector search improve retrieval hit@5 on the v2
question set?

## Why it might help

Keyword search can match exact words that an embedding blurs. 16 (question,
role) rows in the v2 baseline find the right file but not the answer phrase.

It might not help: v2 questions are mostly plain language with few code
identifiers, and `ts_rank` does not weight rare words more than common ones.
This is a hypothesis, not a result.

## The change

As described in ADR 0009. Fixed before the run:

- Postgres full-text search, `english` config, ranked with `ts_rank`.
- Text and questions also split at `.`, `_` and camelCase boundaries.
- Question words OR-ed.
- Reciprocal rank fusion, top 20 from each list, k = 60, ties broken by chunk id.
- A `SECURITY INVOKER` function, behind a flag that defaults to off.

Not changed: chunking, embeddings, corpus, `match_chunks()`, RLS policies.

## What we measure

Local stack, k=5, both roles:

- v2 (`eval/questions_v2.jsonl`) against `eval/results/v2_baseline_exact_k5.json`.
- v1 (`eval/questions.jsonl`) against `eval/results/after_exact_k5.json`.

Before the hybrid run, a vector-only run must match the v2 baseline row for row.
No eval question is run through hybrid search before the measurement. The
measurement is run once. If it fails for a technical reason, the failure and the
rerun are recorded.

## Keep rule

Keep hybrid search only if all of these hold:

1. v2 hit@5 gains at least 6 points on both roles: at least 26/30 for
   contractor (baseline 24/30) and 38/42 for senior (baseline 35/42).
2. v2 phrase@5 does not drop for either role: at least 18/30 for contractor and
   25/42 for senior. This guard is new in this experiment.
3. At most 1 v1 question goes from hit to miss, counted by question id across
   both roles.
4. 0 leaks.
5. RLS stays intact, including adversarial tests for the new function.

Otherwise drop it, and write down what we learned either way. Flips are listed
in both directions.

## Prediction

+4 to 10 points of v2 hit@5, recorded on 2026-11-25, before the v2 baseline was
measured.

## Run plan (not started)

1. Add migration 011 (column, index, function) and list it in CI.
2. Add adversarial tests for the new function.
3. Add the search flag to `app/retrieval.py` and the eval script.
4. Run the vector-only check, then the v2 and v1 measurements.
5. Write `docs/experiment_02_results.md`.

## Safety

Local stack only. The hosted Supabase project is not touched.
