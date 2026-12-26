# Experiment 1: path-prefixed chunks, results

Run Tue 2026-12-22 on the local stack. Pre-registration:
`docs/experiment_01_path_prefix.md`. Baseline: `docs/eval_v2_baseline.md`.

**Decision: not kept.** It met every keep-rule condition except one: the
v2 hit@5 gain on the senior role was +4.8 points, and the rule needs 6 on
both roles. We followed the rule as written.

## What was run

- Added `--path-prefix` to `scripts/ingest_repo.py` (default off). With the
  flag on, the embedded text is `<repo>/<path>` plus a newline plus the chunk
  text. The stored `content` is unchanged.
- Cleared the local corpus (after a backup), re-ingested all four repos
  with the flag on, and checked the result: 155 documents and 2716 chunks
  (identical to the pre-experiment counts), 10 senior-only documents, and 0
  chunks whose stored text starts with the prefix.
- Ran the v2 and v1 evals with the baseline command, once each. Local stack,
  exact search, k=5.

## v2 results (48 questions)

| Role | Metric | Baseline | Prefix |
|---|---|---|---|
| contractor (n=30) | hit@5 | 24/30 = 0.800 | 26/30 = 0.867 |
| | phrase@5 | 0.60 | 0.73 |
| | P@5 / MRR | 0.33 / 0.66 | 0.41 / 0.71 |
| senior_engineer (n=42) | hit@5 | 35/42 = 0.833 | 37/42 = 0.881 |
| | phrase@5 | 0.60 | 0.71 |
| | P@5 / MRR | 0.34 / 0.68 | 0.41 / 0.72 |

Questions that flipped (hit@5):

- Recovered: v024, v037, v038 (both roles) and v029 (senior).
- Lost: v047 (both roles) and v015 (senior).
- v047: `eval_ncr.py` now loses to `eval_ultimate.py`,
  `eval_attention_with_tta.py` and `evaluate_model.py`, which are
  siblings with similar names.
- v015 (senior): `billingOverride.ts` lost.

By repo (contractor / senior hit@5): brain-tumor 0.70 to 0.80 and 0.77 to
0.85; interface-ai 0.88 to 1.00 and 0.83 to 1.00; kanban 0.71 to 0.71 and
0.80 to 0.70; rag-chatbot 1.00 to 1.00.

## v1 regression guard (28 questions; v1 was tuned against)

| Role | hit@5 baseline | hit@5 prefix | phrase@5 | MRR |
|---|---|---|---|---|
| contractor (n=15) | 14/15 | 15/15 | 0.73 to 0.80 | 0.77 to 0.87 |
| senior_engineer (n=25) | 23/25 | 24/25 | 0.72 to 0.80 | 0.78 to 0.86 |

Hits lost: none. Hit gained: q003 (both roles). Compared row by row against
`eval/results/after_exact_k5.json`.

## Keep rule

| Condition | Result |
|---|---|
| v2 hit@5 gain of at least 6 points on both roles | contractor +6.7 passes, senior +4.8 fails |
| v1 loses at most 1 question | 0 lost, passes |
| 0 leaks | 0 on 96 (v2) and 56 (v1) retrievals, passes |
| RLS intact | no policy or scope change, passes |

The "both roles" wording was fixed in the pre-registration before any
measurement. On 42 senior questions one question is 2.4 points, so the
senior result is one question short of the threshold. The rule exists to
stop us keeping a change on thin evidence, and we did not loosen it after
seeing the numbers.

## Prediction check

Predicted +0 to 6 points. Senior (+4.8) landed inside the range and
contractor (+6.7) landed slightly above it.

## What we learned

- Of the five misses named in the pre-registration as likely to flip
  (v011, v019, v037, v038, v041), two did (v037, v038). v011, v019 and v041
  did not. Two others flipped that we had not named (v024, v029).
- The prefix can hurt when a repo has several similarly named siblings
  (v047).
- phrase@5 and MRR improved on both question sets, more than hit@5 did.
  This was not part of the keep rule and is not counted retroactively. It
  is a lead: for experiments 2 and 3 we can decide before running them
  whether phrase@5 is a secondary criterion.
- Top-1 similarity on misses is now lower than on hits, but the six
  unanswerable questions still reach 0.27 to 0.54, so a similarity
  threshold still cannot be the abstain mechanism.

## Housekeeping

- The baseline corpus was restored from a backup taken before the clear. A
  fresh v2 eval on the restored corpus matched the committed baseline file
  on all 96 rows.
- The `--path-prefix` flag stays in the code, default off.
- Results files: `eval/results/v2_path_prefix_exact_k5.json` and
  `eval/results/v1_path_prefix_exact_k5.json`.
- Local stack only. The hosted Supabase project was not touched.

## Next

Experiment 2: hybrid BM25 plus vector search, with an ADR written first,
judged against the original v2 baseline.
