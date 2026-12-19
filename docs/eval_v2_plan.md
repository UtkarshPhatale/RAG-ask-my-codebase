# Eval v2: plan and pre-registered predictions

Written 2026-11-24, before any v2 question exists and before any retrieval experiment has run.

## Why a second set

The v1 set has 28 questions, so one question is worth 4-7 points per role and differences
under about two questions are noise. Retrieval experiments (path-prefixed chunks, hybrid
BM25 + vector, a reranker) need a larger set that was not used to find the weaknesses they
target. v1 stays frozen and untouched.

## Rules

1. New file `eval/questions_v2.jsonl`, same schema as v1, ids `v001`, `v002`, ...
2. Target size about 48 questions: roughly 30 direct, 12 indirect, 6 unanswerable, spread
   over all four repos (more from brain-tumor-segmentation, which has the most files), and
   at least 12 expected files that are senior-only, so the restricted side is measured too.
3. Questions are written by reading the source files, never from retrieval output, and each
   is `author_verified` by the author. Draft help is fine; verification is not delegated.
4. `key_phrases` must appear verbatim in an expected file (checked by `validate_eval`,
   which needs a `--questions` option added first).
5. The v2 baseline is measured with the current system (exact search, 500-character chunks,
   MiniLM, k=5) before any experiment. No question is edited after that measurement,
   except to fix a proven labelling error, logged in this file.
6. Nothing is tuned on v2. Experiments run once each, with the result recorded whether
   or not it helps.

## Keep-or-drop rule for a technique

Kept only if all of these hold:
- v2 hit@5 improves by at least 6 points for the role it targets (about three questions at
  n=48; one question is about 2 points), measured against the v2 baseline;
- v1 hit@5 does not fall by more than one question per role (0.07 contractor, 0.04 senior);
- the leak check reports 0 leaks, and the CI gate (hit@5 >= 0.85 on v1) still passes;
- the RLS guarantee is unchanged: any new retrieval path runs inside Postgres under the
  caller's role (ADR needed before code).

Otherwise it is recorded as a negative result.

## Predictions (written before running anything; my guesses, not measurements)

- v2 baseline hit@5 will be lower than v1's 0.93 / 0.92, because v1 was the set the first
  failures were found on. Guess: 0.75-0.88.
- Path-prefixed chunks: small gain on questions about a file's purpose, little change on
  questions about a specific code line. Guess: +0 to +6 points.
- Hybrid BM25 + vector: the larger gain, on exact-identifier questions (function names,
  flags, config keys). Guess: +4 to +10 points, with a risk of lowering indirect questions.
- A reranker on top of hybrid: gain mostly in precision and MRR, not hit@5.
- If a prediction is wrong in either direction, that is recorded here as the finding.

## Not established

- Whether 48 questions suffices to separate a 6-point gain from noise; it only exceeds the
  noise of single questions, not sampling variation between question sets.
- Whether hit@5 tracks answer quality: no answer-quality eval exists.

## Coverage plan

Question universe: the 155 documents in the `documents` table (not the 214 files on disk).

| Repo | Docs | Senior-only docs | Direct | Indirect | Unanswerable | Total |
|---|---|---|---|---|---|---|
| brain-tumor-segmentation | 96 | 2 | 9 | 4 | 2 | 15 |
| interface-ai-computer-use-project | 32 | 4 | 9 | 3 | 2 | 14 |
| nextplay_kanban | 17 | 3 | 7 | 3 | 1 | 11 |
| rag-chatbot | 10 | 1 | 5 | 2 | 1 | 8 |
| **Total** | **155** | **10** | **30** | **12** | **6** | **48** |

Senior-only expected files: 12 questions, counted inside Direct/Indirect.
Every one of the 10 senior-only files gets one question. The two largest
senior-only files outside interface-ai (`internal/lab_notes.md`,
`data/company_handbook.txt`, 5 chunks each) get a second.
Per repo: brain-tumor 3, interface-ai 4, kanban 3, rag-chatbot 2.

Scored sizes: contractor 30 (v1: 15), senior 42 (v1: 25).

### Targeting rules

1. Write each question from the source file, never from retrieval output.
2. Prefer files that are not an `expected` file in v1.
3. brain-tumor: at least 4 questions where near-duplicate siblings exist
   (train/eval/submit variants). Anchor each question on something that
   exists only in the target file, so the label is unambiguous.
4. No 1-chunk files as direct targets (requirements.txt x2, main.tsx,
   vite.config.ts, data_verification_report.txt, submit_ncr.sh).

### Batches (one commit each)

| Batch | Day | Contents |
|---|---|---|
| 1 | Fri 11/27 | rag-chatbot (8) + kanban (first 4) |
| 2 | Sat 11/28 | kanban (last 7) + interface-ai (first 5) |
| 3 | Sun 11/29 | interface-ai (last 9) + brain-tumor (first 3) |
| 4 | Mon 11/30 | brain-tumor (last 12) |

v2 baseline is measured on Tue 12/1, after all four batches, before any experiment.

### Schedule update (Thu 12/3)

Progress: 12 of 48 questions written and validated (rag-chatbot 8, kanban 4).
Remaining: kanban 7 (including the 3 senior-only files), interface-ai 14,
brain-tumor 15. The original dates above are superseded: the first twelve
questions took six days (about 2 per day), mostly because of the checks in
rule 5 below.

5. Before writing a question, grep its anchor phrase across all four repos
   (`grep -rn -F "<phrase>" corpus_repos/`). Reject the anchor if it appears
   in more than one file. This caught three of the first eight drafts:
   v001 (README repeated the cancellation fee), v002 (pricing.txt repeated
   the keyword limits) and v008 (product_faq.txt mentioned GDPR), each of
   which would have had two valid answer files.

Target pace is about 4 questions per day. Dates are targets and can move.

| Day | Work |
|---|---|
| Fri 12/4 | kanban (4) |
| Sat 12/5 | kanban (last 3) + interface-ai (1) |
| Sun 12/6 | interface-ai (4) |
| Mon 12/7 | interface-ai (4) |
| Tue 12/8 | interface-ai (last 5) |
| Wed 12/9 | brain-tumor (4) |
| Thu 12/10 | brain-tumor (4) |
| Fri 12/11 | brain-tumor (4) |
| Sat 12/12 | brain-tumor (last 3) |
| Sun 12/13 | buffer |
| Mon 12/14 | measure the v2 baseline (before any experiment) |


### Schedule update (Thu 12/17)

Done: all 48 questions are written, validated and committed (last commit
`53b0316`, Wed 12/16). Writing the set ran from 11/27 to 12/16, mostly because
of the rule 5 checks: a draft was rejected whenever a second ingested file
stated the same fact.

Final shape: 30 direct, 12 indirect, 6 unanswerable. Scored sizes are
contractor 30 and senior 42. The senior-only files (10) carry 12 questions:
`internal/lab_notes.md` and `data/company_handbook.txt` have two each.

The v2 baseline was measured on Tue 12/15 (not Mon 12/14), before any
experiment. Result and notes: `docs/eval_v2_baseline.md`; raw per-question
data: `eval/results/v2_baseline_exact_k5.json`. Both roles landed inside the
prediction range above (contractor 0.80, senior 0.83 hit@5), with 0 leaks.

Refinements to rule 5 learned while writing the set:

- Search only the ingested file types (`*.py *.md *.txt *.sh`), so compiled
  `.pyc` files do not count as a second answer file.
- Read each matching line before rejecting. Variable names, imports and
  words such as "preserving" matching "serving" are not a second answer.
- Docs and summaries (README.md, EXPERIMENT_LOG.md, COMPLETE_THESIS_SUMMARY.txt,
  FINDINGS.md) repeat facts often, so check them first.
- A near-duplicate sibling that states a different fact (for example a loss
  that mixes Dice with focal loss, not cross-entropy) does not conflict, and
  makes a good sibling-dependent question.

Next: experiment 1 (path-prefixed chunks), judged against this baseline with
the keep-or-drop rule above.
