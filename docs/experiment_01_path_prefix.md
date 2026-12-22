# Experiment 1: path-prefixed chunks (pre-registration)

Written Sun 2026-12-20, before any code change and before any measurement.

## Question

Does adding the repo name and file path to the text that gets embedded
improve retrieval hit@5 on the v2 question set?

## Why it might help

A chunk from the middle of a file does not contain its own file name, so the
file name is invisible to the vector. Several baseline misses look
name-driven (see `docs/eval_v2_baseline.md`):

- v011 (`nextplay_kanban/src/App.tsx`) and v019 (`nextplay_kanban/src/types/index.ts`)
  lost to interface-ai files.
- v037, v038 and v041 are brain-tumor plotting and analysis scripts
  (for example `graphs/bar_graph_models.py`) that lost to larger thesis and
  training files.

This is a hypothesis, not a result.

## The change

One line in `scripts/ingest_repo.py` (line 78). Today:

    texts = [c.content for c in file_chunks]

The embedded text becomes the repo name and path, a newline, then the chunk
content. The stored `content` column stays exactly as it is, so the answer
phrase check and what the generator sees do not change. Only the vectors
change.

Not changed: chunk size (500), overlap (50), splitters, `required_scope`
tagging, `match_chunks()`, RLS, the query embedding, exact vector search.

The change goes behind a flag that defaults to off, so the baseline stays
reproducible.

## What we measure

Same command as the baseline, same local stack, exact search, k=5:

- v2 set (`eval/questions_v2.jsonl`), compared with `docs/eval_v2_baseline.md`:
  contractor hit@5 0.80, senior hit@5 0.83 (MRR 0.66 and 0.68).
- v1 set (`eval/questions.jsonl`) as a regression guard.
- Leak check and RLS check as usual.

## Keep rule (recorded earlier, clarified here before measuring)

Keep the technique only if all of these hold:

1. v2 hit@5 improves by at least 6 points. The gain must hold on both roles:
   about 2 questions for contractor (n=30) and about 3 for senior (n=42).
2. v1 loses at most 1 question.
3. 0 leaks.
4. RLS stays intact.

Otherwise drop it, and write down what we learned either way.

## Prediction (recorded before the baseline run)

Path prefix: +0 to 6 points. The five questions named above are the most
likely to flip. The prefix could also hurt: it can pull toward files whose
names match the question words while their content does not, so flips in
both directions get listed.

## Run plan (not started)

1. Record the current local document and chunk counts.
2. Add the flag (default off) to `scripts/ingest_repo.py`.
3. Clear the local `chunks` and `documents` tables. Ingestion does a plain
   insert, so re-ingesting without clearing would duplicate every row.
4. Check the target URL is local, then re-ingest all four repos with the
   flag on.
5. Confirm the counts match step 1.
6. Run the v2 and v1 evals.
7. Write the results doc.
8. If the technique is dropped, re-ingest without the flag and confirm the
   baseline numbers reproduce.

## Safety

Local stack only. The hosted Supabase project is not touched.

## Corpus counts before any change (run-plan step 1, recorded Mon 2026-12-21)

Local stack, exact search, no flag. Read from the local database.

| Repo | Documents | Chunks |
|---|---|---|
| brain-tumor-segmentation | 96 | 1884 |
| interface-ai-computer-use-project | 32 | 597 |
| nextplay_kanban | 17 | 156 |
| rag-chatbot | 10 | 79 |
| Total | 155 | 2716 |

After the re-ingest with the flag on, these numbers must match exactly.
Chunking is unchanged, so only the embeddings are allowed to differ. If the
counts differ, the ingest went wrong and the eval result is not trusted.
