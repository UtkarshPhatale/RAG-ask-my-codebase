# v2 retrieval baseline

Measured on 2026-12-15, before any retrieval experiment. This is the number every later experiment is judged against.

- Question set: `eval/questions_v2.jsonl`, 48 questions (30 direct, 12 indirect, 6 unanswerable), as committed in `53b0316`.
- Retrieval: exact vector search (no index), all-MiniLM-L6-v2, 500-character chunks, k=5, local Supabase stack, 155 ingested documents.
- Command:

```bash
( source ~/.supabase_local_env.sh && python -m scripts.eval_retrieval \
    --questions eval/questions_v2.jsonl --out eval/results/v2_baseline_exact_k5.json )
```

Raw per-question results: `eval/results/v2_baseline_exact_k5.json`.

## Result

| Role | n | hit@5 | phrase@5 | P@5 | R@5 | MRR |
|---|---|---|---|---|---|---|
| contractor | 30 | 0.80 | 0.60 | 0.33 | 0.80 | 0.66 |
| senior_engineer | 42 | 0.83 | 0.60 | 0.34 | 0.83 | 0.68 |

Leak check: 0 leaking (question, role) pairs in 96 retrievals; 12 restricted rows (senior-only questions asked as contractor) are not scored.

The prediction written before measuring was 0.75 to 0.88 hit@5. Both roles landed inside it.

v1 scored 0.93 (contractor) and 0.92 (senior) on 28 questions. The two are not comparable: v1 was small, and design decisions (index, k) were made while looking at it. v1 stays in the plan as a regression guard.

## By category and repo (hit@5)

| Group | contractor (n) | senior_engineer (n) |
|---|---|---|
| direct | 0.82 (22) | 0.83 (30) |
| indirect | 0.75 (8) | 0.83 (12) |
| brain-tumor-segmentation | 0.70 (10) | 0.77 (13) |
| interface-ai-computer-use-project | 0.88 (8) | 0.83 (12) |
| nextplay_kanban | 0.71 (7) | 0.80 (10) |
| rag-chatbot | 1.00 (5) | 1.00 (7) |

## Misses

- Contractor (6): v011, v019, v024, v037, v038, v041.
- Senior (7): the same six plus v029.
- v011 and v019 are small kanban files that lost to interface-ai files at similarity of about 0.4. Neither question names its repo.
- v037, v038 and v041 are brain-tumor plotting and analysis scripts that lost to larger thesis and training files.
- v029 misses only for senior_engineer: the senior-only `escalation/models.py` outranks `escalation/console.py`.
- 16 (question, role) rows retrieved the right file but not the chunk holding the answer phrase.

## Reading the numbers

- With 30 and 42 scored questions, one question is worth 3.3 and 2.4 points. The keep rule below therefore means 2 (contractor) or 3 (senior) questions flipping.
- Top-1 similarity does not separate hits (median about 0.52) from misses (about 0.51), and the six unanswerable questions scored 0.25 to 0.52 at top-1. A similarity threshold cannot be the way the assistant decides to say it does not know.

## Keep rule for experiments

A technique is kept only if it gains at least 6 points of v2 hit@5, loses at most 1 question on v1, has 0 leaks, and keeps row-level security intact.

Planned order: path-prefixed chunks, hybrid BM25 + vector search (ADR first), reranker.
