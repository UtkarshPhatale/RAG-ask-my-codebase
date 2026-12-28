# Architecture Decision Records

Short records of the decisions in this project that weren't obvious defaults
and are worth being able to explain precisely — not a log of every choice
made.

| ADR | Decision |
|---|---|
| [0001](0001-security-invoker-on-match-chunks.md) | `match_chunks()` is `SECURITY INVOKER`, not `SECURITY DEFINER` — the single decision the entire RLS guarantee depends on. |
| [0002](0002-jwks-es256-over-static-secret.md) | JWT verification uses JWKS/ES256 (Supabase's current signing scheme), not a static HS256 shared secret. |
| [0003](0003-test-retrieval-function-directly.md) | The adversarial suite tests `retrieve_chunks()` directly for the security guarantee; a separate, smaller suite tests the `/ask` HTTP endpoint for correct wiring. Neither replaces the other. |
| [0004](0004-rls-enforcement-vs-retrieval-quality.md) | RLS enforcement (wording-independent, database-enforced) and retrieval quality (wording-dependent, embedding-model-limited) are different claims, tested and documented separately. |
| [0005](0005-drop-ivfflat-index.md) | The IVFFlat index on `chunks.embedding` is dropped in favor of exact search: found by the retrieval eval, it truncated results to 2-4 chunks because it was built before data was loaded and searched with `probes = 1`. |
| [0006](0006-pin-embedder-to-cpu.md) | The query embedder is pinned to CPU: two concurrent requests crashed the MPS (Apple GPU) backend with a segfault inside PyTorch. Found while building the frontend. |
| [0007](0007-query-logs-in-postgres-with-rls.md) | Query logs are stored in a Postgres table whose access is enforced by RLS (own rows, or all rows for a senior engineer), written in a background task as the caller, instead of a local file read through an application role check. |
| [0008](0008-ci-on-a-local-supabase-stack.md) | CI runs the RLS suite against a local Supabase stack in Docker instead of a second cloud project, with generation stubbed by default and the eval as a `main`-only gate. Status: accepted and implemented. |
| [0009](0009-hybrid-keyword-and-vector-search.md) | Proposed: opt-in hybrid search, fusing Postgres full-text search with vector search inside a `SECURITY INVOKER` function, so RLS still applies. |
