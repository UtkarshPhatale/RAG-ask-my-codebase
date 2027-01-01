from sentence_transformers import SentenceTransformer
from supabase import Client

# Chunks sent to the generator. Decision recorded in docs/eval_baseline.md (k = 5).
DEFAULT_K = 5

# "hybrid" is opt-in (ADR 0009); /ask uses the default.
SEARCH_MODES = ("vector", "hybrid")

# Loaded once at import time — same model used at ingestion. Loading per-request
# would reload ~90MB of weights on every /ask call.
# Pinned to CPU on purpose. On Apple Silicon, sentence-transformers picks the MPS (Metal)
# backend by default, and two requests encoding at once crashed inside PyTorch's MPS
# kernel cache (SIGSEGV in MetalShaderLibrary::exec_unary_kernel, see ADR 0006). FastAPI
# runs sync endpoints on a threadpool, so concurrent requests are concurrent threads.
# For one short query per request, MiniLM on CPU is fast, so the GPU buys nothing here.
_embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def embed_query(text: str) -> list[float]:
    return _embedder.encode(text).tolist()


def retrieve_chunks(
    user_client: Client, question: str, match_count: int = DEFAULT_K, search: str = "vector"
) -> list[dict]:
    """
    Retrieves the top-k most similar chunks for `question`, as the
    AUTHENTICATED USER represented by user_client (publishable key + their
    JWT — see app/auth.py get_current_user).

    Calls the match_chunks() Postgres function via .rpc(), not a raw
    .select(). match_chunks is SECURITY INVOKER (migration 006), so this
    query runs under the CALLER's own Postgres role, and the existing RLS
    policy on `chunks` (role_scoped_chunk_access) filters rows before they
    ever reach this process. There is no manual scope filter here, and
    there must never be one added later -- that would just be app-layer
    filtering hiding behind a database function, which defeats the whole
    point of proving enforcement at the retrieval layer.
    """
    if search not in SEARCH_MODES:
        raise ValueError(f"search must be one of {SEARCH_MODES}, got {search!r}")

    params = {"query_embedding": embed_query(question), "match_count": match_count}
    function = "match_chunks"
    if search == "hybrid":
        # Also SECURITY INVOKER (migration 011), so the same RLS policy applies.
        function = "match_chunks_hybrid"
        params["query_text"] = question

    result = user_client.rpc(function, params).execute()

    return result.data


def lookup_documents(user_client: Client, document_ids: list[str]) -> dict[str, dict]:
    """
    Maps document_id -> {"repo", "path"} for chunks that retrieval ALREADY returned.

    Read as the authenticated user (same client as retrieve_chunks), so RLS on the
    `documents` table applies here too. This labels chunks Postgres has already
    approved; it does not filter anything. A document the user cannot see is simply
    absent from the result, and the caller labels it "unknown" rather than dropping
    the chunk, so this never becomes an app-layer access filter.
    """
    ids = sorted(set(document_ids))
    if not ids:
        return {}
    rows = (
        user_client.table("documents")
        .select("id,repo,path")
        .in_("id", ids)
        .execute()
        .data
    )
    return {r["id"]: {"repo": r["repo"], "path": r["path"]} for r in rows}
