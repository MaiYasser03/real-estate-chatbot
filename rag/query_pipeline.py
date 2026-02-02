from __future__ import annotations

from .config import TOP_K
from .embeddings import embed_texts
from .filters import apply_schema_filters
from .nearby import expand_locations
from .vectorstore import FaissVectorStore


def run_rag_query(
    user_query: str,
    filled_schema: dict,
    all_documents: list[dict] | None = None,
    top_k: int = TOP_K,
    return_debug: bool = False,
):
    """
    1) Strict filter by schema (on documents list)
    2) If empty -> nearby location fallback
    3) Semantic retrieval (FAISS) *within* the filtered set (true strict-first behavior)

    Note:
    - If `all_documents` is None, this loads docs from the saved vector DB.
    """

    store = FaissVectorStore()
    store.load()

    docs = all_documents if all_documents is not None else store.documents

    debug = {
        "strict_count": 0,
        "nearby_used": False,
        "final_pool_count": 0,
    }

    # Step 1: strict filter
    filtered_docs = apply_schema_filters(docs, filled_schema)
    debug["strict_count"] = len(filtered_docs)

    # Step 2: nearby fallback
    if not filtered_docs and filled_schema.get("location"):
        debug["nearby_used"] = True
        nearby_locations = expand_locations(filled_schema.get("city"), filled_schema["location"])

        def _loc_ok(d):
            loc = (d.get("metadata", {}) or {}).get("location")
            return isinstance(loc, str) and loc.strip().lower() in nearby_locations

        filtered_docs = [d for d in docs if _loc_ok(d)]

    if not filtered_docs:
        return ([], debug) if return_debug else []

    debug["final_pool_count"] = len(filtered_docs)

    # Step 3: vector retrieval within subset
    query_embedding = embed_texts([user_query])

    # Map filtered docs back to global indices in store.documents
    # (If you pass an external all_documents list, we fall back to full search.)
    # Build subset indices using stable listing IDs when possible.
    # This works even if `all_documents` came from loading docs.pkl separately.
    def _doc_id(d):
        m = (d.get("metadata", {}) or {})
        return m.get("id") or d.get("id")

    filtered_ids = {_doc_id(d) for d in filtered_docs}
    filtered_ids.discard(None)

    if filtered_ids:
        subset_indices = []
        for i, d in enumerate(store.documents):
            if _doc_id(d) in filtered_ids:
                subset_indices.append(i)
        results = store.search_subset(query_embedding, subset_indices=subset_indices, top_k=top_k)
        return (results, debug) if return_debug else results

    # Last resort: search full store and then filter by schema again.
    results = store.search(query_embedding, top_k=max(top_k * 10, top_k))
    reranked = apply_schema_filters(results, filled_schema)
    out = reranked[:top_k]
    return (out, debug) if return_debug else out

