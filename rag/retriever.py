from __future__ import annotations

from .embeddings import embed_texts


def retrieve_with_faiss(store, query: str, top_k: int):
    query_embedding = embed_texts([query])
    return store.search(query_embedding, top_k=top_k)

