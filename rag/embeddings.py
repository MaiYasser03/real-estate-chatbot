from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL

_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Returns float32 embeddings shaped (N, dim) for FAISS.
    """
    model = get_embedder()
    emb = model.encode(texts, show_progress_bar=True)
    return np.asarray(emb, dtype="float32")

