from __future__ import annotations

import os
import pickle
from dataclasses import dataclass

import numpy as np

from .config import VECTOR_DB_PATH
from .embeddings import embed_texts


try:
    import faiss  # type: ignore
except Exception as e:  # pragma: no cover
    faiss = None  # type: ignore
    _faiss_import_error = e


@dataclass
class VectorDoc:
    text: str
    metadata: dict


class FaissVectorStore:
    """
    Persists:
    - vector_db/index.faiss
    - vector_db/docs.pkl
    - vector_db/embeddings.npy  (for fast subset filtering searches)
    """

    def __init__(self):
        self.index = None
        self.documents: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def build(self, texts: list[str], metadatas: list[dict]):
        if faiss is None:
            raise ImportError(
                f"FAISS is not installed (import error: {_faiss_import_error}). "
                "On Windows, installing FAISS via pip may fail; use conda (faiss-cpu) or a supported wheel."
            )

        embeddings = embed_texts(texts)  # float32
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        dim = int(embeddings.shape[1])
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        self.embeddings = embeddings
        self.documents = [{"text": t, "metadata": m} for t, m in zip(texts, metadatas)]

    def save(self):
        if faiss is None:
            raise ImportError(
                f"FAISS is not installed (import error: {_faiss_import_error})."
            )
        if self.index is None or self.embeddings is None:
            raise ValueError("Build the store before saving.")

        os.makedirs(VECTOR_DB_PATH, exist_ok=True)

        faiss.write_index(self.index, os.path.join(VECTOR_DB_PATH, "index.faiss"))

        with open(os.path.join(VECTOR_DB_PATH, "docs.pkl"), "wb") as f:
            pickle.dump(self.documents, f)

        np.save(os.path.join(VECTOR_DB_PATH, "embeddings.npy"), self.embeddings)

    def load(self):
        if faiss is None:
            raise ImportError(
                f"FAISS is not installed (import error: {_faiss_import_error})."
            )

        self.index = faiss.read_index(os.path.join(VECTOR_DB_PATH, "index.faiss"))

        with open(os.path.join(VECTOR_DB_PATH, "docs.pkl"), "rb") as f:
            self.documents = pickle.load(f)

        self.embeddings = np.load(os.path.join(VECTOR_DB_PATH, "embeddings.npy"))

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Search across the full index.
        query_embedding: shape (1, dim)
        """
        if self.index is None:
            raise ValueError("Index not loaded/built.")

        q = np.asarray(query_embedding, dtype="float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)

        distances, indices = self.index.search(q, int(top_k))

        results: list[dict] = []
        for idx in indices[0]:
            if idx < 0:
                continue
            results.append(self.documents[int(idx)])
        return results

    def search_subset(self, query_embedding: np.ndarray, subset_indices: list[int], top_k: int = 5) -> list[dict]:
        """
        Search only within subset_indices using precomputed embeddings.
        This avoids re-embedding and keeps "strict filtering first" accurate.
        """
        if faiss is None:
            raise ImportError(
                f"FAISS is not installed (import error: {_faiss_import_error})."
            )
        if self.embeddings is None:
            raise ValueError("Embeddings not loaded/built.")

        subset_indices = [int(i) for i in subset_indices if i is not None and int(i) >= 0]
        if not subset_indices:
            return []

        sub_emb = self.embeddings[subset_indices]
        dim = int(sub_emb.shape[1])

        idx = faiss.IndexFlatL2(dim)
        idx.add(sub_emb)

        q = np.asarray(query_embedding, dtype="float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)

        _, local_indices = idx.search(q, min(int(top_k), len(subset_indices)))
        out: list[dict] = []
        for li in local_indices[0]:
            if li < 0:
                continue
            global_i = subset_indices[int(li)]
            out.append(self.documents[global_i])
        return out

