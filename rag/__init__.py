"""
RAG package:
- config: constants
- embeddings: sentence-transformers embedder
- vectorstore: FAISS-backed store + persisted docs/embeddings
- filters: strict schema filtering
- nearby: nearby location expansion
- retriever: embedding + search helper
- query_pipeline: filter -> nearby fallback -> vector retrieval
"""

