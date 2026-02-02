import os

# Embedding model (downloads on first use)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Where FAISS index + docs are saved (relative to project root)
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./vector_db")

# Default retrieval depth
TOP_K = int(os.getenv("TOP_K", "5"))

