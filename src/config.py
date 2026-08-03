"""
config.py
---------
Central place for all settings.

- Embeddings: HuggingFace sentence-transformers (local, free, ~90MB download)
- Reranking: local cross-encoder model (local, free, ~80MB download)
- Answer generation: Groq API (free tier, no local download, very fast)

Only ONE key is needed: a free Groq API key from https://console.groq.com/keys
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Local embedding model (downloaded once, then cached) ---
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384  # dimension of the model above

# --- Groq (free, fast, cloud-hosted LLM — no local download needed) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# --- Local cross-encoder reranker model ---
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- Qdrant Vector DB ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "smart_doc_search")

# --- Chunking settings ---
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# --- Retrieval settings ---
TOP_K_DENSE = 10        # how many chunks vector search returns
TOP_K_SPARSE = 10       # how many chunks keyword (BM25) search returns
TOP_K_FINAL = 5          # how many chunks survive after reranking
