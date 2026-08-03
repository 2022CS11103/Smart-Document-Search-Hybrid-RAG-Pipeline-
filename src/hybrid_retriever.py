"""
hybrid_retriever.py
--------------------
STEP 3 (Two-Way Search) + STEP 4 (Smart Sorting / Re-ranking):

1. Run a KEYWORD search (BM25) — catches exact terms, names, numbers.
2. Run a VECTOR (semantic) search — catches meaning even with different wording.
3. Combine both result sets (Ensemble).
4. Send the combined candidates through Cohere Rerank to pick the
   best final chunks.
"""

from typing import Sequence, Optional, Any
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.callbacks import Callbacks
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import (
    EMBEDDING_MODEL_NAME,
    RERANK_MODEL_NAME,
    QDRANT_URL,
    QDRANT_API_KEY,
    COLLECTION_NAME,
    TOP_K_DENSE,
    TOP_K_SPARSE,
    TOP_K_FINAL,
)


class LocalCrossEncoderReranker(BaseDocumentCompressor):
    """Free, local replacement for Cohere Rerank. Uses a small
    cross-encoder model that runs on your own CPU — no API key, no cost.
    This is the 'Smart Sorting' step: it scores each candidate chunk
    against the question and keeps only the best ones."""

    model_name: str = RERANK_MODEL_NAME
    top_n: int = TOP_K_FINAL
    _model: Any = None

    class Config:
        arbitrary_types_allowed = True

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            print(f"Loading local rerank model: {self.model_name} (first run downloads it)...")
            object.__setattr__(self, "_model", CrossEncoder(self.model_name))
        return self._model

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,
    ) -> Sequence[Document]:
        if not documents:
            return []
        model = self._get_model()
        pairs = [(query, doc.page_content) for doc in documents]
        scores = model.predict(pairs)
        scored_docs = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_docs[: self.top_n]]


def _load_vector_store(client: Optional[QdrantClient] = None, collection_name: str = COLLECTION_NAME) -> QdrantVectorStore:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    if client is None:
        client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    return QdrantVectorStore(client=client, collection_name=collection_name, embedding=embeddings)


def _load_all_chunks_for_bm25(vector_store: QdrantVectorStore, collection_name: str = COLLECTION_NAME):
    """BM25 needs the raw text chunks in memory. We pull every stored
    chunk back out of Qdrant once, so keyword search has a corpus to work on."""
    client = vector_store.client
    all_points, _ = client.scroll(
        collection_name=collection_name,
        limit=10_000,          # fine for a portfolio project; paginate for huge corpora
        with_payload=True,
        with_vectors=False,
    )
    from langchain_core.documents import Document

    docs = []
    for point in all_points:
        payload = point.payload or {}
        text = payload.get("page_content", "")
        metadata = payload.get("metadata", {})
        if text:
            docs.append(Document(page_content=text, metadata=metadata))
    return docs


def build_hybrid_retriever(client: Optional[QdrantClient] = None, collection_name: str = COLLECTION_NAME):
    """Returns a retriever that does keyword + vector search, then reranks.

    Pass an existing `client` (e.g. an in-memory QdrantClient shared with
    ingest.py) so retrieval sees the documents just ingested in the same
    Streamlit session; otherwise a URL-based client is created from config.
    """
    vector_store = _load_vector_store(client=client, collection_name=collection_name)

    # --- Vector (semantic) retriever ---
    dense_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K_DENSE})

    # --- Keyword (BM25) retriever ---
    bm25_corpus = _load_all_chunks_for_bm25(vector_store, collection_name=collection_name)
    sparse_retriever = BM25Retriever.from_documents(bm25_corpus)
    sparse_retriever.k = TOP_K_SPARSE

    # --- Combine both (Two-Way Search) ---
    ensemble_retriever = EnsembleRetriever(
        retrievers=[sparse_retriever, dense_retriever],
        weights=[0.4, 0.6],  # slightly favor semantic search; tune as you like
    )

    # --- Smart Sorting: rerank combined candidates, keep only the best ---
    reranker = LocalCrossEncoderReranker(top_n=TOP_K_FINAL)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble_retriever,
    )

    return compression_retriever


if __name__ == "__main__":
    retriever = build_hybrid_retriever()
    results = retriever.invoke("What is the refund policy?")
    for i, doc in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(doc.page_content[:300])
