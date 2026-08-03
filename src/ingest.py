"""
ingest.py
---------
STEP 1 of the pipeline: read messy real-world PDFs, break them into
chunks, turn chunks into embeddings, and save everything into Qdrant.

Run this file once whenever you add new PDFs to data/sample_docs/.

Usage:
    python -m src.ingest
"""

import os
from typing import List, Optional
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from src.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIM,
    QDRANT_URL,
    QDRANT_API_KEY,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

DATA_DIR = "data/sample_docs"


def load_documents(data_dir: str = DATA_DIR):
    """Load every PDF in data_dir (the folder-based / CLI workflow)."""
    paths = [
        os.path.join(data_dir, filename)
        for filename in os.listdir(data_dir)
        if filename.lower().endswith(".pdf")
    ]
    return load_documents_from_paths(paths)


def load_documents_from_paths(paths: List[str]):
    """Load PDFs from an explicit list of file paths using 'Unstructured' —
    this handles messy real PDFs (weird layouts, tables, scanned-ish text)
    far better than basic pypdf text extraction. Used by both the CLI
    (load_documents) and the Streamlit uploader in app.py."""
    all_docs = []
    for path in paths:
        print(f"Loading: {path}")
        loader = UnstructuredPDFLoader(path, mode="elements")
        docs = loader.load()
        for doc in docs:
            # Use just the filename (not a temp-folder path) as the citation source
            doc.metadata["source"] = os.path.basename(path)
        all_docs.extend(docs)
    print(f"Loaded {len(all_docs)} raw elements from PDFs.")
    return all_docs


def chunk_documents(docs):
    """Split long documents into overlapping chunks so the retriever
    can find precise, relevant sections instead of whole pages."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")
    return chunks


def get_qdrant_client() -> QdrantClient:
    """Default CLI client: connects to a running Qdrant server (Docker or
    Qdrant Cloud) using QDRANT_URL. The Streamlit app builds its own
    embedded (in-memory) client instead and passes it into
    build_vector_store(), so no Docker/server is required for the UI flow."""
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def ensure_collection(client: QdrantClient, collection_name: str = COLLECTION_NAME, embedding_size: int = EMBEDDING_DIM):
    """Create the Qdrant collection if it doesn't already exist."""
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_size, distance=Distance.COSINE),
        )
        print(f"Created new Qdrant collection: {collection_name}")
    else:
        print(f"Using existing Qdrant collection: {collection_name}")


def build_vector_store(chunks, client: Optional[QdrantClient] = None, collection_name: str = COLLECTION_NAME):
    """Embeds chunks locally and stores them in Qdrant.

    Pass an existing `client` (e.g. an in-memory QdrantClient created by
    app.py) to reuse it; otherwise a URL-based client is created from
    config (the Docker/Qdrant Cloud workflow).
    """
    # Local, free embedding model — downloads once (~90MB) then runs on your CPU.
    print(f"Loading local embedding model: {EMBEDDING_MODEL_NAME} (first run downloads it)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    if client is None:
        client = get_qdrant_client()
    ensure_collection(client, collection_name=collection_name, embedding_size=EMBEDDING_DIM)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    vector_store.add_documents(chunks)
    print("All chunks embedded and stored in Qdrant.")
    return vector_store


def main():
    docs = load_documents()
    if not docs:
        print(f"No PDFs found in {DATA_DIR}. Add some PDF files and re-run.")
        return
    chunks = chunk_documents(docs)
    build_vector_store(chunks)
    print("Ingestion complete. You can now run: streamlit run app.py")


if __name__ == "__main__":
    main()
