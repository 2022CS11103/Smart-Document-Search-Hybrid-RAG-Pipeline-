"""
app.py
------
Streamlit UI for the Smart Document Search system.

Flow:
    1. Upload one or more PDFs in the sidebar.
    2. Click "Process documents" — they're loaded, chunked, embedded, and
       stored in an in-memory Qdrant instance for this session.
    3. Ask questions in the chat box. Answers use hybrid (keyword +
       semantic) search, reranked locally, then written by Groq's LLM.

This uses an EMBEDDED, in-memory Qdrant client, so no Docker container or
external Qdrant server is required — this makes the app deployable as-is
on Streamlit Community Cloud. The only secret you need is GROQ_API_KEY.

Run locally with:
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from qdrant_client import QdrantClient

from src.ingest import load_documents_from_paths, chunk_documents, build_vector_store
from src.rag_chain import SmartDocSearch
from src.config import GROQ_API_KEY, COLLECTION_NAME

st.set_page_config(page_title="Smart Document Search", page_icon="🔍", layout="wide")
st.title("🔍 Smart Document Search (Hybrid RAG)")
st.caption(
    "Upload one or more PDFs, then ask questions about them. "
    "Keyword + semantic search, reranked locally for accuracy."
)

if not GROQ_API_KEY:
    st.warning(
        "No GROQ_API_KEY found. Set it as an environment variable (or a Streamlit "
        "secret when deployed) before asking questions — get a free key at "
        "https://console.groq.com/keys",
        icon="⚠️",
    )

# --- session state -----------------------------------------------------
if "qdrant_client" not in st.session_state:
    st.session_state.qdrant_client = QdrantClient(location=":memory:")
if "bot" not in st.session_state:
    st.session_state.bot = None
if "history" not in st.session_state:
    st.session_state.history = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

# --- sidebar: upload + process -----------------------------------------
with st.sidebar:
    st.header("1. Upload your PDFs")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    process_clicked = st.button(
        "Process documents", type="primary", disabled=not uploaded_files
    )

    if process_clicked:
        with st.spinner("Reading, chunking, and embedding your PDFs..."):
            # Start each processing run with a clean, in-memory collection.
            fresh_client = QdrantClient(location=":memory:")

            tmp_dir = tempfile.mkdtemp()
            tmp_paths = []
            for f in uploaded_files:
                path = os.path.join(tmp_dir, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                tmp_paths.append(path)

            docs = load_documents_from_paths(tmp_paths)

            if not docs:
                st.error("Couldn't extract any text from those PDF(s).")
            else:
                chunks = chunk_documents(docs)
                build_vector_store(
                    chunks, client=fresh_client, collection_name=COLLECTION_NAME
                )

                st.session_state.qdrant_client = fresh_client
                st.session_state.bot = SmartDocSearch(
                    client=fresh_client, collection_name=COLLECTION_NAME
                )
                st.session_state.processed_files = [f.name for f in uploaded_files]
                st.session_state.history = []

        if st.session_state.bot is not None:
            st.success(f"Processed {len(uploaded_files)} file(s). Ask away!")

    if st.session_state.processed_files:
        st.divider()
        st.caption("📄 Indexed documents:")
        for name in st.session_state.processed_files:
            st.caption(f"• {name}")

        if st.button("Reset"):
            st.session_state.qdrant_client = QdrantClient(location=":memory:")
            st.session_state.bot = None
            st.session_state.history = []
            st.session_state.processed_files = []
            st.rerun()

# --- main: chat ----------------------------------------------------------
if st.session_state.bot is None:
    st.info("👈 Upload PDF(s) in the sidebar and click **Process documents** to get started.")
else:
    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            if turn["sources"]:
                st.caption("Sources: " + ", ".join(sorted(set(turn["sources"]))))

    user_input = st.chat_input("Ask something about your documents...")

    if user_input:
        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching + reranking..."):
                result = st.session_state.bot.ask(user_input)
            st.write(result["answer"])
            if result["sources"]:
                st.caption("Sources: " + ", ".join(sorted(set(result["sources"]))))

        st.session_state.history.append(
            {
                "question": user_input,
                "answer": result["answer"],
                "sources": result["sources"],
            }
        )
