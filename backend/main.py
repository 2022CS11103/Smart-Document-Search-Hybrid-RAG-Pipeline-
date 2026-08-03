"""
backend/main.py
----------------
FastAPI backend for Smart Document Search.

Routes:
  GET  /api/status   -> is a document set ready? which files?
  POST /api/upload    -> upload PDF(s), ingest into an in-memory Qdrant collection
  POST /api/ask        -> ask a question against the currently ingested docs
  /                    -> serves the static frontend (frontend/index.html etc.)

NOTE ON SCOPE: this keeps ONE global in-memory session — good for a single
demo/reviewer at a time (e.g. sending this link to a founder). It is not
multi-tenant: if two people upload different PDFs at once, the second
upload replaces the first. For real multi-user use, swap `state` for a
per-session store keyed by a cookie/session id.

Run locally with:
    uvicorn backend.main:app --reload
"""

import os
import shutil
import tempfile
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from qdrant_client import QdrantClient

from src.ingest import load_documents_from_paths, chunk_documents, build_vector_store
from src.rag_chain import SmartDocSearch
from src.config import GROQ_API_KEY, COLLECTION_NAME

app = FastAPI(title="Smart Document Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class _State:
    bot: Optional[SmartDocSearch] = None
    files: List[str] = []


state = _State()


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: List[str]


@app.get("/api/status")
def status():
    return {
        "ready": state.bot is not None,
        "files": state.files,
        "groq_key_set": bool(GROQ_API_KEY),
    }


@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "No files were uploaded.")

    tmp_dir = tempfile.mkdtemp()
    tmp_paths = []
    try:
        for f in files:
            if not f.filename.lower().endswith(".pdf"):
                raise HTTPException(400, f"{f.filename} isn't a PDF.")
            path = os.path.join(tmp_dir, f.filename)
            with open(path, "wb") as out:
                shutil.copyfileobj(f.file, out)
            tmp_paths.append(path)

        docs = load_documents_from_paths(tmp_paths)
        if not docs:
            raise HTTPException(422, "Couldn't extract any text from those PDF(s).")

        chunks = chunk_documents(docs)

        # Fresh in-memory collection every time documents are (re)processed.
        client = QdrantClient(location=":memory:")
        build_vector_store(chunks, client=client, collection_name=COLLECTION_NAME)

        state.bot = SmartDocSearch(client=client, collection_name=COLLECTION_NAME)
        state.files = [f.filename for f in files]

        return {"status": "ok", "files": state.files}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if state.bot is None:
        raise HTTPException(400, "No documents processed yet — upload PDFs first.")
    if not req.question.strip():
        raise HTTPException(400, "Question can't be empty.")

    result = state.bot.ask(req.question)
    return AskResponse(answer=result["answer"], sources=sorted(set(result["sources"])))


# --- serve the static frontend -------------------------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
