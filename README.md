# 🔍 Smart Document Search - Hybrid RAG Pipeline

A project that lets you ask questions about long PDFs (manuals, resumes,
textbooks) and get accurate, cited answers — using **hybrid search**
(keyword + semantic) and **reranking**, not just basic keyword matching.

Upload PDFs on a web page, ask questions, get answers with the exact
source file cited — no Docker, no separate ingestion step.

---

## ✨ Features

| Feature | What it does |
|---|---|
| **Two-Way Search** | Combines exact keyword search (BM25) with AI semantic search (embeddings) |
| **Smart Sorting (Rerank)** | Pulls candidate chunks, then reranks locally to keep only the best |
| **Query Clean-up** | Auto-corrects spelling mistakes / messy questions before searching |
| **Source citations** | Every answer shows exactly which PDF(s) it came from |
| **Web UI** | Drag-and-drop PDF upload + chat, right in the browser |

## 🧱 Tech Stack (Free - local embeddings/reranking + free Groq API)

- **FastAPI** - backend API + serves the frontend
- **Vanilla HTML/CSS/JS** - custom frontend (no framework build step)
- **LangChain** - orchestration
- **Qdrant** - vector database, runs **embedded/in-memory** — no server or Docker needed
- **Unstructured** - robust PDF parsing (handles messy real-world PDFs)
- **sentence-transformers (local)** - embeddings, runs on your CPU, ~90MB download
- **Cross-encoder (local)** - reranking, runs on your CPU, ~80MB download
- **Groq API (free tier)** - very fast LLM for answer generation, no local download
- **Streamlit** - a second, simpler UI is also included (`app.py`), useful for quick local testing

---

## 📁 Project Structure

```
Smart-Document-Search-Hybrid-RAG-Pipeline/
├── backend/
│   └── main.py                # FastAPI app: /api/upload, /api/ask, /api/status
├── frontend/
│   ├── index.html              # upload + chat page
│   ├── style.css
│   └── script.js
├── app.py                     # alternate Streamlit UI (simpler, local-only)
├── requirements.txt
├── Dockerfile                  # for deploying the FastAPI app (Render, Railway, Fly.io...)
├── Procfile
├── packages.txt                 # system deps, used if deploying app.py on Streamlit Cloud
├── .env.example                 # copy to .env and fill in your keys
├── .gitignore
├── data/
│   └── sample_docs/             # optional: PDFs for the CLI ingest workflow
└── src/
    ├── config.py                 # all settings in one place
    ├── ingest.py                  # load, chunk, embed, store PDFs
    ├── query_cleanup.py           # fix messy queries
    ├── hybrid_retriever.py        # keyword + vector search + rerank
    └── rag_chain.py                # full pipeline -> final answer
```

---

## 🚀 Running locally (web UI — recommended)

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/2022CS11103/Smart-Document-Search-Hybrid-RAG-Pipeline-.git
cd Smart-Document-Search-Hybrid-RAG-Pipeline-
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Needs `poppler` and `libmagic` at the OS level for PDF parsing:
> - Mac: `brew install poppler`
> - Ubuntu/Linux: `sudo apt-get install poppler-utils libmagic1`
> - Windows: [poppler binaries](https://github.com/oschwartz10612/poppler-windows/releases), add to PATH

### 3. Get a free Groq API key

1. Go to https://console.groq.com/keys
2. Sign up (free, no credit card needed)
3. Click "Create API Key" and copy it

### 4. Set up your `.env` file

```bash
cp .env.example .env
```

Open `.env` and paste your key:
```
GROQ_API_KEY=gsk_your_real_key_here
```

No Qdrant server or Docker needed — the app runs an embedded, in-memory
Qdrant instance automatically.

### 5. Run it

```bash
uvicorn backend.main:app --reload
```

Open **http://127.0.0.1:8000** — upload PDFs on the left, ask questions
on the right. One server, one command, no separate frontend process.

---

## 🧵 Alternate: Streamlit UI

A simpler, single-file UI is also included for quick local testing:

```bash
streamlit run app.py
```

---

## ☁️ Deploying (Render — free tier)

1. Push this repo to GitHub (see below).
2. On [Render](https://render.com), click **New → Web Service**, connect this repo.
   Render detects the `Dockerfile` automatically.
3. Add an environment variable: `GROQ_API_KEY` = your key.
4. Deploy. You'll get a public URL like `https://your-app.onrender.com`.

(`Dockerfile` already installs `poppler-utils` and `libmagic1`, so PDF
parsing works out of the box on Render.)

---

## 🧪 Testing individual pieces (optional, good for learning)

```bash
# Test query cleanup alone
python -m src.query_cleanup

# Test hybrid retrieval + rerank alone
python -m src.hybrid_retriever

# Test the full pipeline in the terminal (no UI)
python -m src.rag_chain
```

---

## 🐙 Maintaining This on GitHub

```bash
git add .
git commit -m "Describe what you changed"
git push
```

> ⚠️ **Never commit your `.env` file** - it contains real API keys.
> The included `.gitignore` already excludes it.

---

## 🔧 Ideas to Extend Further

- Add a `/eval` script using **Ragas** to score answer quality automatically
- Persist documents across sessions (swap in-memory Qdrant for Qdrant Cloud's free tier)
- Per-user sessions (currently one shared document set at a time — fine for a demo, not for multiple simultaneous users)
- Add conversation memory (multi-turn follow-up questions)

---

## 📝 License

MIT - feel free to use this as a learning project or portfolio piece.
