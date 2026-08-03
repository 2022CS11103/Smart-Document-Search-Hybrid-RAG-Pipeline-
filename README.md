# 🔍 Smart Document Search - Hybrid RAG Pipeline

A project that lets you ask questions
about long PDFs (manuals, resumes, textbooks) and get accurate answers -
using **hybrid search** (keyword + semantic) and **reranking**, not just
basic keyword matching.


---

## ✨ Features

| Feature | What it does |
|---|---|
| **Two-Way Search** | Combines exact keyword search (BM25) with AI semantic search (embeddings) |
| **Smart Sorting (Rerank)** | Pulls ~20 candidate chunks, then uses Cohere Rerank to keep only the top 5 best |
| **Query Clean-up** | Auto-corrects spelling mistakes / messy questions before searching |
| **Source citations** | Every answer tells you which PDF it came from |

## 🧱 Tech Stack (Free - local embeddings/reranking + free Groq API)

- **LangChain** - orchestration
- **Qdrant** - vector database (runs locally via Docker)
- **Unstructured** - robust PDF parsing (handles messy real-world PDFs)
- **sentence-transformers (local)** - embeddings, runs on your CPU, ~90MB download
- **Cross-encoder (local)** - reranking, runs on your CPU, ~80MB download
- **Groq API (free tier)** - very fast LLM for answer generation, no local download
- **Streamlit** - simple chat UI

---

## 📁 Project Structure

```
hybrid-rag-pipeline/
├── app.py                    # Streamlit chat UI
├── requirements.txt
├── .env.example               # copy to .env and fill in your keys
├── .gitignore
├── data/
│   └── sample_docs/           # put your PDFs here
└── src/
    ├── config.py               # all settings in one place
    ├── ingest.py                # Step 1: load, chunk, embed, store PDFs
    ├── query_cleanup.py         # Step 2: fix messy queries
    ├── hybrid_retriever.py      # Step 3+4: keyword + vector search + rerank
    └── rag_chain.py             # Step 5: full pipeline -> final answer
```

---

## 🚀 Setup Instructions

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/<your-username>/hybrid-rag-pipeline.git
cd hybrid-rag-pipeline
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start Qdrant (vector database)

Easiest way — Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Keep this terminal window open/running while you use the app.

### 4. Get a free Groq API key

1. Go to https://console.groq.com/keys
2. Sign up (free, no credit card needed)
3. Click "Create API Key" and copy it

### 5. Set up your `.env` file

```bash
cp .env.example .env
```

Open `.env` and paste your key:
```
GROQ_API_KEY=gsk_your_real_key_here
```

Everything else (Qdrant URL, model name) already has sensible defaults -
no other keys needed. Embeddings and reranking run locally on your CPU
(small ~90MB and ~80MB downloads happen automatically on first run).

### 6. Add your PDFs

Drop any PDF files into `data/sample_docs/`.

### 7. Ingest the documents (run once per new PDF)

```bash
python -m src.ingest
```

This reads your PDFs, splits them into chunks, creates embeddings
locally (first run downloads the small embedding model, ~90MB), and
stores everything in Qdrant.

### 8. Run the app

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`) and
start asking questions!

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

### First time pushing this project

```bash
cd hybrid-rag-pipeline
git init
git add .
git commit -m "Initial commit: hybrid RAG pipeline (Project 1)"
git branch -M main
git remote add origin https://github.com/<your-username>/hybrid-rag-pipeline.git
git push -u origin main
```

> ⚠️ **Never commit your `.env` file** - it contains real API keys.
> The included `.gitignore` already excludes it.

### Day-to-day workflow (as you keep improving it)

```bash
git add .
git commit -m "Describe what you changed, e.g. 'Add PDF upload via UI'"
git push
```

### Suggested commit milestones (great for your portfolio's commit history!)

1. `Initial commit: project scaffold`
2. `Add PDF ingestion pipeline`
3. `Add query cleanup step`
4. `Add hybrid retriever (BM25 + vector)`
5. `Add Cohere reranking`
6. `Add Streamlit chat UI`
7. `Add README and setup docs`

A clean, incremental commit history like this is exactly what hiring
managers like to see - it shows you built the system step by step and
understand *why* each piece exists, not just that you copy-pasted a tutorial.

### Good practice for your GitHub repo page

- Add a short **demo GIF/screenshot** of the Streamlit UI to the README
- Add a **"Why I built this"** section explaining the real-world problem
  (companies need to search private/messy documents accurately)
- Pin this repo on your GitHub profile

---

## 🔧 Ideas to Extend Further (bonus points for your portfolio)

- Swap OpenAI embeddings for a free local model (`sentence-transformers`)
- Add a `/eval` script using **Ragas** to score answer quality automatically
- Add PDF upload directly in the Streamlit UI instead of a fixed folder
- Deploy the Streamlit app for free on Streamlit Community Cloud
- Add conversation memory (multi-turn follow-up questions)

---

## 📝 License

MIT - feel free to use this as a learning project or portfolio piece.
