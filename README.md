# 📄 DocChat — RAG Chatbot for Your Documents

![CI](https://github.com/Anfal-Jamil/Docchat/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Upload PDFs, Word docs, or text files and ask questions about them in a chat
interface. Answers are grounded in the actual document content — with
page-level citations — instead of the model guessing from general knowledge.

## Why I built this
I wanted to understand how RAG (Retrieval-Augmented Generation) systems actually
work under the hood, rather than just calling a pre-built library and treating
it as a black box. So I built the full pipeline myself — document chunking,
embedding, vector search, and grounded generation with citations — and paired
it with Claude for the final answer.

I also wanted this project to reflect real engineering practice, not just a
notebook that runs once. That's why it includes a full test suite (mocking
external services like the vector database and the LLM API so tests run fast
and don't need API keys), a CI pipeline that verifies the project on a clean
machine on every push, and Docker packaging so it can be deployed anywhere
with one command.

## Demo
[Add a GIF or screenshot of the chat UI in action here — this matters more
than anything else in the README for a first impression.]

## Features
- 📁 Multi-format ingestion: PDF, DOCX, and TXT
- 🔍 Semantic search over document chunks using local embeddings (no API cost for retrieval)
- 💬 Streaming chat responses with page-level source citations
- 🧠 Multi-turn conversation memory per session
- 🎯 Scope questions to specific uploaded documents
- ✅ Fallback response when no relevant content is found — never hallucinates from nothing
- 🧪 30 unit tests covering ingestion, memory, vector store, and pipeline logic
- 🐳 Dockerized, with CI running tests + lint on every push

## How it works

```
Upload (PDF/DOCX/TXT)
        │
        ▼
Text extraction ──▶ Chunking (500 words, 50-word overlap)
        │
        ▼
Local embeddings (sentence-transformers) ──▶ ChromaDB (vector store)
        │
        ▼
User question ──▶ similarity search ──▶ top-k relevant chunks
        │
        ▼
Claude generates answer, grounded only in retrieved chunks
        │
        ▼
Streamed response + source citations (file + page number)
```

## Tech stack
| Layer | Tech |
|---|---|
| Backend API | FastAPI |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, runs locally) |
| Vector store | ChromaDB |
| LLM | Claude (Anthropic API) |
| Frontend | Streamlit |
| Testing | pytest, unittest.mock |
| CI | GitHub Actions |
| Containerization | Docker, Docker Compose |

## Getting started

### Option A — run locally

```bash
git clone https://github.com/YOUR_USERNAME/docchat.git
cd docchat
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env   # then add your ANTHROPIC_API_KEY
```

Run the backend:
```bash
uvicorn app.api:app --reload
```

In a second terminal, run the frontend:
```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501`, upload a document, and start asking questions.

### Option B — run with Docker

```bash
cp .env.example .env   # add your ANTHROPIC_API_KEY
docker compose up --build
```

- API: `http://localhost:8000`
- UI: `http://localhost:8501`

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest --cov=app --cov-report=term-missing
```

All external services (ChromaDB, the Anthropic API) are mocked in the test
suite, so tests run fast and don't require an API key or network access.
Lint with:
```bash
ruff check app/ tests/ eval/ streamlit_app.py
```

## Evaluating retrieval + answer quality

There's a small evaluation harness in `eval/`. Edit `eval/qa_testset.json`
with real questions about documents you've ingested, then run:

```bash
python -m scripts.ingest path/to/your/document.pdf   # seed the vector store
python -m eval.run_eval
```

This reports:
- **Retrieval hit-rate** — did the top-k retrieved chunks include a chunk from the expected source document?
- **Keyword coverage** — does the generated answer mention the expected keywords?

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload` | Upload and ingest a PDF/DOCX/TXT file |
| `GET` | `/sources` | List all ingested document names |
| `DELETE` | `/sources/{name}` | Remove a document and its chunks |
| `POST` | `/session` | Create a new conversation session id |
| `DELETE` | `/session/{id}` | Clear a session's conversation memory |
| `POST` | `/chat` | Ask a question, get the full answer at once |
| `POST` | `/chat/stream` | Ask a question, get a streamed (ndjson) response |
| `GET` | `/health` | Health check |

## Project structure
```
docchat/
├── app/
│   ├── api.py            # FastAPI routes
│   ├── ingestion.py       # PDF/DOCX/TXT loading + chunking
│   ├── vector_store.py     # ChromaDB wrapper
│   ├── rag_pipeline.py     # Retrieval + generation + streaming
│   └── memory.py          # Conversation memory
├── tests/                # Unit tests (mocked external services)
├── eval/                 # Retrieval/answer quality evaluation
├── scripts/ingest.py       # Headless ingestion CLI
├── streamlit_app.py       # Chat UI
├── Dockerfile / docker-compose.yml
└── .github/workflows/ci.yml
```

## Design decisions
- **Word-based chunking with overlap**: keeps the pipeline dependency-free
  and easy to reason about. Overlap prevents relevant context from being
  split across chunk boundaries. Covered by unit tests including an
  "every word is preserved across chunks" check.
- **Local embeddings**: avoids API cost/rate limits for the embedding step;
  only the final generation call uses the LLM API.
- **Lazy imports for heavy dependencies** (`chromadb`, `anthropic`) inside
  functions rather than at module level, so the app can boot and be tested
  without requiring the embedding model to be downloaded first.
- **Guarding empty-collection queries**: ChromaDB errors if you request more
  results than exist in the collection — the wrapper checks collection size
  first, both to avoid the error and to make "no documents uploaded yet" a
  clean empty result instead of a crash.

## What I'd improve next
- Token-aware chunking instead of word-count based
- A larger, curated eval set with human-graded answer quality (not just keyword matching)
- Persistent conversation memory (Redis) instead of in-process memory
- Support for scanned/image PDFs via OCR

## License
MIT — see [LICENSE](LICENSE)
