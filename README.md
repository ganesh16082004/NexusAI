# Production RAG Knowledge Assistant

A production-grade Retrieval-Augmented Generation (RAG) application. Upload PDF, DOCX, TXT or CSV documents, ask questions, get citation-grounded answers backed by PostgreSQL + pgvector hybrid retrieval.

**Backend regression tests (run locally to verify)** · **6 frontend pages** · **Docker-ready** · **Resume-grade**

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Frontend (Next.js)                     │
│  Upload Page │ Documents │ Chat │ Evals │ Debug Drawer   │
└────────────────────────┬─────────────────────────────────┘
                         │ HTTP
┌────────────────────────▼─────────────────────────────────┐
│                  Backend (FastAPI)                        │
│  /documents  │  /chat/query  │  /evals/run               │
│                                                          │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────────┐   │
│  │Ingestion │  │ Retrieval │  │ Answer Generation    │   │
│  │ PDF→text │  │ Vector+KW │  │ LLM + Citations      │   │
│  │ Chunking │  │ Hybrid     │  │ Hallucination check  │   │
│  └────┬─────┘  └─────┬─────┘  └──────────┬───────────┘   │
│       │              │                   │               │
│  ┌────▼──────────────▼───────────────────▼───────────┐   │
│  │            PostgreSQL + pgvector                   │   │
│  │  Documents │ Chunks │ Embeddings │ QueryLogs       │   │
│  └───────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────┘
```

## Features

- **Multi-format ingestion**: PDF (page-aware text extraction), DOCX (heading sections and tables), UTF-8 TXT and CSV (header-labelled rows in groups of 50). Non-PDF source numbers refer to logical sections, not physical pages. Maximum upload: 20 MB. Scanned PDFs without extractable text require OCR, which is not included.
- **Configurable chunking**: fixed token windows, recursive boundary-aware splitting (default), or semantic sentence grouping using adjacent embedding cosine similarity. Source pages/sections are preserved; each chunk records its strategy and settings in metadata. Semantic mode uses no overlap and requires additional embedding calls.
- **Embedding generation** with Gemini by default, with optional OpenAI models, 1536-dimensional vectors, and embedding-space metadata that prevents cross-model vector comparisons. Explicit mock mode is for tests only.
- **Hybrid retrieval** combining vector similarity (cosine) + keyword matching with weighted score fusion
- **Citation-grounded answers** enforced via system prompt; LLM refuses when context is insufficient
- **Query-level observability** logs every query with latency, token usage, cost, and retrieved chunks
- **Evaluation pipeline** measures retrieval relevance, citation coverage, faithfulness, and latency
- **Clean Next.js frontend** with upload, document list, chat with citations, debug drawer, and eval dashboard

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, FastAPI |
| RAG | LangChain, tiktoken, Gemini embeddings (OpenAI optional) |
| Database | PostgreSQL 16 + pgvector |
| ORM | SQLAlchemy 2.0 + Alembic |
| Frontend | Next.js 14, TypeScript, Tailwind CSS |
| LLM | Gemini Flash (default), OpenAI optional |
| Testing | pytest + pytest-asyncio |
| Infra | Docker, Docker Compose |

## Repository Structure

```
production-rag-assistant/
├── backend/
│   ├── app/
│   │   ├── api/           # FastAPI routers (documents, chat, evals)
│   │   ├── core/          # Config (pydantic-settings)
│   │   ├── db/            # SQLAlchemy session + engine
│   │   ├── models/        # SQLAlchemy ORM models
│   │   ├── schemas/       # Pydantic request/response schemas
│   │   ├── services/      # Document upload, chunking
│   │   ├── rag/           # Embeddings, retrieval, answer generation, ingestion
│   │   ├── evals/         # Evaluation metrics service
│   │   ├── observability/ # (query logging integrated in chat API)
│   │   ├── tests/         # 65 tests across 10 test files
│   │   └── main.py        # FastAPI app entry point
│   ├── alembic/           # Database migrations
│   ├── pyproject.toml     # Dependencies
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── app/           # Next.js pages (home, upload, documents, chat, evals)
│   │   ├── components/    # Reusable components
│   │   └── lib/           # API client
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Local Setup

### Prerequisites

- Docker and Docker Compose (or local PostgreSQL + pgvector)
- An API key for the selected embedding and chat providers (OpenAI or Gemini).

### Quick Start (Docker)

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
docker compose up --build
```

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Manual Setup

```bash
# Backend
cd backend
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload

# Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

## Provider configuration

Gemini is the default for both embeddings and answer generation. Add your key to your local .env (never commit keys):

```dotenv
EMBEDDING_PROVIDER=gemini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_CHAT_MODEL=gemini-flash-latest
```

OpenAI supports text-embedding-3-small and text-embedding-3-large; Gemini supports gemini-embedding-2 and gemini-embedding-001 (the latter has a smaller input limit; use shorter chunks). All are requested at 1536 dimensions. Chat and embedding providers can be set independently. Restart the backend after changing environment settings. Reprocess documents after changing the embedding model: untagged or differently tagged vectors are excluded from vector retrieval, but their text can still be returned by keyword retrieval. Only one active embedding configuration is indexed per document; side-by-side benchmark storage is future work. Provider failures return an error rather than an insufficient-evidence answer. Unknown model pricing is reported as unavailable. Use a fixed model version for reproducible experiments rather than a moving chat alias. Documents sent to remote providers leave the local machine.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql+psycopg2://raguser:ragpass@localhost:5432/ragdb` | PostgreSQL connection |
| `EMBEDDING_PROVIDER` | `gemini` | Embedding provider; OpenAI and explicit mock mode also supported |
| `LLM_PROVIDER` | `gemini` | Answer generation provider; OpenAI optional |
| `GEMINI_API_KEY` | (required for Gemini) | Gemini API key |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Default embedding model |
| `GEMINI_CHAT_MODEL` | `gemini-flash-latest` | Default answer generation model |
| `OPENAI_API_KEY` | (optional) | Required only when using OpenAI |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model for answers |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Chunk size in tokens |
| `CHUNK_OVERLAP` | `200` | Chunk overlap in tokens |
| `TOP_K` | `5` | Chunks retrieved per query |
| `HYBRID_VECTOR_WEIGHT` | `0.7` | Weight for vector score |
| `HYBRID_KEYWORD_WEIGHT` | `0.3` | Weight for keyword score |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/documents/upload` | Upload a PDF, DOCX, TXT or CSV |
| `GET` | `/documents/` | List all documents |
| `GET` | `/documents/{id}` | Get document metadata |
| `GET` | `/documents/{id}/chunks` | Get document chunks |
| `POST` | `/documents/{id}/process` | Run ingestion; optional query parameters: strategy (fixed/recursive/semantic), chunk_size (16–4096), chunk_overlap, semantic_threshold (0–1) |
| `POST` | `/chat/query` | Ask a question, get cited answer |
| `POST` | `/evals/run` | Run evaluation suite |

## How to Upload a Document

1. Open http://localhost:3000/upload
2. Select a PDF, DOCX, TXT or CSV file, choose a chunking strategy and click "Upload & Index"
3. The backend extracts text, chunks it, generates embeddings, and stores everything
4. Check ingestion status on the Documents page

## How to Ask Questions

1. Open http://localhost:3000/chat
2. Type your question
3. The system retrieves relevant chunks and generates a cited answer
4. Citations appear inline as [1], [2], etc.
5. Click "Show Debug" to see retrieval scores, latency, and token usage

## How to Run Evals

```bash
# Via API
curl -X POST http://localhost:8000/evals/run

# Or use the Evals page at http://localhost:3000/evals
```

First, seed evaluation examples:

```python
from app.models.document import EvaluationExample
# Add examples to DB with questions, expected keywords
```

## Running Tests

```bash
cd backend
python -m pytest app/tests/ -v
```

Test coverage:
- Models & database (6 tests)
- PDF extraction & upload (8 tests)
- Chunking pipeline (7 tests)
- Embeddings & ingestion (9 tests)
- Retrieval (10 tests)
- Answer generation & citations (10 tests)
- Observability (5 tests)
- Evaluation metrics (7 tests)
- Additional multi-format and configurable chunking tests are included. Run pytest for the current count and results.

## Resume Bullets

- Built a production RAG assistant with document ingestion, semantic chunking, pgvector retrieval, citation-grounded answers, and FastAPI inference endpoints.
- Implemented retrieval evaluation, hallucination checks, latency tracking, and query-level observability to improve answer faithfulness and debug failed generations.

## Key Design Decisions

- **Provider abstraction** for OpenAI and Gemini embeddings and generation; additional providers can be implemented later
- **Hybrid retrieval** with weighted score fusion ensures both semantic and keyword relevance
- **Citation enforcement** via system prompt prevents hallucination and ensures grounded answers
- **Full observability** logs every query with latency, tokens, cost, and retrieved chunks
- **Clean separation** between upload, ingestion, retrieval, and answer generation services

## Future Improvements

- Additional LLM providers and automatic fallback
- Streaming responses for better UX
- Additional document support (HTML, scanned images)
- Agentic RAG with query rewriting and self-reflection
- User authentication and multi-tenancy
- PDF citations with visual bounding boxes
- CI/CD pipeline for automated evaluation and deployment
