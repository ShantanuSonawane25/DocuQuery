# RAG Document Question Answering System

This project extracts page-aware text from PDFs with PyMuPDF, stores document metadata in SQLite and vectors in persistent ChromaDB, and answers questions using local Ollama models. Inference runs against the configured Ollama service and requires no inference API key.

## Install and prepare Ollama

Install Ollama for your operating system from [ollama.com](https://ollama.com/download), then download the selected models once:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Ollama must be running at `http://localhost:11434`. If the Ollama desktop application is not already running the service, start it in a terminal with:

```powershell
ollama serve
```

Model downloads require network access once. After the models are present locally and Ollama is running, embedding and answer inference run locally without internet access.

## Backend setup

Use Python 3.13 (the supported range is `>=3.13,<3.15`). Run these commands from `rag-document-qa/backend` in PowerShell. Create `.venv` only if it does not already exist:

```powershell
py -3.13 -m venv .venv  # only if .venv does not already exist
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env  # only if backend/.env does not already exist
```

The defaults in `.env.example` select `qwen2.5:3b`, `nomic-embed-text`, and Ollama at `http://localhost:11434`. `OLLAMA_KEEP_ALIVE=10m` keeps each model resident between requests to avoid repeated load delays; Ollama can still unload models under memory pressure. Adjust `OLLAMA_BASE_URL`, model names, `OLLAMA_KEEP_ALIVE`, or `OLLAMA_TIMEOUT_SECONDS` if your local setup differs. Embedding dimensions are read from the Ollama response and stored in Chroma metadata; they are not configured as a fixed value. Embeddings are sent in bounded batches (maximum 64 chunks by default) and written to Chroma batch by batch so a large PDF does not retain every embedding vector at once.

Start the API from the `backend` directory:

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Frontend setup

In a separate PowerShell terminal, run from `rag-document-qa/frontend`:

```powershell
npm install
npm run dev -- --host 127.0.0.1
```

Vite proxies `/documents`, `/chat`, and `/health` to `http://127.0.0.1:8000` by default. Set `VITE_BACKEND_URL` in `frontend/.env` to change the development proxy target. For a production deployment, `VITE_API_BASE_URL` can point at the API origin; configure backend CORS if that origin is cross-site.

## Existing data and Ollama migration

The Ollama embedding model uses a model-specific Chroma collection with its observed vector dimension recorded in collection metadata. The existing `rag_documents` collection and all SQLite records are left intact; vectors from different embedding models are never mixed. After migration, existing document records remain visible, but their old vectors are not searchable until re-indexed.

Re-index without deleting SQLite records or the legacy collection by providing the original PDFs. The command verifies each PDF against the stored SHA-256 checksum before writing anything, and can be run again to resume/skip documents already in the Ollama collection. Run it from `backend` with the environment activated:

```powershell
python -m app.reindex --source-dir "C:\path\to\original-pdfs"
```

The tool reports missing or mismatched source files and does not remove the existing documents or legacy vectors. Keep backups of the SQLite database, Chroma directory, and original PDFs as part of your normal data management.

## API and tests

The health check is `GET /health`. Upload one or more PDFs as multipart `files` fields to `POST /documents`; list and delete documents with `GET /documents` and `DELETE /documents/{document_id}`. Ask questions with `POST /chat/ask`, optionally passing `document_ids` and `conversation_id`. Existing clients receive the same JSON response by default; set `stream: true` for server-sent events (`sources`, incremental `token`, then `complete`) so the React workspace can display output as Ollama generates it. Conversation messages are persisted together only after answer generation completes. Conversation listing, retrieval, and deletion use `/chat/conversations`. Page-aware citations, filtering, persistent history, and existing JSON clients remain supported. The API documentation is available at `/docs` while the backend is running.

The backend logs elapsed times and item counts for PDF extraction, chunking, embedding batches, Chroma insertion, retrieval, and answer generation. Logs do not include PDF excerpts, questions, or credentials.

Run mocked backend tests and a syntax compile from `backend`:

```powershell
python -m unittest discover -s tests -v
python -m compileall app tests
```

No test makes a real Ollama request; Ollama HTTP responses are mocked.
