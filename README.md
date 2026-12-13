# DocuQuery

DocuQuery is a local, AI-powered document question-answering application. Upload PDF files, ask questions in natural language, and get answers grounded in retrieved passages with page-level citations. It combines retrieval-augmented generation (RAG) with local Ollama models so answers can be traced back to your documents.

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Local setup](#local-setup)
- [Environment configuration](#environment-configuration)
- [How the RAG pipeline works](#how-the-rag-pipeline-works)
- [API reference](#api-reference)
- [Data persistence and migration](#data-persistence-and-migration)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations and possible next steps](#limitations-and-possible-next-steps)

## Features

- Upload, list, select, and delete PDF documents from the Library.
- Extract text page by page with PyMuPDF and split it into overlapping, page-aware chunks.
- Detect duplicate uploads using SHA-256 document hashes.
- Generate local embeddings through Ollama using `nomic-embed-text` by default.
- Store and search document vectors in a persistent, model-specific ChromaDB collection.
- Retrieve relevant passages and generate context-grounded answers with Ollama using `qwen2.5:3b` by default.
- Return source citations with document name, page number, chunk text, and similarity information.
- Stream answers to the frontend using server-sent events (SSE).
- Persist conversations and messages in SQLite; browse, reopen, and delete conversation history.
- Filter retrieval to selected documents, or search across the indexed library when no document IDs are selected.
- Keep existing document metadata and legacy Chroma collections intact when switching embedding models; re-index originals into the configured model collection when needed.

## Screenshots

Screenshots are not included yet. Add genuine application captures under a folder such as `docs/screenshots/`, then replace these placeholders with relative image links.

- **Workspace:**
 <img width="1916" height="968" alt="image" src="https://github.com/user-attachments/assets/c7396661-8ad7-407d-837c-543765f29fc6" />

- **Document Library:**
 <img width="529" height="746" alt="image" src="https://github.com/user-attachments/assets/7803fe65-b845-4f0c-ba43-122258707393" />

- **Citations:**
 <img width="1854" height="917" alt="image" src="https://github.com/user-attachments/assets/02de3aa2-bfb5-4a0a-b695-ec2d2e7e12c7" />


## Architecture

```mermaid
flowchart LR
    UI[React + TypeScript frontend]
    API[FastAPI backend]
    PDF[PyMuPDF extraction and page-aware chunking]
    Embed[Ollama embeddings<br/>nomic-embed-text]
    Chroma[(Persistent ChromaDB<br/>model-specific vectors)]
    Retrieve[Semantic retrieval<br/>and relevance filtering]
    LLM[Ollama chat model<br/>qwen2.5:3b]
    Cite[Answer and page-level citations]
    SQLite[(SQLite<br/>document metadata and conversations)]

    UI -->|PDF upload| API
    API --> PDF --> Embed --> Chroma
    API --> SQLite
    UI -->|Question and optional document IDs| API
    API --> Embed
    Embed --> Retrieve
    Chroma --> Retrieve
    Retrieve -->|Relevant excerpts with page metadata| LLM
    LLM --> Cite -->|JSON or streamed SSE| UI
    API -->|Persist completed exchange| SQLite
    SQLite -->|History and document records| API
```

The frontend calls the FastAPI backend. During indexing, the backend extracts text and page metadata, embeds chunks through Ollama, stores vectors in ChromaDB, and saves document metadata in SQLite. For a question, it embeds the query, searches the configured Chroma collection, filters results by relevance, and sends retrieved excerpts to the local chat model. The backend returns the answer with citations and saves the completed exchange in SQLite.

## Technology stack

| Area | Technology |
| --- | --- |
| Frontend | React 19, TypeScript, Vite 8 |
| Backend API | Python 3.13, FastAPI, Uvicorn |
| Local model runtime | Ollama HTTP API |
| Chat model (default) | `qwen2.5:3b` |
| Embedding model (default) | `nomic-embed-text` |
| Vector search | ChromaDB with cosine distance |
| Metadata and conversation storage | SQLite |
| PDF text extraction | PyMuPDF |

## Project structure

```text
DocuQuery/
├── backend/
│   ├── app/                 # FastAPI routes, RAG services, persistence, and Ollama client
│   ├── tests/               # Backend unit tests
│   ├── .env.example         # Backend configuration template
│   ├── pyproject.toml       # Python project and tooling configuration
│   └── requirements.txt     # Backend dependencies
├── frontend/
│   ├── public/              # Static frontend assets
│   ├── src/                 # React application, API client, types, and styles
│   ├── .env.example         # Frontend configuration template
│   ├── package.json         # Scripts, dependencies, and Node.js range
│   └── vite.config.ts       # Development server and API proxy
├── COMPATIBILITY.md         # Runtime and migration compatibility notes
└── README.md
```

Generated data, virtual environments, `node_modules`, and build output are intentionally omitted.

## Prerequisites

- Windows PowerShell for the commands below (adapt paths and activation commands for other operating systems).
- Python `>=3.13,<3.15`; Python 3.13 is the tested setup.
- Node.js `>=24,<25` and npm.
- [Ollama](https://ollama.com/download), installed and running locally.
- The default Ollama models, downloaded before first use:
  - `qwen2.5:3b` for answer generation.
  - `nomic-embed-text` for embeddings.

Model downloads require network access. After the models are available locally, Ollama inference can run without internet access. No inference-provider API key is used by the default configuration.

## Local setup

Run commands from the repository root unless a command changes directory. The backend and frontend run in separate terminals.

### 1. Start Ollama and download models

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Ollama normally runs as a background service. If it is not running, start it in a terminal and leave that terminal open:

```powershell
ollama serve
```

The default Ollama URL is `http://localhost:11434`.

### 2. Set up and start the backend

In a new PowerShell terminal, from the repository root:

```powershell
Set-Location .\backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

If `.venv` or `.env` already exists, keep it and skip its creation or copy command. The backend API will be available at `http://127.0.0.1:8000`; the interactive OpenAPI documentation is at `http://127.0.0.1:8000/docs`.

### 3. Set up and start the frontend

In another PowerShell terminal, from the repository root:

```powershell
Set-Location .\frontend
Copy-Item .env.example .env
npm ci
npm run dev -- --host 127.0.0.1
```

If `frontend/.env` already exists, keep it and skip the copy command. Vite serves the application at `http://127.0.0.1:5173` and proxies `/documents`, `/chat`, and `/health` to the backend at `http://127.0.0.1:8000` by default.

## Environment configuration

The checked-in `.env.example` files use local, non-secret defaults. Copy them to `.env` and edit only values that differ from your setup. Do not commit local `.env` files.

### Backend (`backend/.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama HTTP service URL. |
| `OLLAMA_LLM_MODEL` | `qwen2.5:3b` | Chat model used to generate answers. |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Model used for document and question embeddings. |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | Ollama request timeout. |
| `OLLAMA_KEEP_ALIVE` | `10m` | Requested model residency between Ollama calls. |
| `SQLITE_PATH` | `./data/documents.sqlite3` | SQLite database path, relative to the backend working directory when using this default. |
| `CHROMA_PERSIST_DIRECTORY` | `./data/chroma` | Persistent ChromaDB directory, relative to the backend working directory when using this default. |
| `MAX_UPLOAD_BYTES` | `26214400` | Maximum upload size per file (25 MiB). |
| `CHUNK_SIZE` | `1000` | Target chunk length in characters. |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks on a page. Must be smaller than `CHUNK_SIZE`. |
| `EMBEDDING_BATCH_SIZE` | `64` | Maximum chunks sent in one embedding batch (maximum supported value: 64). |
| `EMBEDDING_RETRIES` | `3` | Retry count for retryable embedding errors. |
| `RETRIEVAL_COUNT` | `5` | Maximum number of vector matches requested for a question. |
| `RELEVANCE_THRESHOLD` | `0.35` | Minimum similarity score retained for answer context. |

The embedding dimension is detected from the model response and stored with Chroma collection metadata; it is not a fixed environment setting.

### Frontend (`frontend/.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_BACKEND_URL` | `http://127.0.0.1:8000` | Development proxy destination used by Vite. |
| `VITE_API_BASE_URL` | Empty | Optional API origin when the frontend is served separately from the API. Leave blank for relative API paths; during development, Vite proxies those paths using `VITE_BACKEND_URL`. |

For a cross-origin deployment, configure the backend’s allowed origins before using `VITE_API_BASE_URL`. The current backend does not add CORS middleware, so cross-origin browser requests require that deployment configuration to be implemented.

## How the RAG pipeline works

1. **Upload:** The frontend sends one or more PDF files to `POST /documents`. The API checks the extension, PDF signature, size limit, and duplicate hash.
2. **Extract:** PyMuPDF extracts text page by page. Password-protected, unreadable, or text-empty PDFs are rejected. Scanned image-only PDFs are not OCR-processed.
3. **Chunk:** Text is divided into overlapping chunks within each page. Each chunk retains its page number, index, and character offsets.
4. **Embed and index:** The configured Ollama embedding model creates vectors in bounded batches. ChromaDB stores vectors, chunk text, and metadata in a collection isolated by embedding-model tag. SQLite stores document records and processing metadata.
5. **Retrieve:** The question is embedded with the same model. ChromaDB returns the closest chunks, optionally constrained to selected document IDs; low-relevance results are filtered out.
6. **Generate:** The chat model receives the question and retrieved excerpts with instructions to answer only from that context. If no useful context is available, the service returns a not-enough-information response.
7. **Cite and persist:** The API returns source identifiers such as `[S1]` with filename and page details. The frontend can show the source excerpt and page. The completed question/answer exchange is saved to SQLite. Streaming responses send `sources`, `token`, and `complete` SSE events (or an `error` event on failure).

Page metadata is stored alongside every chunk so retrieval results can be cited back to the PDF page that supplied the evidence. Citations are derived from retrieved chunks rather than generated from arbitrary model text.

## API reference

All routes are served by the FastAPI backend. Open `/docs` while the backend is running for the interactive API schema.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Return API health status. |
| `POST` | `/documents` | Upload one or more PDFs as multipart `files` fields. Returns per-file indexing status; partial failures can return `207`, and all-invalid uploads can return `422`. |
| `GET` | `/documents` | List indexed document metadata. |
| `DELETE` | `/documents/{document_id}` | Delete a document record and its vectors. Returns `204` on success or `404` if missing. |
| `POST` | `/chat/ask` | Ask a question. JSON fields: `question` (required), `conversation_id` (optional), `document_ids` (optional), `stream` (optional, defaults to `false`). Returns an answer, citations, and conversation ID. |
| `GET` | `/chat/conversations` | List conversation summaries. |
| `GET` | `/chat/conversations/{conversation_id}` | Retrieve a conversation and its messages. |
| `DELETE` | `/chat/conversations/{conversation_id}` | Delete a conversation. Returns `204` on success or `404` if missing. |

With `stream: true`, `POST /chat/ask` responds as `text/event-stream`. Events include `sources` (citations), incremental `token` content, `complete` (final answer and conversation ID), or `error`.

## Data persistence and migration

By default, persistent application data is stored under `backend/data/`:

- `documents.sqlite3` contains document metadata and conversation/message records.
- `chroma/` contains the persistent vector store and its model-specific collections.
- Original PDFs are not copied into the application database; keep source PDFs if you may need to re-index them.

Back up the SQLite database, the complete ChromaDB directory, and original PDFs together. Keep a consistent backup before changing embedding models or re-indexing.

### Switching embedding models or restoring searchable vectors

Chroma collections are isolated by embedding-model tag and record the observed vector dimension. Vectors from different embedding models are not mixed. The legacy `rag_documents` collection and SQLite records are preserved when the Ollama collection is initialized. After a model migration, existing document records may still appear in the Library while their old vectors are not searchable in the newly configured collection.

Re-index the original PDFs from a folder. The command checks each file against the SHA-256 checksum stored in SQLite before embedding; missing or mismatched files are reported, and existing SQLite records and legacy vectors are not deleted. Run from `backend` with its virtual environment active:

```powershell
python -m app.reindex --source-dir "C:\path\to\original-pdfs"
```

The command can be run again to skip documents already indexed in the configured collection. See [COMPATIBILITY.md](COMPATIBILITY.md) for the compatibility notes behind the supported Python range and Chroma migration behavior.

## Testing

### Backend

Run from the `backend` directory with the virtual environment active:

```powershell
python -m unittest discover -s tests -v
python -m compileall app tests
```

The backend tests mock Ollama HTTP responses and vector-store operations where appropriate; they do not make real Ollama inference requests. They cover PDF extraction/chunking, embedding and chat client behavior, retrieval, API routes, persistence, vector isolation, and re-index safeguards.

### Frontend

Run from the `frontend` directory:

```powershell
npm run build
```

The build runs TypeScript project checks (`tsc -b`) and creates the Vite production bundle. `package.json` does not currently define a frontend test script.

## Troubleshooting

### Ollama connection errors

Confirm the Ollama service is running at the configured `OLLAMA_BASE_URL`. If needed, start it with `ollama serve`, then check installed models with `ollama list`.

### A model is missing

Pull the configured model names exactly as set in `backend/.env`:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

If you changed either model name, pull that model instead and keep the matching configuration value.

### Frontend cannot reach the backend

Start FastAPI on `127.0.0.1:8000` and confirm the Vite server is using the expected `VITE_BACKEND_URL`. In local development, Vite proxies `/documents`, `/chat`, and `/health`. Restart Vite after changing `frontend/.env`.

### PDF upload or indexing fails

The current pipeline accepts readable, text-based PDFs up to 25 MiB by default. It does not OCR scanned or image-only files and does not accept password-protected PDFs. Check the API response for per-file failure details, confirm Ollama is available, and check that the backend can write to `SQLITE_PATH` and `CHROMA_PERSIST_DIRECTORY`.

### Re-indexing reports missing or mismatched PDFs

Place the original files in the source directory and ensure their contents match the stored SHA-256 values. The re-indexer intentionally refuses to substitute a file with a different hash.

## Limitations and possible next steps

Current limitations:

- PDF processing extracts embedded text only; scanned/image-only PDFs need OCR before they can be indexed.
- Ollama and the configured models must be installed and available locally; model size and machine resources affect response speed.
- The backend currently has no authentication or CORS middleware. The default setup is local development; do not expose the API publicly without adding appropriate access controls and deployment configuration.
- The frontend has a production build command but no dedicated frontend test script at present.

Possible future work includes OCR support, authentication and access controls, deployment-specific CORS configuration, and automated frontend tests. These are not implemented features.
