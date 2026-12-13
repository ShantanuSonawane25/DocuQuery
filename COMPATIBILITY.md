# Compatibility notes

## Backend

- Python `>=3.13,<3.15` is selected for the Windows development environment because ChromaDB's ONNX Runtime dependency lacked a compatible Windows distribution under the tested Python 3.15 setup.
- Ollama is accessed over its local HTTP API with Python's standard library; no model-provider Python SDK is required.
- The default local models are `qwen2.5:3b` for chat and `nomic-embed-text` for embeddings. Download them with `ollama pull` before offline inference.
- Embedding dimensions are inferred from the model response. Chroma collections are isolated by embedding model tag and retain the observed dimension in their metadata to prevent mixing vector spaces.
- FastAPI, Uvicorn, Pydantic v2, ChromaDB, PyMuPDF, and python-multipart remain the backend dependencies listed in `backend/requirements.txt`.

## Frontend

- Node.js `>=24,<25` is required by `frontend/package.json`; the project uses React 19, TypeScript 5.9, and Vite 8.
- Vite proxies API paths to the configured local backend. A cross-origin production API requires CORS configuration at the deployment boundary.

## Existing Chroma data

The pre-migration `rag_documents` collection is retained and never queried as if it held Ollama vectors. Existing SQLite document metadata is preserved. To make those documents searchable with Ollama, re-index the original PDFs with `python -m app.reindex --source-dir <folder>` from `backend`; the command checks their stored SHA-256 values first and writes to a separate model-specific collection.
