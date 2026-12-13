import hashlib
import logging
import threading
import time
import uuid
from contextlib import contextmanager

from app.database import DocumentDatabase
from app.embeddings import EmbeddingService
from app.pdf_processing import chunk_pages, extract_page_text
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)
_LOCKS_GUARD = threading.Lock()
_DOCUMENT_LOCKS: dict[str, tuple[threading.Lock, int]] = {}


@contextmanager
def _operation_lock(key: str):
    with _LOCKS_GUARD:
        lock, users = _DOCUMENT_LOCKS.get(key, (threading.Lock(), 0))
        _DOCUMENT_LOCKS[key] = (lock, users + 1)
    try:
        with lock:
            yield
    finally:
        with _LOCKS_GUARD:
            current_lock, users = _DOCUMENT_LOCKS[key]
            if users == 1:
                del _DOCUMENT_LOCKS[key]
            else:
                _DOCUMENT_LOCKS[key] = (current_lock, users - 1)


class DuplicateDocumentError(ValueError):
    def __init__(self, document: dict) -> None:
        super().__init__("This PDF has already been indexed.")
        self.document = document


class DocumentService:
    def __init__(
        self,
        database: DocumentDatabase,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        self.database = database
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def index_pdf(self, filename: str, pdf_bytes: bytes) -> dict:
        total_started = time.perf_counter()
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        with _operation_lock(f"digest:{digest}"):
            duplicate = self.database.find_by_hash(digest)
            if duplicate:
                if duplicate.get("status") == "deleting":
                    raise RuntimeError("This document is being deleted; retry the upload shortly.")
                raise DuplicateDocumentError(duplicate)

            stage_started = time.perf_counter()
            pages = extract_page_text(pdf_bytes)
            logger.info(
                "PDF extraction complete (pages=%d elapsed_ms=%.1f).",
                len(pages),
                (time.perf_counter() - stage_started) * 1000,
            )
            stage_started = time.perf_counter()
            chunks = chunk_pages(pages, self.chunk_size, self.chunk_overlap)
            logger.info(
                "PDF chunking complete (chunks=%d elapsed_ms=%.1f).",
                len(chunks),
                (time.perf_counter() - stage_started) * 1000,
            )
            if not chunks:
                raise ValueError("The PDF contains no extractable text.")

            document_id = str(uuid.uuid4())
            record = {
                "id": document_id,
                "filename": filename,
                "sha256": digest,
                "page_count": len(pages),
                "chunk_count": len(chunks),
            }
            try:
                stage_started = time.perf_counter()
                embedding_iterator = getattr(type(self.embedding_service), "iter_embed", None)
                if embedding_iterator is None:
                    embeddings = self.embedding_service.embed([chunk.text for chunk in chunks])
                    if len(embeddings) != len(chunks):
                        raise ValueError("Embedding response count does not match chunk count.")
                    self.vector_store.add_document(document_id, filename, chunks, embeddings)
                else:
                    embedded_count = 0
                    for offset, embeddings in self.embedding_service.iter_embed([chunk.text for chunk in chunks]):
                        if offset != embedded_count or not embeddings:
                            raise ValueError("Embedding response batches are incomplete or out of order.")
                        batch_chunks = chunks[offset : offset + len(embeddings)]
                        if len(batch_chunks) != len(embeddings):
                            raise ValueError("Embedding response count does not match chunk count.")
                        self.vector_store.add_document(document_id, filename, batch_chunks, embeddings)
                        embedded_count += len(embeddings)
                    if embedded_count != len(chunks):
                        raise ValueError("Embedding response count does not match chunk count.")
                logger.info(
                    "Document embedding and vector indexing complete (chunks=%d elapsed_ms=%.1f).",
                    len(chunks),
                    (time.perf_counter() - stage_started) * 1000,
                )
                stage_started = time.perf_counter()
                self.database.create(record)
                logger.info(
                    "SQLite document metadata persisted (elapsed_ms=%.1f).",
                    (time.perf_counter() - stage_started) * 1000,
                )
            except Exception:
                try:
                    self.vector_store.delete_document(document_id)
                except Exception as cleanup_error:
                    logger.error(
                        "Vector cleanup after failed indexing failed (type=%s).",
                        type(cleanup_error).__name__,
                    )
                raise
            logger.info(
                "Document indexing complete (pages=%d chunks=%d elapsed_ms=%.1f).",
                len(pages),
                len(chunks),
                (time.perf_counter() - total_started) * 1000,
            )
            return self.database.get(document_id) or record

    def delete_document(self, document_id: str) -> bool:
        with _operation_lock(f"document:{document_id}"):
            if not self.database.get(document_id):
                return False
            self.database.mark_deleting(document_id)
            try:
                self.vector_store.delete_document(document_id)
            except Exception:
                # Keep the row hidden and marked for deletion so a retry can finish cleanup.
                raise
            self.database.delete(document_id)
            return True
