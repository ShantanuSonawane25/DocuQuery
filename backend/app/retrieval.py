from dataclasses import dataclass
import logging
import time

from app.embeddings import EmbeddingService
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    similarity_score: float


class RetrievalService:
    def __init__(
        self,
        embeddings: EmbeddingService,
        vector_store: VectorStore,
        count: int = 5,
        relevance_threshold: float = 0.35,
    ) -> None:
        if count < 1:
            raise ValueError("Retrieval count must be positive.")
        if not 0 <= relevance_threshold <= 1:
            raise ValueError("Relevance threshold must be between 0 and 1.")
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.count = count
        self.relevance_threshold = relevance_threshold

    def retrieve(
        self,
        question: str,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        embedding_started = started
        query_embedding = self.embeddings.embed_query(question)
        embedding_ms = (time.perf_counter() - embedding_started) * 1000
        search_started = time.perf_counter()
        matches = self.vector_store.search(query_embedding, self.count, document_ids)
        search_ms = (time.perf_counter() - search_started) * 1000
        chunks = []
        for match in matches:
            metadata = match["metadata"]
            similarity = max(0.0, min(1.0, 1.0 - float(match["distance"])))
            if similarity < self.relevance_threshold:
                continue
            try:
                chunks.append(
                    RetrievedChunk(
                        chunk_id=str(match["chunk_id"]),
                        document_id=str(metadata["document_id"]),
                        filename=str(metadata["filename"]),
                        page_number=int(metadata["page_number"]),
                        chunk_index=int(metadata["chunk_index"]),
                        text=str(match["text"]),
                        char_start=int(metadata.get("char_start", 0)),
                        char_end=int(metadata.get("char_end", 0)),
                        similarity_score=similarity,
                    )
                )
            except (KeyError, TypeError, ValueError):
                # Ignore incomplete legacy or corrupted metadata rather than fabricate citations.
                continue
        logger.info(
            "Retrieval complete (requested=%d matched=%d filtered=%s embedding_ms=%.1f search_ms=%.1f elapsed_ms=%.1f).",
            self.count,
            len(chunks),
            document_ids is not None,
            embedding_ms,
            search_ms,
            (time.perf_counter() - started) * 1000,
        )
        return chunks
