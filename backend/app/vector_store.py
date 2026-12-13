import logging
import hashlib
from pathlib import Path
import threading
import time

import chromadb

logger = logging.getLogger(__name__)


class EmbeddingSpaceError(RuntimeError):
    pass


class VectorStore:
    def __init__(self, persist_directory: Path, embedding_model: str = "nomic-embed-text") -> None:
        persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.embedding_model = embedding_model
        model_suffix = hashlib.sha256(embedding_model.encode("utf-8")).hexdigest()[:12]
        self.collection_name = f"rag_documents_{model_suffix}"
        self._dimension_lock = threading.Lock()
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": embedding_model},
        )
        metadata = self.collection.metadata or {}
        if self._distance_space(self.collection, metadata) != "cosine":
            raise EmbeddingSpaceError(
                "The selected Chroma collection does not use cosine distance. "
                "Existing collections were preserved; configure a fresh collection before indexing."
            )
        if metadata.get("embedding_model") != embedding_model:
            if self.collection.count() > 0:
                raise EmbeddingSpaceError(
                    "The selected Chroma collection contains vectors from a different embedding model. "
                    "Existing collections were preserved; use a new collection or re-index from source PDFs."
                )
            metadata = {**metadata, "embedding_model": embedding_model}
            self.collection.modify(metadata=self._mutable_metadata(metadata))
        if self._distance_space(self.collection, metadata) != "cosine":
            raise EmbeddingSpaceError("The selected Chroma collection is not configured for cosine distance.")

    @staticmethod
    def _distance_space(collection, metadata: dict) -> str | None:
        """Read the immutable index distance from Chroma configuration when available."""
        configuration = getattr(collection, "configuration", None)
        if isinstance(configuration, dict):
            index_configuration = configuration.get("hnsw") or configuration.get("spann") or {}
            configured_space = index_configuration.get("space")
            if configured_space is not None:
                return configured_space
        # Compatibility with Chroma versions that expose the legacy metadata only.
        return metadata.get("hnsw:space")

    @staticmethod
    def _mutable_metadata(metadata: dict) -> dict:
        # Chroma maps this legacy key to immutable collection configuration and
        # rejects it in modify(), even when the value is unchanged.
        return {key: value for key, value in metadata.items() if key != "hnsw:space"}

    def ensure_embedding_dimensions(self, dimensions: int) -> None:
        if dimensions < 1:
            raise EmbeddingSpaceError("Embedding vectors must have at least one dimension.")
        with self._dimension_lock:
            metadata = self.collection.metadata or {}
            if metadata.get("embedding_model") != self.embedding_model:
                raise EmbeddingSpaceError("The Chroma collection embedding model does not match configuration.")
            stored_dimensions = metadata.get("embedding_dimensions")
            if stored_dimensions is not None:
                if int(stored_dimensions) != dimensions:
                    raise EmbeddingSpaceError(
                        "The Ollama embedding dimension differs from the vectors already in this model collection. "
                        "Use a new embedding model tag or re-index into a fresh model collection."
                    )
                return

            existing_count = self.collection.count()
            if existing_count:
                stored = self.collection.get(limit=1, include=["embeddings"]).get("embeddings")
                if stored is None or len(stored) == 0:
                    raise EmbeddingSpaceError("Cannot determine the dimension of existing Chroma vectors safely.")
                existing_dimensions = len(stored[0])
                if existing_dimensions != dimensions:
                    raise EmbeddingSpaceError(
                        "The Ollama embedding dimension differs from existing Chroma vectors. "
                        "Use a new embedding model tag or re-index into a fresh model collection."
                    )
            self.collection.modify(
                metadata=self._mutable_metadata(
                    {**metadata, "embedding_dimensions": dimensions}
                )
            )

    def add_document(
        self,
        document_id: str,
        filename: str,
        chunks: list,
        embeddings: list[list[float]],
    ) -> None:
        if not embeddings or any(len(vector) != len(embeddings[0]) for vector in embeddings):
            raise EmbeddingSpaceError("Document embeddings are empty or have inconsistent dimensions.")
        self.ensure_embedding_dimensions(len(embeddings[0]))
        ids = [f"{document_id}:{chunk.chunk_index}" for chunk in chunks]
        started = time.perf_counter()
        try:
            self.collection.add(
                ids=ids,
                documents=[chunk.text for chunk in chunks],
                embeddings=embeddings,
                metadatas=[
                    {
                        "document_id": document_id,
                        "filename": filename,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                    }
                    for chunk in chunks
                ],
            )
        except Exception:
            try:
                self.delete_document(document_id)
            except Exception as cleanup_error:
                logger.error(
                    "Chroma cleanup after partial insert failed (type=%s).",
                    type(cleanup_error).__name__,
                )
            raise
        logger.info(
            "Chroma vector batch inserted (chunks=%d dimensions=%d elapsed_ms=%.1f).",
            len(ids),
            len(embeddings[0]),
            (time.perf_counter() - started) * 1000,
        )

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    def search(
        self,
        query_embedding: list[float],
        count: int,
        document_ids: list[str] | None = None,
    ) -> list[dict]:
        if document_ids == []:
            return []
        self.ensure_embedding_dimensions(len(query_embedding))
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": count,
            "include": ["documents", "metadatas", "distances"],
        }
        if document_ids is not None:
            kwargs["where"] = {"document_id": {"$in": document_ids}}
        result = self.collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
            }
            for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances)
            if text is not None and metadata is not None and distance is not None
        ]
