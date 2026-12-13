"""Re-index existing SQLite documents into the configured Ollama vector collection."""

import argparse
import hashlib
from pathlib import Path

from app.config import get_settings
from app.database import DocumentDatabase
from app.embeddings import EmbeddingService
from app.pdf_processing import chunk_pages, extract_page_text
from app.vector_store import VectorStore


def reindex(source_directory: Path) -> tuple[int, int]:
    settings = get_settings()
    database = DocumentDatabase(settings.sqlite_path)
    records = database.list_document_sources()
    if not records:
        return 0, 0

    source_by_hash: dict[str, Path] = {}
    for path in source_directory.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".pdf":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            source_by_hash.setdefault(digest, path)

    missing = [record["filename"] for record in records if record["sha256"] not in source_by_hash]
    if missing:
        names = ", ".join(missing)
        raise FileNotFoundError(
            "Could not find source PDFs matching the stored document checksums: " + names
        )

    embeddings = EmbeddingService(
        settings.ollama_base_url,
        settings.ollama_embedding_model,
        settings.embedding_batch_size,
        settings.embedding_retries,
        settings.ollama_timeout_seconds,
        settings.ollama_keep_alive,
    )
    vectors = VectorStore(settings.chroma_persist_directory, settings.ollama_embedding_model)
    indexed = 0
    skipped = 0
    for record in records:
        pdf_bytes = source_by_hash[record["sha256"]].read_bytes()
        chunks = chunk_pages(
            extract_page_text(pdf_bytes), settings.chunk_size, settings.chunk_overlap
        )
        document_embeddings = embeddings.embed([chunk.text for chunk in chunks])
        vectors.ensure_embedding_dimensions(embeddings.dimensions or 0)
        existing = vectors.collection.get(
            where={"document_id": record["id"]}, include=["documents"]
        )
        existing_documents = dict(zip(existing.get("ids", []), existing.get("documents", [])))
        expected_documents = {
            f"{record['id']}:{chunk.chunk_index}": chunk.text for chunk in chunks
        }
        if existing_documents == expected_documents:
            skipped += 1
            continue
        if existing_documents:
            # This only replaces vectors in the new Ollama-specific collection.
            # The legacy collection and all SQLite records remain untouched.
            vectors.delete_document(record["id"])
        vectors.add_document(
            record["id"], record["filename"], chunks, document_embeddings
        )
        indexed += 1
    return indexed, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-index stored PDF records into the configured Ollama Chroma collection."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Folder containing the original PDFs; each file is verified against SQLite SHA-256 metadata.",
    )
    args = parser.parse_args()
    if not args.source_dir.is_dir():
        parser.error("--source-dir must be an existing directory.")
    indexed, skipped = reindex(args.source_dir)
    print(f"Ollama re-index complete: {indexed} indexed, {skipped} already present.")


if __name__ == "__main__":
    main()
