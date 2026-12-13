from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen2.5:3b"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_timeout_seconds: float = Field(default=300.0, gt=0)
    ollama_keep_alive: str = "10m"
    sqlite_path: Path = BACKEND_DIR / "data" / "documents.sqlite3"
    chroma_persist_directory: Path = BACKEND_DIR / "data" / "chroma"
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    embedding_batch_size: int = Field(default=64, ge=1, le=64)
    embedding_retries: int = Field(default=3, ge=0, le=8)
    retrieval_count: int = Field(default=5, ge=1, le=50)
    relevance_threshold: float = Field(default=0.35, ge=0, le=1)

    @model_validator(mode="after")
    def validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
