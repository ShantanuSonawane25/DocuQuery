from collections.abc import Iterator, Sequence
import logging
import math
import time

from app.ollama_client import (
    OllamaClient,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaRequestError,
    OllamaUnavailableError,
)


class EmbeddingConfigurationError(RuntimeError):
    pass


class EmbeddingResponseError(EmbeddingConfigurationError):
    pass


logger = logging.getLogger(__name__)


class EmbeddingService:
    RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        base_url: str,
        model: str,
        batch_size: int = 64,
        retries: int = 3,
        timeout_seconds: float = 120.0,
        keep_alive: str | int = "10m",
        retry_base_seconds: float = 0.5,
    ) -> None:
        if batch_size < 1 or batch_size > 64 or retries < 0:
            raise ValueError("Embedding batch size must be between 1 and 64 and retries non-negative.")
        self.client = OllamaClient(base_url, timeout_seconds, keep_alive)
        self.model = model
        self.batch_size = batch_size
        self.retries = retries
        self.retry_base_seconds = retry_base_seconds
        self.dimensions: int | None = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector for _offset, vectors in self.iter_embed(texts) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        _offset, vectors = next(self.iter_embed([text]))
        return vectors[0]

    def iter_embed(self, texts: Sequence[str]) -> Iterator[tuple[int, list[list[float]]]]:
        """Yield bounded embedding batches with their starting text offset."""
        for offset in range(0, len(texts), self.batch_size):
            batch_started = time.perf_counter()
            batch = list(texts[offset : offset + self.batch_size])
            response = self._request_with_retries(batch)
            embeddings = response.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise EmbeddingResponseError("Ollama returned an incomplete embedding batch.")
            batch_vectors = []
            inferred_dimensions = self.dimensions
            for values in embeddings:
                if not isinstance(values, list) or not values:
                    raise EmbeddingResponseError("Ollama returned an invalid embedding vector.")
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
                    raise EmbeddingResponseError("Ollama returned a non-numeric embedding value.")
                if inferred_dimensions is None:
                    inferred_dimensions = len(values)
                if len(values) != inferred_dimensions:
                    raise EmbeddingResponseError(
                        "Ollama embedding dimensions changed within a response."
                    )
                vector = [float(value) for value in values]
                if not all(math.isfinite(value) for value in vector):
                    raise EmbeddingResponseError("Ollama returned a non-finite embedding value.")
                batch_vectors.append(vector)
            self.dimensions = inferred_dimensions
            logger.info(
                "Embedding batch complete (items=%d dimensions=%d elapsed_ms=%.1f).",
                len(batch_vectors),
                inferred_dimensions or 0,
                (time.perf_counter() - batch_started) * 1000,
            )
            yield offset, batch_vectors

    def _request_with_retries(self, texts: list[str]) -> dict:
        for attempt in range(self.retries + 1):
            try:
                return self.client.embed(self.model, texts)
            except OllamaError as error:
                status_code = error.status_code if isinstance(error, OllamaRequestError) else None
                retryable = isinstance(error, OllamaUnavailableError) or status_code in self.RETRYABLE_STATUS_CODES
                if not retryable or attempt >= self.retries:
                    logger.warning(
                        "Ollama embedding request failed (type=%s diagnostic=%s).",
                        type(error).__name__,
                        str(error),
                    )
                    if isinstance(error, OllamaModelNotFoundError):
                        raise EmbeddingConfigurationError(str(error)) from error
                    if isinstance(error, (OllamaUnavailableError, OllamaRequestError)):
                        raise EmbeddingConfigurationError(str(error)) from error
                    if isinstance(error, OllamaResponseError):
                        raise EmbeddingResponseError(str(error)) from error
                    raise
                delay = self.retry_base_seconds * (2**attempt)
                logger.info("Retrying transient Ollama embedding failure (attempt=%d).", attempt + 1)
                time.sleep(delay)
