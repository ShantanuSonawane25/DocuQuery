"""Small, dependency-free client for Ollama's local HTTP API."""

import json
from collections.abc import Iterator
from socket import timeout as SocketTimeout
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    pass


class OllamaUnavailableError(OllamaError):
    pass


class OllamaModelNotFoundError(OllamaError):
    pass


class OllamaRequestError(OllamaError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OllamaResponseError(OllamaError):
    pass


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 120.0,
        keep_alive: str | int = "10m",
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("Ollama timeout must be positive.")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive

    def embed(self, model: str, texts: list[str]) -> dict:
        return self._post(
            "/api/embed",
            {"model": model, "input": texts, "keep_alive": self.keep_alive},
            model,
            "embedding",
        )

    def chat(self, model: str, messages: list[dict[str, str]]) -> dict:
        return self._post(
            "/api/chat",
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0},
                "keep_alive": self.keep_alive,
            },
            model,
            "chat",
        )

    def chat_stream(self, model: str, messages: list[dict[str, str]]) -> Iterator[str]:
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(
                {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": 0},
                    "keep_alive": self.keep_alive,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        saw_done = False
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                for line in response:
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        raise OllamaResponseError("Ollama returned malformed streaming chat data.") from None
                    if not isinstance(event, dict):
                        raise OllamaResponseError("Ollama returned an invalid streaming chat event.")
                    if event.get("error"):
                        message = str(event["error"])
                        if self._model_missing(json.dumps({"error": message})):
                            raise OllamaModelNotFoundError(
                                f"Ollama model '{model}' is not available. Pull it with `ollama pull {model}`."
                            )
                        raise OllamaRequestError("Ollama returned an error during chat generation.")
                    message = event.get("message")
                    if message is not None:
                        if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
                            raise OllamaResponseError("Ollama returned an invalid streaming chat message.")
                        content = message.get("content", "")
                        if content:
                            yield content
                    if event.get("done") is True:
                        saw_done = True
                        break
            if not saw_done:
                raise OllamaResponseError("Ollama ended the streaming chat response prematurely.")
        except HTTPError as error:
            response_text = error.read(64 * 1024).decode("utf-8", errors="replace")
            if error.code == 404 and self._model_missing(response_text):
                raise OllamaModelNotFoundError(
                    f"Ollama model '{model}' is not available. Pull it with `ollama pull {model}`."
                ) from None
            raise OllamaRequestError(
                f"Ollama returned HTTP {error.code} during the chat request.", error.code
            ) from None
        except (TimeoutError, SocketTimeout):
            raise OllamaUnavailableError(
                f"Ollama chat request timed out after {self.timeout_seconds:g} seconds."
            ) from None
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, SocketTimeout)):
                raise OllamaUnavailableError(
                    f"Ollama chat request timed out after {self.timeout_seconds:g} seconds."
                ) from None
            raise OllamaUnavailableError(
                "Could not connect to Ollama at OLLAMA_BASE_URL. Ensure Ollama is running."
            ) from None
        except OSError:
            raise OllamaUnavailableError(
                "Could not connect to Ollama at OLLAMA_BASE_URL. Ensure Ollama is running."
            ) from None

    def _post(self, path: str, payload: dict, model: str, operation: str) -> dict:
        request = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw_response = response.read()
        except HTTPError as error:
            response_text = error.read(64 * 1024).decode("utf-8", errors="replace")
            if error.code == 404 and self._model_missing(response_text):
                raise OllamaModelNotFoundError(
                    f"Ollama model '{model}' is not available. Pull it with `ollama pull {model}`."
                ) from None
            raise OllamaRequestError(
                f"Ollama returned HTTP {error.code} during the {operation} request.", error.code
            ) from None
        except (TimeoutError, SocketTimeout):
            raise OllamaUnavailableError(
                f"Ollama {operation} request timed out after {self.timeout_seconds:g} seconds."
            ) from None
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, SocketTimeout)):
                raise OllamaUnavailableError(
                    f"Ollama {operation} request timed out after {self.timeout_seconds:g} seconds."
                ) from None
            raise OllamaUnavailableError(
                "Could not connect to Ollama at OLLAMA_BASE_URL. Ensure Ollama is running."
            ) from None
        except OSError:
            raise OllamaUnavailableError(
                "Could not connect to Ollama at OLLAMA_BASE_URL. Ensure Ollama is running."
            ) from None

        try:
            response = json.loads(raw_response)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise OllamaResponseError(f"Ollama returned malformed JSON for the {operation} request.") from None
        if not isinstance(response, dict):
            raise OllamaResponseError(f"Ollama returned an invalid {operation} response object.")
        return response

    @staticmethod
    def _model_missing(response_text: str) -> bool:
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError:
            return False
        message = payload.get("error", "") if isinstance(payload, dict) else ""
        return isinstance(message, str) and "model" in message.lower() and "not found" in message.lower()
