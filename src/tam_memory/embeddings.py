from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .llm import LLMProviderError
from .storage import SQLiteMemoryStore


class EmbeddingClient(Protocol):
    provider_name: str
    model: str

    def embed(self, text: str) -> list[float]:
        """Return an embedding vector for text."""


class OpenAICompatibleEmbeddingClient:
    provider_name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        if not model:
            raise ValueError("model is required")
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> "OpenAICompatibleEmbeddingClient":
        resolved_base_url = (
            base_url
            or os.environ.get("TAM_EMBEDDING_BASE_URL")
            or os.environ.get("TAM_LLM_BASE_URL")
            or "https://api.openai.com/v1"
        )
        resolved_api_key = (
            api_key
            or os.environ.get("TAM_EMBEDDING_API_KEY")
            or os.environ.get("TAM_LLM_API_KEY")
        )
        resolved_model = model or os.environ.get("TAM_EMBEDDING_MODEL")
        if not resolved_api_key:
            raise ValueError(
                "TAM_EMBEDDING_API_KEY, TAM_LLM_API_KEY, or --embedding-api-key is required"
            )
        if not resolved_model:
            raise ValueError("TAM_EMBEDDING_MODEL or --embedding-model is required")
        return cls(
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            model=resolved_model,
            timeout=timeout
            or float(os.environ.get("TAM_EMBEDDING_TIMEOUT", "30")),
        )

    def embed(self, text: str) -> list[float]:
        payload = {"model": self.model, "input": text}
        response = self._post_json("embeddings", payload)
        data = response.get("data")
        if not isinstance(data, list) or not data:
            raise LLMProviderError("embedding_response_missing_data")
        first = data[0]
        if not isinstance(first, dict) or "embedding" not in first:
            raise LLMProviderError("embedding_response_missing_vector")
        vector = first["embedding"]
        if not isinstance(vector, list):
            raise LLMProviderError("embedding_vector_not_list")
        return [float(value) for value in vector]

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = urljoin(self.base_url, path)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMProviderError(f"embedding_http_error:{exc.code}:{detail}") from exc
        except URLError as exc:
            raise LLMProviderError(f"embedding_connection_error:{exc.reason}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMProviderError("embedding_response_not_json") from exc
        if not isinstance(data, dict):
            raise LLMProviderError("embedding_response_not_object")
        return data


class CachedEmbeddingProvider:
    def __init__(
        self,
        client: EmbeddingClient,
        store: SQLiteMemoryStore,
    ) -> None:
        self.client = client
        self.store = store

    def embed(self, text: str) -> list[float]:
        cache_key = self.cache_key(
            provider=self.client.provider_name,
            model=self.client.model,
            text=text,
        )
        cached = self.store.get_cached_embedding(cache_key)
        if cached is not None:
            return cached
        vector = self.client.embed(text)
        self.store.set_cached_embedding(
            cache_key=cache_key,
            provider=self.client.provider_name,
            model=self.client.model,
            input_text=text,
            vector=vector,
        )
        return vector

    @staticmethod
    def cache_key(*, provider: str, model: str, text: str) -> str:
        raw = f"{provider}\0{model}\0{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

