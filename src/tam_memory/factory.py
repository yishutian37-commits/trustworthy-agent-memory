from __future__ import annotations

from pathlib import Path

from .embeddings import CachedEmbeddingProvider, OpenAICompatibleEmbeddingClient
from .faithfulness import LLMFaithfulnessGate
from .gate import LLMWriteGateReviewer
from .llm import LLMExtractorAdapter, OpenAICompatibleJSONClient
from .service import TamMemoryService


def build_tam_service(
    db_path: str | Path = ":memory:",
    *,
    llm_extractor: bool = False,
    llm_reviewer: bool = False,
    llm_faithfulness: bool = False,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
    llm_timeout: float | None = None,
    enable_embeddings: bool = False,
    embedding_base_url: str | None = None,
    embedding_api_key: str | None = None,
    embedding_model: str | None = None,
    embedding_timeout: float | None = None,
) -> TamMemoryService:
    client = None
    if llm_extractor or llm_reviewer or llm_faithfulness:
        client = OpenAICompatibleJSONClient.from_env(
            base_url=llm_base_url,
            api_key=llm_api_key,
            model=llm_model,
            timeout=llm_timeout,
        )
    service = TamMemoryService(
        db_path,
        extractor=LLMExtractorAdapter(client) if llm_extractor and client else None,
        adversarial_reviewer=LLMWriteGateReviewer(client)
        if llm_reviewer and client
        else None,
        faithfulness_gate=LLMFaithfulnessGate(client)
        if llm_faithfulness and client
        else None,
    )
    if enable_embeddings:
        embedding_client = OpenAICompatibleEmbeddingClient.from_env(
            base_url=embedding_base_url,
            api_key=embedding_api_key,
            model=embedding_model,
            timeout=embedding_timeout,
        )
        service.retrieval.embedding_provider = CachedEmbeddingProvider(
            embedding_client,
            service.store,
        )
    return service
