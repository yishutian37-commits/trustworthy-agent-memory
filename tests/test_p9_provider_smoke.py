from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import OpenAICompatibleEmbeddingClient, OpenAICompatibleJSONClient


def smoke_enabled(name: str) -> bool:
    values = {"1", "true", "yes", "on"}
    return (
        os.environ.get("TAM_RUN_PROVIDER_SMOKE", "").lower() in values
        or os.environ.get(name, "").lower() in values
    )


class ProviderSmokeTest(unittest.TestCase):
    @unittest.skipUnless(
        smoke_enabled("TAM_RUN_LLM_SMOKE"),
        "set TAM_RUN_LLM_SMOKE=1 or TAM_RUN_PROVIDER_SMOKE=1 to call a real LLM provider",
    )
    def test_openai_compatible_llm_provider_returns_json(self) -> None:
        self.assertTrue(os.environ.get("TAM_LLM_API_KEY"), "TAM_LLM_API_KEY is required")
        self.assertTrue(os.environ.get("TAM_LLM_MODEL"), "TAM_LLM_MODEL is required")
        client = OpenAICompatibleJSONClient.from_env()

        payload = client.complete_json(
            "Return only a JSON object with key ok and value true.",
            {"ping": "tam_provider_smoke"},
        )

        self.assertIsInstance(payload, dict)
        self.assertTrue(payload.get("ok"))

    @unittest.skipUnless(
        smoke_enabled("TAM_RUN_EMBEDDING_SMOKE"),
        "set TAM_RUN_EMBEDDING_SMOKE=1 or TAM_RUN_PROVIDER_SMOKE=1 to call a real embedding provider",
    )
    def test_openai_compatible_embedding_provider_returns_vector(self) -> None:
        self.assertTrue(
            os.environ.get("TAM_EMBEDDING_API_KEY") or os.environ.get("TAM_LLM_API_KEY"),
            "TAM_EMBEDDING_API_KEY or TAM_LLM_API_KEY is required",
        )
        self.assertTrue(
            os.environ.get("TAM_EMBEDDING_MODEL"),
            "TAM_EMBEDDING_MODEL is required",
        )
        client = OpenAICompatibleEmbeddingClient.from_env()

        vector = client.embed("TAM provider smoke test")

        self.assertGreater(len(vector), 0)
        self.assertTrue(all(isinstance(value, float) for value in vector[:5]))


if __name__ == "__main__":
    unittest.main()
