from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import LLMExtractorAdapter
from tam_memory.prompting import (
    PromptValidationError,
    load_prompt,
    validate_extractor_response,
    validate_faithfulness_response,
    validate_reviewer_response,
)


class FakeInvalidClient:
    def complete_json(self, system_prompt: str, payload: dict) -> dict:
        return {"memories": [{"topic_entity": "GEO Agent"}]}


class PromptVersionTest(unittest.TestCase):
    def test_prompt_templates_are_loadable(self) -> None:
        self.assertIn("生产级记忆抽取器", load_prompt("extractor_v1"))
        self.assertIn("记忆写入审查器", load_prompt("write_reviewer_v1"))
        self.assertIn("忠实性审查器", load_prompt("faithfulness_v1"))

    def test_prompt_response_validators_accept_valid_shapes(self) -> None:
        self.assertEqual(validate_extractor_response({"memories": []}), {"memories": []})
        self.assertTrue(validate_reviewer_response({"accepted": True})["accepted"])
        self.assertEqual(
            validate_faithfulness_response(
                {"verdict": "ok", "risk_score": 0, "claims": []}
            )["verdict"],
            "ok",
        )

    def test_prompt_response_validators_reject_bad_shapes(self) -> None:
        with self.assertRaises(PromptValidationError):
            validate_extractor_response({"memories": [{"topic_entity": "missing"}]})
        with self.assertRaises(PromptValidationError):
            validate_reviewer_response({"accepted": "yes"})
        with self.assertRaises(PromptValidationError):
            validate_faithfulness_response({"verdict": "maybe", "claims": []})

    def test_invalid_llm_extractor_response_falls_back_to_no_write(self) -> None:
        adapter = LLMExtractorAdapter(FakeInvalidClient())

        class Event:
            id = "evt_1"
            content = "记住 GEO Agent 要本地化。"

        self.assertEqual(adapter.extract(Event()), [])


if __name__ == "__main__":
    unittest.main()
