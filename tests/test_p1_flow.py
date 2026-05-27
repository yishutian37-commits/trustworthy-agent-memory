from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import (
    LLMExtractorAdapter,
    LLMWriteGateReviewer,
    RawEvent,
    RetrievalConfig,
    Status,
    TamMemoryService,
)
from tam_memory.cli import main as cli_main


class FakeJsonClient:
    def __init__(self, *responses: object) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def complete_json(self, system_prompt: str, payload: dict[str, object]) -> object:
        self.calls.append({"system_prompt": system_prompt, "payload": payload})
        return self.responses.pop(0)


class P1FlowTest(unittest.TestCase):
    def test_llm_extractor_adapter_converts_json_to_memory(self) -> None:
        client = FakeJsonClient(
            {
                "memories": [
                    {
                        "claim_type": "user_preference",
                        "topic_entity": "GEO Agent",
                        "main_claim": "用户希望 GEO Agent 本地化。",
                        "constraints": ["本地化"],
                        "excluded_inferences": [
                            {
                                "forbidden_claim": "用户希望 GEO Agent 使用云端协作底座",
                                "trigger_terms": ["云端", "协作"],
                                "reason": "用户明确说要本地化",
                                "severity": "high",
                                "scope": "GEO Agent",
                            }
                        ],
                        "scope": "GEO Agent",
                        "intent_type": "user_preference",
                        "sensitive": False,
                    }
                ]
            }
        )
        adapter = LLMExtractorAdapter(client)
        event = RawEvent.create(content="我希望 GEO Agent 本地化。")

        memories = adapter.extract(event)

        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0].topic_entity, "GEO Agent")
        self.assertEqual(memories[0].constraints, ["本地化"])
        self.assertEqual(len(memories[0].excluded_inferences), 1)

    def test_llm_gate_reviewer_can_patch_memory_flags(self) -> None:
        client = FakeJsonClient(
            {
                "accepted": True,
                "warnings": ["llm_marked_sensitive"],
                "patch": {
                    "sensitive": True,
                    "quarantined": True,
                    "truth_eval_allowed": False,
                    "requires_external_verification": True,
                },
            }
        )
        service = TamMemoryService(
            adversarial_reviewer=LLMWriteGateReviewer(client)
        )
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn("记住：GEO Agent 必须本地化。")

        self.assertTrue(decisions[0].accepted)
        self.assertIn("llm_marked_sensitive", decisions[0].warnings)
        memory = decisions[0].memory
        assert memory is not None
        self.assertTrue(memory.sensitive)
        self.assertTrue(memory.quarantined)
        self.assertFalse(memory.truth_eval_allowed)

    def test_same_topic_preference_supersedes_previous_memory(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化。")
        service.ingest_user_turn("我这个 GEO Agent 希望云端化。")

        active = service.store.list_memories(active_only=True)
        all_memories = service.store.list_memories(active_only=False)

        self.assertEqual(len(active), 1)
        self.assertEqual(len(all_memories), 2)
        self.assertEqual(
            sorted(memory.status for memory in all_memories),
            [Status.ACTIVE, Status.SUPERSEDED],
        )

    def test_habit_memory_is_accepted_with_rule_confidence(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn(
            "\u6211\u575a\u6301\u6bcf\u5929\u8dd1\u65e9\u8bfe"
        )

        active = service.store.list_memories(active_only=True)
        self.assertEqual(len(decisions), 1)
        self.assertTrue(decisions[0].accepted)
        self.assertEqual(len(active), 1)
        self.assertGreaterEqual(active[0].source_fidelity_confidence, 0.6)

    def test_unrelated_general_memories_coexist(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("\u6587\u4ef6\u5fc5\u987b\u53d1\u9644\u4ef6")
        service.ingest_user_turn("\u79f0\u547c\u5fc5\u987b\u53eb\u4e3b\u4eba")

        active = service.store.list_memories(active_only=True)
        self.assertEqual(len(active), 2)

    def test_similar_general_memory_supersedes_previous_memory(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("\u6587\u4ef6\u5fc5\u987b\u53d1\u9644\u4ef6")
        service.ingest_user_turn("\u8981\u53d1\u9644\u4ef6\u4e0d\u53d1\u97f3\u76d8")

        active = service.store.list_memories(active_only=True)
        all_memories = service.store.list_memories(active_only=False)
        self.assertEqual(len(active), 1)
        self.assertEqual(len(all_memories), 2)
        self.assertEqual(
            sorted(memory.status for memory in all_memories),
            [Status.ACTIVE, Status.SUPERSEDED],
        )

    def test_query_expansion_retrieves_synonymous_query(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("\u6587\u4ef6\u5fc5\u987b\u53d1\u9644\u4ef6")
        context = service.retrieve_context(
            "\u8d44\u6599\u5982\u4f55\u63d0\u4ea4",
            include_debug=True,
        )

        self.assertGreaterEqual(len(context.memories), 1)
        self.assertGreater(context.memories[0].components["query_variant_count"], 1)
        self.assertGreater(context.memories[0].components["bm25_variant_index"], 0)

    def test_retrieval_config_threshold_can_filter_results(self) -> None:
        service = TamMemoryService(
            retrieval_config=RetrievalConfig(lexical_threshold=10.0)
        )
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化。")
        context = service.retrieve_context("GEO Agent 本地化")

        self.assertEqual(context.memories, [])

    def test_cli_ingest_and_retrieve_share_database(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "tam.db")

            ingest_out = io.StringIO()
            with redirect_stdout(ingest_out):
                exit_code = cli_main(
                    [
                        "--db",
                        db_path,
                        "ingest",
                        "我这个 GEO Agent 不想过度依赖飞书/Lark。",
                    ]
                )
            self.assertEqual(exit_code, 0)
            ingest_payload = json.loads(ingest_out.getvalue())
            self.assertEqual(len(ingest_payload["decisions"]), 1)

            retrieve_out = io.StringIO()
            with redirect_stdout(retrieve_out):
                exit_code = cli_main(
                    [
                        "--db",
                        db_path,
                        "retrieve",
                        "GEO Agent 能不能用飞书？",
                    ]
                )
            self.assertEqual(exit_code, 0)
            retrieve_payload = json.loads(retrieve_out.getvalue())
            self.assertGreaterEqual(len(retrieve_payload["negative_constraints"]), 1)


if __name__ == "__main__":
    unittest.main()
