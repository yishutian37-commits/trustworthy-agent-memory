from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import MemoryItem, SQLiteMemoryStore, TamMemoryService


class P0FlowTest(unittest.TestCase):
    def test_ingest_creates_positive_and_negative_memory(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn(
            "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量、买断制。"
        )

        self.assertEqual(len(decisions), 1)
        self.assertTrue(decisions[0].accepted)
        self.assertIsNotNone(decisions[0].memory)
        memory = decisions[0].memory
        assert memory is not None
        self.assertEqual(memory.topic_entity, "GEO Agent")
        self.assertIn("本地化", memory.constraints)
        self.assertGreaterEqual(len(memory.excluded_inferences), 1)

        context = service.retrieve_context("GEO Agent 适合用飞书做核心协作平台吗？")
        self.assertGreaterEqual(len(context.memories), 1)
        self.assertGreaterEqual(len(context.negative_constraints), 1)
        self.assertIn("本轮回答禁止推断", context.prompt_block())

    def test_store_rejects_memory_without_existing_source(self) -> None:
        store = SQLiteMemoryStore()
        self.addCleanup(store.close)

        memory = MemoryItem.explicit(
            topic_entity="GEO Agent",
            main_claim="用户希望 GEO Agent 本地化。",
            source_turn_ref=["evt_missing"],
        )

        with self.assertRaises(ValueError):
            store.add_memory(memory)

    def test_write_gate_rejects_missing_source(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        memory = MemoryItem.explicit(
            topic_entity="GEO Agent",
            main_claim="用户希望 GEO Agent 本地化。",
            source_turn_ref=["evt_missing"],
        )
        decision = service.add_memory(memory)

        self.assertFalse(decision.accepted)
        self.assertIn("source_not_found:evt_missing", decision.reasons)

    def test_deleting_raw_event_invalidates_linked_memory(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        event, decisions = service.ingest_user_turn("记住：GEO Agent 必须本地化、轻量。")
        self.assertTrue(decisions[0].accepted)

        service.delete_event(event.id)

        self.assertEqual(service.store.list_memories(active_only=True), [])
        self.assertEqual(len(service.store.list_memories(active_only=False)), 1)
        self.assertEqual(service.store.list_memories(active_only=False)[0].status.value, "deleted")

    def test_sensitive_explicit_memory_is_quarantined(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn("记住我最近在关注痛风药费用。")

        self.assertTrue(decisions[0].accepted)
        memory = decisions[0].memory
        assert memory is not None
        self.assertTrue(memory.sensitive)
        self.assertTrue(memory.quarantined)
        self.assertFalse(memory.truth_eval_allowed)
        self.assertTrue(memory.requires_external_verification)


if __name__ == "__main__":
    unittest.main()

