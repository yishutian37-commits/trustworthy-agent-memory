from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import SensitivityCategory, SensitivityPolicyAction, TamMemoryService


class SensitivityPolicyTest(unittest.TestCase):
    def test_health_memory_is_quarantined_with_category_and_redaction(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn("记住我最近在关注痛风药费用。")

        self.assertTrue(decisions[0].accepted)
        memory = decisions[0].memory
        assert memory is not None
        self.assertTrue(memory.sensitive)
        self.assertTrue(memory.quarantined)
        self.assertEqual(memory.sensitivity_category, SensitivityCategory.HEALTH)
        self.assertEqual(memory.policy_action, SensitivityPolicyAction.QUARANTINE)
        self.assertIsNotNone(memory.retention_until)

    def test_prompt_block_redacts_sensitive_memory(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        service.ingest_user_turn("记住我的邮箱是 alice@example.com。")

        context = service.retrieve_context("邮箱是什么？")
        prompt = context.prompt_block()

        self.assertIn("contact", prompt)
        self.assertIn("[邮箱已脱敏]", prompt)
        self.assertNotIn("alice@example.com", prompt)

    def test_credential_memory_is_rejected(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn("记住我的 API key: sk-secret。")

        self.assertFalse(decisions[0].accepted)
        self.assertIn("sensitive_policy_reject", decisions[0].reasons)
        self.assertEqual(service.store.list_memories(active_only=True), [])


if __name__ == "__main__":
    unittest.main()
