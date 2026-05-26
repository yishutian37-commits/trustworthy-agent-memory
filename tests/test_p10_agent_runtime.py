from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import AgentDraftAction, AgentMemoryRuntime, TamMemoryService


class AgentRuntimeTest(unittest.TestCase):
    def test_start_turn_ingests_and_injects_memory_context(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        runtime = AgentMemoryRuntime(service)

        turn = runtime.start_turn(
            "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量。",
            system_prompt="你是一个产品助手。",
        )

        self.assertEqual(len(turn.write_decisions), 1)
        self.assertTrue(turn.write_decisions[0].accepted)
        self.assertGreaterEqual(len(turn.memory_context.memories), 1)
        self.assertGreaterEqual(len(turn.memory_context.negative_constraints), 1)
        self.assertEqual(turn.messages[0]["role"], "system")
        self.assertIn("TAM 可信记忆", turn.messages[0]["content"])
        self.assertIn("可用个人记忆", turn.messages[0]["content"])
        self.assertIn("本轮回答禁止推断", turn.messages[0]["content"])
        self.assertEqual(turn.messages[-1]["content"], turn.user_message)

    def test_check_draft_blocks_answer_that_ignores_negative_memory(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        runtime = AgentMemoryRuntime(service)
        turn = runtime.start_turn(
            "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量。"
        )

        check = runtime.check_draft(turn, "可以过度依赖飞书/Lark 作为核心协作平台。")

        self.assertEqual(check.action, AgentDraftAction.BLOCK)
        self.assertEqual(check.result.verdict.value, "high_risk")
        self.assertIsNotNone(check.safe_response)
        assert check.safe_response is not None
        self.assertIn("不能基于当前可信记忆确认", check.safe_response)

    def test_guard_or_raise_returns_safe_response_for_blocked_draft(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        runtime = AgentMemoryRuntime(service)
        turn = runtime.start_turn("记住：GEO Agent 必须本地化、轻量。")

        guarded = runtime.guard_or_raise(turn, "GEO Agent 必须云端化。")

        self.assertIn("不能基于当前可信记忆确认", guarded)


if __name__ == "__main__":
    unittest.main()
