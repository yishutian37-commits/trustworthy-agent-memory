from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import AgentDraftAction, AgentMemoryRuntime, TamMemoryService
from tam_memory.adapters import TAMAutoGenMemory, TAMLangChainMiddleware


class FakeModelContext:
    def __init__(self, messages: list[dict[str, str]]) -> None:
        self.messages = messages

    async def get_messages(self) -> list[dict[str, str]]:
        return self.messages

    async def add_message(self, message: dict[str, str]) -> None:
        self.messages.append(message)


class AgentAdapterTest(unittest.TestCase):
    def test_langchain_middleware_injects_and_guards_messages(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        middleware = TAMLangChainMiddleware(AgentMemoryRuntime(service))

        state = {
            "messages": [
                {"role": "system", "content": "你是产品助手。"},
                {
                    "role": "user",
                    "content": "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化。",
                },
            ]
        }

        before = middleware.before_model(state)
        self.assertIn("TAM 可信记忆", before["messages"][0]["content"])
        self.assertIn("本轮回答禁止推断", before["messages"][0]["content"])

        after_state = {
            **before,
            "messages": [
                *before["messages"],
                {"role": "assistant", "content": "可以过度依赖飞书/Lark。"},
            ],
        }
        after = middleware.after_model(after_state)

        self.assertEqual(after["tam_draft_check"].action, AgentDraftAction.BLOCK)
        self.assertIn("不能基于当前可信记忆确认", after["messages"][-1]["content"])

    def test_autogen_memory_adapter_adds_queries_and_updates_context(self) -> None:
        async def run() -> None:
            service = TamMemoryService()
            memory = TAMAutoGenMemory(AgentMemoryRuntime(service))
            try:
                result = await memory.add(
                    "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化。"
                )
                self.assertEqual(result["accepted_writes"], 1)

                query = await memory.query("GEO Agent 能不能飞书？")
                self.assertGreaterEqual(len(query["negative_constraints"]), 1)

                context = FakeModelContext(
                    [{"role": "user", "content": "GEO Agent 能不能飞书？"}]
                )
                update = await memory.update_context(context)
                self.assertGreaterEqual(update["negative_constraints"], 1)
                self.assertEqual(context.messages[-1]["role"], "system")
                self.assertIn("本轮回答禁止推断", context.messages[-1]["content"])
            finally:
                service.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
