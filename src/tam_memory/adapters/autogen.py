from __future__ import annotations

import inspect
from typing import Any

from ..agent import AgentMemoryRuntime


class TAMAutoGenMemory:
    """Duck-typed AutoGen memory adapter.

    AutoGen memory implementations are async in common agent-chat flows. This
    adapter provides async `add`, `query`, `update_context`, `clear`, and `close`
    methods without importing AutoGen at module import time.
    """

    def __init__(self, runtime: AgentMemoryRuntime) -> None:
        self.runtime = runtime
        self._last_query = ""

    async def add(self, memory: Any, cancellation_token: Any | None = None) -> dict[str, Any]:
        content = self._content(memory)
        if not content:
            return {"accepted_writes": 0, "raw_event_id": None}
        event, decisions = self.runtime.service.ingest_user_turn(
            content,
            metadata={"adapter": "autogen"},
        )
        return {
            "raw_event_id": event.id,
            "accepted_writes": sum(1 for decision in decisions if decision.accepted),
            "write_decisions": [
                {
                    "accepted": decision.accepted,
                    "reasons": decision.reasons,
                    "warnings": decision.warnings,
                    "memory": decision.memory.to_dict() if decision.memory else None,
                }
                for decision in decisions
            ],
        }

    async def query(self, query: Any, cancellation_token: Any | None = None) -> dict[str, Any]:
        text = self._content(query)
        self._last_query = text
        context = self.runtime.service.retrieve_context(
            text,
            limit=self.runtime.config.retrieval_limit,
            include_debug=self.runtime.config.include_debug,
        )
        return {
            "results": [
                {
                    "id": item.memory.id,
                    "content": item.memory.main_claim,
                    "score": item.score,
                    "metadata": item.memory.to_dict(),
                }
                for item in context.memories
            ],
            "negative_constraints": [
                {
                    "memory_id": item.memory_id,
                    "forbidden_claim": item.forbidden_claim,
                    "score": item.score,
                }
                for item in context.negative_constraints
            ],
            "prompt_block": context.prompt_block(),
        }

    async def update_context(
        self,
        model_context: Any,
        cancellation_token: Any | None = None,
    ) -> dict[str, Any]:
        messages = await self._messages(model_context)
        query = self._last_user_message(messages) or self._last_query
        result = await self.query(query, cancellation_token=cancellation_token)
        prompt_block = result["prompt_block"]
        if prompt_block:
            await self._add_system_message(model_context, prompt_block)
        return {
            "memories": len(result["results"]),
            "negative_constraints": len(result["negative_constraints"]),
            "prompt_block": prompt_block,
        }

    async def clear(self) -> None:
        return None

    async def close(self) -> None:
        self.runtime.service.close()

    async def _messages(self, model_context: Any) -> list[Any]:
        if hasattr(model_context, "get_messages"):
            value = model_context.get_messages()
            if inspect.isawaitable(value):
                value = await value
            return list(value or [])
        return list(getattr(model_context, "messages", []) or [])

    async def _add_system_message(self, model_context: Any, content: str) -> None:
        message = {"role": "system", "content": content}
        if hasattr(model_context, "add_message"):
            result = model_context.add_message(message)
            if inspect.isawaitable(result):
                await result
            return
        messages = getattr(model_context, "messages", None)
        if isinstance(messages, list):
            messages.append(message)

    def _last_user_message(self, messages: list[Any]) -> str:
        for message in reversed(messages):
            if self._role(message) == "user":
                return self._content(message)
        return ""

    def _role(self, message: Any) -> str:
        if isinstance(message, dict):
            return str(message.get("role") or message.get("type") or "").lower()
        source = getattr(message, "source", None)
        if source:
            return str(source).lower()
        return str(getattr(message, "role", None) or getattr(message, "type", "")).lower()

    def _content(self, message: Any) -> str:
        if isinstance(message, str):
            return message
        if isinstance(message, dict):
            return str(message.get("content") or message.get("query") or "")
        return str(getattr(message, "content", "") or getattr(message, "query", "") or "")
