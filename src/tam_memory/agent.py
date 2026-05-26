from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .faithfulness import FaithfulnessResult, FaithfulnessVerdict
from .gate import GateDecision
from .retrieval import MemoryContext, RetrievalFilter
from .service import TamMemoryService


class AgentDraftAction(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"


@dataclass(slots=True)
class AgentMemoryConfig:
    retrieval_limit: int = 5
    ingest_user_turns: bool = True
    ingest_before_retrieval: bool = True
    include_debug: bool = False
    allow_sensitive: bool = False
    system_instruction: str = (
        "你正在使用 TAM 可信记忆。只能把下方记忆当作用户明确表达过的偏好、"
        "约束或项目状态；禁止把缺失信息补成事实。若命中禁止推断，必须遵守。"
    )


@dataclass(slots=True)
class AgentTurn:
    user_message: str
    retrieval_query: str
    messages: list[dict[str, str]]
    memory_context: MemoryContext
    write_decisions: list[GateDecision] = field(default_factory=list)
    raw_event_id: str | None = None

    @property
    def prompt_block(self) -> str:
        return self.memory_context.prompt_block()

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_message": self.user_message,
            "retrieval_query": self.retrieval_query,
            "messages": self.messages,
            "prompt_block": self.prompt_block,
            "raw_event_id": self.raw_event_id,
            "write_decisions": [
                {
                    "accepted": decision.accepted,
                    "reasons": decision.reasons,
                    "warnings": decision.warnings,
                    "memory": decision.memory.to_dict() if decision.memory else None,
                }
                for decision in self.write_decisions
            ],
        }


@dataclass(slots=True)
class AgentDraftCheck:
    action: AgentDraftAction
    result: FaithfulnessResult
    safe_response: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "safe_response": self.safe_response,
            "result": self.result.to_dict(),
        }


class AgentMemoryRuntime:
    """Runtime hooks for integrating TAM memory into an agent loop."""

    def __init__(
        self,
        service: TamMemoryService,
        *,
        config: AgentMemoryConfig | None = None,
    ) -> None:
        self.service = service
        self.config = config or AgentMemoryConfig()

    def start_turn(
        self,
        user_message: str,
        *,
        system_prompt: str = "",
        history: list[dict[str, str]] | None = None,
        metadata: dict[str, Any] | None = None,
        retrieval_query: str | None = None,
        intent_type: str | None = None,
        metadata_filter: RetrievalFilter | None = None,
    ) -> AgentTurn:
        event_id: str | None = None
        decisions: list[GateDecision] = []
        query = retrieval_query or user_message

        if self.config.ingest_user_turns and self.config.ingest_before_retrieval:
            event, decisions = self.service.ingest_user_turn(
                user_message,
                metadata=metadata or {},
            )
            event_id = event.id

        context = self.service.retrieve_context(
            query,
            limit=self.config.retrieval_limit,
            intent_type=intent_type,
            metadata_filter=metadata_filter,
            include_debug=self.config.include_debug,
        )

        if self.config.ingest_user_turns and not self.config.ingest_before_retrieval:
            event, decisions = self.service.ingest_user_turn(
                user_message,
                metadata=metadata or {},
            )
            event_id = event.id

        messages = self._messages(
            user_message=user_message,
            system_prompt=system_prompt,
            history=history or [],
            context=context,
        )
        return AgentTurn(
            user_message=user_message,
            retrieval_query=query,
            messages=messages,
            memory_context=context,
            write_decisions=decisions,
            raw_event_id=event_id,
        )

    def check_draft(
        self,
        turn: AgentTurn,
        draft_answer: str,
        *,
        allow_sensitive: bool | None = None,
    ) -> AgentDraftCheck:
        result = self.service.check_answer(
            query=turn.retrieval_query,
            draft_answer=draft_answer,
            context=turn.memory_context,
            allow_sensitive=self.config.allow_sensitive
            if allow_sensitive is None
            else allow_sensitive,
            limit=self.config.retrieval_limit,
        )
        action = self._action(result)
        return AgentDraftCheck(
            action=action,
            result=result,
            safe_response=self._safe_response(result) if action == AgentDraftAction.BLOCK else None,
        )

    def guard_or_raise(self, turn: AgentTurn, draft_answer: str) -> str:
        check = self.check_draft(turn, draft_answer)
        if check.action == AgentDraftAction.BLOCK:
            return check.safe_response or "我不能基于当前可信记忆确认这个回答。"
        return draft_answer

    def _messages(
        self,
        *,
        user_message: str,
        system_prompt: str,
        history: list[dict[str, str]],
        context: MemoryContext,
    ) -> list[dict[str, str]]:
        memory_text = self._memory_system_text(context)
        system_parts = [part for part in [system_prompt.strip(), memory_text] if part]
        messages: list[dict[str, str]] = []
        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts)})
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})
        return messages

    def _memory_system_text(self, context: MemoryContext) -> str:
        prompt_block = context.prompt_block()
        if not prompt_block:
            return self.config.system_instruction
        return f"{self.config.system_instruction}\n\n{prompt_block}"

    def _action(self, result: FaithfulnessResult) -> AgentDraftAction:
        if result.verdict == FaithfulnessVerdict.HIGH_RISK:
            return AgentDraftAction.BLOCK
        if result.verdict == FaithfulnessVerdict.NEEDS_REVIEW:
            return AgentDraftAction.REVIEW
        return AgentDraftAction.ALLOW

    def _safe_response(self, result: FaithfulnessResult) -> str:
        errors = [
            claim.explanation
            for claim in result.claims
            if claim.error_type and claim.explanation
        ]
        suffix = f"原因：{errors[0]}" if errors else "原因：当前可信记忆没有足够依据。"
        return f"我不能基于当前可信记忆确认这个回答。{suffix}"
