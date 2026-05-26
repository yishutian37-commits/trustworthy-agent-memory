from __future__ import annotations

from typing import Any

from ..agent import AgentDraftAction, AgentMemoryRuntime, AgentTurn


class TAMLangChainMiddleware:
    """Duck-typed LangChain/LangGraph middleware adapter.

    The class intentionally avoids importing LangChain so the core package keeps
    zero required runtime dependencies. Use `before_model` to inject memory into
    a state dict before the model call, and `after_model` to guard the draft
    response after the model call.
    """

    def __init__(
        self,
        runtime: AgentMemoryRuntime,
        *,
        user_message_key: str = "messages",
        turn_state_key: str = "tam_turn",
        check_state_key: str = "tam_draft_check",
    ) -> None:
        self.runtime = runtime
        self.user_message_key = user_message_key
        self.turn_state_key = turn_state_key
        self.check_state_key = check_state_key

    def before_model(self, state: dict[str, Any], runtime: Any | None = None) -> dict[str, Any]:
        messages = list(state.get(self.user_message_key, []))
        user_message = self._last_user_message(messages)
        if not user_message:
            return {}
        system_prompt = self._first_system_message(messages)
        history = self._history_without_first_system_or_last_user(messages)
        turn = self.runtime.start_turn(
            user_message,
            system_prompt=system_prompt,
            history=history,
            metadata={"adapter": "langchain"},
        )
        return {
            self.user_message_key: turn.messages,
            self.turn_state_key: turn,
        }

    def after_model(self, state: dict[str, Any], runtime: Any | None = None) -> dict[str, Any]:
        turn = state.get(self.turn_state_key)
        if not isinstance(turn, AgentTurn):
            return {}
        messages = list(state.get(self.user_message_key, []))
        draft_answer = self._last_assistant_message(messages)
        if not draft_answer:
            return {}
        check = self.runtime.check_draft(turn, draft_answer)
        updates: dict[str, Any] = {self.check_state_key: check}
        if check.action == AgentDraftAction.BLOCK and check.safe_response:
            updates[self.user_message_key] = self._replace_last_assistant(
                messages,
                check.safe_response,
            )
        return updates

    def invoke_before_model(self, state: dict[str, Any]) -> dict[str, Any]:
        return self.before_model(state)

    def invoke_after_model(self, state: dict[str, Any]) -> dict[str, Any]:
        return self.after_model(state)

    def _last_user_message(self, messages: list[Any]) -> str:
        for message in reversed(messages):
            if self._role(message) == "user":
                return self._content(message)
        return ""

    def _last_assistant_message(self, messages: list[Any]) -> str:
        for message in reversed(messages):
            if self._role(message) in {"assistant", "ai"}:
                return self._content(message)
        return ""

    def _first_system_message(self, messages: list[Any]) -> str:
        for message in messages:
            if self._role(message) == "system":
                return self._content(message)
        return ""

    def _history_without_first_system_or_last_user(self, messages: list[Any]) -> list[dict[str, str]]:
        normalized = [self._to_message_dict(message) for message in messages]
        first_system = next(
            (index for index, message in enumerate(normalized) if message["role"] == "system"),
            None,
        )
        last_user = next(
            (
                index
                for index in range(len(normalized) - 1, -1, -1)
                if normalized[index]["role"] == "user"
            ),
            None,
        )
        history: list[dict[str, str]] = []
        for index, message in enumerate(normalized):
            if index == first_system or index == last_user:
                continue
            if message["role"] in {"system", "user", "assistant", "tool"}:
                history.append(message)
        return history

    def _replace_last_assistant(
        self,
        messages: list[Any],
        content: str,
    ) -> list[dict[str, str]]:
        normalized = [self._to_message_dict(message) for message in messages]
        for index in range(len(normalized) - 1, -1, -1):
            if normalized[index]["role"] in {"assistant", "ai"}:
                normalized[index] = {"role": "assistant", "content": content}
                return normalized
        normalized.append({"role": "assistant", "content": content})
        return normalized

    def _to_message_dict(self, message: Any) -> dict[str, str]:
        role = self._role(message)
        if role == "ai":
            role = "assistant"
        return {"role": role or "user", "content": self._content(message)}

    def _role(self, message: Any) -> str:
        if isinstance(message, dict):
            return str(message.get("role") or message.get("type") or "").lower()
        role = getattr(message, "role", None) or getattr(message, "type", None)
        return str(role or "").lower()

    def _content(self, message: Any) -> str:
        if isinstance(message, dict):
            return str(message.get("content") or "")
        return str(getattr(message, "content", "") or "")
