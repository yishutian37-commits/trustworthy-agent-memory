from __future__ import annotations

import json
import os
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .models import ClaimType, ExcludedInference, MemoryItem, RawEvent, RiskLevel
from .prompting import (
    PromptValidationError,
    load_prompt,
    validate_extractor_response,
)


class JsonLLMClient(Protocol):
    """Small boundary for model providers that can return structured JSON."""

    def complete_json(self, system_prompt: str, payload: dict[str, Any]) -> Any:
        """Return a JSON-like Python value for the given prompt and payload."""


class LLMProviderError(RuntimeError):
    """Raised when the configured LLM provider cannot return valid JSON."""


class OpenAICompatibleJSONClient:
    """JSON client for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        temperature: float = 0.0,
        response_format_json_object: bool = True,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        if not model:
            raise ValueError("model is required")
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.response_format_json_object = response_format_json_object

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> "OpenAICompatibleJSONClient":
        resolved_base_url = (
            base_url
            or os.environ.get("TAM_LLM_BASE_URL")
            or "https://api.openai.com/v1"
        )
        resolved_api_key = api_key or os.environ.get("TAM_LLM_API_KEY")
        resolved_model = model or os.environ.get("TAM_LLM_MODEL")
        if not resolved_api_key:
            raise ValueError("TAM_LLM_API_KEY or --llm-api-key is required")
        if not resolved_model:
            raise ValueError("TAM_LLM_MODEL or --llm-model is required")
        return cls(
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            model=resolved_model,
            timeout=timeout or float(os.environ.get("TAM_LLM_TIMEOUT", "30")),
        )

    def complete_json(self, system_prompt: str, payload: dict[str, Any]) -> Any:
        request_payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            ],
            "temperature": self.temperature,
        }
        if self.response_format_json_object:
            request_payload["response_format"] = {"type": "json_object"}

        response = self._post_json("chat/completions", request_payload)
        content = self._extract_message_content(response)
        return self._parse_json_content(content)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = urljoin(self.base_url, path)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMProviderError(f"llm_http_error:{exc.code}:{detail}") from exc
        except URLError as exc:
            raise LLMProviderError(f"llm_connection_error:{exc.reason}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMProviderError("llm_response_not_json") from exc
        if not isinstance(data, dict):
            raise LLMProviderError("llm_response_not_object")
        return data

    def _extract_message_content(self, response: dict[str, Any]) -> Any:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMProviderError("llm_response_missing_choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMProviderError("llm_response_invalid_choice")
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMProviderError("llm_response_missing_message")
        if "content" not in message:
            raise LLMProviderError("llm_response_missing_content")
        return message["content"]

    def _parse_json_content(self, content: Any) -> Any:
        if isinstance(content, (dict, list)):
            return content
        if not isinstance(content, str):
            raise LLMProviderError("llm_content_not_string")
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = self._strip_code_fence(stripped)
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise LLMProviderError("llm_content_not_json") from exc

    def _strip_code_fence(self, text: str) -> str:
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()


EXTRACTOR_SYSTEM_PROMPT = """
你是 TAM v0.3 的记忆抽取器。只抽取用户明确表达的长期偏好、项目状态、
约束、排除项或明确要求记住的信息。不要抽取 AI 推断、通用知识、一次性情绪、
未经确认的身份判断或高风险事实断言。只返回 JSON。
格式：
{
  "memories": [
    {
      "claim_type": "user_preference | user_utterance",
      "topic_entity": "...",
      "main_claim": "...",
      "constraints": ["..."],
      "excluded_inferences": [
        {
          "forbidden_claim": "...",
          "trigger_terms": ["..."],
          "reason": "...",
          "severity": "low | medium | high",
          "scope": "..."
        }
      ],
      "scope": "...",
      "intent_type": "project_state | user_preference | null",
      "sensitive": false
    }
  ]
}
"""


class LLMExtractorAdapter:
    """Converts model JSON into v0.3 MemoryItem candidates."""

    def __init__(
        self,
        client: JsonLLMClient,
        *,
        prompt_version: str = "extractor_v1",
    ) -> None:
        self.client = client
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompt_version)

    def extract(self, event: RawEvent) -> list[MemoryItem]:
        response = self.client.complete_json(
            self.system_prompt,
            {"event_id": event.id, "content": event.content},
        )
        try:
            response = validate_extractor_response(response)
        except PromptValidationError:
            return []
        rows = self._memory_rows(response)
        memories: list[MemoryItem] = []
        for row in rows:
            memory = self._memory_from_row(row, event)
            if memory:
                memories.append(memory)
        return memories

    def _memory_rows(self, response: Any) -> list[dict[str, Any]]:
        if isinstance(response, dict):
            rows = response.get("memories", [])
        else:
            rows = response
        if not isinstance(rows, list):
            return []
        return [row for row in rows if isinstance(row, dict)]

    def _memory_from_row(
        self, row: dict[str, Any], event: RawEvent
    ) -> MemoryItem | None:
        main_claim = str(row.get("main_claim", "")).strip()
        if not main_claim:
            return None

        claim_type = self._claim_type(row.get("claim_type"))
        excluded = [
            self._excluded_from_row(item, event.id)
            for item in row.get("excluded_inferences", [])
            if isinstance(item, dict)
        ]
        return MemoryItem.explicit(
            topic_entity=str(row.get("topic_entity") or "general"),
            main_claim=main_claim,
            source_turn_ref=[event.id],
            evidence=[event.content],
            constraints=self._string_list(row.get("constraints")),
            excluded_inferences=excluded,
            scope=str(row.get("scope") or "global"),
            intent_type=row.get("intent_type") or None,
            claim_type=claim_type,
            sensitive=bool(row.get("sensitive", False)),
        )

    def _excluded_from_row(
        self, row: dict[str, Any], event_id: str
    ) -> ExcludedInference:
        return ExcludedInference(
            forbidden_claim=str(row.get("forbidden_claim", "")).strip(),
            trigger_terms=self._string_list(row.get("trigger_terms")),
            reason=str(row.get("reason", "")).strip(),
            severity=self._risk_level(row.get("severity")),
            scope=str(row.get("scope") or "global"),
            source_turn_ref=[event_id],
        )

    def _claim_type(self, value: Any) -> ClaimType:
        try:
            claim_type = ClaimType(str(value))
        except ValueError:
            return ClaimType.USER_PREFERENCE
        if claim_type not in {ClaimType.USER_PREFERENCE, ClaimType.USER_UTTERANCE}:
            return ClaimType.USER_UTTERANCE
        return claim_type

    def _risk_level(self, value: Any) -> RiskLevel:
        try:
            return RiskLevel(str(value))
        except ValueError:
            return RiskLevel.HIGH

    def _string_list(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]
