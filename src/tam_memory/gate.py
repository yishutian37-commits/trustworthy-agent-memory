from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .models import ClaimType, MemoryItem, SensitivityPolicyAction, SourceType
from .prompting import (
    PromptValidationError,
    load_prompt,
    validate_reviewer_response,
)
from .sensitivity import apply_sensitivity_policy
from .storage import SQLiteMemoryStore
from .text import contains_sensitive_terms


@dataclass(slots=True)
class GateDecision:
    accepted: bool
    memory: MemoryItem | None = None
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class WriteGate(Protocol):
    def review(self, memory: MemoryItem, store: SQLiteMemoryStore) -> GateDecision:
        """Return the write decision for a candidate memory."""


class AdversarialReviewer(Protocol):
    def review(self, memory: MemoryItem, store: SQLiteMemoryStore) -> GateDecision:
        """Run an optional deeper review after rule checks pass."""


class RuleBasedWriteGate:
    """Rule-first write gate for explicit v0.3 memories."""

    def review(self, memory: MemoryItem, store: SQLiteMemoryStore) -> GateDecision:
        reasons: list[str] = []
        warnings: list[str] = []

        if not memory.source_turn_ref:
            reasons.append("missing_source_turn_ref")
        for event_id in memory.source_turn_ref:
            event = store.get_raw_event(event_id)
            if event is None:
                reasons.append(f"source_not_found:{event_id}")
            elif event.deleted:
                reasons.append(f"source_deleted:{event_id}")

        if memory.source_type != SourceType.USER_EXPLICIT:
            reasons.append("v0_3_only_accepts_user_explicit")

        if memory.claim_type == ClaimType.AI_INFERENCE:
            reasons.append("ai_inference_not_allowed_in_v0_3")

        if self._looks_like_ai_inference(memory.main_claim):
            reasons.append("possible_ai_inference")

        if not memory.scope:
            memory.scope = "global"
            warnings.append("scope_defaulted_to_global")

        was_sensitive = memory.sensitive or contains_sensitive_terms(memory.main_claim)
        apply_sensitivity_policy(memory)
        if memory.sensitive:
            warnings.append(f"sensitive_policy:{memory.sensitivity_category.value}")
            if memory.policy_action == SensitivityPolicyAction.REJECT:
                reasons.append("sensitive_policy_reject")
        elif was_sensitive:
            warnings.append("sensitive_policy:none")

        if self._is_negative(memory.main_claim) and not memory.excluded_inferences:
            warnings.append("negative_statement_without_excluded_inferences")

        if self._has_possible_conflict(memory, store):
            warnings.append("possible_conflict_same_topic")

        return GateDecision(
            accepted=not reasons,
            memory=memory if not reasons else None,
            reasons=reasons,
            warnings=warnings,
        )

    def _looks_like_ai_inference(self, text: str) -> bool:
        markers = (
            "推断", "可能是", "看起来", "应该是", "大概是", "似乎",
            "probably", "likely", "seems like", "might be", "could be",
            "i think", "appears to", "presumably",
        )
        lower = text.lower()
        return any(marker in lower for marker in markers)

    def _is_negative(self, text: str) -> bool:
        markers = (
            "不想", "不要", "避免", "少依赖", "不喜欢", "不要再",
            "don't", "do not", "never", "avoid", "shouldn't", "must not",
            "can't", "dislike", "hate", "refuse",
        )
        lower = text.lower()
        return any(marker in lower for marker in markers)

    def _has_possible_conflict(
        self, memory: MemoryItem, store: SQLiteMemoryStore
    ) -> bool:
        for existing in store.list_memories(active_only=True):
            if existing.id == memory.id:
                continue
            if existing.topic_entity != memory.topic_entity:
                continue
            if existing.main_claim != memory.main_claim:
                return True
        return False


ADVERSARIAL_REVIEW_PROMPT = """
你是记忆写入审查器。请只挑问题，不要帮忙润色。
检查这条候选记忆是否：
1. 超出了用户原话；
2. 把一次性表达当成长期偏好；
3. 把 AI 推断当成用户事实；
4. 涉及敏感信息；
5. 缺少适用范围；
6. 需要 quarantine。
只返回 JSON：
{
  "accepted": true,
  "reasons": ["..."],
  "warnings": ["..."],
  "patch": {
    "sensitive": false,
    "quarantined": false,
    "truth_eval_allowed": true,
    "requires_external_verification": false,
    "scope": "..."
  }
}
"""


class LLMWriteGateReviewer:
    def __init__(
        self,
        client: Any,
        *,
        prompt_version: str = "write_reviewer_v1",
    ) -> None:
        self.client = client
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompt_version)

    def review(self, memory: MemoryItem, store: SQLiteMemoryStore) -> GateDecision:
        response = self.client.complete_json(
            self.system_prompt,
            {
                "memory": memory.to_dict(),
                "source_events": [
                    event.to_dict()
                    for event_id in memory.source_turn_ref
                    if (event := store.get_raw_event(event_id)) is not None
                ],
            },
        )
        try:
            response = validate_reviewer_response(response)
        except PromptValidationError as exc:
            return GateDecision(
                accepted=False,
                reasons=[str(exc)],
            )
        patched = self._apply_patch(memory, response.get("patch", {}))
        return GateDecision(
            accepted=bool(response.get("accepted", True)),
            memory=patched if bool(response.get("accepted", True)) else None,
            reasons=self._string_list(response.get("reasons")),
            warnings=self._string_list(response.get("warnings")),
        )

    def _apply_patch(self, memory: MemoryItem, patch: Any) -> MemoryItem:
        if not isinstance(patch, dict):
            return memory
        for attr in (
            "sensitive",
            "quarantined",
            "truth_eval_allowed",
            "requires_external_verification",
        ):
            if attr in patch:
                setattr(memory, attr, bool(patch[attr]))
        if "scope" in patch and str(patch["scope"]).strip():
            memory.scope = str(patch["scope"]).strip()
        return memory

    def _string_list(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]


class CompositeWriteGate:
    def __init__(
        self,
        base_gate: WriteGate | None = None,
        adversarial_reviewer: AdversarialReviewer | None = None,
    ) -> None:
        self.base_gate = base_gate or RuleBasedWriteGate()
        self.adversarial_reviewer = adversarial_reviewer

    def review(self, memory: MemoryItem, store: SQLiteMemoryStore) -> GateDecision:
        base = self.base_gate.review(memory, store)
        if not base.accepted or base.memory is None or self.adversarial_reviewer is None:
            return base

        deeper = self.adversarial_reviewer.review(base.memory, store)
        return GateDecision(
            accepted=deeper.accepted,
            memory=deeper.memory if deeper.accepted else None,
            reasons=[*base.reasons, *deeper.reasons],
            warnings=[*base.warnings, *deeper.warnings],
        )
