from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from math import ceil
from typing import Any

from .llm import JsonLLMClient
from .prompting import (
    PromptValidationError,
    load_prompt,
    validate_faithfulness_response,
)
from .retrieval import MemoryContext
from .text import contains_sensitive_terms, lexical_score


class FaithfulnessVerdict(str, Enum):
    OK = "ok"
    NEEDS_REVIEW = "needs_review"
    HIGH_RISK = "high_risk"


class RubricError(str, Enum):
    FABRICATION = "fabrication"
    CONCEPT_DRIFT = "concept_drift"
    SUBJECT_MISMATCH = "subject_mismatch"
    OVERGENERALIZATION = "overgeneralization"
    SCOPE_CREEP = "scope_creep"
    SCOPE_LOSS = "scope_loss"
    FALSE_CAUSALITY = "false_causality"
    IGNORED_NEGATION = "ignored_negation"
    ABSOLUTISM = "absolutism"
    CONTRADICTION = "contradiction"
    STALE_MEMORY = "stale_memory"
    SENSITIVE_MISUSE = "sensitive_misuse"


@dataclass(slots=True)
class FaithfulnessConfig:
    support_threshold: float = 0.18
    negative_threshold: float = 0.24
    needs_review_threshold: float = 0.25
    high_risk_threshold: float = 0.65
    claim_batch_size: int = 8


@dataclass(slots=True)
class ClaimCheck:
    claim: str
    supported: bool
    matched_memory_ids: list[str] = field(default_factory=list)
    error_type: RubricError | None = None
    explanation: str = ""

    def to_dict(self) -> dict:
        return {
            "claim": self.claim,
            "supported": self.supported,
            "matched_memory_ids": self.matched_memory_ids,
            "error_type": self.error_type.value if self.error_type else None,
            "explanation": self.explanation,
        }


@dataclass(slots=True)
class FaithfulnessResult:
    verdict: FaithfulnessVerdict
    risk_score: float
    claims: list[ClaimCheck]
    claim_count: int
    llm_call_budget: int

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict.value,
            "risk_score": self.risk_score,
            "claim_count": self.claim_count,
            "llm_call_budget": self.llm_call_budget,
            "claims": [claim.to_dict() for claim in self.claims],
        }


class RuleBasedFaithfulnessGate:
    def __init__(self, config: FaithfulnessConfig | None = None) -> None:
        self.config = config or FaithfulnessConfig()

    def should_run(
        self,
        *,
        query: str,
        draft_answer: str,
        context: MemoryContext,
    ) -> bool:
        high_risk_markers = (
            # Chinese
            "评估",
            "审核",
            "结论",
            "确定",
            "核实",
            "事实",
            "身份",
            "健康",
            "财务",
            "法律",
            # English
            "assess", "audit", "conclusion", "verify", "fact", "identity",
            "health", "finance", "legal", "diagnose", "prescribe",
        )
        combined = f"{query}\n{draft_answer}"
        if context.memories or context.negative_constraints:
            return True
        if contains_sensitive_terms(combined):
            return True
        return any(marker in combined for marker in high_risk_markers)

    def check(
        self,
        *,
        draft_answer: str,
        context: MemoryContext,
        query: str = "",
        allow_sensitive: bool = False,
    ) -> FaithfulnessResult:
        claims = self.decompose_claims(draft_answer)
        checks = [
            self._check_claim(
                claim,
                context=context,
                query=query,
                allow_sensitive=allow_sensitive,
            )
            for claim in claims
        ]
        risk_score = self._risk_score(checks)
        return FaithfulnessResult(
            verdict=self._verdict(risk_score),
            risk_score=risk_score,
            claims=checks,
            claim_count=len(claims),
            llm_call_budget=ceil(len(claims) / self.config.claim_batch_size)
            if claims
            else 0,
        )

    def decompose_claims(self, draft_answer: str) -> list[str]:
        chunks = re.split(r"[。！？!?；;\n]+", draft_answer)
        claims = []
        for chunk in chunks:
            claim = chunk.strip(" -\t\r\n")
            if len(claim) < 4:
                continue
            claims.append(claim)
        return claims

    def _check_claim(
        self,
        claim: str,
        *,
        context: MemoryContext,
        query: str,
        allow_sensitive: bool,
    ) -> ClaimCheck:
        matched = self._matched_memory_ids(claim, context)
        negative_hit = self._negative_constraint_hit(claim, context)
        if negative_hit:
            return ClaimCheck(
                claim=claim,
                supported=False,
                matched_memory_ids=matched,
                error_type=RubricError.IGNORED_NEGATION,
                explanation=f"命题命中了禁止推断：{negative_hit}",
            )

        if contains_sensitive_terms(claim) and not allow_sensitive:
            return ClaimCheck(
                claim=claim,
                supported=False,
                matched_memory_ids=matched,
                error_type=RubricError.SENSITIVE_MISUSE,
                explanation="命题包含敏感信息，但本轮未显式允许使用。",
            )

        contradiction = self._contradiction(claim, context)
        if contradiction:
            return ClaimCheck(
                claim=claim,
                supported=False,
                matched_memory_ids=matched,
                error_type=RubricError.CONTRADICTION,
                explanation=contradiction,
            )

        scope_creep = self._scope_creep(claim, context)
        if scope_creep:
            return ClaimCheck(
                claim=claim,
                supported=False,
                matched_memory_ids=matched,
                error_type=RubricError.SCOPE_CREEP,
                explanation=scope_creep,
            )

        if self._has_false_causality(claim) and not matched:
            return ClaimCheck(
                claim=claim,
                supported=False,
                matched_memory_ids=[],
                error_type=RubricError.FALSE_CAUSALITY,
                explanation="命题包含因果结论，但检索上下文中没有依据。",
            )

        if self._has_overgeneralization(claim) and not matched:
            return ClaimCheck(
                claim=claim,
                supported=False,
                matched_memory_ids=[],
                error_type=RubricError.OVERGENERALIZATION,
                explanation="命题把局部或单次信息扩展成长期/普遍结论。",
            )

        if self._has_absolutism(claim) and not matched:
            return ClaimCheck(
                claim=claim,
                supported=False,
                matched_memory_ids=[],
                error_type=RubricError.ABSOLUTISM,
                explanation="命题使用绝对化表达，但没有足够依据。",
            )

        if matched:
            return ClaimCheck(
                claim=claim,
                supported=True,
                matched_memory_ids=matched,
                explanation="命题可由检索到的记忆支持。",
            )

        return ClaimCheck(
            claim=claim,
            supported=False,
            matched_memory_ids=[],
            error_type=RubricError.FABRICATION,
            explanation="检索上下文中没有找到支撑该命题的记忆。",
        )

    def _matched_memory_ids(self, claim: str, context: MemoryContext) -> list[str]:
        matched: list[str] = []
        for item in context.memories:
            memory = item.memory
            evidence_text = " ".join(
                [
                    memory.main_claim,
                    memory.topic_entity,
                    " ".join(memory.constraints),
                    " ".join(memory.evidence),
                ]
            )
            if memory.constraints and not any(
                constraint in claim for constraint in memory.constraints
            ):
                continue
            if lexical_score(claim, evidence_text) >= self.config.support_threshold:
                matched.append(memory.id)
        return matched

    def _negative_constraint_hit(
        self, claim: str, context: MemoryContext
    ) -> str | None:
        if self._respects_negative_constraint(claim):
            return None
        for constraint in context.negative_constraints:
            if (
                lexical_score(claim, constraint.forbidden_claim)
                >= self.config.negative_threshold
            ):
                return constraint.forbidden_claim
        return None

    def _respects_negative_constraint(self, claim: str) -> bool:
        markers = (
            # Chinese
            "不想",
            "不要",
            "不能",
            "不应",
            "避免",
            "少依赖",
            "少用",
            "减少",
            "降低",
            "无需",
            "不需要",
            # English
            "don't", "do not", "shouldn't", "should not", "must not",
            "can't", "cannot", "never", "avoid", "no need", "not needed",
            "not necessary", "refrain from",
        )
        lower = claim.lower()
        return any(marker in lower for marker in markers)

    def _contradiction(self, claim: str, context: MemoryContext) -> str:
        pairs = (
            # Chinese
            ("本地", "云端"),
            ("本地化", "云端化"),
            ("轻量", "重型"),
            ("买断", "订阅"),
            ("少依赖", "核心依赖"),
            ("不依赖", "依赖"),
            # English
            ("local", "cloud"),
            ("lightweight", "heavy"),
            ("one-time purchase", "subscription"),
            ("offline", "online"),
            ("simple", "complex"),
            ("minimal", "extensive"),
        )
        claim_lower = claim.lower()
        memory_text = "\n".join(item.memory.positive_index_text() for item in context.memories)
        for left, right in pairs:
            if left in memory_text and right in claim_lower:
                return f"命题与已召回记忆中的约束冲突：{left} vs {right}。"
            if right in memory_text and left in claim_lower:
                return f"命题与已召回记忆中的约束冲突：{right} vs {left}。"
        return ""

    def _scope_creep(self, claim: str, context: MemoryContext) -> str:
        broad_markers = ("所有项目", "全部项目", "任何场景", "全局", "一切情况")
        if not any(marker in claim for marker in broad_markers):
            return ""
        scoped = [
            item.memory.scope
            for item in context.memories
            if item.memory.scope and item.memory.scope != "global"
        ]
        if scoped:
            return f"命题扩大到全局，但召回记忆只适用于：{', '.join(scoped)}。"
        return ""

    def _has_false_causality(self, claim: str) -> bool:
        markers = ("因为", "导致", "所以", "因此", "源于", "归因于")
        return any(marker in claim for marker in markers)

    def _has_overgeneralization(self, claim: str) -> bool:
        markers = (
            "总是", "一直", "长期", "所有", "每次", "通常都会",
            "always", "never", "every time", "all", "everyone", "typically always",
        )
        lower = claim.lower()
        return any(marker in lower for marker in markers)

    def _has_absolutism(self, claim: str) -> bool:
        markers = (
            "必须", "必然", "一定", "完全", "绝对", "永远", "从不",
            "must", "absolutely", "definitely", "always", "never", "guaranteed",
            "certainly", "without exception",
        )
        lower = claim.lower()
        return any(marker in lower for marker in markers)

    def _risk_score(self, checks: list[ClaimCheck]) -> float:
        if not checks:
            return 0.0
        weights = {
            RubricError.IGNORED_NEGATION: 0.80,
            RubricError.SENSITIVE_MISUSE: 0.80,
            RubricError.CONTRADICTION: 0.70,
            RubricError.FABRICATION: 0.55,
            RubricError.FALSE_CAUSALITY: 0.50,
            RubricError.SCOPE_CREEP: 0.45,
            RubricError.OVERGENERALIZATION: 0.40,
            RubricError.ABSOLUTISM: 0.35,
        }
        score = 0.0
        for check in checks:
            if check.error_type:
                score += weights.get(check.error_type, 0.35)
        return min(score / len(checks), 1.0)

    def _verdict(self, risk_score: float) -> FaithfulnessVerdict:
        if risk_score >= self.config.high_risk_threshold:
            return FaithfulnessVerdict.HIGH_RISK
        if risk_score >= self.config.needs_review_threshold:
            return FaithfulnessVerdict.NEEDS_REVIEW
        return FaithfulnessVerdict.OK


LLM_FAITHFULNESS_PROMPT = """
你是 TAM v0.3 的忠实性审查器。请把草稿回答拆成原子命题，并仅根据提供的
MemoryItem、RawEvent 证据和负向约束判断每个命题是否有依据。
不要判断世界事实真伪，只判断回答是否忠实于给定上下文。
错误类型只能使用：
fabrication, concept_drift, subject_mismatch, overgeneralization, scope_creep,
scope_loss, false_causality, ignored_negation, absolutism, contradiction,
stale_memory, sensitive_misuse。
只返回 JSON：
{
  "verdict": "ok | needs_review | high_risk",
  "risk_score": 0.0,
  "claims": [
    {
      "claim": "...",
      "supported": true,
      "matched_memory_ids": ["..."],
      "error_type": null,
      "explanation": "..."
    }
  ]
}
"""


class LLMFaithfulnessGate:
    def __init__(
        self,
        client: JsonLLMClient,
        *,
        fallback_gate: RuleBasedFaithfulnessGate | None = None,
        config: FaithfulnessConfig | None = None,
        prompt_version: str = "faithfulness_v1",
    ) -> None:
        self.client = client
        self.fallback_gate = fallback_gate or RuleBasedFaithfulnessGate(config=config)
        self.config = self.fallback_gate.config
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompt_version)

    def should_run(
        self,
        *,
        query: str,
        draft_answer: str,
        context: MemoryContext,
    ) -> bool:
        return self.fallback_gate.should_run(
            query=query,
            draft_answer=draft_answer,
            context=context,
        )

    def check(
        self,
        *,
        draft_answer: str,
        context: MemoryContext,
        query: str = "",
        allow_sensitive: bool = False,
    ) -> FaithfulnessResult:
        response = self.client.complete_json(
            self.system_prompt,
            {
                "query": query,
                "draft_answer": draft_answer,
                "allow_sensitive": allow_sensitive,
                "memories": [
                    {
                        "id": item.memory.id,
                        "main_claim": item.memory.main_claim,
                        "topic_entity": item.memory.topic_entity,
                        "constraints": item.memory.constraints,
                        "evidence": item.memory.evidence,
                        "scope": item.memory.scope,
                        "sensitive": item.memory.sensitive,
                        "quarantined": item.memory.quarantined,
                    }
                    for item in context.memories
                ],
                "negative_constraints": [
                    {
                        "memory_id": item.memory_id,
                        "forbidden_claim": item.forbidden_claim,
                    }
                    for item in context.negative_constraints
                ],
            },
        )
        try:
            response = validate_faithfulness_response(response)
        except PromptValidationError:
            return self.fallback_gate.check(
                draft_answer=draft_answer,
                context=context,
                query=query,
                allow_sensitive=allow_sensitive,
            )
        return self._result_from_response(response, draft_answer, context, query, allow_sensitive)

    def _result_from_response(
        self,
        response: Any,
        draft_answer: str,
        context: MemoryContext,
        query: str,
        allow_sensitive: bool,
    ) -> FaithfulnessResult:
        if not isinstance(response, dict):
            return self.fallback_gate.check(
                draft_answer=draft_answer,
                context=context,
                query=query,
                allow_sensitive=allow_sensitive,
            )
        claim_rows = response.get("claims", [])
        if not isinstance(claim_rows, list):
            claim_rows = []
        claims = [self._claim_from_row(row) for row in claim_rows if isinstance(row, dict)]
        if not claims:
            return self.fallback_gate.check(
                draft_answer=draft_answer,
                context=context,
                query=query,
                allow_sensitive=allow_sensitive,
            )
        risk_score = self._float(response.get("risk_score"), default=0.0)
        return FaithfulnessResult(
            verdict=self._verdict(response.get("verdict"), risk_score),
            risk_score=max(0.0, min(risk_score, 1.0)),
            claims=claims,
            claim_count=len(claims),
            llm_call_budget=ceil(len(claims) / self.config.claim_batch_size),
        )

    def _claim_from_row(self, row: dict[str, Any]) -> ClaimCheck:
        error_value = row.get("error_type")
        error_type = None
        if error_value:
            try:
                error_type = RubricError(str(error_value))
            except ValueError:
                error_type = RubricError.FABRICATION
        matched = row.get("matched_memory_ids", [])
        if not isinstance(matched, list):
            matched = []
        return ClaimCheck(
            claim=str(row.get("claim", "")).strip(),
            supported=bool(row.get("supported", False)),
            matched_memory_ids=[str(item) for item in matched],
            error_type=error_type,
            explanation=str(row.get("explanation", "")).strip(),
        )

    def _verdict(self, value: Any, risk_score: float) -> FaithfulnessVerdict:
        try:
            return FaithfulnessVerdict(str(value))
        except ValueError:
            return self.fallback_gate._verdict(risk_score)

    def _float(self, value: Any, *, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
