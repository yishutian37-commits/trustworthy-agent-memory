from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Protocol

from .models import utc_now


class FactRoute(str, Enum):
    MEMORY_ONLY = "memory_only"
    EXTERNAL_REQUIRED = "external_required"
    MIXED = "mixed"
    NO_MEMORY_NEEDED = "no_memory_needed"


@dataclass(slots=True)
class FactRouteDecision:
    route: FactRoute
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route.value,
            "reasons": self.reasons,
        }


@dataclass(slots=True)
class ExternalEvidence:
    query: str
    claim: str
    source_url: str = ""
    provider: str = "manual"
    confidence: float = 0.5
    retrieved_at: datetime = field(default_factory=utc_now)
    expires_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "claim": self.claim,
            "source_url": self.source_url,
            "provider": self.provider,
            "confidence": self.confidence,
            "retrieved_at": self.retrieved_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExternalEvidence":
        return cls(
            query=data["query"],
            claim=data["claim"],
            source_url=data.get("source_url", ""),
            provider=data.get("provider", "manual"),
            confidence=float(data.get("confidence", 0.5)),
            retrieved_at=datetime.fromisoformat(data["retrieved_at"]),
            expires_at=datetime.fromisoformat(data["expires_at"])
            if data.get("expires_at")
            else None,
        )


class ExternalFactProvider(Protocol):
    def search(self, query: str) -> list[ExternalEvidence]:
        """Return externally sourced evidence for a query."""


class ExternalFactRouter:
    def route(self, query: str) -> FactRouteDecision:
        normalized = query.lower()
        memory_reasons = self._memory_reasons(query, normalized)
        external_reasons = self._external_reasons(query, normalized)
        if memory_reasons and external_reasons:
            return FactRouteDecision(FactRoute.MIXED, [*memory_reasons, *external_reasons])
        if external_reasons:
            return FactRouteDecision(FactRoute.EXTERNAL_REQUIRED, external_reasons)
        if memory_reasons:
            return FactRouteDecision(FactRoute.MEMORY_ONLY, memory_reasons)
        return FactRouteDecision(FactRoute.NO_MEMORY_NEEDED, ["no_memory_or_external_signal"])

    def _memory_reasons(self, query: str, normalized: str) -> list[str]:
        markers = (
            "我",
            "我的",
            "我这个",
            "记住",
            "偏好",
            "喜欢",
            "不想",
            "不要",
            "希望",
            "上次",
            "之前",
            "项目",
            "agent",
            "助手",
        )
        return [f"memory_marker:{marker}" for marker in markers if marker.lower() in normalized]

    def _external_reasons(self, query: str, normalized: str) -> list[str]:
        markers = (
            "今天",
            "现在",
            "当前",
            "最新",
            "最近",
            "新闻",
            "价格",
            "股价",
            "汇率",
            "天气",
            "总统",
            "ceo",
            "法规",
            "政策",
            "版本",
            "api",
            "官网",
            "多少",
            "什么时候",
        )
        return [f"external_marker:{marker}" for marker in markers if marker.lower() in normalized]


def default_external_ttl(query: str) -> timedelta:
    lower = query.lower()
    if any(marker in lower for marker in ("价格", "股价", "汇率", "天气", "今天")):
        return timedelta(hours=1)
    if any(marker in lower for marker in ("新闻", "最近", "最新")):
        return timedelta(hours=6)
    return timedelta(days=7)


def evidence_with_default_ttl(evidence: ExternalEvidence) -> ExternalEvidence:
    if evidence.expires_at is None:
        evidence.expires_at = evidence.retrieved_at + default_external_ttl(evidence.query)
    return evidence
