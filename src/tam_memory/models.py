from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


class ClaimType(str, Enum):
    FACT = "fact"
    USER_PREFERENCE = "user_preference"
    USER_UTTERANCE = "user_utterance"
    AI_INFERENCE = "ai_inference"
    EXTERNAL_FACT = "external_fact"


class SourceType(str, Enum):
    USER_EXPLICIT = "user_explicit"
    USER_SELF_REPORT = "user_self_report"
    AI_INFERENCE = "ai_inference"
    EXTERNAL = "external"


class Status(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    DELETED = "deleted"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SensitivityCategory(str, Enum):
    NONE = "none"
    CREDENTIAL = "credential"
    PERSONAL_ID = "personal_id"
    CONTACT = "contact"
    LOCATION = "location"
    HEALTH = "health"
    FINANCE = "finance"
    LEGAL = "legal"
    MINOR = "minor"
    PRIVATE_RELATIONSHIP = "private_relationship"
    BIOMETRIC = "biometric"
    UNKNOWN_SENSITIVE = "unknown_sensitive"


class SensitivityPolicyAction(str, Enum):
    ALLOW = "allow"
    REDACT = "redact"
    QUARANTINE = "quarantine"
    REQUIRE_CONSENT = "require_consent"
    REJECT = "reject"


@dataclass(slots=True)
class ExcludedInference:
    forbidden_claim: str
    trigger_terms: list[str] = field(default_factory=list)
    reason: str = ""
    severity: RiskLevel = RiskLevel.HIGH
    scope: str = "global"
    source_turn_ref: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "forbidden_claim": self.forbidden_claim,
            "trigger_terms": self.trigger_terms,
            "reason": self.reason,
            "severity": self.severity.value,
            "scope": self.scope,
            "source_turn_ref": self.source_turn_ref,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExcludedInference":
        return cls(
            forbidden_claim=data["forbidden_claim"],
            trigger_terms=list(data.get("trigger_terms", [])),
            reason=data.get("reason", ""),
            severity=RiskLevel(data.get("severity", RiskLevel.HIGH.value)),
            scope=data.get("scope", "global"),
            source_turn_ref=list(data.get("source_turn_ref", [])),
        )


@dataclass(slots=True)
class MemoryItem:
    id: str
    claim_type: ClaimType
    topic_entity: str
    main_claim: str
    source_type: SourceType
    source_turn_ref: list[str]
    created_at: datetime
    updated_at: datetime
    evidence: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    excluded_inferences: list[ExcludedInference] = field(default_factory=list)
    scope: str = "global"
    intent_type: str | None = None
    corroboration_count: int = 1
    source_fidelity_confidence: float = 0.5
    truth_confidence: float | None = None
    truth_eval_allowed: bool = True
    quarantined: bool = False
    requires_external_verification: bool = False
    sensitive: bool = False
    sensitivity_category: SensitivityCategory = SensitivityCategory.NONE
    policy_action: SensitivityPolicyAction = SensitivityPolicyAction.ALLOW
    retention_until: datetime | None = None
    consent_ref: str | None = None
    redacted_evidence: list[str] = field(default_factory=list)
    status: Status = Status.ACTIVE

    @classmethod
    def explicit(
        cls,
        *,
        topic_entity: str,
        main_claim: str,
        source_turn_ref: list[str],
        evidence: list[str] | None = None,
        constraints: list[str] | None = None,
        excluded_inferences: list[ExcludedInference] | None = None,
        scope: str = "global",
        intent_type: str | None = None,
        claim_type: ClaimType = ClaimType.USER_PREFERENCE,
        sensitive: bool = False,
    ) -> "MemoryItem":
        now = utc_now()
        return cls(
            id=new_id("mem"),
            claim_type=claim_type,
            topic_entity=topic_entity.strip() or "general",
            main_claim=main_claim.strip(),
            evidence=evidence or [],
            constraints=constraints or [],
            excluded_inferences=excluded_inferences or [],
            scope=scope.strip() or "global",
            intent_type=intent_type,
            source_type=SourceType.USER_EXPLICIT,
            source_turn_ref=source_turn_ref,
            source_fidelity_confidence=0.9,
            truth_confidence=0.9,
            sensitive=sensitive,
            created_at=now,
            updated_at=now,
        )

    def positive_index_text(self) -> str:
        return " ".join(
            [
                self.main_claim,
                self.topic_entity,
                " ".join(self.constraints),
                self.scope,
                self.intent_type or "",
            ]
        ).strip()

    def negative_index_entries(self) -> list[tuple[str, ExcludedInference]]:
        entries: list[tuple[str, ExcludedInference]] = []
        for excluded in self.excluded_inferences:
            text = " ".join(
                [
                    excluded.forbidden_claim,
                    " ".join(excluded.trigger_terms),
                    excluded.reason,
                    excluded.scope,
                ]
            ).strip()
            entries.append((text, excluded))
        return entries

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "claim_type": self.claim_type.value,
            "topic_entity": self.topic_entity,
            "main_claim": self.main_claim,
            "evidence": self.evidence,
            "constraints": self.constraints,
            "excluded_inferences": [item.to_dict() for item in self.excluded_inferences],
            "scope": self.scope,
            "intent_type": self.intent_type,
            "source_type": self.source_type.value,
            "source_turn_ref": self.source_turn_ref,
            "corroboration_count": self.corroboration_count,
            "source_fidelity_confidence": self.source_fidelity_confidence,
            "truth_confidence": self.truth_confidence,
            "truth_eval_allowed": self.truth_eval_allowed,
            "quarantined": self.quarantined,
            "requires_external_verification": self.requires_external_verification,
            "sensitive": self.sensitive,
            "sensitivity_category": self.sensitivity_category.value,
            "policy_action": self.policy_action.value,
            "retention_until": self.retention_until.isoformat()
            if self.retention_until
            else None,
            "consent_ref": self.consent_ref,
            "redacted_evidence": self.redacted_evidence,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        return cls(
            id=data["id"],
            claim_type=ClaimType(data["claim_type"]),
            topic_entity=data["topic_entity"],
            main_claim=data["main_claim"],
            evidence=list(data.get("evidence", [])),
            constraints=list(data.get("constraints", [])),
            excluded_inferences=[
                ExcludedInference.from_dict(item)
                for item in data.get("excluded_inferences", [])
            ],
            scope=data.get("scope", "global"),
            intent_type=data.get("intent_type"),
            source_type=SourceType(data["source_type"]),
            source_turn_ref=list(data.get("source_turn_ref", [])),
            corroboration_count=int(data.get("corroboration_count", 1)),
            source_fidelity_confidence=float(data.get("source_fidelity_confidence", 0.5)),
            truth_confidence=data.get("truth_confidence"),
            truth_eval_allowed=bool(data.get("truth_eval_allowed", True)),
            quarantined=bool(data.get("quarantined", False)),
            requires_external_verification=bool(
                data.get("requires_external_verification", False)
            ),
            sensitive=bool(data.get("sensitive", False)),
            sensitivity_category=SensitivityCategory(
                data.get("sensitivity_category", SensitivityCategory.NONE.value)
            ),
            policy_action=SensitivityPolicyAction(
                data.get("policy_action", SensitivityPolicyAction.ALLOW.value)
            ),
            retention_until=datetime.fromisoformat(data["retention_until"])
            if data.get("retention_until")
            else None,
            consent_ref=data.get("consent_ref"),
            redacted_evidence=list(data.get("redacted_evidence", [])),
            status=Status(data.get("status", Status.ACTIVE.value)),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
        )


@dataclass(slots=True)
class RawEvent:
    id: str
    event_type: str
    content: str
    metadata: dict[str, Any]
    created_at: datetime
    deleted: bool = False

    @classmethod
    def create(
        cls,
        *,
        content: str,
        event_type: str = "conversation_turn",
        metadata: dict[str, Any] | None = None,
    ) -> "RawEvent":
        return cls(
            id=new_id("evt"),
            event_type=event_type,
            content=content,
            metadata=metadata or {},
            created_at=utc_now(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "event_type": self.event_type,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "deleted": self.deleted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RawEvent":
        return cls(
            id=data["id"],
            event_type=data["event_type"],
            content=data["content"],
            metadata=dict(data.get("metadata", {})),
            created_at=datetime.fromisoformat(data["created_at"]),
            deleted=bool(data.get("deleted", False)),
        )
