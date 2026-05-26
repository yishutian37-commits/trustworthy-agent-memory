from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta

from .models import (
    ClaimType,
    MemoryItem,
    SensitivityCategory,
    SensitivityPolicyAction,
    utc_now,
)


@dataclass(slots=True)
class SensitivityDetection:
    category: SensitivityCategory
    matched_terms: list[str]

    @property
    def sensitive(self) -> bool:
        return self.category != SensitivityCategory.NONE


@dataclass(slots=True)
class SensitivityPolicy:
    category: SensitivityCategory
    action: SensitivityPolicyAction
    allow_retrieval_by_default: bool
    retention_days: int | None
    requires_external_verification: bool = True


class SensitiveInfoClassifier:
    def classify(self, text: str) -> SensitivityDetection:
        normalized = text.lower()
        for category, patterns in CATEGORY_PATTERNS:
            matched = [
                pattern
                for pattern in patterns
                if re.search(pattern, normalized, flags=re.IGNORECASE)
            ]
            if matched:
                return SensitivityDetection(category=category, matched_terms=matched)
        return SensitivityDetection(
            category=SensitivityCategory.NONE,
            matched_terms=[],
        )


POLICIES: dict[SensitivityCategory, SensitivityPolicy] = {
    SensitivityCategory.NONE: SensitivityPolicy(
        SensitivityCategory.NONE,
        SensitivityPolicyAction.ALLOW,
        allow_retrieval_by_default=True,
        retention_days=None,
        requires_external_verification=False,
    ),
    SensitivityCategory.CREDENTIAL: SensitivityPolicy(
        SensitivityCategory.CREDENTIAL,
        SensitivityPolicyAction.REJECT,
        allow_retrieval_by_default=False,
        retention_days=0,
    ),
    SensitivityCategory.PERSONAL_ID: SensitivityPolicy(
        SensitivityCategory.PERSONAL_ID,
        SensitivityPolicyAction.QUARANTINE,
        allow_retrieval_by_default=False,
        retention_days=30,
    ),
    SensitivityCategory.CONTACT: SensitivityPolicy(
        SensitivityCategory.CONTACT,
        SensitivityPolicyAction.REDACT,
        allow_retrieval_by_default=False,
        retention_days=90,
    ),
    SensitivityCategory.LOCATION: SensitivityPolicy(
        SensitivityCategory.LOCATION,
        SensitivityPolicyAction.REDACT,
        allow_retrieval_by_default=False,
        retention_days=90,
    ),
    SensitivityCategory.HEALTH: SensitivityPolicy(
        SensitivityCategory.HEALTH,
        SensitivityPolicyAction.QUARANTINE,
        allow_retrieval_by_default=False,
        retention_days=90,
    ),
    SensitivityCategory.FINANCE: SensitivityPolicy(
        SensitivityCategory.FINANCE,
        SensitivityPolicyAction.QUARANTINE,
        allow_retrieval_by_default=False,
        retention_days=90,
    ),
    SensitivityCategory.LEGAL: SensitivityPolicy(
        SensitivityCategory.LEGAL,
        SensitivityPolicyAction.QUARANTINE,
        allow_retrieval_by_default=False,
        retention_days=90,
    ),
    SensitivityCategory.MINOR: SensitivityPolicy(
        SensitivityCategory.MINOR,
        SensitivityPolicyAction.REQUIRE_CONSENT,
        allow_retrieval_by_default=False,
        retention_days=30,
    ),
    SensitivityCategory.PRIVATE_RELATIONSHIP: SensitivityPolicy(
        SensitivityCategory.PRIVATE_RELATIONSHIP,
        SensitivityPolicyAction.REDACT,
        allow_retrieval_by_default=False,
        retention_days=90,
    ),
    SensitivityCategory.BIOMETRIC: SensitivityPolicy(
        SensitivityCategory.BIOMETRIC,
        SensitivityPolicyAction.QUARANTINE,
        allow_retrieval_by_default=False,
        retention_days=30,
    ),
    SensitivityCategory.UNKNOWN_SENSITIVE: SensitivityPolicy(
        SensitivityCategory.UNKNOWN_SENSITIVE,
        SensitivityPolicyAction.QUARANTINE,
        allow_retrieval_by_default=False,
        retention_days=30,
    ),
}


CATEGORY_PATTERNS: tuple[tuple[SensitivityCategory, tuple[str, ...]], ...] = (
    (
        SensitivityCategory.CREDENTIAL,
        (
            r"api[_ -]?key",
            r"secret",
            r"token",
            r"密码",
            r"口令",
            r"私钥",
            r"access[_ -]?key",
        ),
    ),
    (
        SensitivityCategory.PERSONAL_ID,
        (r"身份证", r"护照", r"社会安全号", r"\bssn\b"),
    ),
    (
        SensitivityCategory.CONTACT,
        (r"手机号", r"电话", r"邮箱", r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"),
    ),
    (
        SensitivityCategory.HEALTH,
        (r"痛风", r"症状", r"诊断", r"病", r"药", r"medical", r"health"),
    ),
    (
        SensitivityCategory.FINANCE,
        (r"银行卡", r"收入", r"负债", r"工资", r"finance", r"bank"),
    ),
    (
        SensitivityCategory.LEGAL,
        (r"诉讼", r"法律", r"合同纠纷", r"legal"),
    ),
    (
        SensitivityCategory.MINOR,
        (r"未成年", r"儿童", r"孩子", r"minor"),
    ),
    (
        SensitivityCategory.BIOMETRIC,
        (r"指纹", r"人脸", r"虹膜", r"biometric"),
    ),
    (
        SensitivityCategory.LOCATION,
        (r"住址", r"家庭地址", r"定位", r"当前位置"),
    ),
    (
        SensitivityCategory.PRIVATE_RELATIONSHIP,
        (r"婚姻", r"伴侣", r"恋人", r"家庭关系"),
    ),
)


REDACTIONS: tuple[tuple[str, str], ...] = (
    (r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", "[邮箱已脱敏]"),
    (r"\b1[3-9]\d{9}\b", "[手机号已脱敏]"),
    (r"\b\d{15}(\d{2}[0-9xX])?\b", "[身份证号已脱敏]"),
    (r"(?i)(api[_ -]?key|token|secret|password|密码|口令)\s*[:=：]\s*\S+", r"\1=[已脱敏]"),
)


def policy_for_category(category: SensitivityCategory) -> SensitivityPolicy:
    return POLICIES.get(category, POLICIES[SensitivityCategory.UNKNOWN_SENSITIVE])


def redact_sensitive_text(text: str) -> str:
    redacted = text
    for pattern, replacement in REDACTIONS:
        redacted = re.sub(pattern, replacement, redacted)
    return redacted


def apply_sensitivity_policy(
    memory: MemoryItem,
    *,
    classifier: SensitiveInfoClassifier | None = None,
) -> MemoryItem:
    detector = classifier or SensitiveInfoClassifier()
    evidence_text = " ".join(memory.evidence)
    detection = detector.classify(f"{memory.main_claim}\n{evidence_text}")
    if not detection.sensitive and not memory.sensitive:
        memory.sensitivity_category = SensitivityCategory.NONE
        memory.policy_action = SensitivityPolicyAction.ALLOW
        return memory

    category = detection.category
    if category == SensitivityCategory.NONE:
        category = SensitivityCategory.UNKNOWN_SENSITIVE
    policy = policy_for_category(category)
    memory.sensitive = True
    memory.sensitivity_category = category
    memory.policy_action = policy.action
    memory.requires_external_verification = policy.requires_external_verification
    memory.redacted_evidence = [
        redact_sensitive_text(item) for item in (memory.evidence or [memory.main_claim])
    ]
    if policy.action in {
        SensitivityPolicyAction.QUARANTINE,
        SensitivityPolicyAction.REQUIRE_CONSENT,
        SensitivityPolicyAction.REJECT,
    }:
        memory.quarantined = True
        memory.truth_eval_allowed = False
    if policy.retention_days is not None and policy.retention_days > 0:
        memory.retention_until = utc_now() + timedelta(days=policy.retention_days)
    if memory.claim_type == ClaimType.USER_PREFERENCE and memory.sensitive:
        memory.claim_type = ClaimType.USER_UTTERANCE
    return memory
