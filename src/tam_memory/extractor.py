from __future__ import annotations

import re

from .models import ClaimType, ExcludedInference, MemoryItem, RawEvent
from .text import contains_sensitive_terms


EXPLICIT_TRIGGERS = (
    # Chinese
    "记住",
    "以后",
    "从现在开始",
    "不要再",
    "不想",
    "不要",
    "避免",
    "少依赖",
    "希望",
    "最好",
    "必须",
    "优先",
    "定位是",
    "当前",
    "偏好",
    "喜欢",
    "不喜欢",
    # English
    "prefer",
    "remember",
    "do not",
    "don't",
    "i want",
    "i need",
    "i'd like",
    "i would like",
    "always",
    "never",
    "avoid",
    "must",
    "should",
    "shouldn't",
    "from now on",
    "going forward",
    "my preference",
    "i dislike",
    "i hate",
    "please note",
    "keep in mind",
)

STRONG_CONSTRAINT_TRIGGERS = (
    "必须",
    "不能",
    "不得",
    "禁止",
    "不准",
    "一定要",
    "务必",
    "永远不要",
    "不要",
    "别",
    "must",
    "must not",
    "cannot",
    "can't",
    "do not",
    "don't",
    "never",
    "always",
)
PREFERENCE_TRIGGERS = (
    "喜欢",
    "希望",
    "想要",
    "偏好",
    "最好",
    "不喜欢",
    "prefer",
    "i want",
    "i need",
    "i'd like",
    "i would like",
    "my preference",
    "like",
    "dislike",
    "hate",
)
HABIT_TRIGGERS = (
    "每天",
    "每次",
    "坚持",
    "习惯",
    "经常",
    "通常",
    "一直",
    "固定",
    "daily",
    "every day",
    "usually",
    "often",
    "habit",
)
FIRST_PERSON_TERMS = (
    "我",
    "我的",
    "本人",
    "咱",
    "咱们",
    "i ",
    "i'm",
    "my ",
    "me ",
)

NEGATIVE_TRIGGERS = (
    "不想", "不要", "避免", "少依赖", "不喜欢", "不要再", "不发",
    "do not", "don't", "never", "avoid", "shouldn't", "must not", "can't",
)
CONSTRAINT_TERMS = (
    "本地化",
    "轻量",
    "买断制",
    "少依赖",
    "低成本",
    "低延迟",
    "可回溯",
    "可约束",
    "隐私",
    "隐私优先",
    "本地存储",
    "本地",
    "离线",
)


class RuleBasedExtractor:
    """Extracts only explicit user memories for the v0.3 P0 path."""

    def __init__(self, confidence_threshold: float = 0.5) -> None:
        self.confidence_threshold = confidence_threshold

    def extract(self, event: RawEvent) -> list[MemoryItem]:
        sentences = self._split_sentences(event.content)
        memories: list[MemoryItem] = []
        for sentence in sentences:
            confidence = self._explicit_confidence(sentence)
            if confidence < self.confidence_threshold:
                continue
            memory = self._memory_from_sentence(sentence, event, confidence=confidence)
            if memory:
                memories.append(memory)
        return memories

    def _memory_from_sentence(
        self,
        sentence: str,
        event: RawEvent,
        *,
        confidence: float,
    ) -> MemoryItem | None:
        cleaned = sentence.strip()
        if not cleaned:
            return None

        topic_entity = self._guess_topic_entity(cleaned)
        constraints = self._extract_constraints(cleaned)
        excluded = self._extract_excluded_inferences(cleaned, event.id)
        sensitive = contains_sensitive_terms(cleaned)
        claim_type = ClaimType.USER_UTTERANCE if sensitive else ClaimType.USER_PREFERENCE
        main_claim = self._build_main_claim(cleaned)

        memory = MemoryItem.explicit(
            topic_entity=topic_entity,
            main_claim=main_claim,
            source_turn_ref=[event.id],
            evidence=[cleaned],
            constraints=constraints,
            excluded_inferences=excluded,
            scope=topic_entity if topic_entity != "general" else "global",
            intent_type=self._guess_intent_type(cleaned),
            claim_type=claim_type,
            sensitive=sensitive,
        )
        memory.source_fidelity_confidence = confidence
        memory.truth_confidence = confidence
        return memory

    def _is_explicit(self, sentence: str) -> bool:
        return self._explicit_confidence(sentence) >= self.confidence_threshold

    def _explicit_confidence(self, sentence: str) -> float:
        lower = sentence.lower()
        score = 0.0
        if any(trigger in lower for trigger in STRONG_CONSTRAINT_TRIGGERS):
            score = max(score, 1.0)
        if any(trigger in lower for trigger in PREFERENCE_TRIGGERS):
            score = max(score, 0.8)
        if any(trigger in lower for trigger in HABIT_TRIGGERS):
            score = max(score, 0.6)
        if any(trigger in lower for trigger in EXPLICIT_TRIGGERS):
            score = max(score, 0.7)
        if self._first_person_baseline(lower):
            score = max(score, 0.3)
        if self._short_directive_baseline(lower):
            score = max(score, 0.6)
        return min(score, 1.0)

    def _first_person_baseline(self, lower: str) -> bool:
        return len(lower) > 15 and any(term in lower for term in FIRST_PERSON_TERMS)

    def _short_directive_baseline(self, lower: str) -> bool:
        if len(lower) > 20:
            return False
        return lower.startswith(("要", "请", "别")) or "不发" in lower

    def _split_sentences(self, text: str) -> list[str]:
        return [part.strip() for part in re.split(r"[。！？!?；;\n]+", text) if part.strip()]

    def _guess_topic_entity(self, sentence: str) -> str:
        quoted = re.findall(r"[「“\"]([^」”\"]{2,40})[」”\"]", sentence)
        if quoted:
            return quoted[0].strip()

        agent_match = re.search(r"([A-Za-z0-9_+\-/\u4e00-\u9fff]{2,30}\s*Agent)", sentence)
        if agent_match:
            return agent_match.group(1).strip()

        product_match = re.search(
            r"([A-Za-z0-9_+\-/\u4e00-\u9fff]{2,30}(?:系统|工作台|项目|产品|工具|助手))",
            sentence,
        )
        if product_match:
            return product_match.group(1).strip()

        return "general"

    def _extract_constraints(self, sentence: str) -> list[str]:
        constraints = [term for term in CONSTRAINT_TERMS if term in sentence]
        after_markers = re.findall(
            r"(?:最好是|希望|必须|偏好|采用|优先|当前优先|定位是)([^。！？!?；;]+)",
            sentence,
        )
        for chunk in after_markers:
            for part in re.split(r"[、,，和以及 ]+", chunk):
                item = part.strip()
                if 1 < len(item) <= 12 and item not in constraints:
                    constraints.append(item)
        return constraints

    def _extract_excluded_inferences(
        self, sentence: str, event_id: str
    ) -> list[ExcludedInference]:
        lower = sentence.lower()
        if not any(trigger in lower for trigger in NEGATIVE_TRIGGERS):
            return []

        targets = self._negative_targets(sentence)
        if not targets:
            targets = [sentence]

        excluded: list[ExcludedInference] = []
        for target in targets:
            forbidden_claim = f"用户希望或接受{target}"
            excluded.append(
                ExcludedInference(
                    forbidden_claim=forbidden_claim,
                    trigger_terms=self._trigger_terms(target),
                    reason=f"用户明确表达了否定或限制：{sentence}",
                    scope=self._guess_topic_entity(sentence),
                    source_turn_ref=[event_id],
                )
            )
        return excluded

    def _negative_targets(self, sentence: str) -> list[str]:
        targets = re.findall(
            r"(?:不想|不要再|不要|避免|少依赖|不喜欢|不发)([^。！？!?；;，,]+)",
            sentence,
        )
        cleaned = []
        for target in targets:
            item = target.strip(" ，,。；;")
            if item:
                cleaned.append(item)
        return cleaned

    def _trigger_terms(self, target: str) -> list[str]:
        parts = re.split(r"[/、,，和以及 ]+", target)
        return [part.strip() for part in parts if len(part.strip()) >= 2][:8]

    def _guess_intent_type(self, sentence: str) -> str | None:
        project_markers = (
            # Chinese
            "当前", "现在", "状态", "定位", "版本", "进展", "里程碑",
            # English
            "currently", "now", "status", "milestone", "version", "progress", "roadmap",
        )
        preference_markers = (
            # Chinese
            "不想", "不要", "避免", "希望", "最好", "偏好", "喜欢", "不喜欢",
            # English
            "prefer", "don't", "do not", "never", "avoid", "dislike", "hate", "want", "like",
        )
        if any(marker in sentence for marker in project_markers):
            return "project_state"
        if any(marker in sentence for marker in preference_markers):
            return "user_preference"
        return None

    def _build_main_claim(self, sentence: str) -> str:
        if sentence.startswith("我"):
            return f"用户明确表示：{sentence[1:]}"
        return f"用户明确表示：{sentence}"
