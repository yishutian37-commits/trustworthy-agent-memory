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

NEGATIVE_TRIGGERS = (
    "不想", "不要", "避免", "少依赖", "不喜欢", "不要再",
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

    def extract(self, event: RawEvent) -> list[MemoryItem]:
        sentences = self._split_sentences(event.content)
        memories: list[MemoryItem] = []
        for sentence in sentences:
            if not self._is_explicit(sentence):
                continue
            memory = self._memory_from_sentence(sentence, event)
            if memory:
                memories.append(memory)
        return memories

    def _memory_from_sentence(self, sentence: str, event: RawEvent) -> MemoryItem | None:
        cleaned = sentence.strip()
        if not cleaned:
            return None

        topic_entity = self._guess_topic_entity(cleaned)
        constraints = self._extract_constraints(cleaned)
        excluded = self._extract_excluded_inferences(cleaned, event.id)
        sensitive = contains_sensitive_terms(cleaned)
        claim_type = ClaimType.USER_UTTERANCE if sensitive else ClaimType.USER_PREFERENCE
        main_claim = self._build_main_claim(cleaned)

        return MemoryItem.explicit(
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

    def _is_explicit(self, sentence: str) -> bool:
        lower = sentence.lower()
        return any(trigger in lower for trigger in EXPLICIT_TRIGGERS)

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
            r"(?:不想|不要再|不要|避免|少依赖|不喜欢)([^。！？!?；;，,]+)",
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
