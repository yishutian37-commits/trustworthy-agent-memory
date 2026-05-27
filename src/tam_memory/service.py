from __future__ import annotations

from pathlib import Path
import hashlib
import re

from .extractor import RuleBasedExtractor
from .external import ExternalEvidence, ExternalFactRouter, FactRouteDecision
from .faithfulness import FaithfulnessResult, RuleBasedFaithfulnessGate
from .gate import AdversarialReviewer, CompositeWriteGate, GateDecision, WriteGate
from .maintainer import MaintainerReport, MemoryMaintainer
from .models import ClaimType, MemoryItem, RawEvent, Status
from .retrieval import (
    EmbeddingProvider,
    MemoryContext,
    RetrievalConfig,
    RetrievalEngine,
    RetrievalFilter,
)
from .storage import SQLiteMemoryStore
from .text import tokenize


MEMORY_KEYWORD_GROUPS = (
    ("文件", ("文件", "文档", "资料", "材料")),
    ("附件", ("附件", "附档", "attachment")),
    ("发送", ("发", "发送", "传", "上传", "提交", "寄", "send", "share")),
    ("称呼", ("称呼", "叫", "称为", "叫法")),
    ("主人", ("主人",)),
    ("音盘", ("音盘",)),
    ("本地化", ("本地化", "本地", "离线", "local")),
    ("云端化", ("云端化", "云端", "云", "cloud")),
    ("飞书", ("飞书", "lark")),
    ("跑课", ("跑课", "早课", "跑早课")),
)
MEMORY_KEYWORD_STOPWORDS = {
    "用户",
    "明确",
    "表示",
    "希望",
    "喜欢",
    "必须",
    "不能",
    "不要",
    "最好",
    "偏好",
    "当前",
    "以后",
    "记住",
    "the",
    "user",
    "want",
    "wants",
    "prefer",
    "prefers",
    "user_preference",
    "project_state",
    "general",
    "global",
}
SAME_TOPIC_SUPERSEDE_SIMILARITY = 0.5


class TamMemoryService:
    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        extractor: object | None = None,
        write_gate: WriteGate | None = None,
        adversarial_reviewer: AdversarialReviewer | None = None,
        retrieval_config: RetrievalConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        faithfulness_gate: RuleBasedFaithfulnessGate | None = None,
    ) -> None:
        self.store = SQLiteMemoryStore(db_path)
        self.extractor = extractor or RuleBasedExtractor()
        self.write_gate = write_gate or CompositeWriteGate(
            adversarial_reviewer=adversarial_reviewer
        )
        self.retrieval = RetrievalEngine(
            self.store,
            config=retrieval_config,
            embedding_provider=embedding_provider,
        )
        self.faithfulness_gate = faithfulness_gate or RuleBasedFaithfulnessGate()
        self.fact_router = ExternalFactRouter()

    def close(self) -> None:
        self.store.close()

    def ingest_user_turn(
        self,
        content: str,
        *,
        metadata: dict | None = None,
    ) -> tuple[RawEvent, list[GateDecision]]:
        event = self.store.add_raw_event(
            RawEvent.create(content=content, metadata=metadata or {})
        )
        decisions: list[GateDecision] = []
        for candidate in self.extractor.extract(event):
            decision = self.write_gate.review(candidate, self.store)
            decisions.append(decision)
            if decision.accepted and decision.memory:
                self._apply_conflict_policy(decision.memory)
                self.store.add_memory(decision.memory)
        return event, decisions

    def add_memory(self, memory: MemoryItem) -> GateDecision:
        decision = self.write_gate.review(memory, self.store)
        if decision.accepted and decision.memory:
            self._apply_conflict_policy(decision.memory)
            self.store.add_memory(decision.memory)
        return decision

    def retrieve_context(
        self,
        query: str,
        *,
        limit: int = 5,
        intent_type: str | None = None,
        metadata_filter: RetrievalFilter | None = None,
        include_debug: bool = False,
    ) -> MemoryContext:
        return self.retrieval.retrieve(
            query,
            limit=limit,
            intent_type=intent_type,
            metadata_filter=metadata_filter,
            include_debug=include_debug,
        )

    def should_run_faithfulness(
        self,
        *,
        query: str,
        draft_answer: str,
        context: MemoryContext | None = None,
        limit: int = 5,
    ) -> bool:
        actual_context = context or self.retrieve_context(query, limit=limit)
        return self.faithfulness_gate.should_run(
            query=query,
            draft_answer=draft_answer,
            context=actual_context,
        )

    def check_answer(
        self,
        *,
        query: str,
        draft_answer: str,
        context: MemoryContext | None = None,
        allow_sensitive: bool = False,
        limit: int = 5,
    ) -> FaithfulnessResult:
        actual_context = context or self.retrieve_context(query, limit=limit)
        return self.faithfulness_gate.check(
            query=query,
            draft_answer=draft_answer,
            context=actual_context,
            allow_sensitive=allow_sensitive,
        )

    def forget(self, query: str) -> list[str]:
        return self.store.forget_memories_matching(query)

    def delete_event(self, event_id: str) -> None:
        self.store.soft_delete_raw_event(event_id)

    def maintain(self, *, expire_after_days: int | None = None) -> MaintainerReport:
        return MemoryMaintainer(self.store).run(expire_after_days=expire_after_days)

    def route_fact_request(self, query: str) -> FactRouteDecision:
        return self.fact_router.route(query)

    def cache_external_evidence(self, evidence: ExternalEvidence) -> str:
        cache_key = self.external_cache_key(evidence.query, evidence.provider)
        self.store.set_external_evidence(cache_key=cache_key, evidence=evidence)
        return cache_key

    def get_cached_external_evidence(
        self,
        query: str,
        *,
        provider: str = "manual",
    ) -> ExternalEvidence | None:
        return self.store.get_external_evidence(self.external_cache_key(query, provider))

    @staticmethod
    def external_cache_key(query: str, provider: str = "manual") -> str:
        return hashlib.sha256(f"{provider}\0{query}".encode("utf-8")).hexdigest()

    def _apply_conflict_policy(self, memory: MemoryItem) -> None:
        if not self._should_supersede_same_topic(memory):
            return
        for existing in self.store.list_memories(active_only=True):
            if existing.id == memory.id:
                continue
            if existing.topic_entity != memory.topic_entity:
                continue
            if existing.scope != memory.scope:
                continue
            if existing.intent_type and memory.intent_type:
                if existing.intent_type != memory.intent_type:
                    continue
            if (
                self._memory_text_similarity(existing, memory)
                < SAME_TOPIC_SUPERSEDE_SIMILARITY
            ):
                continue
            self.store.set_memory_status(existing.id, Status.SUPERSEDED)

    def _should_supersede_same_topic(self, memory: MemoryItem) -> bool:
        if memory.intent_type in {"project_state", "user_preference"}:
            return True
        return memory.claim_type == ClaimType.USER_PREFERENCE

    def _memory_text_similarity(self, left: MemoryItem, right: MemoryItem) -> float:
        left_keywords = self._memory_keywords(left)
        right_keywords = self._memory_keywords(right)
        if not left_keywords or not right_keywords:
            return 0.0
        overlap = left_keywords & right_keywords
        if not overlap:
            return 0.0
        jaccard = len(overlap) / len(left_keywords | right_keywords)
        containment = len(overlap) / min(len(left_keywords), len(right_keywords))
        return max(jaccard, containment)

    def _memory_keywords(self, memory: MemoryItem) -> set[str]:
        source_text = " ".join(
            [
                *memory.evidence,
                memory.main_claim,
                memory.topic_entity,
                " ".join(memory.constraints),
                memory.intent_type or "",
            ]
        ).lower()
        keywords: set[str] = set()
        for canonical, synonyms in MEMORY_KEYWORD_GROUPS:
            if any(term.lower() in source_text for term in synonyms):
                keywords.add(canonical)
        for token in tokenize(source_text):
            lowered = token.lower()
            if lowered in MEMORY_KEYWORD_STOPWORDS:
                continue
            if re.fullmatch(r"[\u4e00-\u9fff]", lowered):
                continue
            if len(lowered) >= 2:
                keywords.add(lowered)
        return keywords
