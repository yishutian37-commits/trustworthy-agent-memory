from __future__ import annotations

from pathlib import Path
import hashlib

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
            self.store.set_memory_status(existing.id, Status.SUPERSEDED)

    def _should_supersede_same_topic(self, memory: MemoryItem) -> bool:
        if memory.intent_type in {"project_state", "user_preference"}:
            return True
        return memory.claim_type == ClaimType.USER_PREFERENCE
