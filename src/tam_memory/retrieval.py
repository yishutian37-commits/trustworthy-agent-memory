from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from .models import MemoryItem, SourceType
from .storage import SQLiteMemoryStore
from .text import lexical_score, tokenize


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list[float]:
        """Return a dense vector for the given text."""


QUERY_SYNONYM_GROUPS = (
    ("文件", "文档", "资料", "材料"),
    ("怎么", "如何", "怎样", "方式", "办法"),
    ("发送", "发", "传", "上传", "提交"),
    ("附件", "附档", "attachment"),
    ("称呼", "叫", "叫法"),
    ("主人", "主理人"),
    ("记住", "记忆", "保存"),
    ("不要", "不能", "禁止", "避免"),
    ("喜欢", "偏好", "希望"),
    ("每天", "每日", "日常"),
    ("坚持", "习惯", "固定"),
    ("跑课", "早课", "上课"),
    ("本地化", "本地", "离线"),
    ("云端化", "云端", "云"),
    ("轻量", "轻便", "小"),
    ("隐私", "隐私优先", "私密"),
    ("低成本", "便宜", "省钱"),
    ("低延迟", "快", "快速"),
    ("买断制", "买断", "一次性付费"),
    ("删除", "忘记", "移除"),
    ("检查", "审查", "校验"),
    ("回答", "回复", "输出"),
    ("方案", "计划", "建议"),
    ("项目", "产品", "工具"),
    ("agent", "助手", "智能体"),
    ("冲突", "矛盾", "违背"),
    ("外部", "联网", "实时"),
    ("价格", "费用", "价钱"),
    ("今天", "当前", "现在"),
    ("api", "接口", "服务"),
)


@dataclass(slots=True)
class RetrievalFilter:
    topic_entity: str | None = None
    scope: str | None = None
    intent_type: str | None = None
    source_type: SourceType | str | None = None
    include_sensitive: bool = True
    include_quarantined: bool = True

    def matches(self, memory: MemoryItem) -> bool:
        if self.topic_entity and self.topic_entity.lower() not in memory.topic_entity.lower():
            return False
        if self.scope and self.scope.lower() != memory.scope.lower():
            return False
        if self.intent_type and self.intent_type != memory.intent_type:
            return False
        if self.source_type:
            source_type = (
                self.source_type.value
                if isinstance(self.source_type, SourceType)
                else str(self.source_type)
            )
            if source_type != memory.source_type.value:
                return False
        if not self.include_sensitive and memory.sensitive:
            return False
        if not self.include_quarantined and memory.quarantined:
            return False
        return True


@dataclass(slots=True)
class RetrievalConfig:
    lexical_threshold: float = 0.0
    negative_threshold: float = 0.0
    lexical_weight: float = 0.15
    bm25_weight: float = 0.55
    embedding_weight: float = 0.30
    source_confidence_weight: float = 0.20
    negative_confidence_weight: float = 0.10
    intent_match_bonus: float = 0.25
    scope_match_bonus: float = 0.15
    sensitive_penalty: float = 0.30
    quarantined_penalty: float = 0.40
    recency_one_day_boost: float = 0.12
    recency_week_boost: float = 0.08
    recency_month_boost: float = 0.04
    max_query_variants: int = 32


@dataclass(slots=True)
class RetrievedMemory:
    memory: MemoryItem
    score: float
    reason: str
    components: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class NegativeConstraint:
    memory_id: str
    forbidden_claim: str
    score: float
    components: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalDebugTrace:
    target_id: str
    target_type: str
    kept: bool
    reason: str
    components: dict[str, float] = field(default_factory=dict)
    index_text: str = ""

    def to_dict(self) -> dict:
        return {
            "target_id": self.target_id,
            "target_type": self.target_type,
            "kept": self.kept,
            "reason": self.reason,
            "components": self.components,
            "index_text": self.index_text,
        }


@dataclass(slots=True)
class MemoryContext:
    memories: list[RetrievedMemory] = field(default_factory=list)
    negative_constraints: list[NegativeConstraint] = field(default_factory=list)
    debug: list[RetrievalDebugTrace] = field(default_factory=list)

    def prompt_block(self) -> str:
        lines: list[str] = []
        if self.memories:
            lines.append("可用个人记忆：")
            for item in self.memories:
                lines.append(f"- {self._display_claim(item.memory)}")
        if self.negative_constraints:
            lines.append("本轮回答禁止推断：")
            for item in self.negative_constraints:
                lines.append(f"- {item.forbidden_claim}")
        return "\n".join(lines)

    def _display_claim(self, memory: MemoryItem) -> str:
        if not memory.sensitive:
            return memory.main_claim
        category = memory.sensitivity_category.value
        if memory.redacted_evidence:
            return f"存在一条敏感记忆（类别：{category}）：{memory.redacted_evidence[0]}"
        return f"存在一条敏感记忆（类别：{category}），默认不得展开具体内容。"


class RetrievalEngine:
    def __init__(
        self,
        store: SQLiteMemoryStore,
        config: RetrievalConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.store = store
        self.config = config or RetrievalConfig()
        self.embedding_provider = embedding_provider

    def retrieve(
        self,
        query: str,
        *,
        intent_type: str | None = None,
        limit: int = 5,
        metadata_filter: RetrievalFilter | None = None,
        include_debug: bool = False,
    ) -> MemoryContext:
        debug: list[RetrievalDebugTrace] = []
        positives = self.retrieve_positive(
            query,
            intent_type=intent_type,
            limit=limit,
            metadata_filter=metadata_filter,
            debug=debug if include_debug else None,
        )
        negatives = self.retrieve_negative(
            query,
            limit=limit,
            metadata_filter=metadata_filter,
            debug=debug if include_debug else None,
        )
        return MemoryContext(
            memories=positives,
            negative_constraints=negatives,
            debug=debug if include_debug else [],
        )

    def retrieve_positive(
        self,
        query: str,
        *,
        intent_type: str | None = None,
        limit: int = 5,
        metadata_filter: RetrievalFilter | None = None,
        debug: list[RetrievalDebugTrace] | None = None,
    ) -> list[RetrievedMemory]:
        scored: list[RetrievedMemory] = []
        rows = self.store.positive_index_rows()
        documents = [index_text for _memory, index_text in rows]
        query_variants = self._query_variants(query)
        bm25_scores_by_variant = [
            self._bm25_scores(variant, documents) for variant in query_variants
        ]
        query_embedding = self._embed(query)
        for row_index, (memory, index_text) in enumerate(rows):
            if metadata_filter and not metadata_filter.matches(memory):
                self._debug(
                    debug,
                    memory.id,
                    "memory",
                    False,
                    "filtered_by_metadata",
                    {},
                    index_text,
                )
                continue
            lexical, lexical_variant_index = self._best_lexical_score(
                query_variants,
                index_text,
            )
            bm25, bm25_variant_index = self._best_bm25_score(
                bm25_scores_by_variant,
                row_index,
            )
            embedding = self._embedding_score(query_embedding, index_text)
            base_score = (
                self.config.lexical_weight * lexical
                + self.config.bm25_weight * bm25
                + self.config.embedding_weight * embedding
            )
            if base_score <= self.config.lexical_threshold:
                self._debug(
                    debug,
                    memory.id,
                    "memory",
                    False,
                    "below_threshold",
                    {
                        "lexical": lexical,
                        "bm25": bm25,
                        "embedding": embedding,
                        "lexical_variant_index": float(lexical_variant_index),
                        "bm25_variant_index": float(bm25_variant_index),
                    },
                    index_text,
                )
                continue
            confidence_bonus = (
                self.config.source_confidence_weight * memory.source_fidelity_confidence
            )
            recency_bonus = self._recency_boost(memory.updated_at)
            intent_bonus = 0.0
            scope_bonus = 0.0
            sensitive_penalty = 0.0
            quarantined_penalty = 0.0
            score = base_score + confidence_bonus + recency_bonus
            if intent_type and memory.intent_type == intent_type:
                intent_bonus = self.config.intent_match_bonus
                score += intent_bonus
            if memory.scope != "global" and memory.scope.lower() in query.lower():
                scope_bonus = self.config.scope_match_bonus
                score += scope_bonus
            if memory.sensitive:
                sensitive_penalty = self.config.sensitive_penalty
                score -= sensitive_penalty
            if memory.quarantined:
                quarantined_penalty = self.config.quarantined_penalty
                score -= quarantined_penalty
            components = {
                "lexical": lexical,
                "bm25": bm25,
                "embedding": embedding,
                "lexical_variant_index": float(lexical_variant_index),
                "bm25_variant_index": float(bm25_variant_index),
                "query_variant_count": float(len(query_variants)),
                "base": base_score,
                "confidence_bonus": confidence_bonus,
                "recency_bonus": recency_bonus,
                "intent_bonus": intent_bonus,
                "scope_bonus": scope_bonus,
                "sensitive_penalty": sensitive_penalty,
                "quarantined_penalty": quarantined_penalty,
                "final": score,
            }
            scored.append(
                RetrievedMemory(
                    memory=memory,
                    score=score,
                    reason="hybrid",
                    components=components,
                )
            )
            self._debug(debug, memory.id, "memory", True, "hybrid", components, index_text)
        return sorted(scored, key=lambda item: item.score, reverse=True)[:limit]

    def retrieve_negative(
        self,
        query: str,
        *,
        limit: int = 5,
        metadata_filter: RetrievalFilter | None = None,
        debug: list[RetrievalDebugTrace] | None = None,
    ) -> list[NegativeConstraint]:
        scored: list[NegativeConstraint] = []
        rows = self.store.negative_index_rows()
        documents = [index_text for _memory, index_text, _forbidden_claim in rows]
        query_variants = self._query_variants(query)
        bm25_scores_by_variant = [
            self._bm25_scores(variant, documents) for variant in query_variants
        ]
        query_embedding = self._embed(query)
        for row_index, (memory, index_text, forbidden_claim) in enumerate(rows):
            if metadata_filter and not metadata_filter.matches(memory):
                self._debug(
                    debug,
                    memory.id,
                    "negative_constraint",
                    False,
                    "filtered_by_metadata",
                    {},
                    index_text,
                )
                continue
            lexical, lexical_variant_index = self._best_lexical_score(
                query_variants,
                index_text,
            )
            bm25, bm25_variant_index = self._best_bm25_score(
                bm25_scores_by_variant,
                row_index,
            )
            embedding = self._embedding_score(query_embedding, index_text)
            base_score = (
                self.config.lexical_weight * lexical
                + self.config.bm25_weight * bm25
                + self.config.embedding_weight * embedding
            )
            if base_score <= self.config.negative_threshold:
                self._debug(
                    debug,
                    memory.id,
                    "negative_constraint",
                    False,
                    "below_threshold",
                    {
                        "lexical": lexical,
                        "bm25": bm25,
                        "embedding": embedding,
                        "lexical_variant_index": float(lexical_variant_index),
                        "bm25_variant_index": float(bm25_variant_index),
                    },
                    index_text,
                )
                continue
            confidence_bonus = (
                self.config.negative_confidence_weight * memory.source_fidelity_confidence
            )
            score = base_score + confidence_bonus
            components = {
                "lexical": lexical,
                "bm25": bm25,
                "embedding": embedding,
                "lexical_variant_index": float(lexical_variant_index),
                "bm25_variant_index": float(bm25_variant_index),
                "query_variant_count": float(len(query_variants)),
                "base": base_score,
                "confidence_bonus": confidence_bonus,
                "final": score,
            }
            scored.append(
                NegativeConstraint(
                    memory_id=memory.id,
                    forbidden_claim=forbidden_claim,
                    score=score,
                    components=components,
                )
            )
            self._debug(
                debug,
                memory.id,
                "negative_constraint",
                True,
                "hybrid",
                components,
                index_text,
            )
        return sorted(scored, key=lambda item: item.score, reverse=True)[:limit]

    def _recency_boost(self, updated_at: datetime) -> float:
        now = datetime.now(timezone.utc)
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        age_days = max((now - updated_at).days, 0)
        if age_days <= 1:
            return self.config.recency_one_day_boost
        if age_days <= 7:
            return self.config.recency_week_boost
        if age_days <= 30:
            return self.config.recency_month_boost
        return 0.0

    def _query_variants(self, query: str) -> list[str]:
        cleaned = query.strip()
        if not cleaned:
            return [query]
        variants = [cleaned]
        seen = {cleaned.lower()}
        for group in QUERY_SYNONYM_GROUPS:
            current = list(variants)
            for variant in current:
                variant_lower = variant.lower()
                for term in sorted(group, key=len, reverse=True):
                    term_lower = term.lower()
                    if term_lower not in variant_lower:
                        continue
                    for replacement in group:
                        replacement_lower = replacement.lower()
                        if replacement_lower == term_lower:
                            continue
                        candidate = self._replace_case_insensitive(
                            variant,
                            term,
                            replacement,
                        )
                        key = candidate.lower()
                        if key in seen:
                            continue
                        seen.add(key)
                        variants.append(candidate)
                        if len(variants) >= self.config.max_query_variants:
                            return variants
        return variants

    def _replace_case_insensitive(self, text: str, old: str, new: str) -> str:
        start = text.lower().find(old.lower())
        if start < 0:
            return text
        return text[:start] + new + text[start + len(old):]

    def _best_lexical_score(
        self,
        query_variants: list[str],
        document: str,
    ) -> tuple[float, int]:
        best_score = 0.0
        best_index = 0
        for index, variant in enumerate(query_variants):
            score = lexical_score(variant, document)
            if score > best_score:
                best_score = score
                best_index = index
        return best_score, best_index

    def _best_bm25_score(
        self,
        bm25_scores_by_variant: list[list[float]],
        row_index: int,
    ) -> tuple[float, int]:
        best_score = 0.0
        best_index = 0
        for index, scores in enumerate(bm25_scores_by_variant):
            if row_index >= len(scores):
                continue
            score = scores[row_index]
            if score > best_score:
                best_score = score
                best_index = index
        return best_score, best_index

    def _bm25_scores(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        query_terms = tokenize(query)
        tokenized_docs = [tokenize(document) for document in documents]
        avg_doc_len = sum(len(doc) for doc in tokenized_docs) / len(tokenized_docs)
        if avg_doc_len == 0:
            return [0.0 for _doc in tokenized_docs]
        doc_freq: dict[str, int] = {}
        for doc in tokenized_docs:
            for term in set(doc):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        k1 = 1.5
        b = 0.75
        scores: list[float] = []
        for doc in tokenized_docs:
            score = 0.0
            doc_len = len(doc)
            term_freq = {term: doc.count(term) for term in set(doc)}
            for term in query_terms:
                if term not in term_freq:
                    continue
                df = doc_freq.get(term, 0)
                idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
                freq = term_freq[term]
                denominator = freq + k1 * (1 - b + b * doc_len / avg_doc_len)
                score += idf * (freq * (k1 + 1)) / denominator
            scores.append(score)
        max_score = max(scores) if scores else 0.0
        if max_score <= 0:
            return scores
        return [score / max_score for score in scores]

    def _embed(self, text: str) -> list[float] | None:
        if self.embedding_provider is None:
            return None
        return self.embedding_provider.embed(text)

    def _embedding_score(
        self,
        query_embedding: list[float] | None,
        document: str,
    ) -> float:
        if self.embedding_provider is None or query_embedding is None:
            return 0.0
        document_embedding = self.embedding_provider.embed(document)
        return self._cosine_similarity(query_embedding, document_embedding)

    def _cosine_similarity(self, left: list[float], right: list[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return max(0.0, dot / (left_norm * right_norm))

    def _debug(
        self,
        debug: list[RetrievalDebugTrace] | None,
        target_id: str,
        target_type: str,
        kept: bool,
        reason: str,
        components: dict[str, float],
        index_text: str,
    ) -> None:
        if debug is None:
            return
        debug.append(
            RetrievalDebugTrace(
                target_id=target_id,
                target_type=target_type,
                kept=kept,
                reason=reason,
                components=components,
                index_text=index_text,
            )
        )
