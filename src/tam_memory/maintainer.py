from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .models import ClaimType, MemoryItem, Status
from .storage import SQLiteMemoryStore
from .text import normalize_text


@dataclass(slots=True)
class MaintainerReport:
    duplicates_merged: int = 0
    memories_superseded: int = 0
    memories_expired: int = 0
    orphan_memories_deleted: int = 0
    sensitive_memory_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "duplicates_merged": self.duplicates_merged,
            "memories_superseded": self.memories_superseded,
            "memories_expired": self.memories_expired,
            "orphan_memories_deleted": self.orphan_memories_deleted,
            "sensitive_memory_ids": self.sensitive_memory_ids,
            "warnings": self.warnings,
        }


class MemoryMaintainer:
    def __init__(self, store: SQLiteMemoryStore) -> None:
        self.store = store

    def run(self, *, expire_after_days: int | None = None) -> MaintainerReport:
        report = MaintainerReport()
        report.duplicates_merged = self.merge_duplicates()
        report.memories_superseded = self.supersede_same_topic_states()
        if expire_after_days is not None:
            report.memories_expired = self.expire_temporary_memories(expire_after_days)
        report.orphan_memories_deleted = self.delete_orphan_memories()
        report.sensitive_memory_ids = self.audit_sensitive_memories()
        return report

    def merge_duplicates(self) -> int:
        groups: dict[tuple[str, str, str], list[MemoryItem]] = {}
        for memory in self.store.list_memories(active_only=True):
            key = (
                normalize_text(memory.topic_entity),
                normalize_text(memory.main_claim),
                normalize_text(memory.scope),
            )
            groups.setdefault(key, []).append(memory)

        merged = 0
        for memories in groups.values():
            if len(memories) < 2:
                continue
            memories = sorted(memories, key=lambda item: item.updated_at, reverse=True)
            keeper = memories[0]
            for duplicate in memories[1:]:
                keeper.evidence = self._unique([*keeper.evidence, *duplicate.evidence])
                keeper.constraints = self._unique([*keeper.constraints, *duplicate.constraints])
                keeper.source_turn_ref = self._unique(
                    [*keeper.source_turn_ref, *duplicate.source_turn_ref]
                )
                keeper.corroboration_count += duplicate.corroboration_count
                duplicate.status = Status.DELETED
                self.store.update_memory(duplicate)
                merged += 1
            self.store.update_memory(keeper)
        return merged

    def supersede_same_topic_states(self) -> int:
        groups: dict[tuple[str, str, str], list[MemoryItem]] = {}
        for memory in self.store.list_memories(active_only=True):
            if not self._recency_wins(memory):
                continue
            key = (
                normalize_text(memory.topic_entity),
                normalize_text(memory.scope),
                memory.intent_type or memory.claim_type.value,
            )
            groups.setdefault(key, []).append(memory)

        superseded = 0
        for memories in groups.values():
            if len(memories) < 2:
                continue
            memories = sorted(memories, key=lambda item: item.updated_at, reverse=True)
            for old_memory in memories[1:]:
                old_memory.status = Status.SUPERSEDED
                self.store.update_memory(old_memory)
                superseded += 1
        return superseded

    def expire_temporary_memories(self, expire_after_days: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=expire_after_days)
        expired = 0
        for memory in self.store.list_memories(active_only=True):
            if not self._temporary(memory):
                continue
            updated_at = memory.updated_at
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            if updated_at < cutoff:
                memory.status = Status.EXPIRED
                self.store.update_memory(memory)
                expired += 1
        return expired

    def delete_orphan_memories(self) -> int:
        deleted = 0
        for memory in self.store.list_memories(active_only=True):
            if not memory.source_turn_ref:
                memory.status = Status.DELETED
                self.store.update_memory(memory)
                deleted += 1
                continue
            for event_id in memory.source_turn_ref:
                event = self.store.get_raw_event(event_id)
                if event is None or event.deleted:
                    memory.status = Status.DELETED
                    self.store.update_memory(memory)
                    deleted += 1
                    break
        return deleted

    def audit_sensitive_memories(self) -> list[str]:
        ids = []
        for memory in self.store.list_memories(active_only=True):
            if memory.sensitive or memory.quarantined:
                ids.append(memory.id)
        return ids

    def _recency_wins(self, memory: MemoryItem) -> bool:
        if memory.intent_type in {"project_state", "user_preference"}:
            return True
        return memory.claim_type == ClaimType.USER_PREFERENCE

    def _temporary(self, memory: MemoryItem) -> bool:
        return memory.intent_type == "temporary_state" or memory.scope.startswith("temporary")

    def _unique(self, values: list[str]) -> list[str]:
        seen: set[str] = set()
        unique_values: list[str] = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            unique_values.append(value)
        return unique_values

