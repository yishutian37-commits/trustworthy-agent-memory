from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .external import ExternalEvidence, evidence_with_default_ttl
from .models import MemoryItem, RawEvent, Status, utc_now


class SQLiteMemoryStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        self.connection.close()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS raw_events (
                id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                deleted INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                memory_json TEXT NOT NULL,
                status TEXT NOT NULL,
                topic_entity TEXT NOT NULL,
                scope TEXT NOT NULL,
                source_type TEXT NOT NULL,
                sensitive INTEGER NOT NULL,
                quarantined INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memory_sources (
                memory_id TEXT NOT NULL,
                raw_event_id TEXT NOT NULL,
                PRIMARY KEY (memory_id, raw_event_id)
            );

            CREATE TABLE IF NOT EXISTS positive_index (
                memory_id TEXT PRIMARY KEY,
                index_text TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS negative_index (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                forbidden_claim TEXT NOT NULL,
                index_text TEXT NOT NULL,
                severity TEXT NOT NULL,
                scope TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS embedding_cache (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                input_text TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS external_fact_cache (
                cache_key TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                provider TEXT NOT NULL,
                retrieved_at TEXT NOT NULL,
                expires_at TEXT
            );
            """
        )
        self.connection.commit()

    def add_raw_event(self, event: RawEvent) -> RawEvent:
        self.connection.execute(
            """
            INSERT INTO raw_events (
                id, event_type, content, metadata_json, created_at, deleted
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.id,
                event.event_type,
                event.content,
                json.dumps(event.metadata, ensure_ascii=False),
                event.created_at.isoformat(),
                int(event.deleted),
            ),
        )
        self.connection.commit()
        return event

    def get_raw_event(self, event_id: str) -> RawEvent | None:
        row = self.connection.execute(
            "SELECT * FROM raw_events WHERE id = ?",
            (event_id,),
        ).fetchone()
        if not row:
            return None
        return RawEvent.from_dict(
            {
                "id": row["id"],
                "event_type": row["event_type"],
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"]),
                "created_at": row["created_at"],
                "deleted": bool(row["deleted"]),
            }
        )

    def add_memory(self, memory: MemoryItem) -> MemoryItem:
        self._assert_source_events_exist(memory)
        data = memory.to_dict()
        self.connection.execute(
            """
            INSERT OR REPLACE INTO memories (
                id, memory_json, status, topic_entity, scope, source_type,
                sensitive, quarantined, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.id,
                json.dumps(data, ensure_ascii=False),
                memory.status.value,
                memory.topic_entity,
                memory.scope,
                memory.source_type.value,
                int(memory.sensitive),
                int(memory.quarantined),
                memory.created_at.isoformat(),
                memory.updated_at.isoformat(),
            ),
        )
        self.connection.execute(
            "DELETE FROM memory_sources WHERE memory_id = ?",
            (memory.id,),
        )
        for event_id in memory.source_turn_ref:
            self.connection.execute(
                """
                INSERT INTO memory_sources (memory_id, raw_event_id)
                VALUES (?, ?)
                """,
                (memory.id, event_id),
            )
        self.connection.execute(
            """
            INSERT OR REPLACE INTO positive_index (memory_id, index_text)
            VALUES (?, ?)
            """,
            (memory.id, memory.positive_index_text()),
        )
        self.connection.execute(
            "DELETE FROM negative_index WHERE memory_id = ?",
            (memory.id,),
        )
        for index_text, excluded in memory.negative_index_entries():
            self.connection.execute(
                """
                INSERT INTO negative_index (
                    memory_id, forbidden_claim, index_text, severity, scope
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    memory.id,
                    excluded.forbidden_claim,
                    index_text,
                    excluded.severity.value,
                    excluded.scope,
                ),
            )
        self.connection.commit()
        return memory

    def update_memory(self, memory: MemoryItem) -> MemoryItem:
        memory.updated_at = utc_now()
        return self.add_memory(memory)

    def get_memory(self, memory_id: str) -> MemoryItem | None:
        row = self.connection.execute(
            "SELECT memory_json FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if not row:
            return None
        return MemoryItem.from_dict(json.loads(row["memory_json"]))

    def set_memory_status(self, memory_id: str, status: Status) -> MemoryItem | None:
        memory = self.get_memory(memory_id)
        if memory is None:
            return None
        memory.status = status
        return self.update_memory(memory)

    def list_memories(self, *, active_only: bool = True) -> list[MemoryItem]:
        if active_only:
            rows = self.connection.execute(
                "SELECT memory_json FROM memories WHERE status = ?",
                (Status.ACTIVE.value,),
            ).fetchall()
        else:
            rows = self.connection.execute("SELECT memory_json FROM memories").fetchall()
        return [MemoryItem.from_dict(json.loads(row["memory_json"])) for row in rows]

    def positive_index_rows(self) -> list[tuple[MemoryItem, str]]:
        rows = self.connection.execute(
            """
            SELECT m.memory_json, p.index_text
            FROM positive_index p
            JOIN memories m ON m.id = p.memory_id
            WHERE m.status = ?
            """,
            (Status.ACTIVE.value,),
        ).fetchall()
        return [
            (MemoryItem.from_dict(json.loads(row["memory_json"])), row["index_text"])
            for row in rows
        ]

    def negative_index_rows(self) -> list[tuple[MemoryItem, str, str]]:
        rows = self.connection.execute(
            """
            SELECT m.memory_json, n.index_text, n.forbidden_claim
            FROM negative_index n
            JOIN memories m ON m.id = n.memory_id
            WHERE m.status = ?
            """,
            (Status.ACTIVE.value,),
        ).fetchall()
        return [
            (
                MemoryItem.from_dict(json.loads(row["memory_json"])),
                row["index_text"],
                row["forbidden_claim"],
            )
            for row in rows
        ]

    def soft_delete_raw_event(self, event_id: str) -> None:
        self.connection.execute(
            "UPDATE raw_events SET deleted = 1 WHERE id = ?",
            (event_id,),
        )
        memory_ids = [
            row["memory_id"]
            for row in self.connection.execute(
                "SELECT memory_id FROM memory_sources WHERE raw_event_id = ?",
                (event_id,),
            ).fetchall()
        ]
        for memory_id in memory_ids:
            memory = self.get_memory(memory_id)
            if memory:
                memory.status = Status.DELETED
                self.update_memory(memory)
        self.connection.commit()

    def forget_memories_matching(self, query: str) -> list[str]:
        query_lower = query.lower()
        deleted_ids: list[str] = []
        for memory in self.list_memories(active_only=True):
            haystack = " ".join(
                [memory.main_claim, memory.topic_entity, *memory.constraints]
            ).lower()
            if query_lower in haystack:
                memory.status = Status.DELETED
                self.update_memory(memory)
                deleted_ids.append(memory.id)
        return deleted_ids

    def get_cached_embedding(self, cache_key: str) -> list[float] | None:
        row = self.connection.execute(
            "SELECT vector_json FROM embedding_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        values = json.loads(row["vector_json"])
        if not isinstance(values, list):
            return None
        return [float(value) for value in values]

    def set_cached_embedding(
        self,
        *,
        cache_key: str,
        provider: str,
        model: str,
        input_text: str,
        vector: list[float],
    ) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO embedding_cache (
                cache_key, provider, model, input_text, vector_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                provider,
                model,
                input_text,
                json.dumps(vector),
                utc_now().isoformat(),
            ),
        )
        self.connection.commit()

    def embedding_cache_count(self) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) AS count FROM embedding_cache"
        ).fetchone()
        return int(row["count"])

    def set_external_evidence(
        self,
        *,
        cache_key: str,
        evidence: ExternalEvidence,
    ) -> None:
        evidence = evidence_with_default_ttl(evidence)
        self.connection.execute(
            """
            INSERT OR REPLACE INTO external_fact_cache (
                cache_key, query, evidence_json, provider, retrieved_at, expires_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                evidence.query,
                json.dumps(evidence.to_dict(), ensure_ascii=False),
                evidence.provider,
                evidence.retrieved_at.isoformat(),
                evidence.expires_at.isoformat() if evidence.expires_at else None,
            ),
        )
        self.connection.commit()

    def get_external_evidence(self, cache_key: str) -> ExternalEvidence | None:
        row = self.connection.execute(
            """
            SELECT evidence_json, expires_at
            FROM external_fact_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        evidence = ExternalEvidence.from_dict(json.loads(row["evidence_json"]))
        if evidence.expires_at and utc_now() >= evidence.expires_at:
            return None
        return evidence

    def external_fact_cache_count(self) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) AS count FROM external_fact_cache"
        ).fetchone()
        return int(row["count"])

    def _assert_source_events_exist(self, memory: MemoryItem) -> None:
        if not memory.source_turn_ref:
            raise ValueError("MemoryItem must include at least one source_turn_ref")
        for event_id in memory.source_turn_ref:
            event = self.get_raw_event(event_id)
            if event is None:
                if memory.status == Status.DELETED:
                    continue
                raise ValueError(f"source_turn_ref does not exist: {event_id}")
            if event.deleted and memory.status != Status.DELETED:
                raise ValueError(f"source_turn_ref points to a deleted event: {event_id}")
