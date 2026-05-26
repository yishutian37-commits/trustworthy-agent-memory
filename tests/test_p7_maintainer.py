from __future__ import annotations

from datetime import timedelta
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import MemoryItem, RawEvent, SQLiteMemoryStore, TamMemoryService
from tam_memory.cli import main as cli_main
from tam_memory.models import utc_now


class MaintainerTest(unittest.TestCase):
    def test_maintainer_merges_duplicate_memories(self) -> None:
        store = SQLiteMemoryStore()
        event1 = store.add_raw_event(RawEvent.create(content="我希望 GEO Agent 本地化。"))
        event2 = store.add_raw_event(RawEvent.create(content="我希望 GEO Agent 本地化。"))
        store.add_memory(
            MemoryItem.explicit(
                topic_entity="GEO Agent",
                main_claim="用户希望 GEO Agent 本地化。",
                source_turn_ref=[event1.id],
                constraints=["本地化"],
            )
        )
        store.add_memory(
            MemoryItem.explicit(
                topic_entity="GEO Agent",
                main_claim="用户希望 GEO Agent 本地化。",
                source_turn_ref=[event2.id],
                constraints=["本地化"],
            )
        )
        service = TamMemoryService()
        service.store.close()
        service.store = store
        self.addCleanup(service.close)

        report = service.maintain()

        active = store.list_memories(active_only=True)
        self.assertEqual(report.duplicates_merged, 1)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].corroboration_count, 2)

    def test_maintainer_supersedes_same_topic_preferences(self) -> None:
        store = SQLiteMemoryStore()
        event1 = store.add_raw_event(RawEvent.create(content="我希望 GEO Agent 本地化。"))
        event2 = store.add_raw_event(RawEvent.create(content="我希望 GEO Agent 云端化。"))
        store.add_memory(
            MemoryItem.explicit(
                topic_entity="GEO Agent",
                main_claim="用户希望 GEO Agent 本地化。",
                source_turn_ref=[event1.id],
                constraints=["本地化"],
                intent_type="user_preference",
                scope="GEO Agent",
            )
        )
        store.add_memory(
            MemoryItem.explicit(
                topic_entity="GEO Agent",
                main_claim="用户希望 GEO Agent 云端化。",
                source_turn_ref=[event2.id],
                constraints=["云端化"],
                intent_type="user_preference",
                scope="GEO Agent",
            )
        )
        service = TamMemoryService()
        service.store.close()
        service.store = store
        self.addCleanup(service.close)

        report = service.maintain()

        self.assertEqual(report.memories_superseded, 1)
        self.assertEqual(len(store.list_memories(active_only=True)), 1)

    def test_maintainer_expires_temporary_memories(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        event = service.store.add_raw_event(RawEvent.create(content="临时状态：今天在测试。"))
        memory = MemoryItem.explicit(
            topic_entity="GEO Agent",
            main_claim="用户今天在测试 GEO Agent。",
            source_turn_ref=[event.id],
            intent_type="temporary_state",
            scope="temporary:GEO Agent",
        )
        memory.updated_at = utc_now() - timedelta(days=10)
        service.store.add_memory(memory)

        report = service.maintain(expire_after_days=7)

        self.assertEqual(report.memories_expired, 1)
        self.assertEqual(service.store.list_memories(active_only=True), [])

    def test_maintainer_deletes_orphan_memories_and_audits_sensitive(self) -> None:
        store = SQLiteMemoryStore()
        event = store.add_raw_event(RawEvent.create(content="记住我关注痛风药费用。"))
        orphan = MemoryItem.explicit(
            topic_entity="健康助手",
            main_claim="用户关注痛风药费用。",
            source_turn_ref=[event.id],
            sensitive=True,
        )
        store.add_memory(orphan)
        store.connection.execute("DELETE FROM raw_events WHERE id = ?", (event.id,))
        store.connection.commit()
        service = TamMemoryService()
        service.store.close()
        service.store = store
        self.addCleanup(service.close)

        report = service.maintain()

        self.assertEqual(report.orphan_memories_deleted, 1)
        self.assertEqual(report.sensitive_memory_ids, [])

    def test_cli_maintain_outputs_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "tam.db")
            with redirect_stdout(io.StringIO()):
                cli_main(["--db", db_path, "ingest", "记住我最近在关注痛风药费用。"])
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(["--db", db_path, "maintain"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertGreaterEqual(len(payload["sensitive_memory_ids"]), 1)


if __name__ == "__main__":
    unittest.main()
