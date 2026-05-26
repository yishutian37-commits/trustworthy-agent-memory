from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import RetrievalConfig, RetrievalFilter, TamMemoryService
from tam_memory.cli import main as cli_main


class KeywordEmbeddingProvider:
    def __init__(self, keywords: list[str]) -> None:
        self.keywords = keywords

    def embed(self, text: str) -> list[float]:
        return [1.0 if keyword in text else 0.0 for keyword in self.keywords]


class P6RetrievalTest(unittest.TestCase):
    def test_bm25_ranks_more_relevant_memory_first(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")
        service.ingest_user_turn("我这个 销售助手 希望低成本、批处理。")

        context = service.retrieve_context("销售助手 成本 批处理", limit=2)

        self.assertGreaterEqual(len(context.memories), 2)
        self.assertEqual(context.memories[0].memory.topic_entity, "销售助手")
        self.assertIn("bm25", context.memories[0].components)

    def test_metadata_filter_limits_retrieval_scope(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")
        service.ingest_user_turn("我这个 销售助手 希望低成本、批处理。")

        context = service.retrieve_context(
            "本地化 低成本",
            metadata_filter=RetrievalFilter(topic_entity="GEO Agent"),
        )

        self.assertEqual(len(context.memories), 1)
        self.assertEqual(context.memories[0].memory.topic_entity, "GEO Agent")

    def test_debug_trace_records_filtered_and_kept_items(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")
        service.ingest_user_turn("我这个 销售助手 希望低成本、批处理。")

        context = service.retrieve_context(
            "本地化 低成本",
            metadata_filter=RetrievalFilter(topic_entity="GEO Agent"),
            include_debug=True,
        )

        reasons = [trace.reason for trace in context.debug]
        self.assertIn("hybrid", reasons)
        self.assertIn("filtered_by_metadata", reasons)

    def test_embedding_provider_participates_in_score_components(self) -> None:
        service = TamMemoryService(
            retrieval_config=RetrievalConfig(embedding_weight=1.0, bm25_weight=0.0, lexical_weight=0.0),
            embedding_provider=KeywordEmbeddingProvider(["本地化", "轻量"]),
        )
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")
        context = service.retrieve_context("本地化", limit=1)

        self.assertEqual(len(context.memories), 1)
        self.assertGreater(context.memories[0].components["embedding"], 0)

    def test_cli_retrieve_can_include_debug_and_filter(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "tam.db")
            with redirect_stdout(io.StringIO()):
                cli_main(["--db", db_path, "ingest", "我这个 GEO Agent 希望本地化、轻量。"])
                cli_main(["--db", db_path, "ingest", "我这个 销售助手 希望低成本、批处理。"])

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(
                    [
                        "--db",
                        db_path,
                        "retrieve",
                        "本地化 低成本",
                        "--topic",
                        "GEO Agent",
                        "--include-debug",
                    ]
                )

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(len(payload["memories"]), 1)
        self.assertGreaterEqual(len(payload["debug"]), 1)


if __name__ == "__main__":
    unittest.main()
