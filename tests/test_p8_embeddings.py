from __future__ import annotations

import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import (
    CachedEmbeddingProvider,
    OpenAICompatibleEmbeddingClient,
    SQLiteMemoryStore,
    build_api_server,
    build_tam_service,
)
from tam_memory.cli import main as cli_main


class FakeEmbeddingHTTPServer(HTTPServer):
    def __init__(self) -> None:
        self.requests: list[dict] = []
        super().__init__(("127.0.0.1", 0), FakeEmbeddingHandler)


class FakeEmbeddingHandler(BaseHTTPRequestHandler):
    server: FakeEmbeddingHTTPServer

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": body,
            }
        )
        text = str(body.get("input", ""))
        vector = [
            1.0 if "本地化" in text else 0.0,
            1.0 if "低成本" in text else 0.0,
            1.0 if "GEO" in text else 0.0,
        ]
        payload = {"data": [{"embedding": vector}]}
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class EmbeddingProviderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.embedding_server = FakeEmbeddingHTTPServer()
        self.thread = threading.Thread(target=self.embedding_server.serve_forever)
        self.thread.start()

    def tearDown(self) -> None:
        self.embedding_server.shutdown()
        self.thread.join(timeout=5)
        self.embedding_server.server_close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.embedding_server.server_port}/v1"

    def test_openai_compatible_embedding_client_posts_embedding_payload(self) -> None:
        client = OpenAICompatibleEmbeddingClient(
            base_url=self.base_url,
            api_key="embed-key",
            model="embed-model",
        )

        vector = client.embed("GEO Agent 本地化")

        self.assertEqual(vector, [1.0, 0.0, 1.0])
        request = self.embedding_server.requests[0]
        self.assertEqual(request["path"], "/v1/embeddings")
        self.assertEqual(request["authorization"], "Bearer embed-key")
        self.assertEqual(request["body"]["model"], "embed-model")

    def test_cached_embedding_provider_reuses_sqlite_cache(self) -> None:
        store = SQLiteMemoryStore()
        self.addCleanup(store.close)
        client = OpenAICompatibleEmbeddingClient(
            base_url=self.base_url,
            api_key="embed-key",
            model="embed-model",
        )
        provider = CachedEmbeddingProvider(client, store)

        first = provider.embed("GEO Agent 本地化")
        second = provider.embed("GEO Agent 本地化")

        self.assertEqual(first, second)
        self.assertEqual(len(self.embedding_server.requests), 1)
        self.assertEqual(store.embedding_cache_count(), 1)

    def test_service_retrieval_uses_configured_embedding_provider_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "tam.db")
            service = build_tam_service(
                db_path,
                enable_embeddings=True,
                embedding_base_url=self.base_url,
                embedding_api_key="embed-key",
                embedding_model="embed-model",
            )
            try:
                service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")

                first = service.retrieve_context("GEO Agent 本地化", limit=1)
                request_count = len(self.embedding_server.requests)
                second = service.retrieve_context("GEO Agent 本地化", limit=1)

                self.assertEqual(len(first.memories), 1)
                self.assertGreater(first.memories[0].components["embedding"], 0)
                self.assertEqual(len(self.embedding_server.requests), request_count)
                self.assertEqual(len(second.memories), 1)
            finally:
                service.close()

    def test_cli_retrieve_can_enable_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "tam.db")
            with redirect_stdout(io.StringIO()):
                cli_main(["--db", db_path, "ingest", "我这个 GEO Agent 希望本地化、轻量。"])
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(
                    [
                        "--db",
                        db_path,
                        "--enable-embeddings",
                        "--embedding-base-url",
                        self.base_url,
                        "--embedding-api-key",
                        "embed-key",
                        "--embedding-model",
                        "embed-model",
                        "retrieve",
                        "GEO Agent 本地化",
                    ]
                )

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertGreater(payload["memories"][0]["components"]["embedding"], 0)

    def test_api_server_can_enable_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            api_server = build_api_server(
                "127.0.0.1",
                0,
                db_path=Path(temp_dir) / "api.db",
                enable_embeddings=True,
                embedding_base_url=self.base_url,
                embedding_api_key="embed-key",
                embedding_model="embed-model",
            )
            thread = threading.Thread(target=api_server.serve_forever)
            thread.start()
            try:
                connection = http.client.HTTPConnection(
                    "127.0.0.1", api_server.server_port, timeout=10
                )
                body = json.dumps(
                    {"text": "我这个 GEO Agent 希望本地化、轻量。"},
                    ensure_ascii=False,
                ).encode("utf-8")
                connection.request(
                    "POST",
                    "/ingest",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                connection.getresponse().read()
                body = json.dumps(
                    {"query": "GEO Agent 本地化"},
                    ensure_ascii=False,
                ).encode("utf-8")
                connection.request(
                    "POST",
                    "/retrieve",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                payload = json.loads(response.read().decode("utf-8"))
                connection.close()
            finally:
                api_server.shutdown()
                thread.join(timeout=5)
                api_server.server_close()

        self.assertEqual(response.status, 200)
        self.assertGreater(payload["memories"][0]["components"]["embedding"], 0)


if __name__ == "__main__":
    unittest.main()
