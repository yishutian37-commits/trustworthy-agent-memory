from __future__ import annotations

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

from tam_memory import OpenAICompatibleJSONClient, build_api_server, build_tam_service
from tam_memory.cli import main as cli_main


class FakeLLMHTTPServer(HTTPServer):
    def __init__(self) -> None:
        self.responses: list[dict] = []
        self.requests: list[dict] = []
        super().__init__(("127.0.0.1", 0), FakeLLMHandler)


class FakeLLMHandler(BaseHTTPRequestHandler):
    server: FakeLLMHTTPServer

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        self.server.requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": json.loads(body),
            }
        )
        response = self.server.responses.pop(0)
        raw = json.dumps(response, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class LLMProviderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.llm_server = FakeLLMHTTPServer()
        self.thread = threading.Thread(target=self.llm_server.serve_forever)
        self.thread.start()

    def tearDown(self) -> None:
        self.llm_server.shutdown()
        self.thread.join(timeout=5)
        self.llm_server.server_close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.llm_server.server_port}/v1"

    def queue_json_content(self, content: dict) -> None:
        self.llm_server.responses.append(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(content, ensure_ascii=False)
                        }
                    }
                ]
            }
        )

    def test_openai_compatible_client_posts_chat_completion_payload(self) -> None:
        self.queue_json_content({"ok": True})
        client = OpenAICompatibleJSONClient(
            base_url=self.base_url,
            api_key="test-key",
            model="test-model",
        )

        result = client.complete_json("system", {"hello": "world"})

        self.assertEqual(result, {"ok": True})
        request = self.llm_server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["authorization"], "Bearer test-key")
        self.assertEqual(request["body"]["model"], "test-model")
        self.assertEqual(request["body"]["response_format"], {"type": "json_object"})

    def test_service_can_use_llm_extractor(self) -> None:
        self.queue_json_content(
            {
                "memories": [
                    {
                        "claim_type": "user_preference",
                        "topic_entity": "GEO Agent",
                        "main_claim": "用户希望 GEO Agent 本地化。",
                        "constraints": ["本地化"],
                        "scope": "GEO Agent",
                        "intent_type": "user_preference",
                    }
                ]
            }
        )
        service = build_tam_service(
            ":memory:",
            llm_extractor=True,
            llm_base_url=self.base_url,
            llm_api_key="test-key",
            llm_model="test-model",
        )
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn("请记住 GEO Agent 要本地化。")

        self.assertEqual(len(decisions), 1)
        self.assertTrue(decisions[0].accepted)
        self.assertEqual(decisions[0].memory.topic_entity, "GEO Agent")

    def test_service_can_use_llm_reviewer(self) -> None:
        self.queue_json_content(
            {
                "accepted": True,
                "warnings": ["llm_reviewed"],
                "patch": {"scope": "GEO Agent"},
            }
        )
        service = build_tam_service(
            ":memory:",
            llm_reviewer=True,
            llm_base_url=self.base_url,
            llm_api_key="test-key",
            llm_model="test-model",
        )
        self.addCleanup(service.close)

        _event, decisions = service.ingest_user_turn("我这个 GEO Agent 希望本地化。")

        self.assertTrue(decisions[0].accepted)
        self.assertIn("llm_reviewed", decisions[0].warnings)

    def test_service_can_use_llm_faithfulness_gate(self) -> None:
        self.queue_json_content(
            {
                "verdict": "needs_review",
                "risk_score": 0.55,
                "claims": [
                    {
                        "claim": "用户的 GEO Agent 已商业化成功",
                        "supported": False,
                        "matched_memory_ids": [],
                        "error_type": "fabrication",
                        "explanation": "上下文没有商业化成功依据。",
                    }
                ],
            }
        )
        service = build_tam_service(
            ":memory:",
            llm_faithfulness=True,
            llm_base_url=self.base_url,
            llm_api_key="test-key",
            llm_model="test-model",
        )
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化。")
        result = service.check_answer(
            query="GEO Agent 商业化了吗？",
            draft_answer="用户的 GEO Agent 已商业化成功。",
        )

        self.assertEqual(result.verdict.value, "needs_review")
        self.assertEqual(result.claims[0].error_type.value, "fabrication")

    def test_cli_can_use_llm_faithfulness_gate(self) -> None:
        self.queue_json_content(
            {
                "verdict": "needs_review",
                "risk_score": 0.55,
                "claims": [
                    {
                        "claim": "用户的 GEO Agent 已商业化成功",
                        "supported": False,
                        "matched_memory_ids": [],
                        "error_type": "fabrication",
                        "explanation": "上下文没有商业化成功依据。",
                    }
                ],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "tam.db")
            with redirect_stdout(io.StringIO()):
                cli_main(["--db", db_path, "ingest", "我这个 GEO Agent 希望本地化。"])
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(
                    [
                        "--db",
                        db_path,
                        "--llm-faithfulness",
                        "--llm-base-url",
                        self.base_url,
                        "--llm-api-key",
                        "test-key",
                        "--llm-model",
                        "test-model",
                        "check",
                        "GEO Agent 商业化了吗？",
                        "用户的 GEO Agent 已商业化成功。",
                    ]
                )

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["result"]["verdict"], "needs_review")

    def test_cli_can_use_llm_extractor(self) -> None:
        self.queue_json_content(
            {
                "memories": [
                    {
                        "claim_type": "user_preference",
                        "topic_entity": "GEO Agent",
                        "main_claim": "用户希望 GEO Agent 本地化。",
                        "constraints": ["本地化"],
                        "scope": "GEO Agent",
                    }
                ]
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(
                    [
                        "--db",
                        str(Path(temp_dir) / "tam.db"),
                        "--llm-extractor",
                        "--llm-base-url",
                        self.base_url,
                        "--llm-api-key",
                        "test-key",
                        "--llm-model",
                        "test-model",
                        "ingest",
                        "请记住 GEO Agent 要本地化。",
                    ]
                )

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["decisions"][0]["accepted"])

    def test_api_server_can_use_llm_extractor(self) -> None:
        self.queue_json_content(
            {
                "memories": [
                    {
                        "claim_type": "user_preference",
                        "topic_entity": "GEO Agent",
                        "main_claim": "用户希望 GEO Agent 本地化。",
                        "constraints": ["本地化"],
                        "scope": "GEO Agent",
                    }
                ]
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            api_server = build_api_server(
                "127.0.0.1",
                0,
                db_path=Path(temp_dir) / "api.db",
                llm_extractor=True,
                llm_base_url=self.base_url,
                llm_api_key="test-key",
                llm_model="test-model",
            )
            thread = threading.Thread(target=api_server.serve_forever)
            thread.start()
            try:
                import http.client

                connection = http.client.HTTPConnection(
                    "127.0.0.1", api_server.server_port, timeout=10
                )
                body = json.dumps(
                    {"text": "请记住 GEO Agent 要本地化。"},
                    ensure_ascii=False,
                ).encode("utf-8")
                connection.request(
                    "POST",
                    "/ingest",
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
        self.assertTrue(payload["decisions"][0]["accepted"])


if __name__ == "__main__":
    unittest.main()
