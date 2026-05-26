from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import build_api_server


class APITest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.server = build_api_server(
            "127.0.0.1",
            0,
            db_path=Path(self.temp_dir.name) / "api.db",
        )
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.server_close()
        self.temp_dir.cleanup()

    @property
    def port(self) -> int:
        return int(self.server.server_port)

    def request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        headers: dict | None = None,
    ) -> tuple[int, dict]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = None
        request_headers = dict(headers or {})
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request_headers["Content-Type"] = "application/json"
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        data = json.loads(response.read().decode("utf-8"))
        connection.close()
        return response.status, data

    def test_health_ingest_retrieve_check_forget(self) -> None:
        status, payload = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])

        status, payload = self.request(
            "POST",
            "/ingest",
            {"text": "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量。"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["decisions"]), 1)
        self.assertTrue(payload["decisions"][0]["accepted"])

        status, payload = self.request(
            "POST",
            "/retrieve",
            {"query": "GEO Agent 能不能用飞书？"},
        )
        self.assertEqual(status, 200)
        self.assertGreaterEqual(len(payload["memories"]), 1)
        self.assertGreaterEqual(len(payload["negative_constraints"]), 1)

        status, payload = self.request(
            "POST",
            "/check",
            {
                "query": "GEO Agent 能不能用飞书？",
                "answer": "可以过度依赖飞书/Lark。",
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["should_run"])
        self.assertEqual(payload["result"]["verdict"], "high_risk")

        status, payload = self.request("GET", "/memories")
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["memories"]), 1)

        status, payload = self.request("POST", "/forget", {"query": "GEO Agent"})
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["deleted_ids"]), 1)

        status, payload = self.request("GET", "/memories")
        self.assertEqual(status, 200)
        self.assertEqual(payload["memories"], [])

    def test_api_returns_400_for_missing_required_field(self) -> None:
        status, payload = self.request("POST", "/ingest", {})

        self.assertEqual(status, 400)
        self.assertEqual(payload["error"], "missing_required_string:text")

    def test_api_route_endpoint_returns_fact_route(self) -> None:
        status, payload = self.request(
            "POST",
            "/route",
            {"query": "结合我的偏好和今天价格推荐方案"},
        )

        self.assertEqual(status, 200)
        self.assertEqual(payload["route"], "mixed")
        self.assertGreaterEqual(len(payload["reasons"]), 2)

    def test_api_token_protects_non_health_endpoints(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.server_close()
        self.server = build_api_server(
            "127.0.0.1",
            0,
            db_path=Path(self.temp_dir.name) / "protected.db",
            api_token="secret-token",
        )
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

        status, payload = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])

        status, payload = self.request("GET", "/memories")
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"], "unauthorized")

        status, payload = self.request(
            "GET",
            "/memories",
            headers={"Authorization": "Bearer wrong-token"},
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"], "unauthorized")

        status, payload = self.request(
            "GET",
            "/memories",
            headers={"Authorization": "Bearer secret-token"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["memories"], [])


if __name__ == "__main__":
    unittest.main()
