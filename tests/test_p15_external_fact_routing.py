from __future__ import annotations

from datetime import timedelta
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import ExternalEvidence, FactRoute, TamMemoryService
from tam_memory.cli import main as cli_main
from tam_memory.external import default_external_ttl
from tam_memory.models import utc_now


class ExternalFactRoutingTest(unittest.TestCase):
    def test_router_separates_memory_external_and_mixed_queries(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        self.assertEqual(
            service.route_fact_request("我这个 GEO Agent 的偏好是什么？").route,
            FactRoute.MEMORY_ONLY,
        )
        self.assertEqual(
            service.route_fact_request("今天美元汇率是多少？").route,
            FactRoute.EXTERNAL_REQUIRED,
        )
        self.assertEqual(
            service.route_fact_request("结合我的偏好和今天价格推荐方案").route,
            FactRoute.MIXED,
        )

    def test_external_evidence_cache_uses_ttl(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        evidence = ExternalEvidence(
            query="今天美元汇率是多少？",
            claim="1 USD = 7.2 CNY",
            source_url="https://example.com/rate",
            provider="test",
        )

        service.cache_external_evidence(evidence)
        cached = service.get_cached_external_evidence(evidence.query, provider="test")

        self.assertIsNotNone(cached)
        assert cached is not None
        self.assertEqual(cached.claim, evidence.claim)
        self.assertIsNotNone(cached.expires_at)

    def test_expired_external_evidence_is_not_returned(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)
        evidence = ExternalEvidence(
            query="最新新闻",
            claim="old",
            provider="test",
            retrieved_at=utc_now() - timedelta(days=2),
            expires_at=utc_now() - timedelta(days=1),
        )

        service.cache_external_evidence(evidence)

        self.assertIsNone(service.get_cached_external_evidence("最新新闻", provider="test"))

    def test_default_ttl_is_short_for_prices(self) -> None:
        self.assertLess(default_external_ttl("今天 BTC 价格"), timedelta(hours=2))

    def test_cli_route_outputs_decision(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = cli_main(["route", "今天 BTC 价格"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["route"], "external_required")


if __name__ == "__main__":
    unittest.main()
