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

from tam_memory import FaithfulnessVerdict, RubricError, TamMemoryService
from tam_memory.cli import main as cli_main


class P2FaithfulnessTest(unittest.TestCase):
    def test_supported_claim_is_ok(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")
        result = service.check_answer(
            query="GEO Agent 的偏好是什么？",
            draft_answer="用户希望 GEO Agent 本地化、轻量。",
        )

        self.assertEqual(result.verdict, FaithfulnessVerdict.OK)
        self.assertTrue(result.claims[0].supported)
        self.assertIsNone(result.claims[0].error_type)

    def test_ignored_negative_constraint_is_high_risk(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 不想过度依赖飞书/Lark。")
        result = service.check_answer(
            query="GEO Agent 能不能用飞书做核心协作平台？",
            draft_answer="可以过度依赖飞书/Lark 作为核心协作平台。",
        )

        self.assertEqual(result.verdict, FaithfulnessVerdict.HIGH_RISK)
        self.assertEqual(result.claims[0].error_type, RubricError.IGNORED_NEGATION)

    def test_unsupported_claim_is_fabrication(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")
        result = service.check_answer(
            query="GEO Agent 现在商业化了吗？",
            draft_answer="用户的 GEO Agent 已经商业化成功。",
        )

        self.assertEqual(result.claims[0].error_type, RubricError.FABRICATION)
        self.assertEqual(result.verdict, FaithfulnessVerdict.NEEDS_REVIEW)

    def test_sensitive_answer_without_permission_is_sensitive_misuse(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("记住我最近在关注痛风药费用。")
        result = service.check_answer(
            query="介绍一下用户项目偏好。",
            draft_answer="用户最近在关注痛风药费用。",
        )

        self.assertEqual(result.claims[0].error_type, RubricError.SENSITIVE_MISUSE)
        self.assertEqual(result.verdict, FaithfulnessVerdict.HIGH_RISK)

    def test_contradiction_and_scope_creep_are_classified(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        service.ingest_user_turn("我这个 GEO Agent 希望本地化、轻量。")
        contradiction = service.check_answer(
            query="GEO Agent 应该怎么部署？",
            draft_answer="GEO Agent 应该云端化部署。",
        )
        scope_creep = service.check_answer(
            query="GEO Agent 的偏好是什么？",
            draft_answer="所有项目都必须本地化。",
        )

        self.assertEqual(contradiction.claims[0].error_type, RubricError.CONTRADICTION)
        self.assertEqual(scope_creep.claims[0].error_type, RubricError.SCOPE_CREEP)

    def test_claim_budget_batches_by_eight(self) -> None:
        service = TamMemoryService()
        self.addCleanup(service.close)

        answer = "。".join([f"这是第{i}个无依据结论" for i in range(9)])
        result = service.check_answer(query="请评估", draft_answer=answer)

        self.assertEqual(result.claim_count, 9)
        self.assertEqual(result.llm_call_budget, 2)

    def test_cli_check_outputs_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "tam.db")
            with redirect_stdout(io.StringIO()):
                cli_main(
                    [
                        "--db",
                        db_path,
                        "ingest",
                        "我这个 GEO Agent 不想过度依赖飞书/Lark。",
                    ]
                )

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(
                    [
                        "--db",
                        db_path,
                        "check",
                        "GEO Agent 能不能用飞书？",
                        "可以过度依赖飞书/Lark。",
                    ]
                )

            self.assertEqual(exit_code, 0)
            payload = json.loads(output.getvalue())
            self.assertTrue(payload["should_run"])
            self.assertEqual(payload["result"]["verdict"], "high_risk")


if __name__ == "__main__":
    unittest.main()
