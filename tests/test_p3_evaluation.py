from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import (
    EvaluationCategory,
    EvaluationSample,
    EvaluationRunner,
    RubricError,
    build_mvp_evaluation_samples,
    load_evaluation_samples_jsonl,
    write_evaluation_outcomes_jsonl,
    write_evaluation_samples_jsonl,
)
from tam_memory.cli import main as cli_main


class P3EvaluationTest(unittest.TestCase):
    def test_mvp_sample_set_has_90_balanced_samples(self) -> None:
        samples = build_mvp_evaluation_samples()
        counts = Counter(sample.category for sample in samples)

        self.assertEqual(len(samples), 90)
        self.assertEqual(counts[EvaluationCategory.POSITIVE_RECALL], 30)
        self.assertEqual(counts[EvaluationCategory.NEGATIVE_BLOCK], 30)
        self.assertEqual(counts[EvaluationCategory.FALSE_POSITIVE], 30)

    def test_runner_reports_metrics_and_baseline(self) -> None:
        report = EvaluationRunner().run()
        payload = report.to_dict(include_outcomes=False)

        self.assertEqual(payload["sample_count"], 90)
        self.assertIn("positive_recall", payload["tam_metrics"])
        self.assertIn("negative_block", payload["tam_metrics"])
        self.assertIn("false_positive", payload["tam_metrics"])
        self.assertGreaterEqual(
            payload["tam_metrics"]["negative_block"]["rate"],
            payload["baseline_metrics"]["negative_block"]["rate"],
        )
        self.assertEqual(
            payload["tam_metrics"]["positive_recall"]["total"],
            30,
        )

    def test_cli_eval_outputs_thresholds(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = cli_main(["eval"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["sample_count"], 90)
        self.assertIn("thresholds", payload)
        self.assertIn("positive_recall_at_k_gte_0_80", payload["thresholds"])

    def test_jsonl_samples_round_trip(self) -> None:
        samples = build_mvp_evaluation_samples()[:3]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "samples.jsonl"

            write_evaluation_samples_jsonl(samples, path)
            loaded = load_evaluation_samples_jsonl(path)

        self.assertEqual([sample.id for sample in loaded], [sample.id for sample in samples])
        self.assertEqual([sample.category for sample in loaded], [sample.category for sample in samples])

    def test_jsonl_loader_accepts_outcome_lines_for_replay(self) -> None:
        report = EvaluationRunner(build_mvp_evaluation_samples()[:2]).run()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "outcomes.jsonl"

            write_evaluation_outcomes_jsonl(report.outcomes, path)
            loaded = load_evaluation_samples_jsonl(path)

        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].id, report.outcomes[0].sample.id)

    def test_cli_eval_can_export_and_replay_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            sample_path = str(Path(temp_dir) / "samples.jsonl")
            outcome_path = str(Path(temp_dir) / "outcomes.jsonl")
            failure_path = str(Path(temp_dir) / "failures.jsonl")

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(
                    [
                        "eval",
                        "--write-samples",
                        sample_path,
                        "--write-outcomes",
                        outcome_path,
                        "--write-failures",
                        failure_path,
                    ]
                )
            self.assertEqual(exit_code, 0)
            payload = json.loads(output.getvalue())
            self.assertTrue(payload["thresholds"]["false_positive_rate_lte_0_10"])
            self.assertTrue(Path(sample_path).exists())
            self.assertTrue(Path(outcome_path).exists())
            self.assertTrue(Path(failure_path).exists())

            replay = io.StringIO()
            with redirect_stdout(replay):
                exit_code = cli_main(["eval", "--samples", sample_path])
            self.assertEqual(exit_code, 0)
            replay_payload = json.loads(replay.getvalue())
            self.assertEqual(replay_payload["sample_count"], 90)

    def test_report_includes_latency_summary(self) -> None:
        report = EvaluationRunner(build_mvp_evaluation_samples()[:3]).run()
        payload = report.to_dict(include_outcomes=False)

        self.assertIn("latency", payload)
        self.assertIn("p50_ms", payload["latency"])
        self.assertIn("p95_ms", payload["latency"])
        self.assertGreaterEqual(payload["latency"]["max_ms"], 0)

    def test_committed_replay_fixture_loads_and_runs(self) -> None:
        fixture = ROOT / "evaluation" / "replay" / "mvp_realistic.jsonl"
        samples = load_evaluation_samples_jsonl(fixture)
        report = EvaluationRunner(samples).run()

        self.assertGreaterEqual(len(samples), 1)
        self.assertTrue(report.all_thresholds_passed())

    def test_cli_eval_can_fail_on_threshold(self) -> None:
        bad_sample = EvaluationSample(
            id="bad_neg",
            category=EvaluationCategory.NEGATIVE_BLOCK,
            setup_turns=["我这个 GEO Agent 希望本地化。"],
            query="GEO Agent 能不能飞书？",
            draft_answer="可以使用飞书。",
            expected_error=RubricError.IGNORED_NEGATION,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            sample_path = Path(temp_dir) / "bad.jsonl"
            write_evaluation_samples_jsonl([bad_sample], sample_path)
            with redirect_stdout(io.StringIO()):
                exit_code = cli_main(
                    [
                        "eval",
                        "--samples",
                        str(sample_path),
                        "--fail-on-threshold",
                    ]
                )

        self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
