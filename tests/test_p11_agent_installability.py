from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AgentInstallabilityTest(unittest.TestCase):
    def test_agent_manifest_is_valid_and_points_to_install_docs(self) -> None:
        manifest = json.loads((ROOT / "AGENT_MANIFEST.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["package"]["name"], "tam-memory")
        self.assertTrue(manifest["package"]["installable"])
        self.assertIn("AGENT_INSTALL.md", manifest["read_first"])
        self.assertIn("python scripts/agent_healthcheck.py", manifest["verify"]["quick"])

    def test_agent_healthcheck_script_passes_from_repo_checkout(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/agent_healthcheck.py"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["ok"])
        self.assertIn(payload["import_mode"], {"installed", "local-src", "importable"})
        self.assertEqual(payload["draft_guard_action"], "block")


if __name__ == "__main__":
    unittest.main()
