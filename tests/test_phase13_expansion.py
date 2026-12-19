"""Phase 13 Domain Coverage, Licensing, and Pretraining Progress Tests."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
PHASE13_DIR = ROOT / "data" / "corpus_phase13"


class TestPhase13ExpansionAndLearning(unittest.TestCase):
    def test_domain_coverage_report_exists_and_valid(self) -> None:
        report_path = PHASE13_DIR / "domain_coverage_report.json"
        self.assertTrue(report_path.is_file())
        data = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertGreater(data["total_training_tokens"], 0)
        self.assertIn("domain_distribution", data)

        total_pct = sum(item["percentage"] for item in data["domain_distribution"].values())
        self.assertAlmostEqual(total_pct, 100.0, delta=1.0)

    def test_pretraining_progress_report_exists_and_completed(self) -> None:
        report_path = PHASE13_DIR / "pretraining_progress_report.json"
        self.assertTrue(report_path.is_file())
        data = json.loads(report_path.read_text(encoding="utf-8"))
        res = data.get("training_run_result", {})
        self.assertEqual(res.get("final_step"), 10)
        self.assertIsNotNone(res.get("latest_checkpoint"))
        self.assertTrue(Path(res["latest_checkpoint"]).is_file())


if __name__ == "__main__":
    unittest.main()
