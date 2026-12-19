"""Phase 12 Billion-Token Pipeline, Checkpoint Audit, and Reconciliation Tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_billion_token_pipeline import (
    audit_corpus_discrepancy,
    audit_pilot_checkpoint,
    estimate_billion_token_storage,
)


class TestPhase12BillionTokenArchitecture(unittest.TestCase):
    def test_corpus_discrepancy_reconciled(self) -> None:
        disc = audit_corpus_discrepancy()
        self.assertTrue(disc["reconciled"])
        self.assertEqual(disc["phase_10_train_tokens"], 294382)
        self.assertEqual(disc["phase_11_train_tokens"], 294160)
        self.assertIn("seed=42", disc["explanation"])

    def test_pilot_checkpoint_audit(self) -> None:
        ckpt_path = ROOT / "data" / "corpus_phase11" / "pilot_test_ckpt" / "brainstine_step_000005.pt"
        audit = audit_pilot_checkpoint(ckpt_path)
        self.assertTrue(audit["exists"])
        self.assertFalse(audit["has_nan_or_inf"])
        self.assertTrue(audit["verified_loading"])
        self.assertEqual(audit["model_config"]["vocab_size"], 4096)
        self.assertEqual(audit["model_config"]["n_layers"], 6)

    def test_billion_token_storage_estimation(self) -> None:
        est = estimate_billion_token_storage()
        self.assertEqual(est["target_tokens"], 1_000_000_000)
        self.assertEqual(est["number_of_shards"], 1000)
        self.assertGreater(est["estimated_binary_shards_gib"], 1.0)
        self.assertIn("sharded streaming", est["colab_gpu_feasibility"])

    def test_phase12_audit_report_artifact_exists(self) -> None:
        report_path = ROOT / "data" / "corpus_phase12" / "phase12_audit_report.json"
        self.assertTrue(report_path.is_file())
        data = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("corpus_discrepancy_audit", data)
        self.assertIn("checkpoint_audit", data)
        self.assertIn("billion_token_storage_estimation", data)


if __name__ == "__main__":
    unittest.main()
