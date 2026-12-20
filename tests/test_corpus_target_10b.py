"""Unit and Integration Tests for Authoritative 10-Billion-Token Target & Milestones."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import brainstine
from brainstine import (
    AUTHORITATIVE_CORPUS_TARGET_TOKENS,
    OFFICIAL_CORPUS_MILESTONES,
    SourceRegister,
    compute_corpus_composition_report,
)
from brainstine.tokenizer import BrainstineTokenizer
from scripts.build_billion_token_pipeline import (
    BillionTokenPipelineConfig,
    CorpusPipelineConfig,
    estimate_billion_token_storage,
    estimate_corpus_storage,
)


class Test10BillionCorpusTarget(unittest.TestCase):
    def test_authoritative_target_and_milestones_values(self) -> None:
        """Verify the exact authoritative value and ordered milestone schedule."""
        self.assertEqual(AUTHORITATIVE_CORPUS_TARGET_TOKENS, 10_000_000_000)
        self.assertEqual(
            OFFICIAL_CORPUS_MILESTONES,
            (
                1_000_000,
                10_000_000,
                100_000_000,
                1_000_000_000,
                5_000_000_000,
                10_000_000_000,
            ),
        )
        self.assertEqual(len(OFFICIAL_CORPUS_MILESTONES), 6)
        self.assertEqual(OFFICIAL_CORPUS_MILESTONES[-1], AUTHORITATIVE_CORPUS_TARGET_TOKENS)

    def test_brainstine_package_exports(self) -> None:
        """Ensure constants are cleanly exported at the top-level package namespace."""
        self.assertTrue(hasattr(brainstine, "AUTHORITATIVE_CORPUS_TARGET_TOKENS"))
        self.assertTrue(hasattr(brainstine, "OFFICIAL_CORPUS_MILESTONES"))
        self.assertIn("AUTHORITATIVE_CORPUS_TARGET_TOKENS", brainstine.__all__)
        self.assertIn("OFFICIAL_CORPUS_MILESTONES", brainstine.__all__)

    def test_pipeline_config_reads_authoritative_target(self) -> None:
        """Verify pipeline configuration defaults to authoritative 10B target."""
        cfg = BillionTokenPipelineConfig()
        self.assertEqual(cfg.target_tokens, 10_000_000_000)
        self.assertEqual(cfg.milestones, OFFICIAL_CORPUS_MILESTONES)

        # Alias equivalence
        alias_cfg = CorpusPipelineConfig()
        self.assertEqual(alias_cfg.target_tokens, AUTHORITATIVE_CORPUS_TARGET_TOKENS)

        cfg_dict = cfg.to_dict()
        self.assertEqual(cfg_dict["target_tokens"], 10_000_000_000)
        self.assertEqual(len(cfg_dict["milestones"]), 6)

    def test_storage_estimation_scaling(self) -> None:
        """Verify mathematical accuracy of storage projections for 10B and 1B tokens."""
        est_10b = estimate_corpus_storage(10_000_000_000)
        self.assertEqual(est_10b["target_tokens"], 10_000_000_000)
        self.assertEqual(est_10b["number_of_shards"], 10_000)
        # 10B * 2 bytes / 1024^3 = 18.626 GiB
        self.assertAlmostEqual(est_10b["estimated_binary_shards_gib"], 18.63, places=2)
        # 10B * 5 chars / 1024^3 = 46.566 GiB
        self.assertAlmostEqual(est_10b["estimated_raw_text_gib"], 46.57, places=2)
        self.assertGreater(est_10b["estimated_total_project_storage_gib"], 80.0)

        # Legacy 1B estimator compatibility
        est_1b = estimate_billion_token_storage()
        self.assertEqual(est_1b["target_tokens"], 1_000_000_000)
        self.assertEqual(est_1b["number_of_shards"], 1000)
        self.assertAlmostEqual(est_1b["estimated_binary_shards_gib"], 1.86, places=2)

    def test_milestones_storage_breakdown(self) -> None:
        """Ensure all 6 milestones have coherent storage requirements."""
        for m in OFFICIAL_CORPUS_MILESTONES:
            est = estimate_corpus_storage(m)
            self.assertEqual(est["target_tokens"], m)
            self.assertGreaterEqual(est["number_of_shards"], 1)
            self.assertGreaterEqual(est["estimated_documents_needed"], 1)

    def test_composition_report_default_milestones(self) -> None:
        """Verify compute_corpus_composition_report populates all 6 official milestones."""
        tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
        tok = BrainstineTokenizer.load(tok_path)
        shards_dir = ROOT / "data" / "corpus_phase14" / "shards"

        report = compute_corpus_composition_report(
            dataset_dir=shards_dir,
            tokenizer=tok,
        )
        self.assertEqual(report["authoritative_target_tokens"], 10_000_000_000)
        self.assertEqual(len(report["milestones"]), 6)

        expected_milestone_keys = [
            f"milestone_{m:,}_tokens" for m in OFFICIAL_CORPUS_MILESTONES
        ]
        # Verify exact keys generated
        for key, m in zip(expected_milestone_keys, OFFICIAL_CORPUS_MILESTONES):
            self.assertIn(key, report["milestones"])
            m_info = report["milestones"][key]
            self.assertEqual(m_info["target_train_tokens"], m)
            self.assertEqual(m_info["actual_train_tokens"], 304032)
            self.assertFalse(m_info["reached"])
            self.assertEqual(m_info["shortfall"], m - 304032)

    def test_existing_datasets_and_manifests_preservation(self) -> None:
        """Verify existing datasets remain preserved and unchanged."""
        p11_manifest = ROOT / "data" / "corpus_phase11" / "shards" / "manifest.json"
        p14_manifest = ROOT / "data" / "corpus_phase14" / "shards" / "manifest.json"
        self.assertTrue(p11_manifest.is_file())
        self.assertTrue(p14_manifest.is_file())

        p11_data = json.loads(p11_manifest.read_text(encoding="utf-8"))
        p14_data = json.loads(p14_manifest.read_text(encoding="utf-8"))

        self.assertEqual(p11_data["total_train_tokens"], 294160)
        self.assertEqual(p14_data["total_train_tokens"], 304032)

        # Confirm validation tokens are tracked separately and not counted in training total
        self.assertEqual(p11_data["total_val_tokens"], 33085)
        self.assertEqual(p14_data["total_val_tokens"], 32775)

    def test_colab_notebook_consistency(self) -> None:
        """Verify Colab notebook reflects the 10-billion-token target and milestones."""
        nb_path = ROOT / "notebooks" / "brainstine_phase14_colab.ipynb"
        nb_content = nb_path.read_text(encoding="utf-8")
        self.assertIn("10-Billion-Token", nb_content)
        self.assertIn("10,000,000,000", nb_content)
        self.assertIn("1,000,000,000", nb_content)
        self.assertIn("checkpoint_interval", nb_content)


if __name__ == "__main__":
    unittest.main()
