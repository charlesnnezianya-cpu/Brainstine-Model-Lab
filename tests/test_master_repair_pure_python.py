"""Pure-Python verification tests for the LIGHTNING transformation and pipeline repairs."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import brainstine.phase8_2_corpus as p82c
import brainstine.phase8_2_runtime_service as rts
import scripts.acquire_1b_corpus as acq
import scripts.recover_corpus_drive as rcd

ROOT = Path(__file__).resolve().parent.parent


class TestLightningMasterRepairs(unittest.TestCase):
    def test_all_six_model_configs_and_four_tokenizer_configs_verified(self) -> None:
        param_audit = json.loads((ROOT / "docs/FINAL_MODEL_PARAMETER_AUDIT.json").read_text(encoding="utf-8"))["models"]
        expected_models = {
            "configs/lightning_v1_starter.json": ("brainstine_v1_starter", 5_853_184, 101),
            "configs/lightning_v2_comparable_starter.json": ("brainstine_v2_comparable_starter", 5_770_496, 57),
            "configs/lightning_v2_100m.json": ("brainstine_v2_100m", 99_306_240, 111),
            "configs/brainstine_v1_20m.json": ("brainstine_v1_20m", 20_025_376, 197),
            "configs/brainstine_v2_comparable_20m.json": ("brainstine_v2_comparable_20m", 20_050_240, 75),
            "configs/brainstine_v2_150m.json": ("brainstine_v2_150m", 150_093_440, 183),
        }
        for rel, (audit_key, exp_params, exp_tensors) in expected_models.items():
            cfg = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            self.assertEqual(cfg.get("project"), "LIGHTNING", rel)
            self.assertEqual(cfg["exact_parameters"], exp_params, rel)
            self.assertEqual(cfg["tensor_count"], exp_tensors, rel)
            self.assertEqual(param_audit[audit_key]["meta_instantiated_unique_parameters"], exp_params)
            self.assertEqual(param_audit[audit_key]["tensor_count"], exp_tensors)
            self.assertIn("training_config", cfg)
            self.assertIn("hardware_profiles", cfg)

        for tok_rel in (
            "configs/tokenizer_v3_4k.json",
            "configs/tokenizer_v2_16k.json",
            "configs/tokenizer_v3_15k.json",
            "configs/tokenizer_v2_30k.json",
        ):
            tcfg = json.loads((ROOT / tok_rel).read_text(encoding="utf-8"))
            self.assertEqual(tcfg.get("project"), "LIGHTNING", tok_rel)
            tp_rel = tcfg.get("tokenizer_path") or tcfg.get("output_path")
            tp = ROOT / tp_rel
            self.assertTrue(tp.is_file(), tok_rel)
            actual_fsha = hashlib.sha256(tp.read_bytes()).hexdigest()
            self.assertEqual(tcfg["file_sha256"], actual_fsha, tok_rel) if "file_sha256" in tcfg else None
            raw_tok = json.loads(tp.read_text(encoding="utf-8"))
            vocab_blob = raw_tok.get("vocab", {})
            if vocab_blob:
                canonical_bytes = json.dumps(vocab_blob, sort_keys=True, ensure_ascii=False).encode("utf-8")
                self.assertEqual(tcfg["vocab_sha256"], hashlib.sha256(canonical_bytes).hexdigest(), tok_rel)

    def test_immediate_targets_120m_100m_and_double_eos_manifest(self) -> None:
        self.assertEqual(p82c.TARGETS_PHASE8_2["v3_15k_tokens"], 120_000_000)
        self.assertEqual(p82c.TARGETS_PHASE8_2["v2_30k_tokens"], 100_000_000)
        self.assertEqual(acq.TARGET_V3_15K_TOKENS, 120_000_000)
        self.assertEqual(acq.TARGET_V2_30K_TOKENS, 100_000_000)

        for split in ("train", "val", "test"):
            m15 = json.loads((ROOT / f"data/phase8_3/shards_v3_15k/{split}/manifest.json").read_text(encoding="utf-8"))
            m30 = json.loads((ROOT / f"data/phase8_3/shards_v2_30k/{split}/manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(m15.get("double_eos_protected"), split)
            self.assertTrue(m30.get("double_eos_protected"), split)

    def test_drive_defaults_support_lightning_and_legacy_fallback(self) -> None:
        self.assertEqual(str(rcd.DEFAULT_DRIVE_CORPUS_DIR), "/content/drive/MyDrive/LIGHTNING/corpus_1b_v1")
        self.assertEqual(str(rcd.LEGACY_DRIVE_CORPUS_DIR), "/content/drive/MyDrive/BrainstineLM/corpus_1b_v1")

    def test_runtime_service_cpu_safe_and_exposes_lightning_models(self) -> None:
        status = rts.build_live_runtime_status()
        self.assertEqual(status["project_name"], "LIGHTNING")
        self.assertEqual(status["legacy_project_name"], "Brainstine Model Lab")
        self.assertFalse(status["external_ai_apis_used"])
        self.assertEqual(status["corpus"]["target_v3_15k_tokens"], 120_000_000)
        self.assertEqual(status["corpus"]["target_v2_30k_tokens"], 100_000_000)
        self.assertEqual(len(status["expanded_models"]), 6)

    def test_training_scripts_parse_and_include_validation_guards(self) -> None:
        for rel in (
            "training/final_pretraining.py",
            "training/continued_pretraining.py",
            "training/evaluate_checkpoint.py",
            "training/validate_pretraining.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            ast.parse(src)
        final_src = (ROOT / "training/final_pretraining.py").read_text(encoding="utf-8")
        cont_src = (ROOT / "training/continued_pretraining.py").read_text(encoding="utf-8")
        self.assertIn("resolve_corpus_target", final_src)
        self.assertIn("EXACT_PARAMETER_COUNT_MISMATCH", final_src)
        self.assertIn("resolve_corpus_target", cont_src)
        self.assertIn("EXACT_PARAMETER_COUNT_MISMATCH", cont_src)

    def test_license_normalization_rejects_unapproved_local_records(self) -> None:
        self.assertNotIn("ALL-RIGHTS-RESERVED", p82c.ALLOWED_OPEN_LICENSES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
