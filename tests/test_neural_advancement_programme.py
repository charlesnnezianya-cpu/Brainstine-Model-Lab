"""Pure-Python unit tests for the Brainstine Neural Intelligence Advancement Programme."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.advancement_pipeline import (
    MODALITY_BENCHMARK_SPECS,
    STAGE_ORDER,
    build_honest_capability_matrix,
    compute_exact_v1_param_totals,
    compute_packing_efficiency_py,
    compute_retrieval_metrics_py,
    evaluate_stage_gates,
)
from brainstine.reasoning_suite import (
    REASONING_DOMAINS,
    ReasoningItem,
    evaluate_reasoning_predictions,
    generate_reasoning_suite,
    grade_reasoning_response,
    save_reasoning_suite,
)


def _function_names(rel_path: str) -> set[str]:
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
    return names


def _imports_symbol(rel_path: str, symbol: str) -> bool:
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if any(alias.name == symbol for alias in node.names):
                return True
    return False


class TestReasoningSuiteAndGrader(unittest.TestCase):
    def test_all_13_domains_disjoint_zero_leakage(self) -> None:
        self.assertEqual(len(REASONING_DOMAINS), 13)
        suite = generate_reasoning_suite(per_domain_counts={"train": 6, "val": 3, "test_ood": 3}, seed=42)
        self.assertEqual(suite["domain_count"], 13)
        self.assertEqual(sum(suite["cross_split_overlap"].values()), 0)
        for split, expected_n in (("train", 78), ("val", 39), ("test_ood", 39)):
            self.assertEqual(len(suite["splits"][split]), expected_n)

    def test_strict_grader_rejects_empty_and_accepts_oracle(self) -> None:
        suite = generate_reasoning_suite(per_domain_counts={"train": 2, "val": 2, "test_ood": 2}, seed=99)
        ood = suite["splits"]["test_ood"]
        empty_res = evaluate_reasoning_predictions(ood, {})
        self.assertEqual(empty_res["overall_accuracy"], 0.0)
        oracle_preds = {item.item_id: item.final_answer for item in ood}
        oracle_res = evaluate_reasoning_predictions(ood, oracle_preds)
        self.assertEqual(oracle_res["overall_accuracy"], 1.0)

    def test_json_grader_rejects_invalid_json_and_wrong_keys(self) -> None:
        item = ReasoningItem(
            item_id="t1",
            domain="instruction_execution",
            split="test_ood",
            difficulty="ood_hard",
            prompt="Return JSON.",
            solution_steps="format json",
            final_answer='{"a": 1, "b": 2}',
            grader_type="json_keys",
            grader_spec={"expected": {"a": 1, "b": 2}},
            prompt_sha256="abc",
        )
        self.assertFalse(grade_reasoning_response(item, "a=1, b=2")["correct"])
        self.assertFalse(grade_reasoning_response(item, '{"a": 1}')["correct"])
        self.assertTrue(grade_reasoning_response(item, '{"b": 2, "a": 1}')["correct"])

    def test_save_reasoning_suite_writes_sha256_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            man = save_reasoning_suite(tmp, per_domain_counts={"train": 2, "val": 1, "test_ood": 1}, seed=7)
            self.assertEqual(sum(man["cross_split_overlap"].values()), 0)
            self.assertTrue((Path(tmp) / "manifest.json").exists())
            self.assertEqual(man["splits"]["train"]["item_count"], 26)
            self.assertEqual(len(man["splits"]["test_ood"]["sha256"]), 64)


class TestAdvancementPipelineAndGates(unittest.TestCase):
    def test_stage_gates_block_without_evidence(self) -> None:
        gates = evaluate_stage_gates(
            artifacts={
                "corpus_shards_ready": True,
                "tokenizer_verified": True,
                "reasoning_suite_verified": True,
                "lm_checkpoint_present": False,
            },
            metrics_by_stage={},
        )
        self.assertEqual(tuple(gates["stage_order"]), STAGE_ORDER)
        self.assertEqual(gates["passed_count"], 0)
        self.assertEqual(gates["blocked_count"], 8)
        for sid in STAGE_ORDER:
            self.assertEqual(gates["stages"][sid]["status"], "blocked")

    def test_stage_gates_pass_only_when_artifacts_and_thresholds_met(self) -> None:
        gates = evaluate_stage_gates(
            artifacts={
                "corpus_shards_ready": True,
                "tokenizer_verified": True,
                "reasoning_suite_verified": True,
                "kb_integrity_verified": True,
            },
            metrics_by_stage={"A": {"cross_split_leakage": 0.0, "min_unique_train_tokens": 12_755_301.0}},
        )
        self.assertEqual(gates["stages"]["A"]["status"], "passed")
        self.assertEqual(gates["stages"]["B"]["status"], "blocked")

    def test_packing_efficiency_beats_naive_padding(self) -> None:
        stats = compute_packing_efficiency_py([40, 55, 120, 80, 35, 95, 60, 75], seq_len=256, eos_overhead=1)
        self.assertGreater(stats["packing_efficiency"], stats["naive_efficiency"])
        self.assertLess(stats["packed_chunks"], stats["naive_chunks"])

    def test_retrieval_metrics_perfect_vs_inverted(self) -> None:
        a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        perfect = compute_retrieval_metrics_py(a, a)
        self.assertEqual(perfect["mean_recall_at_1"], 1.0)
        self.assertEqual(perfect["mean_mrr"], 1.0)
        shifted = [a[1], a[2], a[0]]
        wrong = compute_retrieval_metrics_py(a, shifted)
        self.assertEqual(wrong["mean_recall_at_1"], 0.0)
        self.assertLess(wrong["mean_mrr"], 1.0)

    def test_honest_capability_matrix_never_claims_untrained_neural_ready(self) -> None:
        matrix = build_honest_capability_matrix(
            kb_docs=510,
            reasoning_suite_counts={"train": 305, "val": 104, "test_ood": 104},
            checkpoints_present=False,
            trained_modalities={},
        )
        self.assertFalse(matrix["external_ai_apis_used"])
        self.assertEqual(matrix["neural_trained_count"], 0)
        self.assertEqual(matrix["total_modalities"], 7)
        by_mod = {m["modality"]: m for m in matrix["modalities"]}
        self.assertEqual(by_mod["language"]["mode"], "retrieval_grounded")
        self.assertFalse(by_mod["vision"]["neural_trained"])
        self.assertEqual(by_mod["video"]["status"], "untrained_unavailable")
        self.assertEqual(len(MODALITY_BENCHMARK_SPECS), 7)

    def test_exact_v1_8model_param_preservation(self) -> None:
        reg = json.loads((ROOT / "docs" / "FRONTIER_MULTIMODAL_REGISTRY.json").read_text(encoding="utf-8"))
        calc = compute_exact_v1_param_totals()
        for mid, info in reg["models"].items():
            self.assertEqual(calc[mid], int(info["total_params"]), f"Param mismatch for {mid}")
        self.assertEqual(sum(calc.values()), int(reg["total_unique_parameters_across_8_models"]))


class TestCheckpointRegistryAndPromotion(unittest.TestCase):
    def test_integrity_detects_tampering_and_promotion_blocks_regression(self) -> None:
        from brainstine.checkpoint_registry import (
            build_checkpoint_record,
            evaluate_promotion_gate,
            save_registry,
            verify_checkpoint_integrity,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ckpt_base = tdir / "base.bin"
            ckpt_cand = tdir / "cand.bin"
            man = tdir / "dataset_manifest.json"
            ckpt_base.write_bytes(b"baseline-weights-v1")
            ckpt_cand.write_bytes(b"candidate-weights-v2")
            man.write_text('{"split_overlap": 0}\n', encoding="utf-8")

            base = build_checkpoint_record(
                checkpoint_id="ckpt_base",
                model_id="dense_70b",
                model_version="v1.0",
                architecture_version="brainstine_dense_70b_v1",
                modality="language",
                checkpoint_file=ckpt_base,
                training_step=100,
                unique_tokens_or_samples=10000,
                tokenizer_or_encoder_version="tokenizer_v3",
                dataset_manifest_file=man,
                training_config={"lr": 3e-4},
                validation_metrics={"val_loss": 3.5, "ood_acc": 0.40},
                cross_split_leakage=0,
                loading_test_passed=True,
                track="production",
            )
            good_cand = build_checkpoint_record(
                checkpoint_id="ckpt_cand_good",
                model_id="dense_70b",
                model_version="v1.1",
                architecture_version="brainstine_dense_70b_v1",
                modality="language",
                checkpoint_file=ckpt_cand,
                training_step=200,
                unique_tokens_or_samples=20000,
                tokenizer_or_encoder_version="tokenizer_v3",
                dataset_manifest_file=man,
                training_config={"lr": 2e-4},
                validation_metrics={"val_loss": 3.1, "ood_acc": 0.55},
                cross_split_leakage=0,
                loading_test_passed=True,
                track="experimental",
            )
            reg_cand = build_checkpoint_record(
                checkpoint_id="ckpt_cand_reg",
                model_id="dense_70b",
                model_version="v1.2",
                architecture_version="brainstine_dense_70b_v1",
                modality="language",
                checkpoint_file=ckpt_cand,
                training_step=250,
                unique_tokens_or_samples=20000,
                tokenizer_or_encoder_version="tokenizer_v3",
                dataset_manifest_file=man,
                training_config={"lr": 2e-4},
                validation_metrics={"val_loss": 3.0, "ood_acc": 0.35},  # regressed ood_acc!
                cross_split_leakage=0,
                loading_test_passed=True,
                track="experimental",
            )

            self.assertTrue(verify_checkpoint_integrity(good_cand)["valid"])
            res_ok = evaluate_promotion_gate(
                good_cand, base, metric_directions={"val_loss": "lower", "ood_acc": "higher"},
                min_primary_improvement=("val_loss", 0.1),
            )
            self.assertTrue(res_ok["promote"])

            res_reg = evaluate_promotion_gate(
                reg_cand, base, metric_directions={"val_loss": "lower", "ood_acc": "higher"},
                min_primary_improvement=("val_loss", 0.1),
            )
            self.assertFalse(res_reg["promote"])
            self.assertTrue(any("regression:ood_acc" in r for r in res_reg["blocking_reasons"]))

            reg_payload = save_registry(tdir / "registry.json", {base.checkpoint_id: base, good_cand.checkpoint_id: good_cand})
            self.assertEqual(reg_payload["production_count"], 1)
            self.assertEqual(reg_payload["experimental_count"], 1)

            # Tamper with checkpoint bytes — integrity verification must catch it!
            ckpt_cand.write_bytes(b"TAMPERED-weights-v2")
            tamper = verify_checkpoint_integrity(good_cand)
            self.assertFalse(tamper["valid"])
            self.assertTrue(any("sha256_mismatch" in e for e in tamper["errors"]))


class TestUpgradedTorchModuleContracts(unittest.TestCase):
    def test_multimodal_core_tuple_import_and_new_methods(self) -> None:
        path = "brainstine/frontier_multimodal_core.py"
        self.assertTrue(_imports_symbol(path, "Tuple"), "Tuple must be imported in frontier_multimodal_core.py")
        fns = _function_names(path)
        for name in ("multi_modal_contrastive_loss", "compute_cross_modal_retrieval_metrics", "fuse"):
            self.assertIn(name, fns)

    def test_multimodal_train_has_video_understanding_and_safe_backward(self) -> None:
        fns = _function_names("brainstine/frontier_multimodal_train.py")
        for name in (
            "_safe_backward_step",
            "train_step_video_understanding",
            "train_step_audio_encoder",
            "train_step_multimodal_alignment",
        ):
            self.assertIn(name, fns)

    def test_lm_and_train_upgrade_contracts(self) -> None:
        lm_fns = _function_names("brainstine/frontier_lm.py")
        self.assertIn("build_doc_causal_mask", lm_fns)
        tree_src = (ROOT / "brainstine/frontier_train.py").read_text(encoding="utf-8")
        for name in ("build_adamw_param_groups", "ModelEMA", "pack_doc_sequences", "sort_windows_by_curriculum"):
            self.assertIn(name, tree_src)

    def test_vision_audio_video_upgrade_contracts(self) -> None:
        self.assertIn("image_dit_adaln_v2", _function_names("brainstine/frontier_vision.py"))
        self.assertIn("compute_ctc_loss", _function_names("brainstine/frontier_audio.py"))
        self.assertIn("generate_mel_and_codec", _function_names("brainstine/frontier_audio.py"))
        self.assertIn("temporal_order_contrastive_loss", _function_names("brainstine/frontier_video.py"))
        self.assertIn("sample_video", _function_names("brainstine/frontier_video.py"))


if __name__ == "__main__":
    unittest.main()
