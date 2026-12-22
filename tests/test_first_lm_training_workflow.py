"""Pure-Python contract tests for Brainstine's first LM Colab training workflow."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_first_lm_colab as first_lm  # noqa: E402


class TestFirstLMTrainingWorkflow(unittest.TestCase):
    def test_script_and_notebook_ast_valid(self) -> None:
        script_path = REPO_ROOT / "scripts" / "train_first_lm_colab.py"
        nb_path = REPO_ROOT / "notebooks" / "brainstine_first_lm_training_colab.ipynb"
        self.assertTrue(script_path.is_file())
        self.assertTrue(nb_path.is_file())

        ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIn("cells", nb)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for idx, cell in enumerate(code_cells, 1):
            src = "".join(cell.get("source", []))
            ast.parse(src, filename=f"{nb_path}:cell{idx}")

        nb_text = json.dumps(nb)
        self.assertIn("corpus_v2_20m", nb_text)
        self.assertIn("tokenizer_v3.json", nb_text)
        self.assertIn("scripts/train_first_lm_colab.py", nb_text)
        self.assertIn("/content/drive/MyDrive", nb_text)

    def test_profiles_and_honest_gpu_guard(self) -> None:
        self.assertEqual(
            first_lm.PROFILES["cpu_smoke"]["run_mode"],
            "CPU_SMOKE_TEST_NOT_GPU_TRAINING",
        )
        self.assertEqual(first_lm.PROFILES["cpu_smoke"]["evidence_grade"], "smoke_only")
        self.assertEqual(first_lm.PROFILES["t4_starter"]["evidence_grade"], "gpu_training_run")
        self.assertEqual(first_lm._select_profile("auto", False, True, 15.0), "t4_starter")
        self.assertEqual(first_lm._select_profile("auto", False, True, 24.0), "l4_starter")
        self.assertEqual(first_lm._select_profile("auto", False, True, 40.0), "a100_starter")
        self.assertEqual(first_lm._select_profile("auto", True, False, 0.0), "cpu_smoke")

        with self.assertRaises(RuntimeError):
            first_lm._select_profile("auto", False, False, 0.0)

    def test_real_corpus_preflight_and_three_way_leakage(self) -> None:
        info = first_lm._verify_corpus_and_tokenizer_pure_python(
            dataset_dir=REPO_ROOT / first_lm.EXPECTED_CORPUS_DIR,
            tokenizer_path=REPO_ROOT / first_lm.EXPECTED_TOKENIZER_PATH,
            strict_expected_counts=True,
        )
        self.assertEqual(info["tokenizer_vocab_size"], 4096)
        self.assertEqual(info["tokenizer_format_version"], 3)
        self.assertEqual(info["unique_train_tokens"], 12_755_301)
        self.assertEqual(info["held_out_val_tokens"], 579_526)
        self.assertEqual(info["held_out_test_tokens"], 846_448)
        self.assertEqual(
            info["validation_report"]["splits"]["train"]["num_shards"], 25
        )
        self.assertEqual(
            info["validation_report"]["splits"]["val"]["num_shards"], 2
        )
        self.assertEqual(
            info["validation_report"]["splits"]["test"]["num_shards"], 2
        )
        leakage = info["three_way_doc_leakage"]
        self.assertTrue(leakage["performed"])
        self.assertFalse(leakage["leakage_detected"])
        self.assertEqual(leakage["pairwise_overlaps"], {"train_val": 0, "train_test": 0, "val_test": 0})

    def test_engine_and_training_colab_safety_patches(self) -> None:
        training_src = (REPO_ROOT / "brainstine" / "training.py").read_text(encoding="utf-8")
        engine_src = (REPO_ROOT / "brainstine" / "engine.py").read_text(encoding="utf-8")
        ast.parse(training_src)
        ast.parse(engine_src)

        self.assertIn("scale_after >= scale_before", training_src)
        self.assertIn("if scheduler is not None and optimizer_stepped:", training_src)
        self.assertIn("brainstine_bpe_v3", engine_src)
        self.assertIn("consecutive_skipped_amp", engine_src)

    def test_model_config_matches_tokenizer_specials(self) -> None:
        cfg = first_lm._build_model_config("colab_starter", 4096, 0, 2, 3)
        self.assertEqual(cfg.vocab_size, 4096)
        self.assertEqual(cfg.pad_token_id, 0)
        self.assertEqual(cfg.bos_token_id, 2)
        self.assertEqual(cfg.eos_token_id, 3)
        self.assertEqual(cfg.context_length, 256)
        self.assertTrue(cfg.tie_weights)

    def test_markdown_report_renders_without_fabrication(self) -> None:
        sample_evidence = {
            "generated_at_utc": "2026-12-22T00:00:00+00:00",
            "run_mode": "DRY_RUN_PREFLIGHT_ONLY_NO_TRAINING",
            "evidence_grade": "preflight_only",
            "git_commit": None,
            "learning_verified": False,
            "hardware": {"device": "cpu", "gpu_name": None, "gpu_total_memory_gib": None},
            "corpus_verification": {
                "tokenizer_path": first_lm.EXPECTED_TOKENIZER_PATH,
                "tokenizer_format_version": 3,
                "tokenizer_vocab_size": 4096,
                "tokenizer_vocab_sha256": "abc",
                "manifest_sha256": "def",
                "unique_train_tokens": 12_755_301,
                "held_out_val_tokens": 579_526,
                "held_out_test_tokens": 846_448,
                "three_way_doc_leakage": {"leakage_detected": False},
            },
            "model": {"architecture": "BrainstineLM", "preset": "colab_starter", "num_parameters": 5_853_184},
            "training_summary": {"final_step": 0, "start_step": 0, "total_non_pad_tokens_seen": 0},
            "baseline_val_metrics": None,
            "best_val_metrics": None,
            "val_loss_delta": None,
            "final_test_metrics": None,
            "reload_verification": {},
            "post_training_samples": [],
        }
        md = first_lm._render_markdown_report(sample_evidence)
        self.assertIn("DRY_RUN_PREFLIGHT_ONLY_NO_TRAINING", md)
        self.assertIn("12,755,301", md)
        self.assertIn("5,853,184", md)
        self.assertIn("unavailable (no .git in environment)", md)

    def test_brainstine_script_imports_and_kwargs_match_real_modules(self) -> None:
        script_tree = ast.parse(
            (REPO_ROOT / "scripts" / "train_first_lm_colab.py").read_text(encoding="utf-8")
        )
        func_sigs = {}
        for mod_name in (
            "brainstine.checkpoint",
            "brainstine.config",
            "brainstine.dataset",
            "brainstine.engine",
            "brainstine.generation",
            "brainstine.model",
            "brainstine.tokenizer",
            "brainstine.training",
        ):
            mod_path = REPO_ROOT.joinpath(*mod_name.split(".")).with_suffix(".py")
            mt = ast.parse(mod_path.read_text(encoding="utf-8"))
            for node in mt.body:
                if isinstance(node, ast.FunctionDef):
                    args = node.args
                    func_sigs[node.name] = (
                        [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs],
                        args.kwarg is not None,
                    )
                elif isinstance(node, ast.ClassDef):
                    for cnode in node.body:
                        if isinstance(cnode, ast.FunctionDef) and cnode.name == "__init__":
                            args = cnode.args
                            func_sigs[node.name] = (
                                [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs if a.arg != "self"],
                                args.kwarg is not None,
                            )

        for node in ast.walk(script_tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("brainstine."):
                mod_path = REPO_ROOT.joinpath(*node.module.split(".")).with_suffix(".py")
                mt = ast.parse(mod_path.read_text(encoding="utf-8"))
                defined = set()
                for mnode in mt.body:
                    if isinstance(mnode, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        defined.add(mnode.name)
                    elif isinstance(mnode, ast.Assign):
                        for t in mnode.targets:
                            if isinstance(t, ast.Name):
                                defined.add(t.id)
                    elif isinstance(mnode, ast.ImportFrom):
                        for alias in mnode.names:
                            defined.add(alias.asname or alias.name)
                for alias in node.names:
                    self.assertIn(alias.name, defined, f"{node.module}.{alias.name} missing")

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in func_sigs:
                allowed, has_kw = func_sigs[node.func.id]
                if not has_kw:
                    for kw in node.keywords:
                        if kw.arg is not None:
                            self.assertIn(kw.arg, allowed, f"Bad kwarg {kw.arg} for {node.func.id}")


if __name__ == "__main__":
    unittest.main()
