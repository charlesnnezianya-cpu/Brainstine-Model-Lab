"""Automated regression & verification tests for Brainstine Model Lab Phase 5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from brainstine.checkpoint import load_checkpoint, verify_checkpoint_integrity
from brainstine.config import BrainstineConfig
from brainstine.dataset import validate_dataset_dir
from brainstine.engine import check_split_leakage
from brainstine.model import BrainstineLM
from brainstine.phase5_curriculum import (
    CAPABILITY_PRIORITIES,
    PHASE5_CURRICULUM_STAGES,
    PHASE5_UNSEEN_EVAL_CASES,
    audit_phase5_curriculum,
    diagnose_mcq_scoring,
)
from brainstine.tokenizer import BrainstineTokenizer
from scripts.ai_studio_training_assistant import validate_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase5_preserves_phase1_to_4_checkpoints_and_validates_phase5() -> None:
    # Historical Phase 1, 3, and 4 checkpoints must stay byte-for-byte untouched.
    assert _sha256(REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt") == "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d"
    assert _sha256(REPO_ROOT / "checkpoints" / "phase3_lm" / "brainstine_step_002050.pt") == "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4"
    assert _sha256(REPO_ROOT / "checkpoints" / "phase4_lm" / "brainstine_step_002200.pt") == "364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666"
    assert _sha256(REPO_ROOT / "checkpoints" / "phase4_lm" / "best_val_phase4.pt") == "364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666"

    p2350 = REPO_ROOT / "checkpoints" / "phase5_lm" / "brainstine_step_002350.pt"
    pbest = REPO_ROOT / "checkpoints" / "phase5_lm" / "best_val_phase5.pt"
    assert p2350.is_file() and pbest.is_file()
    assert verify_checkpoint_integrity(p2350)["valid"] is True
    assert verify_checkpoint_integrity(pbest)["valid"] is True

    run = json.loads((REPO_ROOT / "docs" / "PHASE_5_TRAINING_RUN.json").read_text(encoding="utf-8"))
    assert run["start_step"] == 2200
    assert run["final_step"] == 2350
    assert run["completed_optimizer_steps_this_run"] == 150
    assert run["changed_tensors_vs_2200"] == run["total_tensors"]
    assert run["actual_hardware"]["device"] in ("cpu", "cuda")
    if not run["actual_hardware"]["cuda_available"]:
        assert run["actual_hardware"]["honest_label"] == "CPU_ONLY_TRAINING_NO_GPU_IN_CONTAINER"
    assert _sha256(p2350) == run["final_checkpoint_sha256"]
    assert _sha256(pbest) == run["best_val_sha256"]
    assert (p2350.with_name(p2350.name + ".sha256")).read_text(encoding="utf-8").strip().split()[0] == run["final_checkpoint_sha256"]
    assert (pbest.with_name(pbest.name + ".sha256")).read_text(encoding="utf-8").strip().split()[0] == run["best_val_sha256"]


def test_phase5_corpus_and_reasoning_expansion_valid_and_uninflated() -> None:
    p5_main = json.loads((REPO_ROOT / "data" / "corpus_phase5" / "expansion_manifest.json").read_text(encoding="utf-8"))
    assert p5_main["shards_valid"] is True
    assert p5_main["leakage_detected"] is False
    assert p5_main["verified_train_tokens"] >= 1_900_000
    assert p5_main["prior_combined_main_train_tokens"] == 12_557_352
    assert p5_main["new_combined_main_train_tokens"] == 12_557_352 + p5_main["verified_train_tokens"]
    assert p5_main["target_100m_reached"] is False  # Honest reporting

    chk_main = validate_dataset_dir(REPO_ROOT / "data" / "corpus_phase5" / "shards", expected_vocab_size=4096, verify_checksums=True, verify_token_bounds=True)
    assert chk_main["valid"] is True

    rs = json.loads((REPO_ROOT / "data" / "reasoning_suite_phase5" / "manifest.json").read_text(encoding="utf-8"))
    assert rs["base_phase3_items"] == 3200
    assert rs["total_unique_items"] >= 4000
    assert rs["stretch_milestone_4000_reached"] is True
    assert rs["cross_split_overlap"] == {"train_vs_val": 0, "train_vs_test_ood": 0, "val_vs_test_ood": 0}
    assert rs["phase2_eval_prompt_leakage"] == 0


def test_phase5_curriculum_unseen_evals_and_mcq_diagnostics() -> None:
    audit = audit_phase5_curriculum(REPO_ROOT)
    assert audit["contamination_free"] is True
    assert audit["capability_count"] == 11
    assert len(PHASE5_CURRICULUM_STAGES) == 6

    unseen_domains = {c.domain for c in PHASE5_UNSEEN_EVAL_CASES}
    assert unseen_domains == set(CAPABILITY_PRIORITIES)

    curr_dir = REPO_ROOT / "data" / "corpus_phase5_curriculum" / "shards"
    assert validate_dataset_dir(curr_dir, expected_vocab_size=4096, verify_checksums=True, verify_token_bounds=True)["valid"] is True
    assert check_split_leakage(curr_dir, ngram_size=16, fail_on_doc_overlap=True)["leakage_detected"] is False

    ev = json.loads((REPO_ROOT / "docs" / "PHASE_5_INTELLIGENCE_EVAL_RESULTS.json").read_text(encoding="utf-8"))
    c2200 = ev["checkpoints"]["step_2200_phase4"]
    c2350 = ev["checkpoints"]["step_2350_phase5"]
    assert c2350["reasoning_phase5_test_ood"]["mean_answer_loss_nats"] < c2200["reasoning_phase5_test_ood"]["mean_answer_loss_nats"]
    assert c2350["phase5_main_val_isolated"]["loss"] < c2200["phase5_main_val_isolated"]["loss"]
    assert c2350["mcq_diagnosis_phase2"]["mean_nll_accuracy"] >= c2200["mcq_diagnosis_phase2"]["mean_nll_accuracy"]

    tok = BrainstineTokenizer.load(REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json")
    ck = load_checkpoint(REPO_ROOT / "checkpoints" / "phase5_lm" / "brainstine_step_002350.pt", map_location="cpu")
    m = BrainstineLM(BrainstineConfig.from_dict(ck["model_config"]))
    m.load_state_dict(ck["model_state_dict"])
    diag = diagnose_mcq_scoring(m, tok, PHASE5_UNSEEN_EVAL_CASES[:3], label="smoke")
    assert diag["cases_evaluated"] == 3
    assert {"mean_nll_accuracy", "sum_nll_accuracy", "pmi_nll_accuracy"} <= set(diag.keys())


def test_phase5_gpu_notebook_valid_gemini_free_and_hard_stops() -> None:
    nb_path = REPO_ROOT / "notebooks" / "brainstine_phase_5_gpu_training.ipynb"
    assert nb_path.is_file()
    chk = validate_notebook(nb_path)
    assert chk["valid"] is True
    assert chk["gemini_independent_runtime"] is True
    assert chk["syntax_errors"] == []
    assert chk["forbidden_llm_imports"] == []
    raw = nb_path.read_text(encoding="utf-8")
    assert "HARD STOP:" in raw
    assert "best_val_phase5.pt" in raw
    assert "diagnose_mcq_scoring" in raw


def test_phase5_multimodal_7_tracks_validated_and_isolated() -> None:
    p3_mm = REPO_ROOT / "data" / "multimodal_datasets_v1" / "phase3_starter" / "phase3_media_records.jsonl"
    assert p3_mm.is_file()
    rep = json.loads((REPO_ROOT / "docs" / "PHASE_5_MULTIMODAL_REPORT.json").read_text(encoding="utf-8"))
    assert len(rep["tracks"]) == 7
    assert rep["phase5_validation"]["valid"] is True
    assert rep["phase5_validation"]["text_token_accounting_isolated"] is True
    t7 = rep["tracks"][6]
    assert t7["text_token_accounting_isolated"] is True
    assert t7["text_lm_has_native_multimodal_weights"] is False
