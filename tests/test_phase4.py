"""Automated tests for Brainstine Model Lab — Phase 4 transfer, replay, training & evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from brainstine.checkpoint import verify_checkpoint_integrity
from brainstine.dataset import validate_dataset_dir
from scripts.ai_studio_training_assistant import validate_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase4_transfer_package_and_manifest_integrity() -> None:
    arch = REPO_ROOT / "artifacts" / "phase4_transfer" / "brainstine_phase4_transfer_bundle.tar.gz"
    sidecar = arch.with_name(arch.name + ".sha256")
    manifest_p = REPO_ROOT / "artifacts" / "phase4_transfer" / "transfer_package_manifest.json"
    assert arch.is_file() and sidecar.is_file() and manifest_p.is_file()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    actual = _sha256(arch)
    assert actual == manifest["archive_sha256"]
    assert sidecar.read_text(encoding="utf-8").strip().split()[0] == actual
    assert arch.stat().st_size == manifest["archive_bytes"]
    assert manifest["gitignored"] is True


def test_phase4_mixed_replay_dataset_valid_and_clean() -> None:
    mix_dir = REPO_ROOT / "data" / "corpus_phase4_mixed"
    chk = validate_dataset_dir(
        mix_dir / "shards",
        expected_vocab_size=4096,
        verify_checksums=True,
        verify_token_bounds=True,
    )
    assert chk["valid"] is True
    summary = json.loads((mix_dir / "mix_summary.json").read_text(encoding="utf-8"))
    assert summary["leakage_detected"] is False
    assert summary["composition"]["v3_replay_fraction"] >= 0.45


def test_phase4_gpu_notebook_valid_gemini_free_and_hard_stops() -> None:
    nb_path = REPO_ROOT / "notebooks" / "brainstine_phase_4_gpu_training.ipynb"
    assert nb_path.is_file()
    chk = validate_notebook(nb_path)
    assert chk["valid"] is True
    assert chk["gemini_independent_runtime"] is True
    assert chk["syntax_errors"] == []
    assert chk["forbidden_llm_imports"] == []
    raw = nb_path.read_text(encoding="utf-8")
    assert "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4" in raw
    assert "HARD STOP:" in raw
    assert "best_val_phase4.pt" in raw


def test_phase4_checkpoints_and_historical_preservation() -> None:
    p2000 = REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt"
    p2050 = REPO_ROOT / "checkpoints" / "phase3_lm" / "brainstine_step_002050.pt"
    p2200 = REPO_ROOT / "checkpoints" / "phase4_lm" / "brainstine_step_002200.pt"
    pbest = REPO_ROOT / "checkpoints" / "phase4_lm" / "best_val_phase4.pt"

    assert _sha256(p2000) == "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d"
    assert _sha256(p2050) == "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4"
    assert p2200.is_file() and pbest.is_file()
    assert verify_checkpoint_integrity(p2200)["valid"] is True
    assert verify_checkpoint_integrity(pbest)["valid"] is True

    run = json.loads((REPO_ROOT / "docs" / "PHASE_4_TRAINING_RUN.json").read_text(encoding="utf-8"))
    assert run["start_step"] == 2050
    assert run["final_step"] == 2200
    assert run["completed_optimizer_steps_this_run"] == 150
    assert run["changed_tensors_vs_2050"] == run["total_tensors"]
    assert run["final_checkpoint_sha256"] == _sha256(p2200)
    assert run["best_val_sha256"] == _sha256(pbest)
    assert (p2200.with_name(p2200.name + ".sha256")).read_text(encoding="utf-8").strip().split()[0] == run["final_checkpoint_sha256"]
    assert (pbest.with_name(pbest.name + ".sha256")).read_text(encoding="utf-8").strip().split()[0] == run["best_val_sha256"]

    # Confirm V3 val, V3 test, and Phase 3 delta val all improved from Step 2,000 -> Step 2,200.
    ev = json.loads((REPO_ROOT / "docs" / "PHASE_4_EVAL_RESULTS.json").read_text(encoding="utf-8"))
    c2000 = ev["checkpoints"]["step_2000_best_val"]
    c2200 = ev["checkpoints"]["step_2200_phase4"]
    assert c2200["v3_val_isolated"]["loss"] < c2000["v3_val_isolated"]["loss"]
    assert c2200["v3_test_isolated"]["loss"] < c2000["v3_test_isolated"]["loss"]
    assert c2200["phase3_delta_val"]["loss"] < c2000["phase3_delta_val"]["loss"]
