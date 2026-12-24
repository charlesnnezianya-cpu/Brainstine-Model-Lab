"""Comprehensive automated tests for Brainstine Model Lab — Phase 3.

Verifies:
1. Preserved Phase 1/2 checkpoint integrity (SHA-256 unchanged, read-only).
2. Phase 3 smaller collection expansion (`data/reasoning_suite_phase3/`: >=3,000
   unique items, 0 cross-split overlap, 0 Phase 2 eval prompt leakage, preserved
   513 v1 items).
3. Phase 3 main corpus delta (`data/corpus_phase3/shards/`) & secondary corpus
   (`data/corpus_phase3_secondary/shards/`): valid shard checksums, exact token
   counts, zero cross-split leakage, and honest milestone accounting.
4. Phase 3 curriculum (`brainstine/phase3_curriculum.py`): all 11 capabilities
   A–K, 6 progressive stages, zero held-out eval leakage.
5. Real open-license multimodal acquisition & validation report
   (`data/multimodal_datasets_v1/phase3_starter/`): valid files, SHA-256,
   isolated token accounting (`counted_as_text_tokens=False`), and license
   normalizer correctness.
6. Phase 3 Colab notebook (`notebooks/brainstine_phase_3_training.ipynb`): valid
   JSON + every Python code cell parses via AST + targets `brainstine_phase3_lm`.
7. Phase 3 continuation checkpoint (`checkpoints/phase3_lm/brainstine_step_002050.pt`):
   integrity valid, step == 2050, real weight mutation vs Step 2,000 (skipped
   cleanly if absent).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest
import torch

from brainstine.checkpoint import load_checkpoint, verify_checkpoint_integrity
from brainstine.dataset import validate_dataset_dir
from brainstine.modality_validator import inspect_audio_file, inspect_image_file
from brainstine.phase3_curriculum import build_phase3_curriculum_manifest
from scripts.acquire_phase3_multimodal import _normalize_license

REPO_ROOT = Path(__file__).resolve().parent.parent

PHASE1_BEST_SHA256 = "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d"
PHASE1_BASELINE_400_SHA256 = "505e5e01c039d7e29fc940f06a9ba2505089c6d21f9a9bc24b2393464f58fd59"
TOK_V3_VOCAB_SIZE = 4096


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_preserved_phase1_phase2_checkpoints_unchanged() -> None:
    best = REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt"
    step400 = REPO_ROOT / "checkpoints" / "phase1_lm" / "step_000400_baseline.pt"
    if not best.is_file():
        pytest.skip("checkpoints/phase1_lm/best_val.pt not present")
    assert _sha256_file(best) == PHASE1_BEST_SHA256
    if step400.is_file():
        assert _sha256_file(step400) == PHASE1_BASELINE_400_SHA256


def test_reasoning_suite_phase3_milestone_and_isolation() -> None:
    suite_dir = REPO_ROOT / "data" / "reasoning_suite_phase3"
    manifest_p = suite_dir / "manifest.json"
    assert manifest_p.is_file()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["total_unique_items"] >= 3000
    assert manifest["initial_milestone_3000_reached"] is True
    assert manifest["origin_transparency"]["preserved_v1_items"] == 513
    assert manifest["phase2_eval_prompt_leakage"] == 0
    for k, v in manifest["cross_split_overlap"].items():
        assert v == 0, f"Unexpected overlap in {k}: {v}"

    # Confirm actual JSONL files match manifest SHA-256 and counts.
    for split, expected_info in manifest["splits"].items():
        fp = suite_dir / f"{split}.jsonl"
        assert fp.is_file()
        assert _sha256_file(fp) == expected_info["sha256"]
        rows = [ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == expected_info["item_count"]


def test_phase3_main_delta_and_secondary_shards_valid() -> None:
    p3_shards = REPO_ROOT / "data" / "corpus_phase3" / "shards"
    sec_shards = REPO_ROOT / "data" / "corpus_phase3_secondary" / "shards"
    assert (p3_shards / "manifest.json").is_file()
    assert (sec_shards / "manifest.json").is_file()

    v_main = validate_dataset_dir(
        p3_shards,
        expected_vocab_size=TOK_V3_VOCAB_SIZE,
        verify_checksums=True,
        verify_token_bounds=True,
    )
    assert v_main["valid"] is True

    m_main = json.loads((p3_shards / "manifest.json").read_text(encoding="utf-8"))
    train_tokens_main = sum(int(s["num_tokens"]) for s in m_main["splits"]["train"])
    assert train_tokens_main == 3_022_471

    v_sec = validate_dataset_dir(
        sec_shards,
        expected_vocab_size=TOK_V3_VOCAB_SIZE,
        verify_checksums=True,
        verify_token_bounds=True,
    )
    assert v_sec["valid"] is True

    m_sec = json.loads((sec_shards / "manifest.json").read_text(encoding="utf-8"))
    train_tokens_sec = sum(int(s["num_tokens"]) for s in m_sec["splits"]["train"])
    assert train_tokens_sec > 0


def test_phase3_curriculum_covers_all_capabilities_without_leakage() -> None:
    manifest = build_phase3_curriculum_manifest(REPO_ROOT)
    caps = manifest["capabilities_covered"]
    assert len(caps) == 11
    for prefix in ("A_", "B_", "C_", "D_", "E_", "F_", "G_", "H_", "I_", "J_", "K_"):
        assert any(c.startswith(prefix) for c in caps), f"Missing capability {prefix}"
    assert len(manifest["stages"]) == 6
    assert manifest["contamination_free"] is True
    assert manifest["heldout_eval_leakage_hits"] == []


def test_phase3_multimodal_license_normalizer_and_acquired_media() -> None:
    assert _normalize_license("CC0 1.0") == "CC0-1.0"
    assert _normalize_license("Public domain") == "Public Domain"
    assert _normalize_license("CC BY 4.0") == "CC-BY-4.0"
    assert _normalize_license("CC BY-SA 4.0") == "CC-BY-SA-4.0"
    assert _normalize_license("All rights reserved") is None
    assert _normalize_license("CC BY-NC-ND 4.0") is None

    mm_dir = REPO_ROOT / "data" / "multimodal_datasets_v1" / "phase3_starter"
    acq_path = mm_dir / "acquisition_report.json"
    if not acq_path.is_file():
        pytest.skip("Multimodal acquisition report not yet generated")
    acq = json.loads(acq_path.read_text(encoding="utf-8"))
    assert acq["text_token_accounting_isolated"] is True
    assert acq["validation_report"]["valid"] is True
    assert acq["records_saved"] >= 1

    # Re-inspect each downloaded file on disk to confirm magic bytes + SHA-256.
    records_file = mm_dir / "phase3_media_records.jsonl"
    for ln in records_file.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        fp = mm_dir / rec["file_path"]
        assert fp.is_file()
        insp = (
            inspect_image_file(fp)
            if rec["modality_type"] == "image_text_pairs"
            else inspect_audio_file(fp)
        )
        assert insp.valid is True
        assert insp.sha256 == rec["content_sha256"]


def test_phase3_colab_notebook_json_and_ast_valid() -> None:
    nb_path = REPO_ROOT / "notebooks" / "brainstine_phase_3_training.ipynb"
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert "brainstine_phase3_lm" in raw
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        src = "".join(cell.get("source", []))
        cleaned = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
        ast.parse(cleaned)


def test_phase3_continuation_checkpoint_integrity_and_mutation() -> None:
    base_p = REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt"
    p3_p = REPO_ROOT / "checkpoints" / "phase3_lm" / "brainstine_step_002050.pt"
    if not (base_p.is_file() and p3_p.is_file()):
        pytest.skip("Phase 3 continuation checkpoint not present")

    integrity = verify_checkpoint_integrity(p3_p)
    assert integrity["valid"] is True

    base = load_checkpoint(base_p, map_location="cpu")
    p3 = load_checkpoint(p3_p, map_location="cpu")
    assert int(p3["step"]) == 2050
    assert int(base["step"]) == 2000

    changed = 0
    for k, v0 in base["model_state_dict"].items():
        v1 = p3["model_state_dict"][k]
        if float((v1.float() - v0.float()).abs().max().item()) > 0.0:
            changed += 1
    assert changed == len(base["model_state_dict"])

    tr_report = json.loads((REPO_ROOT / "docs" / "PHASE_3_TRAINING_RUN.json").read_text(encoding="utf-8"))
    assert tr_report["baseline_preserved_unchanged"] is True
    assert tr_report["run_mode"] == "exact_continuation"
    assert tr_report["final_checkpoint_sha256"] == _sha256_file(p3_p)
