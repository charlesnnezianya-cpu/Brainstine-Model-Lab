"""Automated tests for Brainstine Model Lab checkpoint recovery & AI Studio workflow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brainstine.dataset import validate_dataset_dir
from scripts.ai_studio_training_assistant import (
    KNOWN_VERIFIED_CHECKPOINTS,
    RECOVERY_NOTEBOOK_PATH,
    TRANSFER_MANIFEST_PATH,
    decide_recovery_action,
    sha256_file,
    validate_notebook,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_local_checkpoints_verified_and_sidecars_match() -> None:
    inv_path = REPO_ROOT / "docs" / "CHECKPOINT_INVENTORY_VERIFIED.json"
    assert inv_path.is_file()
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    assert inv["total_checkpoints_found"] == 10
    assert inv["readable_compatible_checkpoints"] == 10
    assert inv["highest_verified_step"] == 2050

    for row in inv["checkpoints"]:
        p = REPO_ROOT / row["path"]
        assert p.is_file(), f"Missing checkpoint: {p}"
        actual_sha = sha256_file(p)
        assert actual_sha == row["sha256"]
        assert p.stat().st_size == row["bytes"]
        assert row["weights_all_finite"] is True
        assert row["optimizer_all_finite"] is True
        assert row["tokenizer_sha256_matches_v3"] is True
        assert row["exact_continuation_compatible"] is True
        sidecar = p.with_name(p.name + ".sha256")
        assert sidecar.is_file(), f"Missing .sha256 sidecar for {p}"
        assert sidecar.read_text(encoding="utf-8").strip().split()[0] == actual_sha


def test_recovery_decision_selects_step_2050_exact_continuation() -> None:
    res_p3 = decide_recovery_action(
        [REPO_ROOT / "checkpoints" / "phase1_lm", REPO_ROOT / "checkpoints" / "phase3_lm"],
        repo_root=REPO_ROOT,
    )
    dec_p3 = res_p3["decision"]
    assert res_p3["gitignore_audit"]["blocks_checkpoints"] is True
    assert res_p3["gitignore_audit"]["blocks_shards"] is True
    assert dec_p3["recovery_mode"] == "exact_continuation"
    assert dec_p3["selected_step"] == 2050
    assert dec_p3["selected_sha256"] == KNOWN_VERIFIED_CHECKPOINTS["brainstine_step_002050.pt"]["sha256"]
    assert dec_p3["use_fresh_optimizer"] is False
    assert dec_p3["reset_scheduler_on_resume"] is True
    assert dec_p3["requires_explicit_fresh_init_flag"] is False

    res_all = decide_recovery_action([REPO_ROOT / "checkpoints"], repo_root=REPO_ROOT)
    assert res_all["decision"]["recovery_mode"] == "exact_continuation"
    assert res_all["decision"]["selected_step"] >= 2050


def test_recovery_refuses_silent_random_init_when_empty(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_drive"
    empty_dir.mkdir()
    res = decide_recovery_action([empty_dir], repo_root=REPO_ROOT)
    assert res["checkpoints_found"] == 0
    assert res["decision"]["recovery_mode"] == "no_checkpoint_found_stop"
    assert res["decision"]["selected_checkpoint"] is None
    assert res["decision"]["requires_explicit_fresh_init_flag"] is True


def test_corrupt_checkpoint_is_rejected_not_loaded(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt_step_9999.pt"
    bad.write_bytes(b"NOT_A_VALID_PYTORCH_CHECKPOINT_PAYLOAD")
    res = decide_recovery_action([tmp_path], repo_root=REPO_ROOT)
    assert res["checkpoints_found"] == 1
    assert res["compatible_count"] == 0
    assert res["checkpoints"][0]["integrity_valid"] is False
    assert res["decision"]["recovery_mode"] == "no_checkpoint_found_stop"


def test_recovery_transfer_manifest_hashes_match_disk() -> None:
    assert TRANSFER_MANIFEST_PATH.is_file()
    manifest = json.loads(TRANSFER_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest["entries"]) >= 8
    for entry in manifest["entries"]:
        assert entry["exists"] is True
        fp = REPO_ROOT / entry["relative_path"]
        assert fp.is_file()
        assert fp.stat().st_size == entry["bytes"]
        assert sha256_file(fp) == entry["sha256"]


def test_recovery_notebook_valid_gemini_free_and_safe_defaults() -> None:
    assert RECOVERY_NOTEBOOK_PATH.is_file()
    chk = validate_notebook(RECOVERY_NOTEBOOK_PATH)
    assert chk["valid"] is True
    assert chk["gemini_independent_runtime"] is True
    assert chk["syntax_errors"] == []
    assert chk["forbidden_llm_imports"] == []
    raw = RECOVERY_NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "ALLOW_FRESH_INIT = False" in raw
    assert "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4" in raw
    assert "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d" in raw


def test_secondary_ext_shards_valid() -> None:
    sec_ext_dir = REPO_ROOT / "data" / "corpus_phase3_secondary_ext"
    m_path = sec_ext_dir / "expansion_manifest.json"
    if not m_path.is_file():
        pytest.skip("Incremental secondary ext batch not present")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert manifest["prior_secondary_preserved_unchanged"] is True
    assert manifest["shards_valid"] is True
    assert manifest["verified_train_tokens"] > 0
    chk = validate_dataset_dir(
        sec_ext_dir / "shards",
        expected_vocab_size=4096,
        verify_checksums=True,
        verify_token_bounds=True,
    )
    assert chk["valid"] is True
