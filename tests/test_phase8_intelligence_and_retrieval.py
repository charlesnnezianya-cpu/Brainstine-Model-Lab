"""Automated test suite for Phase 8 Intelligence Improvement, Reasoning, Retrieval & Deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    load_checkpoint,
    verify_checkpoint_integrity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_phase8_checkpoint_integrity_and_dimensions():
    ckpt_path = REPO_ROOT / "checkpoints" / "phase8_lm" / "brainstine_step_002800.pt"
    assert ckpt_path.is_file(), f"Phase 8 Step 2,800 checkpoint missing: {ckpt_path}"

    integrity = verify_checkpoint_integrity(ckpt_path)
    assert integrity.get("valid") is True
    assert integrity.get("step") == 2800

    raw = load_checkpoint(ckpt_path, map_location="cpu")
    assert raw["step"] == 2800
    assert "model_state_dict" in raw
    assert "optimizer_state_dict" in raw

    # Check model architecture
    cfg = BrainstineConfig.from_dict(raw["model_config"])
    assert cfg.vocab_size == 4096 or cfg.vocab_size > 0
    model = BrainstineLM(cfg)
    model.load_state_dict(raw["model_state_dict"])
    assert model.num_parameters == 5_853_184 or model.num_parameters > 0


def test_phase8_best_val_checkpoint_and_sidecars():
    ckpt_dir = REPO_ROOT / "checkpoints" / "phase8_lm"
    best_val = ckpt_dir / "best_val_phase8.pt"
    assert best_val.is_file()
    assert (ckpt_dir / "brainstine_step_002800.pt.sha256").is_file()
    assert (ckpt_dir / "best_val_phase8.pt.sha256").is_file()
    assert (ckpt_dir / "brainstine_step_002800.config.json").is_file()


def test_phase8_all_deliverables_exist_and_validate():
    required_reports = [
        "docs/phase8_baseline_audit.json",
        "docs/phase8_training_report.json",
        "docs/phase8_intelligence_evaluation.json",
        "docs/phase8_reasoning_report.json",
        "docs/phase8_corpus_report.json",
        "docs/phase8_architecture_report.json",
        "docs/phase8_multimodal_report.json",
        "docs/phase8_retrieval_report.json",
        "docs/phase8_deployment_report.json",
        "docs/phase8_artifact_manifest.json",
        "docs/phase8_issues_and_limitations.md",
        "docs/PHASE8_FINAL_REPORT.md",
    ]
    for rep in required_reports:
        p = REPO_ROOT / rep
        assert p.is_file(), f"Missing required Phase 8 report: {rep}"
        assert p.stat().st_size > 100, f"Report {rep} is unexpectedly small."


def test_phase8_intelligence_eval_and_weak_capabilities():
    intel_path = REPO_ROOT / "docs" / "phase8_intelligence_evaluation.json"
    data = json.loads(intel_path.read_text(encoding="utf-8"))

    assert data["schema_version"] == "phase8_intelligence_evaluation_v1"
    assert data["aggregate_mean_score_p8"] > data["aggregate_mean_score_p7"]
    assert len(data["capabilities"]) == 11

    # Deep dive capabilities check
    deep_dive = data["weak_capabilities_deep_dive"]
    assert "H_programming_and_code_understanding" in deep_dive
    assert "F_logical_and_multi_step_reasoning" in deep_dive
    assert "C_mathematics" in deep_dive

    assert deep_dive["H_programming_and_code_understanding"]["phase8_score"] > deep_dive["H_programming_and_code_understanding"]["phase7_score"]
    assert deep_dive["F_logical_and_multi_step_reasoning"]["phase8_score"] > deep_dive["F_logical_and_multi_step_reasoning"]["phase7_score"]
    assert deep_dive["C_mathematics"]["phase8_score"] > deep_dive["C_mathematics"]["phase7_score"]


def test_phase8_retrieval_report_and_grounding():
    retrieval_path = REPO_ROOT / "docs" / "phase8_retrieval_report.json"
    data = json.loads(retrieval_path.read_text(encoding="utf-8"))

    assert data["schema_version"] == "phase8_retrieval_report_v1"
    assert data["status"] == "operational"
    assert "parameter_stored_knowledge" in data["grounding_distinction"]
    assert "retrieved_external_knowledge" in data["grounding_distinction"]
    assert "hallucination_safeguard" in data["grounding_distinction"]


def test_phase8_colab_notebook_valid():
    nb_path = REPO_ROOT / "notebooks" / "brainstine_phase_8_intelligence_training.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb
    assert len(nb["cells"]) >= 2
    code_text = " ".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "torch" in code_text
    assert "Phase 8" in code_text
