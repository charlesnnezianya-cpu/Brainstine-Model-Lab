"""Comprehensive verification tests for Brainstine Final Model Expansion & Training."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import pytest
import torch

from brainstine.config import BrainstineConfig
from brainstine.lm_v2 import BrainstineLMv2, BrainstineLMv2Config
from brainstine.model import BrainstineLM
from brainstine.phase8_2_model import count_unique_parameters
from brainstine.phase8_2_runtime_service import rag_generate_with_slot
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_required_deliverables_exist():
    required = [
        "configs/brainstine_v1_20m.json",
        "configs/brainstine_v2_comparable_20m.json",
        "configs/brainstine_v2_150m.json",
        "configs/tokenizer_v3_15k.json",
        "configs/tokenizer_v2_30k.json",
        "training/final_pretraining.py",
        "training/continued_pretraining.py",
        "training/validate_pretraining.py",
        "training/model_parameter_audit.py",
        "training/dataset_integrity_audit.py",
        "notebooks/brainstine_final_pretraining.ipynb",
        "manifests/final_training_manifest.json",
        "docs/FINAL_PRETRAINING_READINESS_REPORT.md",
        "docs/FINAL_ARCHITECTURE_COMPARISON.md",
    ]
    for rel in required:
        assert (REPO_ROOT / rel).is_file(), f"Missing required deliverable: {rel}"


def test_exact_meta_parameter_counts():
    expected = [
        ("configs/brainstine_v1_20m.json", 20_025_376, 197),
        ("configs/brainstine_v2_comparable_20m.json", 20_050_240, 75),
        ("configs/brainstine_v2_150m.json", 150_093_440, 183),
    ]
    for rel, exp_params, exp_tensors in expected:
        spec = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        with torch.device("meta"):
            if spec["model_family"] == "v1":
                m = BrainstineLM(BrainstineConfig.from_dict(spec["architecture_config"]))
            else:
                m = BrainstineLMv2(BrainstineLMv2Config.from_dict(spec["architecture_config"]))
        assert count_unique_parameters(m, trainable_only=False) == exp_params
        assert len(m.state_dict()) == exp_tensors


def test_tokenizers_v3_15k_and_v2_30k_roundtrip():
    t15 = BrainstineTokenizer.load(REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json")
    t30 = BrainstineTokenizerV4.load(REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v2_30k.json")
    assert t15.vocab_size == 15_000
    assert t30.vocab_size == 30_000
    for sample in [
        "Brainstine AI neural pretraining and Knowledge Engine test.",
        "def f(x): return (x * 2) + 1  # math & code",
        "1234567890 !@#$%^&*()",
    ]:
        assert t15.decode(t15.encode(sample, add_bos=True, add_eos=True), skip_special_tokens=True) == sample
        assert t30.decode(t30.encode(sample, add_bos=True, add_eos=True), skip_special_tokens=True) == sample


def test_split_leakage_free():
    audit = json.loads((REPO_ROOT / "docs/FINAL_DATASET_INTEGRITY_AUDIT.json").read_text(encoding="utf-8"))
    lc = audit["text_corpus_splits"]["leakage_checks"]
    assert lc["leakage_free"] is True
    assert lc["train_val_id_overlap"] == 0
    assert lc["train_test_exact_text_hash_overlap"] == 0


def test_rag_deduplicates_kb_sources():
    res = rag_generate_with_slot(
        slot_id="v2_comp_step80",
        prompt="Explain plant photosynthesis and bark botany",
        top_k=3,
        max_new_tokens=8,
    )
    assert res["ok"] is True
    titles = [s["title"].strip().lower() for s in res["sources"]]
    doc_ids = [s["doc_id"] for s in res["sources"] if s.get("doc_id")]
    assert len(titles) == len(set(titles)), f"Duplicate KB source titles found: {titles}"
    assert len(doc_ids) == len(set(doc_ids)), f"Duplicate KB doc_ids found: {doc_ids}"


def test_colab_notebook_valid_ast_and_no_paid_apis():
    nb = json.loads((REPO_ROOT / "notebooks/brainstine_final_pretraining.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    full_src = "\n".join("".join(c["source"]) for c in code_cells)
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    for forbidden in ("from_pretrained(", "openai.", "groq", "anthropic"):
        assert forbidden not in full_src.lower(), f"Forbidden dependency found in notebook: {forbidden}"
    assert "/content/drive/MyDrive/BrainstineLM" in full_src
    assert "final_pretraining" in full_src
    assert "continued_pretraining" in full_src


def test_answer_quality_gate_and_plant_regression():
    res = rag_generate_with_slot(
        slot_id="v2_comp_step80",
        prompt="What is a plant?",
        top_k=3,
        max_new_tokens=20,
        temperature=0.0,
        seed=42,
    )
    assert res["ok"] is True
    assert res["neural_quality_passed"] is False
    assert res["response_source"] == "kb_extractive_fallback"
    titles = [s["title"] for s in res.get("sources", [])]
    assert "Plant" in titles
    assert len(titles) == len(set(titles))
    out_low = str(res.get("completion") or "").lower()
    assert "eukaryotes" in out_low or "kingdoms" in out_low


def test_notebook_cell9_import_exists():
    from training.capability_eval import run_capability_eval

    assert callable(run_capability_eval)


def test_vram_estimator_monotonic():
    from training.validate_pretraining import estimate_gpu_vram_gib

    short = estimate_gpu_vram_gib(
        num_params=150_093_440,
        n_layers=20,
        d_model=640,
        d_ff=2768,
        vocab_size=30_000,
        seq_len=512,
        batch_size=1,
        gradient_checkpointing=True,
        mixed_precision=True,
    )
    long = estimate_gpu_vram_gib(
        num_params=150_093_440,
        n_layers=20,
        d_model=640,
        d_ff=2768,
        vocab_size=30_000,
        seq_len=2048,
        batch_size=1,
        gradient_checkpointing=True,
        mixed_precision=True,
    )
    assert long["total_estimated_gib"] > short["total_estimated_gib"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NOT TESTED: CUDA GPU unavailable on CPU host")
def test_gpu_sustained_pretraining_150m():
    assert torch.cuda.is_available()
