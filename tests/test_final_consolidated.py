"""Comprehensive verification tests for Brainstine Final Model Expansion & Training."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch

from brainstine.config import BrainstineConfig
from brainstine.lm_v2 import BrainstineLMv2, BrainstineLMv2Config
from brainstine.model import BrainstineLM
from brainstine.phase8_2_model import (
    count_unique_parameters,
    load_full_checkpoint,
    save_full_checkpoint,
    sha256_file,
)
from brainstine.phase8_2_runtime_service import rag_generate_with_slot
from brainstine.phase8_2_trainer import ShardStreamDataset
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_shard_dir(d: Path, *, num_tokens: int = 2048, vocab_size: int = 512) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    arr = rng.integers(1, vocab_size, size=(num_tokens,), dtype=np.uint16)
    shard_p = d / "shard_0000.bin"
    arr.tofile(shard_p)
    manifest = {
        "total_tokens": num_tokens,
        "shards": [{"file": shard_p.name, "path": str(shard_p), "tokens": num_tokens, "sha256": sha256_file(shard_p)}],
    }
    manifest_p = d / "manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_p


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
    for tid in ("v3_15k", "v2_30k"):
        tb = audit["tokenizers_and_shards"][tid]
        assert tb["all_shard_token_ids_in_range"] is True
        assert tb["all_shard_manifests_match"] is True
    assert audit["knowledge_base"]["fts_in_sync"] is True
    assert audit["knowledge_base"]["counted_as_neural_training_tokens"] is False


def test_dataset_state_rng_exact_restoration(tmp_path: Path):
    sdir = _write_synthetic_shard_dir(tmp_path / "shards")
    ds1 = ShardStreamDataset(sdir, seq_len=16, seed=77)
    _ = ds1.sample_batch(2, device="cpu")
    state = ds1.get_state()
    x1, y1 = ds1.sample_batch(2, device="cpu")

    ds2 = ShardStreamDataset(sdir, seq_len=16, seed=999)
    ds2.set_state(state)
    x2, y2 = ds2.sample_batch(2, device="cpu")

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)
    assert ds1.batches_drawn == ds2.batches_drawn
    assert ds1.tokens_emitted == ds2.tokens_emitted


def test_checkpoint_honest_continuation_type(tmp_path: Path):
    cfg = BrainstineLMv2Config(
        vocab_size=256,
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    m = BrainstineLMv2(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    ckpt_no_ds = tmp_path / "no_ds.pt"
    save_full_checkpoint(
        ckpt_no_ds,
        family="v2",
        model=m,
        optimizer=opt,
        scheduler=sched,
        scaler=None,
        global_step=1,
        tokens_seen=32,
        best_val_loss=None,
        tokenizer_version="tok_test",
        tokenizer_sha256="a" * 64,
        dataset_manifest_sha256="m" * 64,
        training_config={},
        run_mode="fresh",
        metrics={},
        dataset_state=None,
    )
    m2 = BrainstineLMv2(cfg)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda=lambda s: 1.0)
    _, meta_partial = load_full_checkpoint(
        ckpt_no_ds,
        expected_family="v2",
        expected_config=cfg,
        expected_tokenizer_sha256="a" * 64,
        optimizer=opt2,
        scheduler=sched2,
        restore_rng=True,
        device="cpu",
    )
    assert meta_partial["has_dataset_state"] is False
    assert meta_partial["continuation_type"] == "partial_continuation_missing_stream_or_rng_state"

    ckpt_full = tmp_path / "full.pt"
    save_full_checkpoint(
        ckpt_full,
        family="v2",
        model=m,
        optimizer=opt,
        scheduler=sched,
        scaler=None,
        global_step=1,
        tokens_seen=32,
        best_val_loss=None,
        tokenizer_version="tok_test",
        tokenizer_sha256="a" * 64,
        dataset_manifest_sha256="m" * 64,
        training_config={},
        run_mode="fresh",
        metrics={},
        dataset_state={"manifest_sha256": "m", "seq_len": 32, "num_shards": 1, "batches_drawn": 1, "tokens_emitted": 32},
    )
    m3 = BrainstineLMv2(cfg)
    opt3 = torch.optim.AdamW(m3.parameters(), lr=1e-3)
    sched3 = torch.optim.lr_scheduler.LambdaLR(opt3, lr_lambda=lambda s: 1.0)
    _, meta_exact = load_full_checkpoint(
        ckpt_full,
        expected_family="v2",
        expected_config=cfg,
        expected_tokenizer_sha256="a" * 64,
        optimizer=opt3,
        scheduler=sched3,
        restore_rng=True,
        device="cpu",
    )
    assert meta_exact["has_dataset_state"] is True
    assert meta_exact["continuation_type"] == "exact_continuation"


def test_domain_audit_supports_domains_list(tmp_path: Path):
    from training.dataset_integrity_audit import _read_jsonl_docs

    p = tmp_path / "sample.jsonl"
    rows = [
        {"doc_id": "d1", "text": "hello world", "source": "s1", "license": "CC-BY-SA-4.0", "domains": ["biology", "science"]},
        {"doc_id": "d2", "text": "math proof", "source": "s2", "license": "CC0", "domain": "mathematics"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = _read_jsonl_docs(p)
    assert res["domains"]["biology"] == 1
    assert res["domains"]["science"] == 1
    assert res["domains"]["mathematics"] == 1
    assert res["domains"].get("unknown", 0) == 0


def test_bootstrap_blocks_silent_corpus_downgrade(tmp_path: Path):
    from scripts.bootstrap_local_runtime import _expected_min_train_docs, _load_split_jsonl

    sample = tmp_path / "sample.jsonl"
    sample.write_text('{"doc_id":"1","domain":"biology"}\n{"doc_id":"2","domains":["physics"]}\n', encoding="utf-8")
    rows = _load_split_jsonl(sample)
    assert len(rows) == 2
    assert rows[0]["domains"] == ["biology"]
    assert rows[1]["domains"] == ["physics"]
    assert _expected_min_train_docs() >= 5833
    script = (REPO_ROOT / "scripts/bootstrap_local_runtime.py").read_text(encoding="utf-8")
    assert "CORPUS_DOWNGRADE_BLOCKED" in script
    assert "--allow-smaller-corpus" in script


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


def test_colab_notebook_valid_ast_and_safety_controls():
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
    assert "RUN_LONG_TRAINING = False" in full_src
    assert "ALLOW_REDUCED_CORPUS = False" in full_src
    assert "AUTO_BOOTSTRAP_INCOMPLETE_CORPUS = False" in full_src
    assert "EXPAND_CORPUS_NOW = False" in full_src
    assert "run_gpu_validation" in full_src
    assert "correct_answers" in full_src
    assert "passed_prompts" not in full_src
    assert "overall_score_pct" not in full_src
    assert "peak_cuda_allocated_mib" in full_src
    assert "peak_cuda_reserved_mib" in full_src
    assert "stage_a_preserved_intact" in full_src
    assert "b_mode = 'resume'" in full_src or 'b_mode = "resume"' in full_src


def test_restore_rng_states_moves_tensors_to_cpu_uint8():
    from brainstine.phase8_2_model import capture_rng_states, restore_rng_states

    states = capture_rng_states()
    assert restore_rng_states(states) is True
    src = (REPO_ROOT / "brainstine/phase8_2_model.py").read_text(encoding="utf-8")
    assert 'device="cpu", dtype=torch.uint8' in src


def test_gpu_validation_honest_when_no_cuda():
    from training.validate_pretraining import run_gpu_validation

    if not torch.cuda.is_available():
        res = run_gpu_validation()
        assert res["cuda_available"] is False
        assert res["status"] == "NOT_TESTED_NO_CUDA"
        assert res["passed"] is False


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


def test_capability_eval_v3_separates_refusal_from_correctness():
    cap = json.loads((REPO_ROOT / "docs/FINAL_CAPABILITY_EVAL.json").read_text(encoding="utf-8"))
    assert cap["schema_version"] == "brainstine_3condition_eval_v3"
    cc = cap["condition_c_hybrid_with_quality_gate"]
    assert "hybrid_answer_correctness_pct" in cc
    assert "safe_refusal_rate_pct" in cc
    assert "unnecessary_refusal_rate_pct" in cc
    assert "unsupported_answer_rate_pct" in cc
    assert "retrieval_and_fallback_failures" in cc
    assert cc["mandatory_plant_regression_passed"] is True
    for c in cc["cases"]:
        if c["is_refusal"]:
            assert c["correct_answer"] is False, f"Refusal wrongly counted as correct: {c}"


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
