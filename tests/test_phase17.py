"""Phase 17 regression tests: LR resume fix, Tokenizer v4 isolation, neural-only eval, integrity."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest
import torch

from brainstine.checkpoint import verify_checkpoint_integrity
from brainstine.config import BrainstineConfig, TrainingConfig
from brainstine.dataset import compute_file_sha256, prepare_sharded_dataset_from_splits
from brainstine.engine import run_training_pipeline
from brainstine.model import BrainstineLM
from brainstine.neural_eval import NEURAL_TASK_SUITE, evaluate_neural_split_bpb
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_PHASE14_MANIFEST_SHA = "a7c70480c04eefff821928fe76302d2df1db02ec2ce17b218ea626fa23137efd"
EXPECTED_PHASE16_MANIFEST_SHA = "0563b727fe51130ee7c393bedcd7fbd90da5ef812225e63284b9f7ad8d4c227d"
EXPECTED_TRACK02_STEP64_SHA = "25f8efc66f7ec36db91e93eeed4a229f649a82c309fb04d09bf61c3154bdac06"

REQUIRED_NEURAL_CATEGORIES = {
    "coherent_sentence_generation",
    "paragraph_generation",
    "basic_factual_qa",
    "context_understanding",
    "instruction_following",
    "basic_mathematics",
    "basic_science_explanations",
}


def _make_tiny_shard_dataset(tmp_path: Path, tok: BrainstineTokenizer) -> Path:
    ds_dir = tmp_path / "shards"
    docs = [
        (
            "The Earth orbits the Sun once every year. Water freezes at zero degrees Celsius. "
            "Plants absorb carbon dioxide during photosynthesis and produce oxygen. "
        )
        * 4
        for _ in range(4)
    ]
    prepare_sharded_dataset_from_splits(
        train_texts=docs,
        val_texts=docs[:2],
        tokenizer=tok,
        output_dir=ds_dir,
        tokens_per_shard=1024,
        overwrite=True,
    )
    return ds_dir


def test_engine_resume_scheduler_reset_vs_preserve(tmp_path: Path) -> None:
    tok = BrainstineTokenizer.train(
        ["The quick brown fox jumps over the lazy dog. Science studies nature."],
        vocab_size=320,
        min_pair_freq=1,
    )
    ds_dir = _make_tiny_shard_dataset(tmp_path, tok)
    model_cfg = BrainstineConfig(
        vocab_size=tok.vocab_size,
        context_length=32,
        n_layers=1,
        n_heads=2,
        d_model=32,
        d_ff=64,
        dropout=0.0,
        pad_token_id=tok.pad_token_id,
    )

    # Initial run finishes at step 4 with LR decayed to min_learning_rate=1e-5.
    init_cfg = TrainingConfig(
        dataset_dir=str(ds_dir),
        checkpoint_dir=str(tmp_path / "run_init"),
        batch_size=2,
        seq_len=16,
        grad_accum_steps=1,
        max_steps=4,
        warmup_steps=1,
        learning_rate=1e-3,
        min_learning_rate=1e-5,
        eval_interval=4,
        checkpoint_interval=4,
        log_interval=1,
        mixed_precision="none",
        device="cpu",
        seed=7,
    )
    res_init = run_training_pipeline(
        model_config=model_cfg,
        training_config=init_cfg,
        dataset_dir=ds_dir,
        checkpoint_dir=tmp_path / "run_init",
        tokenizer=tok,
        check_leakage=False,
    )
    assert res_init.final_step == 4
    ckpt4 = tmp_path / "run_init" / "brainstine_step_000004.pt"
    assert ckpt4.is_file()

    # Check checkpoint_history[-1]["path"] was populated BEFORE serialization inside the .pt file.
    payload = torch.load(ckpt4, map_location="cpu", weights_only=False)
    history = payload["extra_metadata"]["checkpoint_history"]
    assert history and history[-1]["path"] == str(ckpt4)

    # Default resume (reset_scheduler_on_resume=False) keeps saved schedule pinned at min_lr.
    keep_cfg = TrainingConfig(
        dataset_dir=str(ds_dir),
        checkpoint_dir=str(tmp_path / "run_keep"),
        batch_size=2,
        seq_len=16,
        grad_accum_steps=1,
        max_steps=8,
        warmup_steps=1,
        learning_rate=8e-4,
        min_learning_rate=8e-5,
        eval_interval=8,
        checkpoint_interval=8,
        log_interval=1,
        mixed_precision="none",
        device="cpu",
        seed=7,
    )
    res_keep = run_training_pipeline(
        model_config=model_cfg,
        training_config=keep_cfg,
        dataset_dir=ds_dir,
        checkpoint_dir=tmp_path / "run_keep",
        tokenizer=tok,
        resume_from=ckpt4,
        check_leakage=False,
        reset_scheduler_on_resume=False,
    )
    assert res_keep.final_step == 8
    kept_lrs = [r["learning_rate"] for r in res_keep.train_history]
    assert all(lr == pytest.approx(1e-5, abs=1e-9) for lr in kept_lrs)

    # Opt-in continuation (reset_scheduler_on_resume=True) re-horizons LR cleanly.
    res_reset = run_training_pipeline(
        model_config=model_cfg,
        training_config=keep_cfg,
        dataset_dir=ds_dir,
        checkpoint_dir=tmp_path / "run_reset",
        tokenizer=tok,
        resume_from=ckpt4,
        check_leakage=False,
        reset_scheduler_on_resume=True,
    )
    assert res_reset.final_step == 8
    reset_lrs = [r["learning_rate"] for r in res_reset.train_history]
    assert max(reset_lrs) > 5e-4
    assert reset_lrs[-1] == pytest.approx(8e-5, rel=1e-3)


def test_tokenizer_v4_roundtrip_leading_space_and_isolation(tmp_path: Path) -> None:
    corpus = [
        "The quick brown fox jumps over the lazy dog. " * 20,
        "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius.\n\n",
        "Café naïve résumé — 2 + 2 = 4.   Multiple   spaces.\tTab!",
    ]
    tok_v3 = BrainstineTokenizer.train(corpus, vocab_size=400, min_pair_freq=1)
    tok_v4 = BrainstineTokenizerV4.train(corpus, vocab_size=400, min_pair_freq=1)

    probes = [
        "The quick brown fox jumps over the lazy dog.",
        "Café naïve résumé — 2 + 2 = 4.   Multiple   spaces.\n\nEnd.",
        "Leading space  and trailing space   ",
        "Question: What is 7 + 5? Answer: 12.",
    ]
    for sample in probes:
        assert tok_v4.decode(tok_v4.encode(sample, add_bos=True, add_eos=True)) == sample

    # Leading-space merging: " the" should be fewer tokens in v4 than v3 (1 vs 2).
    assert len(tok_v4.encode(" the")) == 1
    assert len(tok_v3.encode(" the")) == 2

    # Format isolation: v3 and v4 JSON files must reject each other strictly.
    v3_path = tmp_path / "tok_v3.json"
    v4_path = tmp_path / "tok_v4.json"
    tok_v3.save(v3_path)
    tok_v4.save(v4_path)
    loaded_v4 = BrainstineTokenizerV4.load(v4_path)
    assert loaded_v4.vocab_sha256 == tok_v4.vocab_sha256

    with pytest.raises(ValueError):
        BrainstineTokenizerV4.load(v3_path)
    with pytest.raises((ValueError, KeyError)):
        BrainstineTokenizer.load(v4_path)


def test_neural_eval_suite_pure_and_bpb_metrics(tmp_path: Path) -> None:
    cats = {t.category for t in NEURAL_TASK_SUITE}
    assert REQUIRED_NEURAL_CATEGORIES.issubset(cats)

    # Verify zero imports of deterministic/symbolic modules inside neural_eval.py.
    source = (REPO_ROOT / "brainstine" / "neural_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned_tokens = ("math_solver", "symbolic", "document_qa", "router", "knowledge_engine", "calculator")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not any(b in node.module.lower() for b in banned_tokens), f"Unexpected import: {node.module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(b in alias.name.lower() for b in banned_tokens), f"Unexpected import: {alias.name}"

    tok = BrainstineTokenizer.train(
        ["The Earth orbits the Sun once every year. Water is H2O."],
        vocab_size=320,
        min_pair_freq=1,
    )
    ds_dir = _make_tiny_shard_dataset(tmp_path, tok)
    cfg = BrainstineConfig(
        vocab_size=tok.vocab_size,
        context_length=32,
        n_layers=1,
        n_heads=2,
        d_model=32,
        d_ff=64,
        dropout=0.0,
        pad_token_id=tok.pad_token_id,
    )
    model = BrainstineLM(cfg)
    metrics = evaluate_neural_split_bpb(model, ds_dir, "val", tok, seq_len=16, batch_size=2, max_batches=4)
    assert metrics["bits_per_byte"] > 0.0
    assert metrics["tokens_evaluated"] > 0
    assert 0.0 <= metrics["accuracy_all_tokens"] <= 1.0
    assert 0.0 <= metrics["accuracy_non_whitespace"] <= 1.0


def test_preserved_snapshots_and_phase17_artifacts_integrity() -> None:
    p14_manifest = REPO_ROOT / "data" / "corpus_phase14" / "shards" / "manifest.json"
    p16_manifest = REPO_ROOT / "data" / "corpus_phase16_v1" / "shards" / "manifest.json"
    ckpt64 = REPO_ROOT / "artifacts" / "runs" / "track02_p16_v1" / "brainstine_step_000064.pt"
    ckpt224 = REPO_ROOT / "artifacts" / "runs" / "track02_p17_v3_continued" / "brainstine_step_000224.pt"

    assert compute_file_sha256(p14_manifest) == EXPECTED_PHASE14_MANIFEST_SHA
    assert compute_file_sha256(p16_manifest) == EXPECTED_PHASE16_MANIFEST_SHA
    assert compute_file_sha256(ckpt64) == EXPECTED_TRACK02_STEP64_SHA

    info224 = verify_checkpoint_integrity(ckpt224)
    assert info224["valid"] is True
    assert info224["step"] == 224
    assert info224["total_tokens_seen"] == 229376

    for rel in (
        "artifacts/diagnostics/phase17_root_cause_report.json",
        "artifacts/evals/phase17_tokenizer_v3_vs_v4.json",
        "artifacts/evals/phase17_track02_comparison.json",
    ):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing Phase 17 artifact: {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
