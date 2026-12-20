#!/usr/bin/env python3
"""Brainstine Phase 18 — Neural Training & 15-Domain Layered Benchmark Runner.

Two reproducible modes:
  --mode continue_track02 : Resumes from preserved Phase 17 Track 02 step-224 checkpoint
                            onto `data/corpus_phase18_v1/shards` for +224 steps (224 -> 448,
                            cumulative 458,752 non-pad tokens) into a NEW preserved dir
                            `artifacts/runs/track02_p18_v3_continued/`.
                            Runs full 15-domain layered benchmark (neural/retrieval/symbolic).
  --mode tok_v4           : Trains BrainstineTokenizerV4 strictly on Phase 18 train_docs.jsonl,
                            runs 200-step matched-compute v3 vs v4 comparison (2.5x longer than
                            Phase 17's 80-step test) evaluated on UTF-8 BPB + non-WS acc + entropy.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import struct
import sys
import time
from typing import Any, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.checkpoint import load_model_from_checkpoint, verify_checkpoint_integrity
from brainstine.config import BrainstineConfig, TrainingConfig
from brainstine.dataset import ShardedTokenDataset
from brainstine.engine import run_training_pipeline
from brainstine.intelligence_bench_v2 import (
    evaluate_neural_layer_15domains,
    evaluate_retrieval_layer_15domains,
    evaluate_symbolic_layer_15domains,
    render_15domain_report_markdown,
)
from brainstine.model import BrainstineLM
from brainstine.neural_eval import evaluate_neural_split_bpb
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4
from brainstine.training import CosineWarmupScheduler, create_optimizer, train_accumulation_step
from scripts.run_phase17_experiments import _build_v4_shards


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_v4_shards_from_splits(splits_dir: Path, tok_v4: BrainstineTokenizerV4, out_shards_dir: Path) -> Path:
    if out_shards_dir.exists():
        shutil.rmtree(out_shards_dir)

    def _load(name: str) -> List[Dict[str, Any]]:
        p = splits_dir / f"{name}_docs.jsonl"
        out: List[Dict[str, Any]] = []
        if p.is_file():
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        out.append(json.loads(line))
        return out

    _build_v4_shards(out_shards_dir, tok_v4, _load("train"), _load("val"), _load("test"))
    return out_shards_dir


def _train_matched_model(
    *,
    label: str,
    dataset_dir: Path,
    tokenizer: Any,
    steps: int,
    seq_len: int = 128,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 1e-3,
    min_lr: float = 1e-4,
    warmup: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = BrainstineConfig.colab_starter(vocab_size=tokenizer.vocab_size)
    tcfg = TrainingConfig(
        dataset_dir=str(dataset_dir),
        checkpoint_dir=str(ROOT / "artifacts" / f"tmp_{label}"),
        batch_size=batch_size,
        seq_len=seq_len,
        grad_accum_steps=grad_accum,
        max_steps=steps,
        warmup_steps=warmup,
        learning_rate=lr,
        min_learning_rate=min_lr,
        weight_decay=0.1,
        max_grad_norm=1.0,
        device="cpu",
        mixed_precision="none",
        seed=seed,
    )
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=lr, weight_decay=0.1)
    scheduler = CosineWarmupScheduler(
        optimizer, max_steps=steps, warmup_steps=warmup, min_learning_rate=min_lr, schedule="cosine"
    )

    t0 = time.perf_counter()
    curve: List[Dict[str, Any]] = []
    tokens_seen = 0
    with ShardedTokenDataset(
        dataset_dir,
        split="train",
        seq_len=seq_len,
        expected_vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
    ) as ds:
        batch_iter = iter(ds.iter_batches(batch_size=batch_size, shuffle=True, seed=seed))
        epoch = 0
        for step in range(1, steps + 1):
            micros = []
            for _ in range(grad_accum):
                try:
                    b = next(batch_iter)
                except StopIteration:
                    epoch += 1
                    batch_iter = iter(ds.iter_batches(batch_size=batch_size, shuffle=True, seed=seed + epoch))
                    b = next(batch_iter)
                micros.append(b)
            sm = train_accumulation_step(
                model,
                optimizer,
                micros,
                max_grad_norm=tcfg.max_grad_norm,
                ignore_index=tokenizer.pad_token_id,
                isolate_documents=True,
                scheduler=scheduler,
            )
            tokens_seen += int(sm.num_non_pad_tokens)
            if step in (1, 25, 50, 100, 150, steps):
                elapsed = max(1e-6, time.perf_counter() - t0)
                rec = {
                    "step": step,
                    "loss": round(float(sm.loss), 4),
                    "lr": round(float(sm.learning_rate), 6),
                    "grad_norm": round(float(sm.grad_norm), 3),
                }
                curve.append(rec)
                print(
                    f"[{label} step {step:03d}/{steps}] loss={rec['loss']:.4f} lr={rec['lr']:.2e} "
                    f"grad={rec['grad_norm']:.3f} tok/s={tokens_seen/elapsed:.1f}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    val_m = evaluate_neural_split_bpb(model, dataset_dir, "val", tokenizer, seq_len=seq_len, batch_size=batch_size, max_batches=16)
    test_m = evaluate_neural_split_bpb(model, dataset_dir, "test", tokenizer, seq_len=seq_len, batch_size=batch_size, max_batches=16)
    return {
        "label": label,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(elapsed, 2),
        "mean_tokens_per_sec": round(tokens_seen / max(1e-6, elapsed), 1),
        "train_curve": curve,
        "val_metrics": val_m,
        "test_metrics": test_m,
    }


def run_continue_track02(steps_to_add: int = 224) -> int:
    src_ckpt = ROOT / "artifacts" / "runs" / "track02_p17_v3_continued" / "brainstine_step_000224.pt"
    out_dir = ROOT / "artifacts" / "runs" / "track02_p18_v3_continued"
    ds_dir = ROOT / "data" / "corpus_phase18_v1" / "shards"
    tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    kb_path = ROOT / "data" / "brainstine_knowledge.db"
    eval_dir = ROOT / "artifacts" / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    tok = BrainstineTokenizer.load(tok_path)
    src_sha_before = _sha256_file(src_ckpt)
    print(f"CUDA available: {torch.cuda.is_available()} (running CPU continuation)", flush=True)
    print(f"Evaluating Phase 17 checkpoint (step 224) on Phase 18 15-domain benchmark...", flush=True)
    base_model, _ = load_model_from_checkpoint(src_ckpt, device="cpu")
    base_neural = evaluate_neural_layer_15domains(base_model, tok, ds_dir, label="track02_step_000224_p17", seq_len=128, batch_size=4, max_batches=16)

    target_step = 224 + steps_to_add
    model_cfg = BrainstineConfig.colab_starter(vocab_size=tok.vocab_size)
    train_cfg = TrainingConfig(
        dataset_dir=str(ds_dir),
        checkpoint_dir=str(out_dir),
        batch_size=4,
        seq_len=128,
        grad_accum_steps=2,
        max_steps=target_step,
        warmup_steps=16,
        learning_rate=6e-4,
        min_learning_rate=6e-5,
        weight_decay=0.1,
        max_grad_norm=1.0,
        eval_interval=56,
        checkpoint_interval=112,
        log_interval=28,
        device="cpu",
        mixed_precision="none",
        seed=42,
    )
    print(f"Continuing Track 02: step 224 -> {target_step} on corpus_phase18_v1 (reset_scheduler_on_resume=True)...", flush=True)
    result = run_training_pipeline(
        model_config=model_cfg,
        training_config=train_cfg,
        dataset_dir=ds_dir,
        checkpoint_dir=out_dir,
        tokenizer=tok,
        resume_from=src_ckpt,
        reset_scheduler_on_resume=True,
        check_leakage=True,
        verify_checksums=True,
        max_val_batches=16,
        on_log=lambda r: print(
            f"[step {r['step']:03d}] loss={r['loss']:.4f} lr={r['learning_rate']:.2e} "
            f"grad={r['grad_norm']:.3f} tok/s={r['tokens_per_sec']:.1f}",
            flush=True,
        ),
        on_eval=lambda e: print(
            f"[EVAL step {e['step']:03d}] val_loss={e['val_loss']:.4f} ppl={e['val_perplexity']:.2f} acc={e['val_accuracy']:.4f}",
            flush=True,
        ),
        on_checkpoint=lambda s, p: print(f"[CKPT step {s:03d}] saved {p.name}", flush=True),
    )

    final_ckpt = out_dir / f"brainstine_step_{result.final_step:06d}.pt"
    final_integrity = verify_checkpoint_integrity(final_ckpt)
    final_sha = _sha256_file(final_ckpt)
    src_sha_after = _sha256_file(src_ckpt)
    assert src_sha_before == src_sha_after, "CRITICAL: Phase 17 checkpoint mutated!"

    final_model, _ = load_model_from_checkpoint(final_ckpt, device="cpu")
    final_neural = evaluate_neural_layer_15domains(final_model, tok, ds_dir, label=f"track02_step_{result.final_step:06d}_p18", seq_len=128, batch_size=4, max_batches=16)
    retrieval_15 = evaluate_retrieval_layer_15domains(kb_path)
    symbolic_15 = evaluate_symbolic_layer_15domains()

    layered_report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": bool(torch.cuda.is_available()),
        "source_checkpoint": str(src_ckpt.relative_to(ROOT)),
        "source_checkpoint_sha256": src_sha_before,
        "final_checkpoint": str(final_ckpt.relative_to(ROOT)),
        "final_checkpoint_sha256": final_sha,
        "final_checkpoint_integrity": final_integrity,
        "run_summary": {
            "start_step": result.start_step,
            "final_step": result.final_step,
            "total_non_pad_tokens_seen": result.total_non_pad_tokens_seen,
            "elapsed_sec": round(result.elapsed_sec, 2),
            "mean_tokens_per_sec": round(result.mean_tokens_per_sec, 1),
            "stop_reason": result.stop_reason,
            "health_report": result.health_report,
        },
        "baseline_step224_neural": base_neural,
        "neural_only": final_neural,
        "retrieval_assisted": retrieval_15,
        "deterministic_symbolic": symbolic_15,
    }
    json_out = eval_dir / "phase18_15domain_benchmark.json"
    md_out = eval_dir / "phase18_15domain_benchmark.md"
    json_out.write_text(json.dumps(layered_report, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_15domain_report_markdown(layered_report), encoding="utf-8")

    bvm, btm = base_neural["val_metrics"], base_neural["test_metrics"]
    fvm, ftm = final_neural["val_metrics"], final_neural["test_metrics"]
    print("=== TRACK 02 PHASE 18 CONTINUATION COMPLETE ===", flush=True)
    print(f"  step 224 -> {result.final_step} ({result.total_non_pad_tokens_seen:,} cumulative tok, {result.mean_tokens_per_sec:.1f} tok/s)", flush=True)
    print(f"  Val loss: {bvm['loss_nats']:.4f} -> {fvm['loss_nats']:.4f} | PPL: {bvm['perplexity']:.2f} -> {fvm['perplexity']:.2f} | BPB: {bvm['bits_per_byte']:.4f} -> {fvm['bits_per_byte']:.4f}", flush=True)
    print(f"  Val non-WS acc: {bvm['accuracy_non_whitespace']*100:.2f}% -> {fvm['accuracy_non_whitespace']*100:.2f}% | pred space: {bvm['pred_pure_space_fraction']*100:.1f}% -> {fvm['pred_pure_space_fraction']*100:.1f}% | unique preds: {bvm['unique_tokens_predicted']} -> {fvm['unique_tokens_predicted']}", flush=True)
    print(f"  Test loss: {btm['loss_nats']:.4f} -> {ftm['loss_nats']:.4f} | PPL: {btm['perplexity']:.2f} -> {ftm['perplexity']:.2f} | BPB: {btm['bits_per_byte']:.4f} -> {ftm['bits_per_byte']:.4f}", flush=True)
    print(f"  Retrieval 15-domain: {retrieval_15['passed']}/{retrieval_15['total']} | Symbolic 15-domain: {symbolic_15['passed']}/{symbolic_15['total']}", flush=True)
    print(f"  Final ckpt SHA-256: {final_sha}", flush=True)
    return 0


def run_tok_v4_long(steps: int = 200) -> int:
    splits_dir = ROOT / "data" / "corpus_phase18_v1" / "shards" / "splits"
    v3_shards = ROOT / "data" / "corpus_phase18_v1" / "shards"
    v3_tok = BrainstineTokenizer.load(ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json")

    exp_dir = ROOT / "artifacts" / "phase18_tokenizer_v4"
    exp_dir.mkdir(parents=True, exist_ok=True)
    tok_v4_path = exp_dir / "tokenizer_v4_p18.json"
    if tok_v4_path.is_file():
        tok_v4 = BrainstineTokenizerV4.load(tok_v4_path)
    else:
        train_texts: List[str] = []
        with (splits_dir / "train_docs.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    train_texts.append(str(json.loads(line).get("text") or ""))
        print(f"Training Tokenizer v4 strictly on {len(train_texts)} Phase 18 train docs...", flush=True)
        t0 = time.perf_counter()
        tok_v4 = BrainstineTokenizerV4.train(train_texts, vocab_size=4096, min_pair_freq=2)
        tok_v4.save(tok_v4_path)
        print(f"Trained v4 in {time.perf_counter()-t0:.1f}s (merges={len(tok_v4.merges)})", flush=True)

    v4_shards = exp_dir / "shards"
    if not (v4_shards / "manifest.json").is_file():
        print("Building isolated experimental v4 shards from Phase 18 splits...", flush=True)
        _build_v4_shards_from_splits(splits_dir, tok_v4, v4_shards)

    print(f"Running matched-compute {steps}-step comparison: v3 vs v4 (lr=1e-3->1e-4, {steps*1024:,} tok each)...", flush=True)
    res_v3 = _train_matched_model(label="p18_v3_200", dataset_dir=v3_shards, tokenizer=v3_tok, steps=steps)
    res_v4 = _train_matched_model(label="p18_v4_200", dataset_dir=v4_shards, tokenizer=tok_v4, steps=steps)

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": bool(torch.cuda.is_available()),
        "dataset_source": "data/corpus_phase18_v1/shards",
        "steps_each": steps,
        "tokens_each": steps * 1024,
        "v3": res_v3,
        "v4": res_v4,
    }
    eval_dir = ROOT / "artifacts" / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "phase18_tokenizer_v3_vs_v4.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        f"# Brainstine Phase 18 — Controlled Tokenizer v3 vs v4 Comparison ({steps} Steps)",
        "",
        f"- **Dataset:** `data/corpus_phase18_v1/shards` | **Compute:** `{steps}` steps (`{steps*1024:,}` tok each, `lr=1e-3→1e-4`, CPU)",
        "",
        "| Metric | v3 (Val / Test) | v4 (Val / Test) |",
        "| --- | ---: | ---: |",
        f"| **Bits-Per-Byte (BPB, lower=better)** | `{res_v3['val_metrics']['bits_per_byte']:.4f}` / `{res_v3['test_metrics']['bits_per_byte']:.4f}` | `{res_v4['val_metrics']['bits_per_byte']:.4f}` / `{res_v4['test_metrics']['bits_per_byte']:.4f}` |",
        f"| Loss (nats/tok) | `{res_v3['val_metrics']['loss_nats']:.4f}` / `{res_v3['test_metrics']['loss_nats']:.4f}` | `{res_v4['val_metrics']['loss_nats']:.4f}` / `{res_v4['test_metrics']['loss_nats']:.4f}` |",
        f"| Perplexity | `{res_v3['val_metrics']['perplexity']:.2f}` / `{res_v3['test_metrics']['perplexity']:.2f}` | `{res_v4['val_metrics']['perplexity']:.2f}` / `{res_v4['test_metrics']['perplexity']:.2f}` |",
        f"| Acc (All tokens) | `{res_v3['val_metrics']['accuracy_all_tokens']*100:.2f}%` / `{res_v3['test_metrics']['accuracy_all_tokens']*100:.2f}%` | `{res_v4['val_metrics']['accuracy_all_tokens']*100:.2f}%` / `{res_v4['test_metrics']['accuracy_all_tokens']*100:.2f}%` |",
        f"| **Acc (Non-WS tokens)** | `{res_v3['val_metrics']['accuracy_non_whitespace']*100:.2f}%` / `{res_v3['test_metrics']['accuracy_non_whitespace']*100:.2f}%` | `{res_v4['val_metrics']['accuracy_non_whitespace']*100:.2f}%` / `{res_v4['test_metrics']['accuracy_non_whitespace']*100:.2f}%` |",
        f"| Pred pure-space % | `{res_v3['val_metrics']['pred_pure_space_fraction']*100:.1f}%` / `{res_v3['test_metrics']['pred_pure_space_fraction']*100:.1f}%` | `{res_v4['val_metrics']['pred_pure_space_fraction']*100:.1f}%` / `{res_v4['test_metrics']['pred_pure_space_fraction']*100:.1f}%` |",
        f"| Unique tokens predicted | `{res_v3['val_metrics']['unique_tokens_predicted']}` / `{res_v3['test_metrics']['unique_tokens_predicted']}` | `{res_v4['val_metrics']['unique_tokens_predicted']}` / `{res_v4['test_metrics']['unique_tokens_predicted']}` |",
        f"| UTF-8 bytes seen (`tokens × B/tok`) | `{res_v3['val_metrics']['bytes_per_token']*steps*1024:,.0f}` | `{res_v4['val_metrics']['bytes_per_token']*steps*1024:,.0f}` |",
        "",
    ]
    (eval_dir / "phase18_tokenizer_v3_vs_v4.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("continue_track02", "tok_v4"), required=True)
    p.add_argument("--steps", type=int, default=0)
    args = p.parse_args()
    if args.mode == "continue_track02":
        return run_continue_track02(steps_to_add=args.steps or 224)
    return run_tok_v4_long(steps=args.steps or 200)


if __name__ == "__main__":
    raise SystemExit(main())
