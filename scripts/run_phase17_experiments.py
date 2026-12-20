#!/usr/bin/env python3
"""Brainstine Phase 17 — Controlled Experiments:
  1. --mode tok_v4: Non-breaking Tokenizer v4 training, shard build, and apples-to-apples
     v3 vs v4 matched-compute training comparison using UTF-8 Bits-Per-Byte (BPB) + 7 neural tasks.
  2. --mode continue_track02: Preserve Track 02 step-64 checkpoint untouched and continue
     into artifacts/runs/track02_p17_v3_continued/ with reset_scheduler_on_resume=True,
     evaluating step-64 vs final checkpoint on val/test + all 7 neural-only tasks.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import torch

from brainstine.checkpoint import load_model_from_checkpoint, verify_checkpoint_integrity
from brainstine.config import BrainstineConfig, TrainingConfig
from brainstine.dataset import (
    StreamingShardWriter,
    ShardedTokenDataset,
    compute_file_sha256,
    write_token_shard,
    _write_json_atomic,
)
from brainstine.engine import (
    EpochBatchCursor,
    run_training_pipeline,
)
from brainstine.model import BrainstineLM
from brainstine.neural_eval import evaluate_neural_7tasks, evaluate_neural_split_bpb
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4
from brainstine.training import (
    CosineWarmupScheduler,
    create_optimizer,
    evaluate_batches,
    train_accumulation_step,
)


def _read_jsonl_docs(path: Path) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                docs.append(json.loads(s))
    return docs


def _tokenizer_stats(tok: Any, docs: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    total_toks = 0
    total_bytes = 0
    total_chars = 0
    doc_lens: List[int] = []
    pure_space_ids = {
        enc[0]
        for sp in (" ", "  ")
        for enc in (tok.encode(sp, add_bos=False, add_eos=False),)
        if len(enc) == 1
    }
    space_toks = 0
    cnt: Counter[int] = Counter()
    roundtrip_ok = 0
    probes = [
        "Water freezes at 0°C and boils at 100°C.",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1",
        "E = mc^2; ∫_0^1 x^2 dx = 1/3",
        "Multiple   spaces\tand\nnewlines! ",
    ]
    for p in probes:
        enc = tok.encode(p, add_bos=False, add_eos=False)
        if tok.decode(enc, skip_special_tokens=True) == p:
            roundtrip_ok += 1

    for d in docs:
        txt = d["text"]
        ids = tok.encode(txt, add_bos=True, add_eos=True)
        total_toks += len(ids)
        total_bytes += len(txt.encode("utf-8"))
        total_chars += len(txt)
        doc_lens.append(len(ids))
        cnt.update(ids)
        for i in ids:
            if i in pure_space_ids:
                space_toks += 1

    doc_lens.sort()
    n = len(doc_lens)
    return {
        "label": label,
        "format_version": tok.format_version,
        "vocab_size": tok.vocab_size,
        "vocab_sha256": tok.vocab_sha256,
        "roundtrip_probes_passed": f"{roundtrip_ok}/{len(probes)}",
        "total_docs": n,
        "total_tokens": total_toks,
        "total_utf8_bytes": total_bytes,
        "bytes_per_token": round(total_bytes / max(1, total_toks), 4),
        "chars_per_token": round(total_chars / max(1, total_toks), 4),
        "pure_space_token_pct": round(100.0 * space_toks / max(1, total_toks), 3),
        "unique_tokens_used": len(cnt),
        "vocab_utilization_pct": round(100.0 * len(cnt) / tok.vocab_size, 2),
        "median_doc_tokens": doc_lens[n // 2] if n else 0,
        "p90_doc_tokens": doc_lens[int(0.9 * n)] if n else 0,
    }


def _build_v4_shards(
    out_dir: Path,
    tok_v4: BrainstineTokenizerV4,
    train_docs: List[Dict[str, Any]],
    val_docs: List[Dict[str, Any]],
    test_docs: List[Dict[str, Any]],
) -> None:
    """Write minimal clean BSTNSHD1 shards for the isolated v4 experiment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_entries: Dict[str, List[Dict[str, Any]]] = {}
    totals: Dict[str, int] = {}
    for split, docs in (("train", train_docs), ("val", val_docs), ("test", test_docs)):
        all_ids: List[int] = []
        for d in docs:
            all_ids.extend(tok_v4.encode(d["text"], add_bos=True, add_eos=True))
        entries: List[Dict[str, Any]] = []
        chunk_sz = 131_072
        for idx, start in enumerate(range(0, len(all_ids), chunk_sz)):
            fname = f"{split}_{idx:04d}.bin"
            meta = write_token_shard(out_dir / fname, all_ids[start : start + chunk_sz], vocab_size=tok_v4.vocab_size)
            entries.append(
                {
                    "filename": fname,
                    "num_tokens": meta.num_tokens,
                    "dtype_code": meta.dtype_code,
                    "sha256": meta.sha256,
                }
            )
        splits_entries[split] = entries
        totals[split] = len(all_ids)

    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "vocab_size": tok_v4.vocab_size,
        "pad_token_id": tok_v4.pad_token_id,
        "bos_token_id": tok_v4.bos_token_id,
        "eos_token_id": tok_v4.eos_token_id,
        "tokenizer": {
            "format_version": 4,
            "tokenizer_type": "brainstine_bpe_v4",
            "vocab_size": tok_v4.vocab_size,
            "vocab_sha256": tok_v4.vocab_sha256,
        },
        "total_train_tokens": totals["train"],
        "total_val_tokens": totals["val"],
        "total_test_tokens": totals["test"],
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "test_documents": len(test_docs),
        "splits": splits_entries,
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)


def _train_matched_model(
    label: str,
    dataset_dir: Path,
    tok: Any,
    *,
    max_steps: int = 80,
    batch_size: int = 4,
    seq_len: int = 128,
    grad_accum: int = 2,
    lr: float = 8e-4,
    min_lr: float = 8e-5,
    warmup: int = 10,
    seed: int = 42,
) -> Tuple[Dict[str, Any], BrainstineLM]:
    torch.manual_seed(seed)
    cfg = BrainstineConfig.colab_starter(vocab_size=tok.vocab_size)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=lr, weight_decay=0.1)
    scheduler = CosineWarmupScheduler(
        optimizer, max_steps=max_steps, warmup_steps=warmup, min_learning_rate=min_lr, schedule="cosine"
    )

    t0 = time.perf_counter()
    train_losses: List[Dict[str, Any]] = []
    tokens_seen = 0
    with ShardedTokenDataset(dataset_dir, split="train", seq_len=seq_len) as train_ds:
        cursor = EpochBatchCursor(train_ds, batch_size=batch_size, seed=seed, shuffle=True, include_remainder=True)
        micro = 0
        for step in range(1, max_steps + 1):
            mbs = []
            for _ in range(grad_accum):
                micro += 1
                mbs.append(cursor.get_batch(micro))
            m = train_accumulation_step(
                model,
                optimizer,
                mbs,
                max_grad_norm=1.0,
                ignore_index=cfg.pad_token_id,
                isolate_documents=True,
                scheduler=scheduler,
            )
            tokens_seen += m.num_non_pad_tokens
            if step in (1, max_steps // 4, max_steps // 2, (3 * max_steps) // 4, max_steps):
                train_losses.append(
                    {"step": step, "loss": round(m.loss, 4), "lr": round(m.learning_rate, 6), "grad_norm": round(m.grad_norm, 3)}
                )
                print(
                    f"[{label} step {step:03d}/{max_steps}] loss={m.loss:.4f} lr={m.learning_rate:.2e} "
                    f"grad={m.grad_norm:.3f} tok/s={m.tokens_per_sec:.1f}",
                    flush=True,
                )
    elapsed = time.perf_counter() - t0
    eval_res = evaluate_neural_7tasks(
        model,
        tok,
        dataset_dir=dataset_dir,
        label=label,
        seq_len=seq_len,
        batch_size=batch_size,
        max_batches=16,
        decode_mode="sampled_guarded",
    )
    return (
        {
            "label": label,
            "max_steps": max_steps,
            "tokens_seen": tokens_seen,
            "elapsed_sec": round(elapsed, 2),
            "mean_tokens_per_sec": round(tokens_seen / max(1e-6, elapsed), 1),
            "train_curve": train_losses,
            "eval": eval_res,
        },
        model,
    )


def run_tok_v4_experiment() -> int:
    p16_dir = Path("data/corpus_phase16_v1/shards")
    splits_dir = p16_dir / "splits"
    train_docs = _read_jsonl_docs(splits_dir / "train_docs.jsonl")
    val_docs = _read_jsonl_docs(splits_dir / "val_docs.jsonl")
    test_docs = _read_jsonl_docs(splits_dir / "test_docs.jsonl")

    tok_v3 = BrainstineTokenizer.load("data/corpus_phase10/tokenizer_v3.json")

    v4_root = Path("artifacts/phase17_tokenizer_v4")
    v4_tok_path = v4_root / "tokenizer_v4.json"
    v4_shards_dir = v4_root / "shards"

    if v4_tok_path.is_file():
        print(f"Loading existing Tokenizer v4 from {v4_tok_path}...", flush=True)
        tok_v4 = BrainstineTokenizerV4.load(v4_tok_path)
    else:
        print(f"Training experimental Tokenizer v4 on {len(train_docs)} train docs (zero val/test leakage)...", flush=True)
        t0 = time.perf_counter()
        tok_v4 = BrainstineTokenizerV4.train(
            (d["text"] for d in train_docs),
            vocab_size=4096,
            min_pair_freq=2,
            byte_fallback=True,
        )
        tok_v4.save(v4_tok_path)
        print(f"Trained & saved Tokenizer v4 in {time.perf_counter()-t0:.1f}s (merges={len(tok_v4.merges)}, sha={tok_v4.vocab_sha256[:16]}...)", flush=True)

    print("Measuring Tokenizer v3 vs v4 statistics on identical held-out val docs...", flush=True)
    v3_stats = _tokenizer_stats(tok_v3, val_docs, "tokenizer_v3")
    v4_stats = _tokenizer_stats(tok_v4, val_docs, "tokenizer_v4")
    print("  v3 val:", v3_stats, flush=True)
    print("  v4 val:", v4_stats, flush=True)

    print("Building isolated experimental v4 shards...", flush=True)
    _build_v4_shards(v4_shards_dir, tok_v4, train_docs, val_docs, test_docs)

    print("Running matched-compute training: v3 vs v4 (80 steps, lr=8e-4, 81,920 tok each)...", flush=True)
    res_v3, _ = _train_matched_model("matched_v3", p16_dir, tok_v3, max_steps=80, lr=8e-4, min_lr=8e-5, warmup=10)
    res_v4, _ = _train_matched_model("matched_v4", v4_shards_dir, tok_v4, max_steps=80, lr=8e-4, min_lr=8e-5, warmup=10)

    # Also compute greedy_raw surface comparison for v3 vs v4
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": str(p16_dir),
        "tokenizer_v3_stats_val": v3_stats,
        "tokenizer_v4_stats_val": v4_stats,
        "compression_gain_pct": round(
            100.0 * (1.0 - v4_stats["total_tokens"] / max(1, v3_stats["total_tokens"])), 2
        ),
        "matched_training_v3": res_v3,
        "matched_training_v4": res_v4,
    }
    out_dir = Path("artifacts/evals")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "phase17_tokenizer_v3_vs_v4.json"
    out_md = out_dir / "phase17_tokenizer_v3_vs_v4.md"
    _write_json_atomic(out_json, report)

    v3v = res_v3["eval"]["val_metrics"]
    v4v = res_v4["eval"]["val_metrics"]
    v3t = res_v3["eval"]["test_metrics"]
    v4t = res_v4["eval"]["test_metrics"]
    lines = [
        "# Brainstine Phase 17 — Tokenizer v3 vs v4 Controlled Experiment",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Compression gain (val tokens reduced by v4):** **`{report['compression_gain_pct']}%`**",
        "",
        "## 1. Tokenizer Properties (Identical Held-Out Val Docs)",
        "",
        "| Metric | Tokenizer v3 | Tokenizer v4 (Leading-Space) |",
        "| --- | ---: | ---: |",
        f"| Round-trip lossless | `{v3_stats['roundtrip_probes_passed']}` | `{v4_stats['roundtrip_probes_passed']}` |",
        f"| Total val tokens | `{v3_stats['total_tokens']:,}` | `{v4_stats['total_tokens']:,}` |",
        f"| Bytes / token | `{v3_stats['bytes_per_token']}` | `{v4_stats['bytes_per_token']}` |",
        f"| Chars / token | `{v3_stats['chars_per_token']}` | `{v4_stats['chars_per_token']}` |",
        f"| Pure standalone `' '` % | `{v3_stats['pure_space_token_pct']}%` | `{v4_stats['pure_space_token_pct']}%` |",
        f"| Vocab utilization (val) | `{v3_stats['vocab_utilization_pct']}%` | `{v4_stats['vocab_utilization_pct']}%` |",
        f"| Median doc tokens | `{v3_stats['median_doc_tokens']}` | `{v4_stats['median_doc_tokens']}` |",
        "",
        "## 2. Matched-Compute Neural Training (80 steps, `colab_starter`, 81,920 tok each)",
        "",
        "| Metric | v3 (Val / Test) | v4 (Val / Test) |",
        "| --- | ---: | ---: |",
        f"| **Bits-Per-Byte (BPB, lower=better)** | `{v3v['bits_per_byte']:.4f}` / `{v3t['bits_per_byte']:.4f}` | `{v4v['bits_per_byte']:.4f}` / `{v4t['bits_per_byte']:.4f}` |",
        f"| Loss (nats/token) | `{v3v['loss_nats']:.4f}` / `{v3t['loss_nats']:.4f}` | `{v4v['loss_nats']:.4f}` / `{v4t['loss_nats']:.4f}` |",
        f"| Perplexity | `{v3v['perplexity']:.2f}` / `{v3t['perplexity']:.2f}` | `{v4v['perplexity']:.2f}` / `{v4t['perplexity']:.2f}` |",
        f"| Acc (All tokens) | `{v3v['accuracy_all_tokens']*100:.2f}%` / `{v3t['accuracy_all_tokens']*100:.2f}%` | `{v4v['accuracy_all_tokens']*100:.2f}%` / `{v4t['accuracy_all_tokens']*100:.2f}%` |",
        f"| **Acc (Non-WS tokens)** | `{v3v['accuracy_non_whitespace']*100:.2f}%` / `{v3t['accuracy_non_whitespace']*100:.2f}%` | `{v4v['accuracy_non_whitespace']*100:.2f}%` / `{v4t['accuracy_non_whitespace']*100:.2f}%` |",
        f"| Predicted pure-space % | `{v3v['pred_pure_space_fraction']*100:.1f}%` / `{v3t['pred_pure_space_fraction']*100:.1f}%` | `{v4v['pred_pure_space_fraction']*100:.1f}%` / `{v4t['pred_pure_space_fraction']*100:.1f}%` |",
        f"| Unique tokens predicted | `{v3v['unique_tokens_predicted']}` / `{v3t['unique_tokens_predicted']}` | `{v4v['unique_tokens_predicted']}` / `{v4t['unique_tokens_predicted']}` |",
        f"| 7-task Distinct-1 / Distinct-2 | `{res_v3['eval']['generation_summary']['mean_distinct_1']}` / `{res_v3['eval']['generation_summary']['mean_distinct_2']}` | `{res_v4['eval']['generation_summary']['mean_distinct_1']}` / `{res_v4['eval']['generation_summary']['mean_distinct_2']}` |",
        f"| 7-task Keyword hit rate | `{res_v3['eval']['generation_summary']['mean_keyword_hit_rate']*100:.1f}%` | `{res_v4['eval']['generation_summary']['mean_keyword_hit_rate']*100:.1f}%` |",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    print(f"Saved: {out_json} and {out_md}", flush=True)
    return 0


def run_continue_track02() -> int:
    p16_dir = Path("data/corpus_phase16_v1/shards")
    tok_v3 = BrainstineTokenizer.load("data/corpus_phase10/tokenizer_v3.json")
    src_ckpt = Path("artifacts/runs/track02_p16_v1/brainstine_step_000064.pt")
    out_dir = Path("artifacts/runs/track02_p17_v3_continued")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Evaluating Phase 16 baseline checkpoint (step 64) on neural-only 7-task suite...", flush=True)
    m64, _ = load_model_from_checkpoint(src_ckpt, device="cpu")
    eval_64 = evaluate_neural_7tasks(
        m64, tok_v3, dataset_dir=p16_dir, label="track02_step_000064_p16_baseline", decode_mode="sampled_guarded"
    )
    del m64

    model_cfg = BrainstineConfig.colab_starter(vocab_size=tok_v3.vocab_size)
    tcfg = TrainingConfig(
        batch_size=4,
        seq_len=128,
        grad_accum_steps=2,
        learning_rate=8e-4,
        min_learning_rate=8e-5,
        warmup_steps=12,
        lr_schedule="cosine",
        weight_decay=0.1,
        max_steps=224,  # +160 continuation steps from step 64 -> 224
        eval_interval=32,
        checkpoint_interval=80,
        log_interval=16,
        seed=42,
        dataset_dir=str(p16_dir),
        tokenizer_path="data/corpus_phase10/tokenizer_v3.json",
        checkpoint_dir=str(out_dir),
        device="cpu",
        mixed_precision="none",
        isolate_documents=True,
    )

    print("Continuing Track 02 from step 64 -> 224 with reset_scheduler_on_resume=True (lr=8e-4->8e-5)...", flush=True)
    result = run_training_pipeline(
        model_config=model_cfg,
        training_config=tcfg,
        dataset_dir=p16_dir,
        checkpoint_dir=out_dir,
        tokenizer=tok_v3,
        resume_from=src_ckpt,
        reset_scheduler_on_resume=True,
        verify_checksums=True,
        check_leakage=True,
        max_val_batches=16,
        on_log=lambda e: print(
            f"[step {e['step']:03d}] loss={e['loss']:.4f} lr={e['learning_rate']:.2e} "
            f"grad={e['grad_norm']:.3f} tok/s={e['tokens_per_sec']:.1f}",
            flush=True,
        ),
        on_eval=lambda e: print(
            f"[EVAL step {e['step']:03d}] val_loss={e['val_loss']:.4f} ppl={e['val_perplexity']:.2f} acc={e['val_accuracy']:.4f}",
            flush=True,
        ),
        on_checkpoint=lambda s, p: print(f"[CKPT step {s:03d}] saved {p.name}", flush=True),
    )

    final_ckpt = Path(result.latest_checkpoint)
    integrity = verify_checkpoint_integrity(final_ckpt)
    ckpt_sha = compute_file_sha256(final_ckpt)
    m_fin, _ = load_model_from_checkpoint(final_ckpt, device="cpu")
    eval_fin = evaluate_neural_7tasks(
        m_fin, tok_v3, dataset_dir=p16_dir, label=f"track02_step_{result.final_step:06d}_p17_continued", decode_mode="sampled_guarded"
    )
    del m_fin

    comp = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(src_ckpt),
        "source_checkpoint_sha256": compute_file_sha256(src_ckpt),
        "final_checkpoint": str(final_ckpt),
        "final_checkpoint_sha256": ckpt_sha,
        "final_checkpoint_integrity": integrity,
        "run_result_summary": {
            "start_step": result.start_step,
            "final_step": result.final_step,
            "total_non_pad_tokens_seen": result.total_non_pad_tokens_seen,
            "elapsed_sec": result.elapsed_sec,
            "mean_tokens_per_sec": result.mean_tokens_per_sec,
            "stop_reason": result.stop_reason,
            "health_report": result.health_report,
        },
        "baseline_step64": eval_64,
        "continued_final": eval_fin,
    }
    eval_dir = Path("artifacts/evals")
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_dir / "phase17_track02_comparison.json"
    out_md = eval_dir / "phase17_track02_comparison.md"
    _write_json_atomic(out_json, comp)

    b_v, b_t = eval_64["val_metrics"], eval_64["test_metrics"]
    c_v, c_t = eval_fin["val_metrics"], eval_fin["test_metrics"]
    lines = [
        "# Brainstine Phase 17 — Track 02 Continuation Comparison (Neural Weights Only)",
        "",
        f"- **Generated (UTC):** `{comp['generated_at_utc']}`",
        f"- **Source (preserved untouched):** `{src_ckpt}` (`{comp['source_checkpoint_sha256'][:16]}...`)",
        f"- **Final checkpoint:** `{final_ckpt}` (`{ckpt_sha[:16]}...`, valid=`{integrity['valid']}`)",
        f"- **Steps:** `{result.start_step} -> {result.final_step}` (`{result.total_non_pad_tokens_seen:,}` cumulative non-pad tokens, `{result.mean_tokens_per_sec:.1f}` tok/s)",
        "",
        "## Before (Step 64) vs After (Step 224)",
        "",
        "| Metric | Step 64 (Val / Test) | Step 224 (Val / Test) |",
        "| --- | ---: | ---: |",
        f"| Loss (nats) | `{b_v['loss_nats']:.4f}` / `{b_t['loss_nats']:.4f}` | `{c_v['loss_nats']:.4f}` / `{c_t['loss_nats']:.4f}` |",
        f"| Perplexity | `{b_v['perplexity']:.2f}` / `{b_t['perplexity']:.2f}` | `{c_v['perplexity']:.2f}` / `{c_t['perplexity']:.2f}` |",
        f"| Bits-Per-Byte (BPB) | `{b_v['bits_per_byte']:.4f}` / `{b_t['bits_per_byte']:.4f}` | `{c_v['bits_per_byte']:.4f}` / `{c_t['bits_per_byte']:.4f}` |",
        f"| Acc (All tokens) | `{b_v['accuracy_all_tokens']*100:.2f}%` / `{b_t['accuracy_all_tokens']*100:.2f}%` | `{c_v['accuracy_all_tokens']*100:.2f}%` / `{c_t['accuracy_all_tokens']*100:.2f}%` |",
        f"| **Acc (Non-WS tokens)** | `{b_v['accuracy_non_whitespace']*100:.2f}%` / `{b_t['accuracy_non_whitespace']*100:.2f}%` | **`{c_v['accuracy_non_whitespace']*100:.2f}%` / `{c_t['accuracy_non_whitespace']*100:.2f}%`** |",
        f"| Pred pure-space % | `{b_v['pred_pure_space_fraction']*100:.1f}%` / `{b_t['pred_pure_space_fraction']*100:.1f}%` | `{c_v['pred_pure_space_fraction']*100:.1f}%` / `{c_t['pred_pure_space_fraction']*100:.1f}%` |",
        f"| Unique tokens predicted | `{b_v['unique_tokens_predicted']}` / `{b_t['unique_tokens_predicted']}` | `{c_v['unique_tokens_predicted']}` / `{c_t['unique_tokens_predicted']}` |",
        f"| Pred entropy (nats) | `{b_v['mean_pred_entropy_nats']:.4f}` / `{b_t['mean_pred_entropy_nats']:.4f}` | `{c_v['mean_pred_entropy_nats']:.4f}` / `{c_t['mean_pred_entropy_nats']:.4f}` |",
        f"| 7-task Distinct-1 / Distinct-2 | `{eval_64['generation_summary']['mean_distinct_1']}` / `{eval_64['generation_summary']['mean_distinct_2']}` | `{eval_fin['generation_summary']['mean_distinct_1']}` / `{eval_fin['generation_summary']['mean_distinct_2']}` |",
        f"| 7-task Keyword hit rate | `{eval_64['generation_summary']['mean_keyword_hit_rate']*100:.1f}%` | `{eval_fin['generation_summary']['mean_keyword_hit_rate']*100:.1f}%` |",
        "",
        "## Sample Neural-Only Continuations (Step 224)",
        "",
    ]
    for t in eval_fin["tasks"][:5]:
        cont = t["continuation"].replace("\n", "\\n")
        lines.append(f"- **`{t['task_id']}` ({t['category']}):** `{t['prompt']}` → `{cont[:140]}`")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    print(f"Saved: {out_json} and {out_md}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tok_v4", "continue_track02"), required=True)
    args = parser.parse_args()
    if args.mode == "tok_v4":
        return run_tok_v4_experiment()
    return run_continue_track02()


if __name__ == "__main__":
    raise SystemExit(main())
