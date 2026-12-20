#!/usr/bin/env python3
"""Brainstine Phase 19 — Neural Competence Evaluation, Checkpoint Selection & v3/v4 Comparison.

Modes:
  --mode eval_suite :
      1. Evaluates step-0 random init + all saved checkpoints in
         `artifacts/runs/track03_p19_p18base` and `artifacts/runs/track03_p19_v1_continued`
         on the fixed held-out Phase 19 benchmark (`brainstine/neural_eval_v2.py`) over
         `data/corpus_phase19_v1/shards`.
      2. Scores every checkpoint via multi-metric `compute_checkpoint_selection_score`
         (never assuming newest == best) and selects the best stable checkpoint.
      3. Runs 15-domain layered reporting keeping Neural, Retrieval (15/15), and
         Symbolic (15/15) strictly separate.
      4. Exercises `BrainstineInferenceEngine` end-to-end (`raw` & `instruction` modes,
         readiness report + tokenizer SHA verification) on the selected checkpoint.

  --mode tok_v4 --steps 160 :
      Controlled matched-compute comparison between production `tokenizer_v3` and
      experimental `tokenizer_v4` over identical `corpus_phase19_v1` documents and split
      boundaries, reporting all 10 required metrics without promoting v4 unless
      repeatably superior across val & test.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import resource
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.checkpoint import load_model_from_checkpoint, verify_checkpoint_integrity
from brainstine.config import BrainstineConfig, TrainingConfig, estimate_memory_bytes
from brainstine.dataset import ShardedTokenDataset
from brainstine.deployment import BrainstineInferenceEngine
from brainstine.intelligence_bench_v2 import (
    evaluate_neural_layer_15domains,
    evaluate_retrieval_layer_15domains,
    evaluate_symbolic_layer_15domains,
    render_15domain_report_markdown,
)
from brainstine.model import BrainstineLM
from brainstine.neural_eval import evaluate_neural_split_bpb
from brainstine.neural_eval_v2 import (
    NEURAL_BENCHMARK_VERSION,
    compute_checkpoint_selection_score,
    evaluate_neural_competence_v2,
    render_neural_competence_comparison_markdown,
    verify_eval_suite_not_in_train,
)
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


def _rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def run_eval_suite() -> int:
    eval_dir = ROOT / "artifacts" / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    p19_shards = ROOT / "data" / "corpus_phase19_v1" / "shards"
    kb_path = ROOT / "data" / "brainstine_knowledge.db"
    tok = BrainstineTokenizer.load(tok_path)

    # Leakage verification of v2 neural suite against Phase 19 train split
    leak_check = verify_eval_suite_not_in_train(p19_shards)
    assert leak_check["clean"], f"Eval suite leaked into train! {leak_check}"

    # Collect candidate checkpoints: step-0 random init + all saved Track 03 checkpoints
    candidates: List[Tuple[str, Optional[Path], int, int]] = [("step_000000_random_init", None, 0, 0)]
    for run_name in ("track03_p19_p18base", "track03_p19_v1_continued"):
        rdir = ROOT / "artifacts" / "runs" / run_name
        if not rdir.is_dir():
            continue
        for cp in sorted(rdir.glob("brainstine_step_*.pt")):
            integrity = verify_checkpoint_integrity(cp)
            assert integrity["valid"], f"Corrupt checkpoint: {cp}"
            step_num = int(integrity["step"])
            # Load exact non-pad tokens seen cleanly from checkpoint payload
            payload = torch.load(cp, map_location="cpu", weights_only=False)
            toks_seen = int(payload.get("total_tokens_seen") or (step_num * 1024))
            candidates.append((f"{run_name}/{cp.name}", cp, step_num, toks_seen))

    print(f"[eval_suite] Evaluating {len(candidates)} candidate states against {NEURAL_BENCHMARK_VERSION}...", flush=True)
    reports: List[Dict[str, Any]] = []
    for idx, (label, cp_path, step_num, toks_seen) in enumerate(candidates):
        if cp_path is None:
            torch.manual_seed(42)
            model = BrainstineLM(BrainstineConfig.colab_starter(vocab_size=tok.vocab_size))
            ckpt_sha = None
        else:
            model, _ = load_model_from_checkpoint(cp_path, device="cpu")
            ckpt_sha = _sha256_file(cp_path)

        # Check leakage on first evaluation only to avoid redundant JSONL scan
        rep = evaluate_neural_competence_v2(
            model,
            tok,
            p19_shards,
            label=label,
            seq_len=128,
            batch_size=4,
            max_batches=16,
            decode_mode="sampled_guarded",
            seed=2026,
            check_train_leakage=False,
        )
        rep["step"] = step_num
        rep["checkpoint_path"] = str(cp_path.relative_to(ROOT)) if cp_path else None
        rep["checkpoint_sha256"] = ckpt_sha
        rep["total_non_pad_tokens_seen"] = toks_seen
        reports.append(rep)
        sel = rep["selection_score"]
        print(
            f"  [{label}] score={sel['composite_score']:.4f} val_bpb={sel['val_bpb']:.4f} "
            f"test_bpb={sel['test_bpb']:.4f} non_ws_acc={sel['val_non_whitespace_acc']*100:.2f}% "
            f"ws={sel['val_pred_pure_space_fraction']*100:.1f}% uniq={sel['val_unique_tokens_predicted']} "
            f"stable={sel['stable_and_non_collapsed']}",
            flush=True,
        )
        del model

    baseline_rep = reports[0]
    # Objectively select highest composite score among trained, stable checkpoints
    trained_reps = [r for r in reports if r["checkpoint_path"] is not None]
    stable_trained = [r for r in trained_reps if r["selection_score"]["stable_and_non_collapsed"]]
    pool = stable_trained if stable_trained else trained_reps
    best_rep = max(pool, key=lambda r: r["selection_score"]["composite_score"])
    newest_rep = trained_reps[-1]
    best_ckpt_path = ROOT / best_rep["checkpoint_path"]

    # Also evaluate the selected best checkpoint in raw unguarded greedy mode for full honesty
    best_model, _ = load_model_from_checkpoint(best_ckpt_path, device="cpu")
    best_greedy_raw = evaluate_neural_competence_v2(
        best_model,
        tok,
        p19_shards,
        label=f"{best_rep['label']}__greedy_raw",
        seq_len=128,
        batch_size=4,
        max_batches=16,
        decode_mode="greedy_raw",
        seed=2026,
        check_train_leakage=False,
    )

    # Run 15-domain layered eval keeping Neural, Retrieval, and Symbolic strictly separate
    neural_15 = evaluate_neural_layer_15domains(
        best_model, tok, p19_shards, label=best_rep["label"], seq_len=128, batch_size=4, max_batches=16
    )
    del best_model
    retrieval_15 = evaluate_retrieval_layer_15domains(kb_path)
    symbolic_15 = evaluate_symbolic_layer_15domains()

    layered_15 = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": bool(torch.cuda.is_available()),
        "selected_checkpoint": best_rep["checkpoint_path"],
        "selected_checkpoint_sha256": best_rep["checkpoint_sha256"],
        "neural_only": neural_15,
        "retrieval_assisted": retrieval_15,
        "deterministic_symbolic": symbolic_15,
    }
    (eval_dir / "phase19_15domain_benchmark.json").write_text(json.dumps(layered_15, indent=2) + "\n", encoding="utf-8")
    (eval_dir / "phase19_15domain_benchmark.md").write_text(render_15domain_report_markdown(layered_15), encoding="utf-8")

    # Exercise BrainstineInferenceEngine end-to-end on selected checkpoint
    engine = BrainstineInferenceEngine(
        checkpoint_path=best_ckpt_path,
        tokenizer_path=tok_path,
        device="cpu",
    )
    readiness = engine.get_readiness_report()
    probe_raw = engine.generate(
        "Water freezes at zero degrees Celsius and",
        mode="raw",
        max_new_tokens=20,
        temperature=0.0,
        no_repeat_ngram_size=3,
        repetition_penalty=1.15,
    )
    probe_inst = engine.generate(
        "What is cellular respiration?",
        mode="instruction",
        max_new_tokens=24,
        temperature=0.8,
        no_repeat_ngram_size=3,
        repetition_penalty=1.1,
    )

    selection_payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_version": NEURAL_BENCHMARK_VERSION,
        "dataset_dir": str(p19_shards.relative_to(ROOT)),
        "leakage_check": leak_check,
        "note_on_prior_artifacts": (
            "No historical .pt files from Phases 16-18 exist in the repository container; "
            "evaluation covers fresh step-0 baseline + all Track 03 Phase 19 checkpoints."
        ),
        "candidates": [
            {
                "label": r["label"],
                "step": r["step"],
                "checkpoint_path": r["checkpoint_path"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "total_non_pad_tokens_seen": r["total_non_pad_tokens_seen"],
                "selection_score": r["selection_score"],
            }
            for r in reports
        ],
        "selected_best": {
            "label": best_rep["label"],
            "step": best_rep["step"],
            "checkpoint_path": best_rep["checkpoint_path"],
            "checkpoint_sha256": best_rep["checkpoint_sha256"],
            "selection_score": best_rep["selection_score"],
            "matches_newest_checkpoint": best_rep["checkpoint_path"] == newest_rep["checkpoint_path"],
        },
        "inference_engine_check": {
            "readiness": readiness,
            "probe_raw_output": probe_raw["reply"],
            "probe_instruction_output": probe_inst["reply"],
        },
    }
    (eval_dir / "phase19_checkpoint_selection.json").write_text(json.dumps(selection_payload, indent=2) + "\n", encoding="utf-8")

    comp_md = render_neural_competence_comparison_markdown(
        baseline_rep,
        best_rep,
        title="Brainstine Phase 19 — Neural Competence Benchmark (v2) Baseline vs Best Selected Checkpoint",
    )
    comp_json = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": bool(torch.cuda.is_available()),
        "leakage_check": leak_check,
        "baseline_step0": baseline_rep,
        "best_selected_sampled_guarded": best_rep,
        "best_selected_greedy_raw": best_greedy_raw,
        "all_candidates_summary": selection_payload["candidates"],
        "inference_engine_check": selection_payload["inference_engine_check"],
    }
    (eval_dir / "phase19_neural_competence_eval.json").write_text(json.dumps(comp_json, indent=2) + "\n", encoding="utf-8")
    (eval_dir / "phase19_neural_competence_eval.md").write_text(comp_md, encoding="utf-8")

    print("=== PHASE 19 NEURAL EVALUATION & CHECKPOINT SELECTION COMPLETE ===", flush=True)
    print(f"  Best checkpoint : {best_rep['checkpoint_path']} (step {best_rep['step']}, score={best_rep['selection_score']['composite_score']:.4f})", flush=True)
    print(f"  Best SHA-256    : {best_rep['checkpoint_sha256']}", flush=True)
    print(f"  15-Domain Layer : Retrieval={retrieval_15['passed']}/{retrieval_15['total']} | Symbolic={symbolic_15['passed']}/{symbolic_15['total']}", flush=True)
    print(f"  InferenceReady  : {readiness['model_loaded']} | tok_match={readiness['tokenizer_vocab_sha256'] == tok.vocab_sha256}", flush=True)
    return 0


def _train_matched_v_model(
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
    warmup: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = BrainstineConfig.colab_starter(vocab_size=tokenizer.vocab_size)
    param_count = sum(p.numel() for p in BrainstineLM(cfg).parameters() if p.requires_grad)
    mem_est = estimate_memory_bytes(cfg, batch_size=batch_size, seq_len=seq_len, precision_bytes=4)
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
                max_grad_norm=1.0,
                ignore_index=tokenizer.pad_token_id,
                isolate_documents=True,
                scheduler=scheduler,
            )
            tokens_seen += int(sm.num_non_pad_tokens)
            if step in (1, 40, 80, 120, steps):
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
    comp_eval = evaluate_neural_competence_v2(
        model, tokenizer, dataset_dir, label=label, seq_len=seq_len, batch_size=batch_size, max_batches=16, decode_mode="sampled_guarded", seed=2026
    )
    bpt = float(val_m["bytes_per_token"])
    del model
    return {
        "label": label,
        "format_version": tokenizer.format_version,
        "vocab_size": tokenizer.vocab_size,
        "vocab_sha256": tokenizer.vocab_sha256,
        "trainable_params": param_count,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "utf8_bytes_seen_est": round(tokens_seen * bpt, 1),
        "elapsed_sec": round(elapsed, 2),
        "mean_tokens_per_sec": round(tokens_seen / max(1e-6, elapsed), 1),
        "mean_utf8_bytes_per_sec": round((tokens_seen * bpt) / max(1e-6, elapsed), 1),
        "estimated_memory_mib": mem_est["estimated_total_mib"],
        "process_rss_mib": _rss_mib(),
        "train_curve": curve,
        "val_metrics": val_m,
        "test_metrics": test_m,
        "generation_summary": comp_eval["overall_generation"],
        "sample_outputs": comp_eval["cases"][:5],
    }


def run_tok_v4_phase19(steps: int = 160, prepare_only: bool = False) -> int:
    splits_dir = ROOT / "data" / "corpus_phase19_v1" / "shards" / "splits"
    v3_shards = ROOT / "data" / "corpus_phase19_v1" / "shards"
    v3_tok = BrainstineTokenizer.load(ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json")

    exp_dir = ROOT / "artifacts" / "phase19_tokenizer_v4"
    exp_dir.mkdir(parents=True, exist_ok=True)
    tok_v4_path = exp_dir / "tokenizer_v4_p19.json"

    def _load_split(name: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with (splits_dir / f"{name}_docs.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    out.append(json.loads(s))
        return out

    if tok_v4_path.is_file():
        tok_v4 = BrainstineTokenizerV4.load(tok_v4_path)
    else:
        # Stratified train subset (every 3rd doc = ~1,963 diverse train docs across all 49 subjects)
        # gives fast BPE training (~15s) strictly inside the train split while keeping zero val/test leakage.
        all_train = _load_split("train")
        bpe_sample = [d["text"] for idx, d in enumerate(all_train) if idx % 3 == 0]
        print(f"[tok_v4] Training Tokenizer v4 on {len(bpe_sample)}/{len(all_train)} stratified Phase 19 train docs...", flush=True)
        t0 = time.perf_counter()
        tok_v4 = BrainstineTokenizerV4.train(bpe_sample, vocab_size=4096, min_pair_freq=3)
        tok_v4.save(tok_v4_path)
        print(f"[tok_v4] Trained v4 in {time.perf_counter()-t0:.1f}s (merges={len(tok_v4.merges)}, sha={tok_v4.vocab_sha256[:12]})", flush=True)

    v4_shards = exp_dir / "shards"
    if not (v4_shards / "manifest.json").is_file():
        print("[tok_v4] Building isolated v4 shards from identical corpus_phase19_v1 splits...", flush=True)
        t0 = time.perf_counter()
        _build_v4_shards(v4_shards, tok_v4, _load_split("train"), _load_split("val"), _load_split("test"))
        print(f"[tok_v4] Built v4 shards in {time.perf_counter()-t0:.1f}s", flush=True)

    v3_m = json.loads((v3_shards / "manifest.json").read_text(encoding="utf-8"))
    v4_m = json.loads((v4_shards / "manifest.json").read_text(encoding="utf-8"))
    v3_train_toks = int(v3_m["total_train_tokens"])
    v4_train_toks = int(v4_m["total_train_tokens"])
    compression_ratio = round(v3_train_toks / max(1, v4_train_toks), 4)
    print(
        f"[tok_v4] Corpus tokenization equivalence: v3_train={v3_train_toks:,} vs v4_train={v4_train_toks:,} "
        f"(v3/v4 token ratio={compression_ratio:.4f}x fewer tokens needed by v4)",
        flush=True,
    )
    if prepare_only:
        return 0

    print(f"[tok_v4] Running matched-compute {steps}-step comparison on corpus_phase19_v1...", flush=True)
    res_v3 = _train_matched_v_model(label="p19_v3", dataset_dir=v3_shards, tokenizer=v3_tok, steps=steps, seed=42)
    res_v4 = _train_matched_v_model(label="p19_v4", dataset_dir=v4_shards, tokenizer=tok_v4, steps=steps, seed=42)

    v3_val_bpb = res_v3["val_metrics"]["bits_per_byte"]
    v4_val_bpb = res_v4["val_metrics"]["bits_per_byte"]
    v3_test_bpb = res_v3["test_metrics"]["bits_per_byte"]
    v4_test_bpb = res_v4["test_metrics"]["bits_per_byte"]
    v4_beats_both = (v4_val_bpb < v3_val_bpb - 0.02) and (v4_test_bpb < v3_test_bpb - 0.02)
    verdict = (
        "inconclusive_single_seed_keep_v3_production"
        if (v4_val_bpb < v3_val_bpb) != (v4_test_bpb < v3_test_bpb) or not v4_beats_both
        else "v4_promising_requires_multiseed_gpu_confirmation_before_promotion"
    )

    report = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": bool(torch.cuda.is_available()),
        "dataset_source": "data/corpus_phase19_v1/shards",
        "steps_each": steps,
        "tokens_per_step": 1024,
        "corpus_token_efficiency": {
            "v3_train_tokens": v3_train_toks,
            "v4_train_tokens": v4_train_toks,
            "v3_val_tokens": int(v3_m["total_val_tokens"]),
            "v4_val_tokens": int(v4_m["total_val_tokens"]),
            "v3_to_v4_train_token_ratio": compression_ratio,
        },
        "v3": res_v3,
        "v4": res_v4,
        "production_decision": "keep_tokenizer_v3_as_production",
        "experimental_verdict": verdict,
    }
    eval_dir = ROOT / "artifacts" / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "phase19_tokenizer_v3_vs_v4.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        f"# Brainstine Phase 19 — Controlled Tokenizer v3 vs v4 Comparison ({steps} Steps)",
        "",
        f"- **Dataset:** `data/corpus_phase19_v1/shards` (`5,888` train / `318` val / `213` test identical docs)",
        f"- **Compute:** `{steps}` steps each (`{steps*1024:,}` tok/run, `lr=1e-3→1e-4`, CPU, seed=42)",
        f"- **Corpus Token Efficiency:** `v3` = `{v3_train_toks:,}` train toks | `v4` = `{v4_train_toks:,}` train toks (`{compression_ratio:.3f}x` higher compression)",
        f"- **Production Policy Decision:** `{report['production_decision']}` (`verdict={verdict}`)",
        "",
        "| Metric | v3 (Val / Test) | v4 (Val / Test) |",
        "| --- | ---: | ---: |",
        f"| **Bits-Per-Byte (BPB, lower=better)** | `{res_v3['val_metrics']['bits_per_byte']:.4f}` / `{res_v3['test_metrics']['bits_per_byte']:.4f}` | `{res_v4['val_metrics']['bits_per_byte']:.4f}` / `{res_v4['test_metrics']['bits_per_byte']:.4f}` |",
        f"| Loss (nats/tok) | `{res_v3['val_metrics']['loss_nats']:.4f}` / `{res_v3['test_metrics']['loss_nats']:.4f}` | `{res_v4['val_metrics']['loss_nats']:.4f}` / `{res_v4['test_metrics']['loss_nats']:.4f}` |",
        f"| Perplexity | `{res_v3['val_metrics']['perplexity']:.2f}` / `{res_v3['test_metrics']['perplexity']:.2f}` | `{res_v4['val_metrics']['perplexity']:.2f}` / `{res_v4['test_metrics']['perplexity']:.2f}` |",
        f"| Non-whitespace accuracy | `{res_v3['val_metrics']['accuracy_non_whitespace']*100:.2f}%` / `{res_v3['test_metrics']['accuracy_non_whitespace']*100:.2f}%` | `{res_v4['val_metrics']['accuracy_non_whitespace']*100:.2f}%` / `{res_v4['test_metrics']['accuracy_non_whitespace']*100:.2f}%` |",
        f"| Predicted pure-space % | `{res_v3['val_metrics']['pred_pure_space_fraction']*100:.1f}%` / `{res_v3['test_metrics']['pred_pure_space_fraction']*100:.1f}%` | `{res_v4['val_metrics']['pred_pure_space_fraction']*100:.1f}%` / `{res_v4['test_metrics']['pred_pure_space_fraction']*100:.1f}%` |",
        f"| Unique tokens predicted | `{res_v3['val_metrics']['unique_tokens_predicted']}` / `{res_v3['test_metrics']['unique_tokens_predicted']}` | `{res_v4['val_metrics']['unique_tokens_predicted']}` / `{res_v4['test_metrics']['unique_tokens_predicted']}` |",
        f"| Generation Keyword Hit / Distinct-1 / Rep-3 | `{res_v3['generation_summary']['mean_keyword_hit_rate']*100:.1f}%` / `{res_v3['generation_summary']['mean_distinct_1']:.3f}` / `{res_v3['generation_summary']['mean_repeated_word_trigram_rate']:.3f}` | `{res_v4['generation_summary']['mean_keyword_hit_rate']*100:.1f}%` / `{res_v4['generation_summary']['mean_distinct_1']:.3f}` / `{res_v4['generation_summary']['mean_repeated_word_trigram_rate']:.3f}` |",
        f"| Throughput (tok/s & bytes/s) | `{res_v3['mean_tokens_per_sec']:.1f} tok/s` (`{res_v3['mean_utf8_bytes_per_sec']:.0f} B/s`) | `{res_v4['mean_tokens_per_sec']:.1f} tok/s` (`{res_v4['mean_utf8_bytes_per_sec']:.0f} B/s`) |",
        f"| Memory (Est MiB / Process RSS MiB) | `{res_v3['estimated_memory_mib']:.1f}` / `{res_v3['process_rss_mib']:.1f}` | `{res_v4['estimated_memory_mib']:.1f}` / `{res_v4['process_rss_mib']:.1f}` |",
        f"| Bytes-per-token / UTF-8 Bytes Seen | `{res_v3['val_metrics']['bytes_per_token']:.3f}` / `{res_v3['utf8_bytes_seen_est']:,.0f}` | `{res_v4['val_metrics']['bytes_per_token']:.3f}` / `{res_v4['utf8_bytes_seen_est']:,.0f}` |",
        "",
    ]
    (eval_dir / "phase19_tokenizer_v3_vs_v4.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Brainstine Phase 19 Evaluation & Tokenizer v3/v4 Runner")
    p.add_argument("--mode", choices=("eval_suite", "tok_v4"), required=True)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.mode == "eval_suite":
        return run_eval_suite()
    return run_tok_v4_phase19(steps=args.steps, prepare_only=args.prepare_only)


if __name__ == "__main__":
    raise SystemExit(main())
