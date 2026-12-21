#!/usr/bin/env python3
"""Stage 4: Multi-Tier LM Scaling Progression, Multi-Seed V3 vs V4 Resolution & Frontier Readiness."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)

from brainstine.benchmark_49subjects import evaluate_49_subject_benchmark
from brainstine.frontier_distributed import (
    build_parallelism_plan,
    load_sharded_state_dict,
    run_single_process_distributed_smoke_test,
    save_sharded_state_dict,
)
from brainstine.frontier_lm import (
    FrontierDenseConfig,
    FrontierDenseLM,
    FrontierMoEConfig,
    FrontierMoELM,
    estimate_frontier_dense_params,
    estimate_frontier_memory_gib,
    estimate_frontier_moe_params,
)
from brainstine.frontier_train import (
    FrontierTrainConfig,
    detect_hardware_profile,
    find_max_safe_micro_batch,
    load_verified_checkpoint,
    train_frontier_lm,
    verify_checkpoint_integrity,
)
from brainstine.lm_v2 import BrainstineLMv2, BrainstineLMv2Config, estimate_lm_v2_memory_gib, estimate_lm_v2_params
from brainstine.neural_eval_stage1 import _detect_standalone_space_id
from brainstine.stratified_sampling import (
    build_windows_from_docs,
    load_verified_corpus_splits,
    select_stratified_subset,
)
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

OUT_DIR = ROOT / "artifacts" / "major_execution_v2"
RUNS_DIR = OUT_DIR / "lm_runs"
TOK_V3_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
TOK_V4_PATH = ROOT / "data" / "corpus_v2_20m" / "tokenizer_v4.json"


def _compute_split_bpb(metrics: Dict[str, Any], mean_bytes_per_tok: float) -> float:
    loss = float(metrics.get("loss") or 10.0)
    bpt = loss / math.log(2.0)
    return round(bpt / max(1e-6, mean_bytes_per_tok), 4)


def _measure_moe_routing(model: FrontierMoELM, windows: List[torch.Tensor]) -> Dict[str, Any]:
    if not windows:
        return {}
    model.eval()
    batch = torch.stack(windows[:4])
    with torch.no_grad():
        out = model(batch)
    stats = out.get("routing_stats") or []
    if not stats:
        return {}
    exec_counts = [int(s.get("executed_experts", 0)) for s in stats]
    min_loads = [int(s.get("min_load", 0)) for s in stats]
    max_loads = [int(s.get("max_load", 0)) for s in stats]
    aux_vals = [float(s.get("aux_loss", 0.0)) for s in stats]
    return {
        "n_layers": len(stats),
        "n_experts_per_layer": int(model.config.n_experts),
        "n_active_per_token": int(model.config.n_active_experts),
        "mean_executed_experts_per_layer": round(sum(exec_counts) / len(exec_counts), 2),
        "min_token_load": min(min_loads),
        "max_token_load": max(max_loads),
        "mean_aux_loss": round(sum(aux_vals) / len(aux_vals), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    hw = detect_hardware_profile()
    print(f"[Stage4] Hardware: {hw['device_selected']} | CPUs={hw['cpu_count']} | RAM={hw['ram_available_gib']} GiB", flush=True)

    tok_v3 = BrainstineTokenizer.load(TOK_V3_PATH)
    tok_v4 = BrainstineTokenizerV4.load(TOK_V4_PATH)
    sp_id_v3 = _detect_standalone_space_id(tok_v3)
    sp_id_v4 = _detect_standalone_space_id(tok_v4)

    # Load unified 49-subject corpus pool (P19 + C1B + corpus_v2_20m)
    pools, pool_audit = load_verified_corpus_splits(
        include_c1b=True,
        extra_splits_dirs=[ROOT / "data" / "corpus_v2_20m" / "splits"],
    )
    train_docs, train_man = select_stratified_subset(pools["train"], 980, seed=42, split_label="train")
    val_docs, val_man = select_stratified_subset(pools["val"], 196, seed=42, split_label="val")
    test_docs, test_man = select_stratified_subset(pools["test"], 196, seed=42, split_label="test")
    print(
        f"[Stage4] Stratified subsets (49-subject): train={len(train_docs)} ({train_man['subjects_covered']}/49), "
        f"val={len(val_docs)} ({val_man['subjects_covered']}/49), test={len(test_docs)} ({test_man['subjects_covered']}/49)",
        flush=True,
    )

    seq_len = 96
    w_train_v3, s_train_v3, st_tr_v3 = build_windows_from_docs(train_docs, tok_v3, seq_len=seq_len, pad_token_id=tok_v3.pad_token_id, max_windows_per_doc=2)
    w_val_v3, _, st_va_v3 = build_windows_from_docs(val_docs, tok_v3, seq_len=seq_len, pad_token_id=tok_v3.pad_token_id, max_windows_per_doc=2)
    w_test_v3, _, st_te_v3 = build_windows_from_docs(test_docs, tok_v3, seq_len=seq_len, pad_token_id=tok_v3.pad_token_id, max_windows_per_doc=2)

    w_train_v4, s_train_v4, st_tr_v4 = build_windows_from_docs(train_docs, tok_v4, seq_len=seq_len, pad_token_id=tok_v4.pad_token_id, max_windows_per_doc=2)
    w_val_v4, _, st_va_v4 = build_windows_from_docs(val_docs, tok_v4, seq_len=seq_len, pad_token_id=tok_v4.pad_token_id, max_windows_per_doc=2)
    w_test_v4, _, st_te_v4 = build_windows_from_docs(test_docs, tok_v4, seq_len=seq_len, pad_token_id=tok_v4.pad_token_id, max_windows_per_doc=2)

    print(
        f"[Stage4] Tokenization comparison -> V3 train_wins={len(w_train_v3)} ({st_tr_v3['mean_bytes_per_token']} B/tok) | "
        f"V4 train_wins={len(w_train_v4)} ({st_tr_v4['mean_bytes_per_token']} B/tok)",
        flush=True,
    )

    # =========================================================================
    # PART A: Multi-Seed Matched-Compute V3 vs V4 Study (Dense 2 seeds + MoE)
    # =========================================================================
    tok_study_runs: List[Dict[str, Any]] = []
    study_specs = [
        ("v3", "dense", 42, 160, tok_v3, sp_id_v3, w_train_v3, s_train_v3, w_val_v3, w_test_v3, st_va_v3, st_te_v3),
        ("v4", "dense", 42, 160, tok_v4, sp_id_v4, w_train_v4, s_train_v4, w_val_v4, w_test_v4, st_va_v4, st_te_v4),
        ("v3", "dense", 137, 160, tok_v3, sp_id_v3, w_train_v3, s_train_v3, w_val_v3, w_test_v3, st_va_v3, st_te_v3),
        ("v4", "dense", 137, 160, tok_v4, sp_id_v4, w_train_v4, s_train_v4, w_val_v4, w_test_v4, st_va_v4, st_te_v4),
        ("v3", "moe", 42, 140, tok_v3, sp_id_v3, w_train_v3, s_train_v3, w_val_v3, w_test_v3, st_va_v3, st_te_v3),
        ("v4", "moe", 42, 140, tok_v4, sp_id_v4, w_train_v4, s_train_v4, w_val_v4, w_test_v4, st_va_v4, st_te_v4),
    ]

    for tok_ver, kind, seed, steps, tok, sp_id, w_tr, s_tr, w_va, w_te, st_va, st_te in study_specs:
        torch.manual_seed(seed)
        if kind == "dense":
            cfg_m = FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size)
            model = FrontierDenseLM(cfg_m)
            params = model.count_parameters()
            active_params = params
        else:
            cfg_m = FrontierMoEConfig.dev_small(vocab_size=tok.vocab_size)
            model = FrontierMoELM(cfg_m)
            pc = model.count_parameters()
            params = pc["total_params"]
            active_params = pc["active_params_per_token"]

        run_name = f"tokstudy_{tok_ver}_{kind}_s{seed}"
        tcfg = FrontierTrainConfig(
            run_name=run_name,
            model_kind=kind,
            max_steps=steps,
            eval_every=40,
            save_every=steps,
            micro_batch_size=2,
            grad_accum_steps=2,
            seq_len=seq_len,
            lr=5e-4,
            min_lr=5e-5,
            warmup_steps=16,
            lr_schedule="cosine",
            seed=seed,
            pad_token_id=tok.pad_token_id,
            space_token_id=sp_id,
            balance_subjects=True,
            output_dir=str(RUNS_DIR),
        )
        summary = train_frontier_lm(model, w_tr, w_va, w_te, tcfg, train_subjects=s_tr)
        # Load best checkpoint if available for fair eval
        best_meta = summary.get("best_checkpoint") or summary["checkpoint"]
        load_verified_checkpoint(best_meta["checkpoint_path"], model, expected_vocab_size=tok.vocab_size, expected_model_kind=kind)
        bench = evaluate_49_subject_benchmark(model, tok, model_label=run_name, max_new_tokens=16)

        val_bpb = _compute_split_bpb(summary["val_metrics"], st_va["mean_bytes_per_token"])
        test_bpb = _compute_split_bpb(summary["test_metrics"], st_te["mean_bytes_per_token"])
        rec = {
            "run_name": run_name,
            "tokenizer": tok_ver,
            "model_kind": kind,
            "seed": seed,
            "steps": steps,
            "total_params": params,
            "active_params": active_params,
            "bytes_per_token_val": st_va["mean_bytes_per_token"],
            "bytes_per_token_test": st_te["mean_bytes_per_token"],
            "first_train_loss": summary["first_train_loss"],
            "final_train_loss": summary["final_train_loss"],
            "val_loss": summary["val_metrics"]["loss"],
            "val_non_space_ppl": summary["val_metrics"]["non_space_ppl"],
            "test_loss": summary["test_metrics"]["loss"],
            "test_non_space_ppl": summary["test_metrics"]["non_space_ppl"],
            "val_bpb": val_bpb,
            "test_bpb": test_bpb,
            "bench_49_non_space_ppl": bench["fluency_and_likelihood"]["non_space_ppl"],
            "bench_49_bpb": bench["fluency_and_likelihood"]["bits_per_byte"],
            "bench_49_pure_space_rate": bench["fluency_and_likelihood"]["predicted_pure_space_rate"],
            "bench_49_greedy_rep3": bench["fluency_and_likelihood"]["greedy_rep3_rate"],
            "bench_49_controlled_rep3": bench["fluency_and_likelihood"]["controlled_rep3_rate"],
            "bench_49_controlled_distinct": bench["fluency_and_likelihood"]["controlled_distinct_ratio"],
            "bench_49_greedy_hits": bench["factual_and_task_competence"]["greedy_keyword_hits"],
            "bench_49_controlled_hits": bench["factual_and_task_competence"]["controlled_keyword_hits"],
            "checkpoint": best_meta,
            "elapsed_seconds": summary["elapsed_seconds"],
        }
        tok_study_runs.append(rec)
        print(
            f"[TokStudy] {run_name}: train {rec['first_train_loss']}->{rec['final_train_loss']} | "
            f"val_bpb={val_bpb} | test_bpb={test_bpb} | nsPPL={rec['test_non_space_ppl']} | space_rate={rec['bench_49_pure_space_rate']}",
            flush=True,
        )

    v3_runs = [r for r in tok_study_runs if r["tokenizer"] == "v3"]
    v4_runs = [r for r in tok_study_runs if r["tokenizer"] == "v4"]
    v3_mean_test_bpb = round(sum(r["test_bpb"] for r in v3_runs) / len(v3_runs), 4)
    v4_mean_test_bpb = round(sum(r["test_bpb"] for r in v4_runs) / len(v4_runs), 4)
    v3_mean_val_bpb = round(sum(r["val_bpb"] for r in v3_runs) / len(v3_runs), 4)
    v4_mean_val_bpb = round(sum(r["val_bpb"] for r in v4_runs) / len(v4_runs), 4)
    v3_mean_rep3 = round(sum(r["bench_49_controlled_rep3"] for r in v3_runs) / len(v3_runs), 4)
    v4_mean_rep3 = round(sum(r["bench_49_controlled_rep3"] for r in v4_runs) / len(v4_runs), 4)

    v4_better_bpb = v4_mean_test_bpb < v3_mean_test_bpb
    tok_decision = {
        "v3_mean_val_bpb": v3_mean_val_bpb,
        "v4_mean_val_bpb": v4_mean_val_bpb,
        "v3_mean_test_bpb": v3_mean_test_bpb,
        "v4_mean_test_bpb": v4_mean_test_bpb,
        "v3_mean_controlled_rep3": v3_mean_rep3,
        "v4_mean_controlled_rep3": v4_mean_rep3,
        "v3_bytes_per_token": st_te_v3["mean_bytes_per_token"],
        "v4_bytes_per_token": st_te_v4["mean_bytes_per_token"],
        "compression_gain_v4_over_v3_pct": round(((st_te_v4["mean_bytes_per_token"] / st_te_v3["mean_bytes_per_token"]) - 1.0) * 100.0, 2),
        "decision": (
            "Retain V3 as official historical baseline tokenizer for P19/C1B/V2_20M comparability, "
            "AND promote V4 as recommended next-generation experimental candidate (higher bytes/token & competitive BPB) — "
            "NOT replacing V3 silently."
            if v4_better_bpb or st_te_v4["mean_bytes_per_token"] > st_te_v3["mean_bytes_per_token"] * 1.15
            else "Keep V3 as default production tokenizer; V4 remains experimental-only because V3 achieves superior held-out BPB."
        ),
        "production_tokenizer_unchanged": "brainstine_bpe_v3",
    }

    # =========================================================================
    # PART B: Scaled CPU Progression (Dense Medium, MoE 5A vs 8A, LMv2 Resume)
    # =========================================================================
    progression_runs: List[Dict[str, Any]] = []

    # 1. Dense Medium (13.97M, 8L/384D, GQA 8Q/2KV) with seq_len warmup + WSD + activation checkpointing
    torch.manual_seed(42)
    m_dense_med = FrontierDenseLM(FrontierDenseConfig.dev_medium(vocab_size=tok_v3.vocab_size, context_length=128))
    probe_dense_med = find_max_safe_micro_batch(m_dense_med, seq_len=96, candidates=(1, 2, 4), vocab_size=tok_v3.vocab_size)
    tcfg_dm = FrontierTrainConfig(
        run_name="scale_dense_dev_medium_wsd",
        model_kind="dense",
        max_steps=80,
        eval_every=20,
        save_every=80,
        micro_batch_size=2,
        grad_accum_steps=2,
        seq_len=seq_len,
        initial_seq_len=48,
        seq_len_warmup_steps=24,
        lr=4e-4,
        min_lr=4e-5,
        warmup_steps=8,
        lr_schedule="wsd",
        activation_checkpointing=True,
        seed=42,
        pad_token_id=tok_v3.pad_token_id,
        space_token_id=sp_id_v3,
        balance_subjects=True,
        output_dir=str(RUNS_DIR),
    )
    sum_dm = train_frontier_lm(m_dense_med, w_train_v3, w_val_v3, w_test_v3, tcfg_dm, train_subjects=s_train_v3)
    best_dm = sum_dm.get("best_checkpoint") or sum_dm["checkpoint"]
    load_verified_checkpoint(best_dm["checkpoint_path"], m_dense_med, expected_vocab_size=tok_v3.vocab_size, expected_model_kind="dense")
    bench_dm = evaluate_49_subject_benchmark(m_dense_med, tok_v3, model_label="scale_dense_dev_medium_wsd", max_new_tokens=16)
    progression_runs.append({
        "tier": "dense_dev_medium_8L_384D_gqa",
        "total_params": m_dense_med.count_parameters(),
        "active_params": m_dense_med.count_parameters(),
        "safe_micro_batch_probe": probe_dense_med,
        "train_summary": {k: v for k, v in sum_dm.items() if k != "history"},
        "val_bpb": _compute_split_bpb(sum_dm["val_metrics"], st_va_v3["mean_bytes_per_token"]),
        "test_bpb": _compute_split_bpb(sum_dm["test_metrics"], st_te_v3["mean_bytes_per_token"]),
        "benchmark_49": {
            "fluency": bench_dm["fluency_and_likelihood"],
            "competence": bench_dm["factual_and_task_competence"],
            "selected_samples": bench_dm["selected_samples"],
        },
    })
    print(f"[Prog] Dense Medium (13.97M): loss {sum_dm['first_train_loss']}->{sum_dm['final_train_loss']} | test_nsPPL={sum_dm['test_metrics']['non_space_ppl']}", flush=True)

    # 2. Sparse MoE Medium 16E/5A vs 16E/8A routing & efficiency study
    for n_act in (5, 8):
        torch.manual_seed(42)
        m_moe_med = FrontierMoELM(FrontierMoEConfig.dev_medium(vocab_size=tok_v3.vocab_size, context_length=128, n_active_experts=n_act))
        pc_mm = m_moe_med.count_parameters()
        rname = f"scale_moe_dev_medium_16e_{n_act}a"
        tcfg_mm = FrontierTrainConfig(
            run_name=rname,
            model_kind="moe",
            max_steps=70,
            eval_every=35,
            save_every=70,
            micro_batch_size=2,
            grad_accum_steps=2,
            seq_len=seq_len,
            lr=4e-4,
            min_lr=4e-5,
            warmup_steps=8,
            lr_schedule="wsd",
            activation_checkpointing=False,
            seed=42,
            pad_token_id=tok_v3.pad_token_id,
            space_token_id=sp_id_v3,
            balance_subjects=True,
            output_dir=str(RUNS_DIR),
        )
        sum_mm = train_frontier_lm(m_moe_med, w_train_v3, w_val_v3, w_test_v3, tcfg_mm, train_subjects=s_train_v3)
        best_mm = sum_mm.get("best_checkpoint") or sum_mm["checkpoint"]
        load_verified_checkpoint(best_mm["checkpoint_path"], m_moe_med, expected_vocab_size=tok_v3.vocab_size, expected_model_kind="moe")
        routing_mm = _measure_moe_routing(m_moe_med, w_val_v3)
        bench_mm = evaluate_49_subject_benchmark(m_moe_med, tok_v3, model_label=rname, max_new_tokens=16)
        progression_runs.append({
            "tier": f"moe_dev_medium_16e_{n_act}a",
            "total_params": pc_mm["total_params"],
            "active_params": pc_mm["active_params_per_token"],
            "routing_diagnostics": routing_mm,
            "train_summary": {k: v for k, v in sum_mm.items() if k != "history"},
            "val_bpb": _compute_split_bpb(sum_mm["val_metrics"], st_va_v3["mean_bytes_per_token"]),
            "test_bpb": _compute_split_bpb(sum_mm["test_metrics"], st_te_v3["mean_bytes_per_token"]),
            "benchmark_49": {
                "fluency": bench_mm["fluency_and_likelihood"],
                "competence": bench_mm["factual_and_task_competence"],
                "selected_samples": bench_mm["selected_samples"],
            },
        })
        print(
            f"[Prog] MoE Medium 16E/{n_act}A (total={pc_mm['total_params']:,}, act={pc_mm['active_params_per_token']:,}): "
            f"loss {sum_mm['first_train_loss']}->{sum_mm['final_train_loss']} | routing={routing_mm}",
            flush=True,
        )

    # 3. BrainstineLMv2 small_local (RoPE+RMSNorm+MHA) + SHA-256 deterministic resume test (0->70->140)
    torch.manual_seed(42)
    m_v2 = BrainstineLMv2(BrainstineLMv2Config.small_local(vocab_size=tok_v3.vocab_size))
    tcfg_v2_p1 = FrontierTrainConfig(
        run_name="scale_lm_v2_small_local",
        model_kind="dense",
        max_steps=70,
        eval_every=35,
        save_every=70,
        micro_batch_size=2,
        grad_accum_steps=2,
        seq_len=seq_len,
        lr=4e-4,
        min_lr=4e-5,
        warmup_steps=10,
        lr_schedule="wsd",
        seed=42,
        pad_token_id=tok_v3.pad_token_id,
        space_token_id=sp_id_v3,
        balance_subjects=True,
        output_dir=str(RUNS_DIR),
    )
    sum_v2_p1 = train_frontier_lm(m_v2, w_train_v3, w_val_v3, w_test_v3, tcfg_v2_p1, train_subjects=s_train_v3)
    resume_ckpt = Path(sum_v2_p1["checkpoint"]["checkpoint_path"])
    resume_integrity = verify_checkpoint_integrity(resume_ckpt)

    tcfg_v2_p2 = FrontierTrainConfig(
        run_name="scale_lm_v2_small_local",
        model_kind="dense",
        max_steps=140,
        eval_every=35,
        save_every=140,
        micro_batch_size=2,
        grad_accum_steps=2,
        seq_len=seq_len,
        lr=4e-4,
        min_lr=4e-5,
        warmup_steps=10,
        lr_schedule="wsd",
        seed=42,
        pad_token_id=tok_v3.pad_token_id,
        space_token_id=sp_id_v3,
        balance_subjects=True,
        output_dir=str(RUNS_DIR),
    )
    sum_v2_p2 = train_frontier_lm(m_v2, w_train_v3, w_val_v3, w_test_v3, tcfg_v2_p2, train_subjects=s_train_v3, resume_from=resume_ckpt)
    bench_v2 = evaluate_49_subject_benchmark(m_v2, tok_v3, model_label="scale_lm_v2_small_local_140", max_new_tokens=16)
    progression_runs.append({
        "tier": "brainstine_lm_v2_small_local_rope_rmsnorm",
        "total_params": m_v2.count_parameters(),
        "active_params": m_v2.count_parameters(),
        "resume_check": {
            "resumed_from_step": sum_v2_p2["resumed_from_step"],
            "steps_completed": sum_v2_p2["steps_completed"],
            "checkpoint_integrity_valid": resume_integrity["valid"],
            "p1_final_val_loss": sum_v2_p1["val_metrics"]["loss"],
            "p2_final_val_loss": sum_v2_p2["val_metrics"]["loss"],
        },
        "train_summary": {k: v for k, v in sum_v2_p2.items() if k != "history"},
        "val_bpb": _compute_split_bpb(sum_v2_p2["val_metrics"], st_va_v3["mean_bytes_per_token"]),
        "test_bpb": _compute_split_bpb(sum_v2_p2["test_metrics"], st_te_v3["mean_bytes_per_token"]),
        "benchmark_49": {
            "fluency": bench_v2["fluency_and_likelihood"],
            "competence": bench_v2["factual_and_task_competence"],
            "selected_samples": bench_v2["selected_samples"],
        },
    })
    print(
        f"[Prog] LMv2 Small Local (5.77M, resumed 70->140): val_loss {sum_v2_p1['val_metrics']['loss']}->{sum_v2_p2['val_metrics']['loss']} | "
        f"test_nsPPL={sum_v2_p2['test_metrics']['non_space_ppl']}",
        flush=True,
    )

    # =========================================================================
    # PART C: Meta-Device Frontier Architecture Verification & Distributed Smoke Test
    # =========================================================================
    frontier_checks: Dict[str, Any] = {}
    with torch.device("meta"):
        m_4b = BrainstineLMv2(BrainstineLMv2Config.brainstine_4b())
        m_70b = FrontierDenseLM(FrontierDenseConfig.dense_70b())
        m_200b_8a = FrontierMoELM(FrontierMoEConfig.moe_200b_64e_8a())
        m_200b_5a = FrontierMoELM(FrontierMoEConfig.moe_200b_top5_20b_active())
        m_c125 = FrontierDenseLM(FrontierDenseConfig.colab_125m(vocab_size=tok_v3.vocab_size))

    frontier_checks["brainstine_lm_v2_4b"] = {
        "meta_device_verified_params": m_4b.count_parameters(),
        "analytical_params": estimate_lm_v2_params(BrainstineLMv2Config.brainstine_4b())["total"],
        "memory_gib": estimate_lm_v2_memory_gib(BrainstineLMv2Config.brainstine_4b()),
        "parallelism_a100_80g": build_parallelism_plan(
            model_name="BrainstineLMv2-4B",
            total_params=m_4b.count_parameters(),
            active_params=m_4b.count_parameters(),
            n_layers=48,
            gpu_vram_gib=80.0,
        ),
        "honest_status": "architecture_and_meta_verified_not_trained_on_2core_cpu",
    }
    p70 = m_70b.count_parameters()
    frontier_checks["frontier_dense_70b"] = {
        "meta_device_verified_params": p70,
        "analytical_params": estimate_frontier_dense_params(FrontierDenseConfig.dense_70b())["total"],
        "memory_gib": estimate_frontier_memory_gib(p70, n_layers=80, n_kv_heads=8, d_head=128),
        "parallelism_h100_80g": build_parallelism_plan(
            model_name="FrontierDense-70B",
            total_params=p70,
            active_params=p70,
            n_layers=80,
            gpu_vram_gib=80.0,
        ),
        "honest_status": "architecture_and_meta_verified_not_trained_on_2core_cpu",
    }
    c200_8 = m_200b_8a.count_parameters()
    frontier_checks["frontier_moe_200b_64e_8a"] = {
        "meta_device_verified_params": c200_8,
        "analytical": estimate_frontier_moe_params(FrontierMoEConfig.moe_200b_64e_8a()),
        "memory_gib": estimate_frontier_memory_gib(c200_8["total_params"], n_layers=80, n_kv_heads=8, d_head=128, active_params=c200_8["active_params_per_token"]),
        "parallelism_h100_80g": build_parallelism_plan(
            model_name="FrontierMoE-200B-64E-8A",
            total_params=c200_8["total_params"],
            active_params=c200_8["active_params_per_token"],
            n_layers=80,
            n_experts=64,
            gpu_vram_gib=80.0,
        ),
        "honest_status": "architecture_and_meta_verified_not_trained_on_2core_cpu",
    }
    c200_5 = m_200b_5a.count_parameters()
    frontier_checks["frontier_moe_200b_64e_5a"] = {
        "meta_device_verified_params": c200_5,
        "analytical": estimate_frontier_moe_params(FrontierMoEConfig.moe_200b_top5_20b_active()),
        "honest_status": "architecture_and_meta_verified_not_trained_on_2core_cpu",
    }
    pc125 = m_c125.count_parameters()
    frontier_checks["colab_125m_dense_tier"] = {
        "meta_device_verified_params": pc125,
        "memory_gib_1024ctx": estimate_frontier_memory_gib(pc125, n_layers=12, n_kv_heads=4, d_head=64, seq_len=1024),
        "honest_status": "colab_t4_executable_tier_verified_on_meta",
    }

    # Sharded checkpoint roundtrip on CPU dense medium model + distributed gloo smoke test
    shard_dir = RUNS_DIR / "sharded_roundtrip_test"
    sh_idx = save_sharded_state_dict(m_dense_med, shard_dir, max_shard_bytes=2 * 1024 * 1024)
    m_reload = FrontierDenseLM(FrontierDenseConfig.dev_medium(vocab_size=tok_v3.vocab_size, context_length=128))
    sh_load = load_sharded_state_dict(m_reload, shard_dir)
    dist_smoke = run_single_process_distributed_smoke_test()

    report = {
        "schema_version": "brainstine_stage4_scaling_tok_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "hardware": hw,
        "corpus_pool_audit": pool_audit,
        "stratified_subsets": {
            "train": {k: v for k, v in train_man.items() if k != "per_subject_tokens_est"},
            "val": {k: v for k, v in val_man.items() if k != "per_subject_tokens_est"},
            "test": {k: v for k, v in test_man.items() if k != "per_subject_tokens_est"},
        },
        "tokenizer_v3_vs_v4_study": {
            "runs": tok_study_runs,
            "summary_decision": tok_decision,
        },
        "scaling_progression_runs": progression_runs,
        "frontier_readiness_and_distributed": {
            "models": frontier_checks,
            "sharded_state_dict_roundtrip": {"num_shards": sh_idx["num_shards"], **sh_load},
            "distributed_smoke_test": dist_smoke,
        },
    }
    out_path = OUT_DIR / "stage4_scaling_and_tok_study.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage4] Complete in {report['elapsed_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
