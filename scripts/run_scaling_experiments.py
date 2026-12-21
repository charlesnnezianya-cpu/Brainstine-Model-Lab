"""Phased Scaling & Generalization Experiment Runner.

Phases (run individually or all):
  - manifests: Build & verify deterministic stratified manifests (490, 1200, 2400, full)
  - v3_vs_v4:  Multi-seed (42, 137) controlled V3 vs V4 comparison on identical 490
               stratified train docs (all 49/49 subjects) + full val/test eval + 49-subj benchmark
  - scale:     Progressively larger subsets (490 -> 1200 -> 2400 docs, all 49/49 subjects)
               comparing Dense dev_small & MoE dev_small + paragraph samples (64 tok)
  - ablate:    Single-variable LR, subject-balance alpha, seq_len/batch, and
               checkpoint save/resume recovery verification
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List

import torch

from brainstine.benchmark_49subjects import (
    evaluate_49_subject_benchmark,
    save_49subject_benchmark_dataset,
)
from brainstine.frontier_lm import (
    FrontierDenseConfig,
    FrontierDenseLM,
    FrontierMoEConfig,
    FrontierMoELM,
)
from brainstine.frontier_train import (
    FrontierTrainConfig,
    _eval_split,
    detect_hardware_profile,
    train_frontier_lm,
    verify_checkpoint_integrity,
)
from brainstine.stratified_sampling import (
    build_windows_from_docs,
    load_verified_corpus_splits,
    save_sampling_manifest,
    select_stratified_subset,
)
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4


V3_PATH = Path("data/corpus_phase10/tokenizer_v3.json")
MANIFEST_DIR = Path("data/corpus_scaling_v1/manifests")
RUN_ROOT = Path("artifacts/scaling_runs")


def _detect_space_id(tok: Any) -> int | None:
    ids = tok.encode(" ", add_bos=False, add_eos=False)
    if len(ids) == 1 and tok.decode(ids) == " ":
        return int(ids[0])
    return None


def _compute_grad_stats(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    gn = [float(r["grad_norm"]) for r in history if "grad_norm" in r]
    finite = all(math.isfinite(x) for x in gn)
    return {
        "all_finite": finite,
        "mean_grad_norm": round(sum(gn) / max(1, len(gn)), 4),
        "max_grad_norm": round(max(gn) if gn else 0.0, 4),
        "first_loss": history[0]["train_loss"] if history else None,
        "last_loss": history[-1]["train_loss"] if history else None,
    }


def _gen_paragraphs(model: torch.nn.Module, tok: Any, prompts: List[str], max_new: int = 64, seed: int = 99) -> List[Dict[str, str]]:
    out = []
    model.eval()
    for i, pr in enumerate(prompts):
        ids = tok.encode(pr, add_bos=True, add_eos=False)
        inp = torch.tensor([ids], dtype=torch.long)
        g_ids = model.generate(inp, max_new_tokens=max_new, temperature=0.0, stop_on_eos=True)[0, len(ids) :].tolist()
        torch.manual_seed(seed + i)
        c_ids = model.generate(
            inp, max_new_tokens=max_new, temperature=0.8, top_p=0.9, top_k=40,
            repetition_penalty=1.18, no_repeat_ngram_size=3, stop_on_eos=True,
        )[0, len(ids) :].tolist()
        out.append({"prompt": pr, "greedy": tok.decode(g_ids), "controlled": tok.decode(c_ids)})
    return out


def _compact_train(s: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "run_name": s["run_name"],
        "model_kind": s["model_kind"],
        "honest_label": s["honest_label"],
        "steps_completed": s["steps_completed"],
        "resumed_from_step": s["resumed_from_step"],
        "tokens_processed": s["tokens_processed"],
        "non_pad_tokens_processed": s["non_pad_tokens_processed"],
        "elapsed_seconds": s["elapsed_seconds"],
        "tokens_per_sec": s["tokens_per_sec"],
        "peak_rss_mib": s["peak_rss_mib"],
        "first_train_loss": s["first_train_loss"],
        "final_train_loss": s["final_train_loss"],
        "best_val_loss": s["best_val_loss"],
        "val_metrics": s["val_metrics"],
        "test_metrics": s["test_metrics"],
        "grad_stats": _compute_grad_stats(s["history"]),
        "best_checkpoint": s["best_checkpoint"],
        "final_checkpoint": s["checkpoint"],
    }


def _load_best_if_present(model: torch.nn.Module, run_dir: Path, kind: str) -> None:
    best_p = run_dir / f"{kind}_best.pt"
    if best_p.is_file():
        ckpt = torch.load(best_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])


def phase_manifests() -> None:
    print("=== PHASE 1: Stratified Sampling Manifests & Integrity ===", flush=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    save_49subject_benchmark_dataset("data/eval_49subjects_neural_only_v1.json")

    pools, audit = load_verified_corpus_splits(include_c1b=True)
    print("POOL AUDIT:", json.dumps(audit, indent=2), flush=True)

    manifests: Dict[str, Any] = {"pool_audit": audit, "subsets": {}}
    for label, target, seed in (
        ("train_strat_490_seed42", 490, 42),
        ("train_strat_490_seed137", 490, 137),
        ("train_strat_1200_seed42", 1200, 42),
        ("train_strat_2400_seed42", 2400, 42),
        ("train_full_seed42", None, 42),
        ("val_full_seed42", None, 42),
        ("test_full_seed42", None, 42),
    ):
        split = "val" if label.startswith("val") else ("test" if label.startswith("test") else "train")
        _, m = select_stratified_subset(pools[split], target, seed=seed, split_label=split)
        save_sampling_manifest(m, MANIFEST_DIR / f"{label}.json")
        manifests["subsets"][label] = {
            k: m[k]
            for k in (
                "split", "seed", "selected_docs", "unique_doc_ids", "duplicate_doc_ids",
                "duplicate_sha256", "subjects_covered", "total_canonical_subjects",
                "missing_canonical_subjects", "manifest_sha256", "per_pillar_docs", "per_license_docs",
            )
        }
        print(f"  {label}: docs={m['selected_docs']} subj={m['subjects_covered']}/49 dups={m['duplicate_doc_ids']} sha={m['manifest_sha256'][:12]}", flush=True)

    # Repeatability check (same seed twice + reversed input order)
    _, rep_a = select_stratified_subset(pools["train"], 490, seed=42, split_label="train")
    _, rep_b = select_stratified_subset(list(reversed(pools["train"])), 490, seed=42, split_label="train")
    manifests["repeatability_verified"] = (rep_a["manifest_sha256"] == rep_b["manifest_sha256"])
    (MANIFEST_DIR / "summary.json").write_text(json.dumps(manifests, indent=2) + "\n", encoding="utf-8")
    print("REPEATABILITY OK:", manifests["repeatability_verified"], flush=True)


def phase_v3_vs_v4() -> None:
    print("=== PHASE 2: Multi-Seed Controlled V3 vs V4 Comparison (490 docs, 49/49 subjects) ===", flush=True)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    pools, _ = load_verified_corpus_splits(include_c1b=True)
    tr_docs, tr_man = select_stratified_subset(pools["train"], 490, seed=42, split_label="train")
    va_docs, _ = select_stratified_subset(pools["val"], 96, seed=42, split_label="val")
    te_docs, _ = select_stratified_subset(pools["test"], 96, seed=42, split_label="test")

    tok_v3 = BrainstineTokenizer.load(V3_PATH)
    v4_path = RUN_ROOT / "tokenizer_v4_strat490_4096.json"
    if v4_path.is_file():
        tok_v4 = BrainstineTokenizerV4.load(v4_path)
    else:
        print("  Training experimental V4 on exact 490 stratified train docs (49/49 subjects)...", flush=True)
        tok_v4 = BrainstineTokenizerV4.train([d.text for d in tr_docs], vocab_size=4096, min_pair_freq=2, byte_fallback=True)
        tok_v4.save(v4_path)

    # Cap windows per doc evenly (max 4 windows/doc -> ~1960 windows covering ALL 49 subjects cleanly on CPU)
    tr_w_v3, tr_s_v3, st_tr_v3 = build_windows_from_docs(tr_docs, tok_v3, seq_len=64, max_windows_per_doc=4)
    va_w_v3, _, st_va_v3 = build_windows_from_docs(va_docs, tok_v3, seq_len=64, max_windows_per_doc=2)
    te_w_v3, _, st_te_v3 = build_windows_from_docs(te_docs, tok_v3, seq_len=64, max_windows_per_doc=2)

    tr_w_v4, tr_s_v4, st_tr_v4 = build_windows_from_docs(tr_docs, tok_v4, seq_len=64, max_windows_per_doc=4)
    va_w_v4, _, st_va_v4 = build_windows_from_docs(va_docs, tok_v4, seq_len=64, max_windows_per_doc=2)
    te_w_v4, _, st_te_v4 = build_windows_from_docs(te_docs, tok_v4, seq_len=64, max_windows_per_doc=2)

    print(f"  V3 bpt={st_tr_v3['mean_bytes_per_token']} win={len(tr_w_v3)}/{len(va_w_v3)}/{len(te_w_v3)} subj={st_tr_v3['subjects_with_windows']}/49", flush=True)
    print(f"  V4 bpt={st_tr_v4['mean_bytes_per_token']} win={len(tr_w_v4)}/{len(va_w_v4)}/{len(te_w_v4)} subj={st_tr_v4['subjects_with_windows']}/49", flush=True)

    # Compute val/test BPB helper
    def _split_bpb(model: torch.nn.Module, windows: List[torch.Tensor], bpt: float, sp_id: int | None) -> float:
        m = _eval_split(model, windows, torch.device("cpu"), batch_size=4, pad_token_id=0, space_token_id=sp_id)
        return round((m["loss"] / math.log(2.0)) / max(0.1, bpt), 4)

    out: Dict[str, Any] = {
        "hardware": detect_hardware_profile(),
        "train_manifest_sha256": tr_man["manifest_sha256"],
        "train_subjects_covered": tr_man["subjects_covered"],
        "tokenizer_v3_sha256": tok_v3.vocab_sha256,
        "tokenizer_v4_exp_sha256": tok_v4.vocab_sha256,
        "window_stats": {
            "v3": {"train": st_tr_v3, "val": st_va_v3, "test": st_te_v3},
            "v4_exp": {"train": st_tr_v4, "val": st_va_v4, "test": st_te_v4},
        },
        "runs": {},
    }

    for seed in (42, 137):
        for tok_name, tok, tr_w, tr_s, va_w, te_w, st_va, st_te in (
            ("v3", tok_v3, tr_w_v3, tr_s_v3, va_w_v3, te_w_v3, st_va_v3, st_te_v3),
            ("v4_exp", tok_v4, tr_w_v4, tr_s_v4, va_w_v4, te_w_v4, st_va_v4, st_te_v4),
        ):
            sp_id = _detect_space_id(tok)
            run_name = f"cmp_{tok_name}_dense_devsmall_seed{seed}_250s"
            torch.manual_seed(seed)
            model = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size))
            bench_start = evaluate_49_subject_benchmark(model, tok, model_label=f"{run_name}_step0", max_new_tokens=16)

            cfg = FrontierTrainConfig(
                run_name=run_name, model_kind="dense", is_full_scale=False,
                max_steps=250, eval_every=50, save_every=250, early_stop_patience=0,
                micro_batch_size=4, grad_accum_steps=2, seq_len=64,
                lr=1.5e-3, min_lr=1.5e-4, warmup_steps=15, seed=seed,
                space_token_id=sp_id, balance_subjects=True, subject_balance_alpha=0.5,
                output_dir=str(RUN_ROOT),
            )
            print(f"  Running {run_name}...", flush=True)
            tr_sum = train_frontier_lm(model, tr_w, va_w, te_w, cfg, train_subjects=tr_s)
            _load_best_if_present(model, RUN_ROOT / run_name, "dense")
            bench_end = evaluate_49_subject_benchmark(model, tok, model_label=run_name, max_new_tokens=16)
            val_bpb = _split_bpb(model, va_w, st_va["mean_bytes_per_token"], sp_id)
            test_bpb = _split_bpb(model, te_w, st_te["mean_bytes_per_token"], sp_id)
            # Estimated UTF-8 bytes seen across training tokens
            bpt_tr = st_tr_v3["mean_bytes_per_token"] if tok_name == "v3" else st_tr_v4["mean_bytes_per_token"]
            utf8_bytes_seen = int(tr_sum["non_pad_tokens_processed"] * bpt_tr)

            out["runs"][run_name] = {
                "tokenizer": tok_name,
                "seed": seed,
                "params": model.count_parameters(),
                "utf8_bytes_seen_est": utf8_bytes_seen,
                "val_bpb": val_bpb,
                "test_bpb": test_bpb,
                "train_summary": _compact_train(tr_sum),
                "benchmark_step0": {
                    "fluency": bench_start["fluency_and_likelihood"],
                    "factual": bench_start["factual_and_task_competence"],
                },
                "benchmark_final": bench_end,
            }
            print(
                f"    -> val_ns_ppl={tr_sum['val_metrics']['non_space_ppl']} test_ns_ppl={tr_sum['test_metrics']['non_space_ppl']} "
                f"val_bpb={val_bpb} test_bpb={test_bpb} b49_bpb={bench_end['fluency_and_likelihood']['bits_per_byte']} "
                f"pure_sp={bench_end['fluency_and_likelihood']['predicted_pure_space_rate']} "
                f"g_rep3={bench_end['fluency_and_likelihood']['greedy_rep3_rate']} "
                f"non_ws_acc={bench_end['factual_and_task_competence']['non_whitespace_token_accuracy']} "
                f"kw={bench_end['factual_and_task_competence']['greedy_keyword_accuracy']}/{bench_end['factual_and_task_competence']['controlled_keyword_accuracy']}",
                flush=True,
            )

    (RUN_ROOT / "phase2_v3_vs_v4_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("SAVED phase2_v3_vs_v4_summary.json", flush=True)


def phase_scale(tokenizer_choice: str = "v4_exp") -> None:
    print(f"=== PHASE 3: Scaling Dense & MoE Across Representative Subsets (tokenizer={tokenizer_choice}) ===", flush=True)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    pools, _ = load_verified_corpus_splits(include_c1b=True)
    va_docs, _ = select_stratified_subset(pools["val"], 120, seed=42, split_label="val")
    te_docs, _ = select_stratified_subset(pools["test"], 120, seed=42, split_label="test")

    if tokenizer_choice == "v4_exp":
        v4_path = RUN_ROOT / "tokenizer_v4_strat490_4096.json"
        if not v4_path.is_file():
            d490, _ = select_stratified_subset(pools["train"], 490, seed=42, split_label="train")
            tok = BrainstineTokenizerV4.train([d.text for d in d490], vocab_size=4096, min_pair_freq=2, byte_fallback=True)
            tok.save(v4_path)
        else:
            tok = BrainstineTokenizerV4.load(v4_path)
    else:
        tok = BrainstineTokenizer.load(V3_PATH)

    sp_id = _detect_space_id(tok)
    va_w, _, st_va = build_windows_from_docs(va_docs, tok, seq_len=96, max_windows_per_doc=2)
    te_w, _, st_te = build_windows_from_docs(te_docs, tok, seq_len=96, max_windows_per_doc=2)

    para_prompts = [
        "Mathematics is the study of",
        "In biology, living cells require energy to",
        "Throughout world history, trade routes connected",
        "A computer program executes instructions by",
    ]

    specs = [
        ("scale_dense_490docs_250s", "dense", 490, 250, 2),
        ("scale_dense_1200docs_400s", "dense", 1200, 400, 2),
        ("scale_dense_2400docs_600s", "dense", 2400, 600, 2),
        ("scale_moe_490docs_250s", "moe", 490, 250, 2),
        ("scale_moe_2400docs_450s", "moe", 2400, 450, 2),
    ]

    out: Dict[str, Any] = {
        "tokenizer": tokenizer_choice,
        "tokenizer_sha256": tok.vocab_sha256,
        "val_stats": st_va,
        "test_stats": st_te,
        "runs": {},
    }

    cache_windows: Dict[int, Any] = {}
    for run_name, kind, n_docs, steps, wpd in specs:
        if n_docs not in cache_windows:
            tr_docs, tr_man = select_stratified_subset(pools["train"], n_docs, seed=42, split_label="train")
            tr_w, tr_s, st_tr = build_windows_from_docs(tr_docs, tok, seq_len=96, max_windows_per_doc=wpd)
            cache_windows[n_docs] = (tr_w, tr_s, st_tr, tr_man)
        tr_w, tr_s, st_tr, tr_man = cache_windows[n_docs]

        torch.manual_seed(42)
        model: torch.nn.Module = (
            FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size))
            if kind == "dense"
            else FrontierMoELM(FrontierMoEConfig.dev_small(vocab_size=tok.vocab_size))
        )
        cfg = FrontierTrainConfig(
            run_name=f"{run_name}_{tokenizer_choice}", model_kind=kind, is_full_scale=False,
            max_steps=steps, eval_every=max(50, steps // 4), save_every=steps, early_stop_patience=0,
            micro_batch_size=4, grad_accum_steps=2, seq_len=96,
            lr=1.5e-3, min_lr=1.5e-4, warmup_steps=max(10, steps // 16), seed=42,
            space_token_id=sp_id, balance_subjects=True, subject_balance_alpha=0.5,
            output_dir=str(RUN_ROOT),
        )
        print(f"  Running {cfg.run_name} ({n_docs} docs, {st_tr['subjects_with_windows']}/49 subj, {len(tr_w)} win, {steps} steps)...", flush=True)
        tr_sum = train_frontier_lm(model, tr_w, va_w, te_w, cfg, train_subjects=tr_s)
        _load_best_if_present(model, RUN_ROOT / cfg.run_name, kind)
        bench = evaluate_49_subject_benchmark(model, tok, model_label=cfg.run_name, max_new_tokens=16)
        paras = _gen_paragraphs(model, tok, para_prompts, max_new=64, seed=99)
        val_bpb = round((tr_sum["val_metrics"]["loss"] / math.log(2.0)) / max(0.1, st_va["mean_bytes_per_token"]), 4)
        test_bpb = round((tr_sum["test_metrics"]["loss"] / math.log(2.0)) / max(0.1, st_te["mean_bytes_per_token"]), 4)
        out["runs"][cfg.run_name] = {
            "kind": kind,
            "docs": n_docs,
            "subjects_covered": tr_man["subjects_covered"],
            "manifest_sha256": tr_man["manifest_sha256"],
            "params": model.count_parameters(),
            "val_bpb": val_bpb,
            "test_bpb": test_bpb,
            "train_summary": _compact_train(tr_sum),
            "benchmark_49": {
                "fluency": bench["fluency_and_likelihood"],
                "factual": bench["factual_and_task_competence"],
                "by_pillar": bench["by_pillar"],
            },
            "paragraph_samples_64tok": paras,
        }
        print(
            f"    -> val_ns_ppl={tr_sum['val_metrics']['non_space_ppl']} test_ns_ppl={tr_sum['test_metrics']['non_space_ppl']} "
            f"test_bpb={test_bpb} b49_bpb={bench['fluency_and_likelihood']['bits_per_byte']} "
            f"g_rep3={bench['fluency_and_likelihood']['greedy_rep3_rate']} "
            f"non_ws_acc={bench['factual_and_task_competence']['non_whitespace_token_accuracy']} "
            f"tok/s={tr_sum['tokens_per_sec']}",
            flush=True,
        )

    (RUN_ROOT / f"phase3_scaling_{tokenizer_choice}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED phase3_scaling_{tokenizer_choice}_summary.json", flush=True)


def phase_ablate() -> None:
    print("=== PHASE 4: Single-Variable Efficiency, Hyperparameter & Recovery Ablations ===", flush=True)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    pools, _ = load_verified_corpus_splits(include_c1b=True)
    tr_docs, _ = select_stratified_subset(pools["train"], 490, seed=42, split_label="train")
    va_docs, _ = select_stratified_subset(pools["val"], 96, seed=42, split_label="val")
    te_docs, _ = select_stratified_subset(pools["test"], 96, seed=42, split_label="test")

    tok = BrainstineTokenizer.load(V3_PATH)
    tr64, trs64, _ = build_windows_from_docs(tr_docs, tok, seq_len=64, max_windows_per_doc=3)
    va64, _, _ = build_windows_from_docs(va_docs, tok, seq_len=64, max_windows_per_doc=2)
    te64, _, _ = build_windows_from_docs(te_docs, tok, seq_len=64, max_windows_per_doc=2)

    tr96, trs96, _ = build_windows_from_docs(tr_docs, tok, seq_len=96, max_windows_per_doc=2)
    va96, _, _ = build_windows_from_docs(va_docs, tok, seq_len=96, max_windows_per_doc=2)
    te96, _, _ = build_windows_from_docs(te_docs, tok, seq_len=96, max_windows_per_doc=2)

    results: Dict[str, Any] = {"lr_ablation": {}, "alpha_ablation": {}, "seq_batch_ablation": {}, "resume_verification": {}}

    # 1. Learning rate ablation (single variable: lr)
    for lr in (6e-4, 1.5e-3, 3.0e-3):
        torch.manual_seed(42)
        m = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size))
        cfg = FrontierTrainConfig(
            run_name=f"abl_lr_{lr}", model_kind="dense", is_full_scale=False,
            max_steps=120, eval_every=60, save_every=0,
            micro_batch_size=4, grad_accum_steps=2, seq_len=64,
            lr=lr, min_lr=lr * 0.1, warmup_steps=10, seed=42,
            space_token_id=264, balance_subjects=True, subject_balance_alpha=0.5,
            output_dir=str(RUN_ROOT),
        )
        s = train_frontier_lm(m, tr64, va64, te64, cfg, train_subjects=trs64)
        results["lr_ablation"][str(lr)] = _compact_train(s)
        print(f"  LR={lr}: val_ns_ppl={s['val_metrics']['non_space_ppl']} grad={results['lr_ablation'][str(lr)]['grad_stats']}", flush=True)

    # 2. Subject-balance temperature alpha ablation (single variable: alpha)
    for alpha in (0.0, 0.5, 1.0):
        torch.manual_seed(42)
        m = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size))
        cfg = FrontierTrainConfig(
            run_name=f"abl_alpha_{alpha}", model_kind="dense", is_full_scale=False,
            max_steps=120, eval_every=60, save_every=0,
            micro_batch_size=4, grad_accum_steps=2, seq_len=64,
            lr=1.5e-3, min_lr=1.5e-4, warmup_steps=10, seed=42,
            space_token_id=264, balance_subjects=True, subject_balance_alpha=alpha,
            output_dir=str(RUN_ROOT),
        )
        s = train_frontier_lm(m, tr64, va64, te64, cfg, train_subjects=trs64)
        results["alpha_ablation"][str(alpha)] = _compact_train(s)
        print(f"  alpha={alpha}: val_ns_ppl={s['val_metrics']['non_space_ppl']} test_ns_ppl={s['test_metrics']['non_space_ppl']}", flush=True)

    # 3. Sequence-length / micro-batch ablation (matched 384 tokens/micro-batch)
    for label, sl, mb, trw, trs, vaw, tew in (
        ("seq64_mb6", 64, 6, tr64, trs64, va64, te64),
        ("seq96_mb4", 96, 4, tr96, trs96, va96, te96),
    ):
        torch.manual_seed(42)
        m = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size))
        cfg = FrontierTrainConfig(
            run_name=f"abl_{label}", model_kind="dense", is_full_scale=False,
            max_steps=100, eval_every=50, save_every=0,
            micro_batch_size=mb, grad_accum_steps=2, seq_len=sl,
            lr=1.5e-3, min_lr=1.5e-4, warmup_steps=10, seed=42,
            space_token_id=264, balance_subjects=True, subject_balance_alpha=0.5,
            output_dir=str(RUN_ROOT),
        )
        s = train_frontier_lm(m, trw, vaw, tew, cfg, train_subjects=trs)
        results["seq_batch_ablation"][label] = _compact_train(s)
        print(f"  {label}: tok/s={s['tokens_per_sec']} peak_rss={s['peak_rss_mib']}MiB val_ns_ppl={s['val_metrics']['non_space_ppl']}", flush=True)

    # 4. Checkpoint save/resume recovery verification (step 0 -> 40 -> resume -> 80)
    torch.manual_seed(42)
    m_r1 = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size))
    cfg_r1 = FrontierTrainConfig(
        run_name="abl_resume_verify", model_kind="dense", is_full_scale=False,
        max_steps=40, eval_every=40, save_every=40,
        micro_batch_size=4, grad_accum_steps=1, seq_len=64,
        lr=1.5e-3, min_lr=1.5e-4, warmup_steps=5, seed=42,
        space_token_id=264, output_dir=str(RUN_ROOT),
    )
    s_r1 = train_frontier_lm(m_r1, tr64, va64, te64, cfg_r1, train_subjects=trs64)
    ckpt40 = Path(s_r1["checkpoint"]["checkpoint_path"])
    integ = verify_checkpoint_integrity(ckpt40)
    m_r2 = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size))
    cfg_r2 = FrontierTrainConfig(
        run_name="abl_resume_verify", model_kind="dense", is_full_scale=False,
        max_steps=80, eval_every=40, save_every=40,
        micro_batch_size=4, grad_accum_steps=1, seq_len=64,
        lr=1.5e-3, min_lr=1.5e-4, warmup_steps=5, seed=42,
        space_token_id=264, output_dir=str(RUN_ROOT),
    )
    s_r2 = train_frontier_lm(m_r2, tr64, va64, te64, cfg_r2, train_subjects=trs64, resume_from=ckpt40)
    results["resume_verification"] = {
        "ckpt40_integrity": integ,
        "step40_val_loss": s_r1["val_metrics"]["loss"],
        "resumed_from_step": s_r2["resumed_from_step"],
        "step80_completed": s_r2["steps_completed"],
        "step80_val_loss": s_r2["val_metrics"]["loss"],
        "step80_tokens_processed": s_r2["tokens_processed"],
        "recovery_ok": bool(integ["valid"] and s_r2["resumed_from_step"] == 40 and s_r2["steps_completed"] == 80 and s_r2["tokens_processed"] > s_r1["tokens_processed"]),
    }
    print("  RESUME VERIFY:", json.dumps(results["resume_verification"]), flush=True)

    (RUN_ROOT / "phase4_ablations_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("SAVED phase4_ablations_summary.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["manifests", "v3_vs_v4", "scale", "ablate", "all"], default="all")
    parser.add_argument("--scale-tokenizer", choices=["v3", "v4_exp"], default="v4_exp")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.phase in ("manifests", "all"):
        phase_manifests()
    if args.phase in ("v3_vs_v4", "all"):
        phase_v3_vs_v4()
    if args.phase in ("scale", "all"):
        phase_scale(args.scale_tokenizer)
    if args.phase in ("ablate", "all"):
        phase_ablate()
    print(f"DONE phase={args.phase} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
