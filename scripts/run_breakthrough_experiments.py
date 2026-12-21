"""Controlled Before-vs-After Neural Intelligence Breakthrough Experiments.

Runs on strictly honest small CPU-safe budgets (NEVER labeled as 70B or 200B):
  - BEFORE baselines: re-evaluate existing Stage 1 Dense & MoE 150-step checkpoints
    with Neural Evaluator v2 (space vs non-space loss, greedy vs controlled decoding)
  - AFTER Exp A: FrontierDenseConfig.dev_small (tied weights, 4L/192D) + Tokenizer V3
  - AFTER Exp B: FrontierMoEConfig.dev_small (tied weights, 4L/128D, 8E/2A) + Tokenizer V3
  - AFTER Exp C: FrontierDenseConfig.dev_small (tied weights, 4L/192D) + Experimental
    Tokenizer V4 (leading-space BPE, kept strictly separate from production V3)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import torch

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
    load_doc_bounded_windows_from_jsonl,
    train_frontier_lm,
)
from brainstine.neural_eval_stage1 import evaluate_neural_only, save_eval_dataset
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4


JSONL_PATH = Path("data/corpus_1b_v1/fetched/wikimedia_1b_stream.jsonl")
V3_PATH = Path("data/corpus_phase10/tokenizer_v3.json")
OUT_ROOT = Path("artifacts/breakthrough_runs")


def _load_stage1_ckpt(path: Path, kind: str) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mcfg_dict = dict(ckpt["model_config"])
    if kind == "dense":
        model = FrontierDenseLM(FrontierDenseConfig(**mcfg_dict))
    else:
        model = FrontierMoELM(FrontierMoEConfig(**mcfg_dict))
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def _train_or_load_exp_v4(jsonl_path: Path, out_path: Path, max_docs: int = 300) -> BrainstineTokenizerV4:
    if out_path.is_file():
        return BrainstineTokenizerV4.load(out_path)
    texts: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(texts) >= max_docs:
                break
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("split") != "train":
                continue
            t = (rec.get("text") or "").strip()
            if t:
                texts.append(t)
    tok_v4 = BrainstineTokenizerV4.train(texts, vocab_size=4096, min_pair_freq=2, byte_fallback=True)
    tok_v4.save(out_path)
    return tok_v4


def _compact_eval(ev: dict, sample_ids: tuple[str, ...] = ("lang_1", "math_1", "sci_1", "reas_1", "prog_1", "inst_1", "gen_1", "gram_1")) -> dict:
    g_map = {s["prompt_id"]: s for s in ev["generated_samples"]}
    c_map = {s["prompt_id"]: s for s in ev["controlled_samples"]}
    return {
        "eval_version": ev["eval_version"],
        "model_label": ev["model_label"],
        "tokenizer_standalone_space_id": ev["tokenizer_standalone_space_id"],
        "probes_evaluated": ev["probes_evaluated"],
        "heldout_reference_loss": ev["heldout_reference_loss"],
        "heldout_reference_ppl": ev["heldout_reference_ppl"],
        "heldout_space_only_loss": ev["heldout_space_only_loss"],
        "heldout_non_space_loss": ev["heldout_non_space_loss"],
        "heldout_non_space_ppl": ev["heldout_non_space_ppl"],
        "heldout_space_fraction": ev["heldout_space_fraction"],
        "predicted_pure_space_rate": ev["predicted_pure_space_rate"],
        "bits_per_byte": ev["bits_per_byte"],
        "non_whitespace_token_accuracy": ev["non_whitespace_token_accuracy"],
        "overall_task_keyword_accuracy": ev["overall_task_keyword_accuracy"],
        "avg_distinct_token_ratio": ev["avg_distinct_token_ratio"],
        "avg_repetition_3gram_rate": ev["avg_repetition_3gram_rate"],
        "controlled_overall_task_keyword_accuracy": ev["controlled_overall_task_keyword_accuracy"],
        "controlled_avg_distinct_token_ratio": ev["controlled_avg_distinct_token_ratio"],
        "controlled_avg_repetition_3gram_rate": ev["controlled_avg_repetition_3gram_rate"],
        "four_level_assessment": ev["four_level_assessment"],
        "by_category": ev["by_category"],
        "selected_samples": {
            pid: {
                "prompt": g_map[pid]["prompt"],
                "greedy": g_map[pid]["generated_text"],
                "greedy_rep3": g_map[pid]["repetition_3gram_rate"],
                "greedy_distinct": g_map[pid]["distinct_token_ratio"],
                "greedy_hit": g_map[pid]["keyword_hit"],
                "controlled": c_map[pid]["generated_text"],
                "controlled_rep3": c_map[pid]["repetition_3gram_rate"],
                "controlled_distinct": c_map[pid]["distinct_token_ratio"],
                "controlled_hit": c_map[pid]["keyword_hit"],
            }
            for pid in sample_ids if pid in g_map
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    save_eval_dataset("data/eval_breakthrough_neural_only_v2.json")

    hw = detect_hardware_profile()
    print("HARDWARE:", json.dumps(hw), flush=True)

    tok_v3 = BrainstineTokenizer.load(V3_PATH)
    tr_v3, tr_s_v3, tr_st_v3 = load_doc_bounded_windows_from_jsonl(JSONL_PATH, tok_v3, split="train", seq_len=64, max_docs=250)
    va_v3, _, va_st_v3 = load_doc_bounded_windows_from_jsonl(JSONL_PATH, tok_v3, split="val", seq_len=64, max_docs=32)
    te_v3, _, te_st_v3 = load_doc_bounded_windows_from_jsonl(JSONL_PATH, tok_v3, split="test", seq_len=64, max_docs=40)
    va_v3_eval = va_v3[:64]
    te_v3_eval = te_v3[:64]
    print(f"V3 windows: train={len(tr_v3)} val={len(va_v3_eval)}/{len(va_v3)} test={len(te_v3_eval)}/{len(te_v3)}", flush=True)

    results: dict = {
        "hardware": hw,
        "corpus_source": str(JSONL_PATH),
        "window_stats_v3": {"train": tr_st_v3, "val": va_st_v3, "test": te_st_v3},
        "before_baselines": {},
        "after_experiments": {},
    }

    # 1. BEFORE BASELINES (Stage 1 150-step checkpoints)
    for label, p, kind in (
        ("stage1_dense_tiny_150steps_v3", Path("artifacts/stage1_runs/stage1_dense_150steps_balanced/dense_step_000150.pt"), "dense"),
        ("stage1_moe_tiny_150steps_v3", Path("artifacts/stage1_runs/stage1_moe_150steps_balanced/moe_step_000150.pt"), "moe"),
    ):
        if not p.is_file():
            print(f"SKIP missing baseline: {p}", flush=True)
            continue
        m, ckpt = _load_stage1_ckpt(p, kind)
        val_decomp = _eval_split(m, va_v3_eval, torch.device("cpu"), batch_size=4, pad_token_id=0, space_token_id=264)
        ev = evaluate_neural_only(m, tok_v3, model_label=label, max_new_tokens=16)
        results["before_baselines"][label] = {
            "checkpoint": str(p),
            "params": m.count_parameters(),
            "step": ckpt.get("step"),
            "tokens_seen": ckpt.get("tokens_seen"),
            "val_decomposed": val_decomp,
            "eval_v2": _compact_eval(ev),
        }
        print(f"BEFORE {label}: val={val_decomp} | greedy_rep3={ev['avg_repetition_3gram_rate']} ctrl_rep3={ev['controlled_avg_repetition_3gram_rate']} non_ws_acc={ev['non_whitespace_token_accuracy']}", flush=True)

    # 2. AFTER Exp A — FrontierDenseConfig.dev_small (tied, 4L/192D) + Tokenizer V3
    torch.manual_seed(42)
    m_d = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok_v3.vocab_size))
    cfg_d = FrontierTrainConfig(
        run_name="exp_a_dense_dev_small_v3_250steps",
        model_kind="dense",
        is_full_scale=False,
        max_steps=250,
        eval_every=50,
        save_every=125,
        early_stop_patience=0,
        micro_batch_size=4,
        grad_accum_steps=2,
        seq_len=64,
        lr=1.5e-3,
        min_lr=1.5e-4,
        warmup_steps=15,
        seed=42,
        space_token_id=264,
        balance_subjects=True,
        subject_balance_alpha=0.5,
        output_dir=str(OUT_ROOT),
    )
    print(f"Starting Exp A Dense dev_small ({m_d.count_parameters():,} params)...", flush=True)
    sum_d = train_frontier_lm(m_d, tr_v3, va_v3_eval, te_v3_eval, cfg_d, train_subjects=tr_s_v3)
    # Reload best checkpoint for eval
    best_d_path = OUT_ROOT / cfg_d.run_name / "dense_best.pt"
    if best_d_path.is_file():
        m_d.load_state_dict(torch.load(best_d_path, map_location="cpu", weights_only=False)["model_state_dict"])
    ev_d = evaluate_neural_only(
        m_d, tok_v3, model_label=cfg_d.run_name, max_new_tokens=16,
        train_loss_delta={"first_train_loss": sum_d["first_train_loss"], "final_train_loss": sum_d["final_train_loss"], "delta": round(sum_d["first_train_loss"] - sum_d["final_train_loss"], 4)},
    )
    results["after_experiments"]["exp_a_dense_dev_small_v3"] = {
        "params": m_d.count_parameters(),
        "tokenizer": "v3 (production baseline)",
        "tokenizer_sha256": tok_v3.vocab_sha256,
        "train_summary": {k: sum_d[k] for k in ("honest_label", "steps_completed", "tokens_processed", "non_pad_tokens_processed", "elapsed_seconds", "tokens_per_sec", "peak_rss_mib", "first_train_loss", "final_train_loss", "best_val_loss", "val_metrics", "test_metrics", "best_checkpoint", "checkpoint")},
        "eval_v2": _compact_eval(ev_d),
    }
    print(f"AFTER Exp A: val={sum_d['val_metrics']} | test={sum_d['test_metrics']} | tok/s={sum_d['tokens_per_sec']} | greedy_rep3={ev_d['avg_repetition_3gram_rate']} ctrl_rep3={ev_d['controlled_avg_repetition_3gram_rate']} kw={ev_d['overall_task_keyword_accuracy']}/{ev_d['controlled_overall_task_keyword_accuracy']}", flush=True)

    # 3. AFTER Exp B — FrontierMoEConfig.dev_small (tied, 4L/128D, 8E/2A) + Tokenizer V3
    torch.manual_seed(42)
    m_m = FrontierMoELM(FrontierMoEConfig.dev_small(vocab_size=tok_v3.vocab_size))
    cfg_m = FrontierTrainConfig(
        run_name="exp_b_moe_dev_small_v3_200steps",
        model_kind="moe",
        is_full_scale=False,
        max_steps=200,
        eval_every=50,
        save_every=100,
        early_stop_patience=0,
        micro_batch_size=4,
        grad_accum_steps=2,
        seq_len=64,
        lr=1.5e-3,
        min_lr=1.5e-4,
        warmup_steps=15,
        seed=42,
        space_token_id=264,
        balance_subjects=True,
        subject_balance_alpha=0.5,
        output_dir=str(OUT_ROOT),
    )
    print(f"Starting Exp B MoE dev_small ({m_m.count_parameters()})...", flush=True)
    sum_m = train_frontier_lm(m_m, tr_v3, va_v3_eval, te_v3_eval, cfg_m, train_subjects=tr_s_v3)
    best_m_path = OUT_ROOT / cfg_m.run_name / "moe_best.pt"
    if best_m_path.is_file():
        m_m.load_state_dict(torch.load(best_m_path, map_location="cpu", weights_only=False)["model_state_dict"])
    ev_m = evaluate_neural_only(
        m_m, tok_v3, model_label=cfg_m.run_name, max_new_tokens=16,
        train_loss_delta={"first_train_loss": sum_m["first_train_loss"], "final_train_loss": sum_m["final_train_loss"], "delta": round(sum_m["first_train_loss"] - sum_m["final_train_loss"], 4)},
    )
    results["after_experiments"]["exp_b_moe_dev_small_v3"] = {
        "params": m_m.count_parameters(),
        "tokenizer": "v3 (production baseline)",
        "tokenizer_sha256": tok_v3.vocab_sha256,
        "train_summary": {k: sum_m[k] for k in ("honest_label", "steps_completed", "tokens_processed", "non_pad_tokens_processed", "elapsed_seconds", "tokens_per_sec", "peak_rss_mib", "first_train_loss", "final_train_loss", "best_val_loss", "val_metrics", "test_metrics", "best_checkpoint", "checkpoint")},
        "eval_v2": _compact_eval(ev_m),
    }
    print(f"AFTER Exp B: val={sum_m['val_metrics']} | test={sum_m['test_metrics']} | tok/s={sum_m['tokens_per_sec']} | greedy_rep3={ev_m['avg_repetition_3gram_rate']} ctrl_rep3={ev_m['controlled_avg_repetition_3gram_rate']} kw={ev_m['overall_task_keyword_accuracy']}/{ev_m['controlled_overall_task_keyword_accuracy']}", flush=True)

    # 4. AFTER Exp C — Controlled Tokenizer V4 (experimental leading-space BPE, NEVER replaces V3)
    print("Training experimental Tokenizer V4 (4096 vocab, train split only)...", flush=True)
    tok_v4 = _train_or_load_exp_v4(JSONL_PATH, OUT_ROOT / "tokenizer_v4_exp_4096.json", max_docs=250)
    tr_v4, tr_s_v4, tr_st_v4 = load_doc_bounded_windows_from_jsonl(JSONL_PATH, tok_v4, split="train", seq_len=64, max_docs=250)
    va_v4, _, va_st_v4 = load_doc_bounded_windows_from_jsonl(JSONL_PATH, tok_v4, split="val", seq_len=64, max_docs=32)
    te_v4, _, te_st_v4 = load_doc_bounded_windows_from_jsonl(JSONL_PATH, tok_v4, split="test", seq_len=64, max_docs=40)
    va_v4_eval = va_v4[:64]
    te_v4_eval = te_v4[:64]
    results["window_stats_v4_exp"] = {"train": tr_st_v4, "val": va_st_v4, "test": te_st_v4}

    torch.manual_seed(42)
    m_v4 = FrontierDenseLM(FrontierDenseConfig.dev_small(vocab_size=tok_v4.vocab_size))
    cfg_v4 = FrontierTrainConfig(
        run_name="exp_c_dense_dev_small_v4_exp_250steps",
        model_kind="dense",
        is_full_scale=False,
        max_steps=250,
        eval_every=50,
        save_every=125,
        early_stop_patience=0,
        micro_batch_size=4,
        grad_accum_steps=2,
        seq_len=64,
        lr=1.5e-3,
        min_lr=1.5e-4,
        warmup_steps=15,
        seed=42,
        space_token_id=None,
        balance_subjects=True,
        subject_balance_alpha=0.5,
        output_dir=str(OUT_ROOT),
    )
    print(f"Starting Exp C Dense dev_small + V4 ({m_v4.count_parameters():,} params)...", flush=True)
    sum_v4 = train_frontier_lm(m_v4, tr_v4, va_v4_eval, te_v4_eval, cfg_v4, train_subjects=tr_s_v4)
    best_v4_path = OUT_ROOT / cfg_v4.run_name / "dense_best.pt"
    if best_v4_path.is_file():
        m_v4.load_state_dict(torch.load(best_v4_path, map_location="cpu", weights_only=False)["model_state_dict"])
    ev_v4 = evaluate_neural_only(
        m_v4, tok_v4, model_label=cfg_v4.run_name, max_new_tokens=16,
        train_loss_delta={"first_train_loss": sum_v4["first_train_loss"], "final_train_loss": sum_v4["final_train_loss"], "delta": round(sum_v4["first_train_loss"] - sum_v4["final_train_loss"], 4)},
    )
    results["after_experiments"]["exp_c_dense_dev_small_v4_exp"] = {
        "params": m_v4.count_parameters(),
        "tokenizer": "v4_experimental_leading_space (does NOT replace production v3)",
        "tokenizer_path": str(OUT_ROOT / "tokenizer_v4_exp_4096.json"),
        "tokenizer_sha256": tok_v4.vocab_sha256,
        "train_summary": {k: sum_v4[k] for k in ("honest_label", "steps_completed", "tokens_processed", "non_pad_tokens_processed", "elapsed_seconds", "tokens_per_sec", "peak_rss_mib", "first_train_loss", "final_train_loss", "best_val_loss", "val_metrics", "test_metrics", "best_checkpoint", "checkpoint")},
        "eval_v2": _compact_eval(ev_v4),
    }
    print(f"AFTER Exp C (V4): val={sum_v4['val_metrics']} | test={sum_v4['test_metrics']} | bpb={ev_v4['bits_per_byte']} | non_ws_acc={ev_v4['non_whitespace_token_accuracy']} | pure_space_pred={ev_v4['predicted_pure_space_rate']} | greedy_rep3={ev_v4['avg_repetition_3gram_rate']} ctrl_rep3={ev_v4['controlled_avg_repetition_3gram_rate']}", flush=True)

    results["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    out_json = OUT_ROOT / "breakthrough_experiments_summary.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {out_json} in {results['total_wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
