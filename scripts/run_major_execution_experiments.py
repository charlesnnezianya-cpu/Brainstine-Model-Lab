#!/usr/bin/env python3
"""Controlled Full-49-Subject V3 vs V4 & Dense vs MoE Experiments (Major Execution).

Uses the newly expanded, verified, CC-BY-SA-4.0 `data/corpus_1b_v1/fetched/wikimedia_1b_stream.jsonl`
(1,047 train docs covering 49/49 canonical subjects) + disjoint val/test splits.

Strict CPU-safe defaults: `torch.set_num_threads(1)` so the 2-core control plane stays responsive.
Honestly labels every model as `SMALL_DEVELOPMENT_EXPERIMENT_NOT_FULL_70B_OR_200B`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import torch

from brainstine.benchmark_49subjects import evaluate_49_subject_benchmark
from brainstine.domain_registry import ALL_CANONICAL_SUBJECTS, normalize_canonical_subject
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
)
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

ROOT = Path(__file__).resolve().parent.parent
V3_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
C1B_JSONL = ROOT / "data" / "corpus_1b_v1" / "fetched" / "wikimedia_1b_stream.jsonl"
P19_VAL = ROOT / "data" / "corpus_phase19_v1" / "shards" / "splits" / "val_docs.jsonl"
P19_TEST = ROOT / "data" / "corpus_phase19_v1" / "shards" / "splits" / "test_docs.jsonl"
OUT_ROOT = ROOT / "artifacts" / "major_execution"


def _detect_space_id(tok: Any) -> int | None:
    ids = tok.encode(" ", add_bos=False, add_eos=False)
    if len(ids) == 1 and tok.decode(ids) == " ":
        return int(ids[0])
    return None


def _load_clean_splits() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    train_docs: List[Dict[str, Any]] = []
    val_docs: List[Dict[str, Any]] = []
    test_docs: List[Dict[str, Any]] = []
    seen_sha = set()

    def _add(rec: Dict[str, Any], target: List[Dict[str, Any]], origin: str) -> None:
        text = (rec.get("text") or "").strip()
        if not text:
            return
        sha = str(rec.get("content_sha256") or "")
        if sha and sha in seen_sha:
            return
        if sha:
            seen_sha.add(sha)
        subj = normalize_canonical_subject(rec.get("subject") or rec.get("domain"), rec.get("title", ""))
        target.append({
            "doc_id": rec.get("doc_id", ""),
            "title": rec.get("title", ""),
            "subject": subj,
            "origin": origin,
            "text": text,
            "utf8_bytes": len(text.encode("utf-8")),
        })

    # Load C1B train/val/test
    with C1B_JSONL.open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            sp = r.get("split")
            if sp == "train":
                _add(r, train_docs, "c1b_train")
            elif sp == "val":
                _add(r, val_docs, "c1b_val")
            elif sp == "test":
                _add(r, test_docs, "c1b_test")

    # Add up to 100 disjoint P19 val/test docs for stronger held-out evaluation statistical power
    for p, target, orig in ((P19_VAL, val_docs, "p19_val"), (P19_TEST, test_docs, "p19_test")):
        if not p.is_file():
            continue
        added = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if added >= 80:
                    break
                r = json.loads(line)
                before = len(target)
                _add(r, target, orig)
                if len(target) > before:
                    added += 1

    tr_subjs = sorted({d["subject"] for d in train_docs})
    audit = {
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "test_docs": len(test_docs),
        "train_canonical_subjects": len(tr_subjs),
        "missing_canonical_subjects": [s for s in ALL_CANONICAL_SUBJECTS if s not in tr_subjs],
        "train_utf8_bytes": sum(d["utf8_bytes"] for d in train_docs),
        "val_utf8_bytes": sum(d["utf8_bytes"] for d in val_docs),
        "test_utf8_bytes": sum(d["utf8_bytes"] for d in test_docs),
    }
    return train_docs, val_docs, test_docs, audit


def _tokenize_windows(
    docs: List[Dict[str, Any]],
    tok: Any,
    *,
    seq_len: int,
    pad_id: int = 0,
    max_windows_per_doc: int = 6,
) -> Tuple[List[torch.Tensor], List[str], Dict[str, Any]]:
    windows: List[torch.Tensor] = []
    subjects: List[str] = []
    total_tokens = 0
    total_bytes = 0
    space_id = _detect_space_id(tok)
    space_tokens = 0
    for d in docs:
        ids = tok.encode(d["text"], add_bos=True, add_eos=True)
        if len(ids) < 16:
            continue
        total_tokens += len(ids)
        total_bytes += d["utf8_bytes"]
        if space_id is not None:
            space_tokens += sum(1 for t in ids if t == space_id)
        doc_wins = 0
        for start in range(0, len(ids), seq_len):
            if doc_wins >= max_windows_per_doc:
                break
            chunk = ids[start : start + seq_len]
            if len(chunk) < 16:
                continue
            if len(chunk) < seq_len:
                chunk = chunk + [pad_id] * (seq_len - len(chunk))
            windows.append(torch.tensor(chunk, dtype=torch.long))
            subjects.append(d["subject"])
            doc_wins += 1
    bpt = total_bytes / float(max(1, total_tokens))
    return windows, subjects, {
        "docs": len(docs),
        "windows": len(windows),
        "full_doc_tokens": total_tokens,
        "full_doc_utf8_bytes": total_bytes,
        "bytes_per_token": round(bpt, 4),
        "space_token_id": space_id,
        "space_token_fraction": round(space_tokens / float(max(1, total_tokens)), 4),
    }


def _eval_bpb(eval_metrics: Dict[str, Any], bytes_per_token: float) -> float:
    loss = eval_metrics.get("loss")
    if loss is None or not math.isfinite(loss) or bytes_per_token <= 0:
        return float("nan")
    return round(float(loss) / (math.log(2.0) * bytes_per_token), 4)


def _grad_stats(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    gn = [float(r["grad_norm"]) for r in history if r.get("grad_norm") is not None]
    finite = all(bool(r.get("finite", True)) for r in history) and all(math.isfinite(x) for x in gn)
    return {
        "all_finite": finite,
        "mean_grad_norm": round(sum(gn) / max(1, len(gn)), 4),
        "max_grad_norm": round(max(gn) if gn else 0.0, 4),
        "first_loss": history[0]["train_loss"] if history else None,
        "last_loss": history[-1]["train_loss"] if history else None,
    }


def _run_one(
    label: str,
    model_kind: str,
    tok_name: str,
    tok: Any,
    train_w: List[torch.Tensor],
    train_s: List[str],
    val_w: List[torch.Tensor],
    test_w: List[torch.Tensor],
    bpt_val: float,
    bpt_test: float,
    *,
    max_steps: int,
    seed: int = 42,
    lr: float = 1.5e-3,
    seq_len: int = 96,
    mb: int = 4,
) -> Dict[str, Any]:
    print(f"--- Running {label} ({model_kind}, {tok_name}, {max_steps} steps) ---", flush=True)
    torch.manual_seed(seed)
    space_id = _detect_space_id(tok)
    if model_kind == "dense":
        mcfg = FrontierDenseConfig.dev_small(vocab_size=tok.vocab_size)
        model = FrontierDenseLM(mcfg)
        total_params = int(model.count_parameters())
        active_params = total_params
    else:
        mcfg = FrontierMoEConfig.dev_small(vocab_size=tok.vocab_size)
        model = FrontierMoELM(mcfg)
        pc = model.count_parameters()
        total_params = int(pc["total_params"])
        active_params = int(pc["active_params_per_token"])

    tcfg = FrontierTrainConfig(
        run_name=label,
        model_kind=model_kind,
        is_full_scale=False,
        max_steps=max_steps,
        eval_every=max(40, max_steps // 4),
        save_every=0,
        micro_batch_size=mb,
        grad_accum_steps=1,
        seq_len=seq_len,
        lr=lr,
        min_lr=lr * 0.1,
        warmup_steps=max(8, max_steps // 10),
        weight_decay=0.1,
        grad_clip=1.0,
        use_amp=False,
        seed=seed,
        pad_token_id=0,
        space_token_id=space_id,
        balance_subjects=True,
        subject_balance_alpha=0.5,
        output_dir=str(OUT_ROOT),
    )
    t0 = time.perf_counter()
    best_p = OUT_ROOT / label / f"{model_kind}_best.pt"
    sum_p = OUT_ROOT / label / "train_summary.json"
    if best_p.is_file() and sum_p.is_file():
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        elapsed = float(summary.get("elapsed_seconds", 0.0))
        ckpt = torch.load(best_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Reusing saved checkpoint for {label}", flush=True)
    else:
        summary = train_frontier_lm(model, train_w, val_w, test_w, tcfg, train_subjects=train_s)
        elapsed = time.perf_counter() - t0
        if best_p.is_file():
            ckpt = torch.load(best_p, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])

    val_m = _eval_split(model, val_w, torch.device("cpu"), batch_size=mb, pad_token_id=0, space_token_id=space_id)
    test_m = _eval_split(model, test_w, torch.device("cpu"), batch_size=mb, pad_token_id=0, space_token_id=space_id)
    val_m["bits_per_byte"] = _eval_bpb(val_m, bpt_val)
    test_m["bits_per_byte"] = _eval_bpb(test_m, bpt_test)

    b49 = evaluate_49_subject_benchmark(
        model,
        tok,
        model_label=label,
        max_new_tokens=20,
        device=torch.device("cpu"),
        save_all_samples=False,
    )
    fl = b49["fluency_and_likelihood"]
    fc = b49["factual_and_task_competence"]

    utf8_bytes_processed = round(summary["non_pad_tokens_processed"] * bpt_val)
    result = {
        "label": label,
        "model_kind": model_kind,
        "tokenizer": tok_name,
        "total_params": total_params,
        "active_params": active_params,
        "honest_label": summary["honest_label"],
        "steps_completed": summary["steps_completed"],
        "tokens_processed": summary["tokens_processed"],
        "non_pad_tokens_processed": summary["non_pad_tokens_processed"],
        "est_utf8_bytes_processed": utf8_bytes_processed,
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_sec": summary["tokens_per_sec"],
        "est_utf8_bytes_per_sec": round(utf8_bytes_processed / max(1e-6, summary["elapsed_seconds"]), 1),
        "peak_rss_mib": summary["peak_rss_mib"],
        "non_finite_skips": summary.get("non_finite_skips", 0),
        "grad_stats": _grad_stats(summary["history"]),
        "val_metrics": val_m,
        "test_metrics": test_m,
        "benchmark_49_summary": {
            "b49_loss": fl["all_tokens_loss"],
            "b49_non_space_ppl": fl["non_space_ppl"],
            "b49_bpb": fl["bits_per_byte"],
            "non_ws_top1_acc": fc["non_whitespace_token_accuracy"],
            "pure_space_rate": fl["predicted_pure_space_rate"],
            "greedy_rep3": fl["greedy_rep3_rate"],
            "greedy_distinct": fl["greedy_distinct_ratio"],
            "greedy_kw_acc": fc["greedy_keyword_accuracy"],
            "greedy_kw_hits": fc["greedy_keyword_hits"],
            "ctrl_rep3": fl["controlled_rep3_rate"],
            "ctrl_distinct": fl["controlled_distinct_ratio"],
            "ctrl_kw_acc": fc["controlled_keyword_accuracy"],
            "ctrl_kw_hits": fc["controlled_keyword_hits"],
            "by_pillar": b49["by_pillar"],
        },
        "selected_samples": b49["selected_samples"],
        "best_checkpoint": summary["best_checkpoint"],
        "final_checkpoint": summary["checkpoint"],
    }
    print(
        f"  DONE {label} in {elapsed:.1f}s | test_ns_ppl={test_m['non_space_ppl']} "
        f"test_bpb={test_m['bits_per_byte']} b49_bpb={fl['bits_per_byte']} "
        f"pure_sp={fl['predicted_pure_space_rate']} g_rep3={fl['greedy_rep3_rate']} "
        f"c_rep3={fl['controlled_rep3_rate']} kw={fc['greedy_keyword_hits']}/{fc['controlled_keyword_hits']}",
        flush=True,
    )
    return result


def main() -> None:
    torch.set_num_threads(1)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_profile()
    train_docs, val_docs, test_docs, audit = _load_clean_splits()
    print("DATA AUDIT:", json.dumps(audit, indent=2), flush=True)

    tok_v3 = BrainstineTokenizer.load(V3_PATH)
    # Train experimental V4 on the full 49/49-subject training docs only (NEVER touch val/test!)
    v4_path = OUT_ROOT / "tokenizer_v4_exp_49subj.json"
    if v4_path.is_file():
        tok_v4 = BrainstineTokenizerV4.load(v4_path)
        print(f"Loaded cached experimental V4 tokenizer (vocab={tok_v4.vocab_size})", flush=True)
    else:
        print("Training experimental Tokenizer V4 on 1,047 train docs (first 3,000 chars/doc, 49/49 subjects)...", flush=True)
        t_v4 = time.perf_counter()
        tok_v4 = BrainstineTokenizerV4.train(
            texts=[d["text"][:3000] for d in train_docs],
            vocab_size=4096,
            min_pair_freq=4,
        )
        tok_v4.save(v4_path)
        print(f"V4 trained in {time.perf_counter() - t_v4:.1f}s (vocab={tok_v4.vocab_size})", flush=True)

    # Tokenize identical docs & splits with both V3 and V4 (fair apples-to-apples)
    seq_len = 96
    v3_tr_w, v3_tr_s, v3_tr_stats = _tokenize_windows(train_docs, tok_v3, seq_len=seq_len, max_windows_per_doc=5)
    v3_va_w, _, v3_va_stats = _tokenize_windows(val_docs, tok_v3, seq_len=seq_len, max_windows_per_doc=2)
    v3_te_w, _, v3_te_stats = _tokenize_windows(test_docs, tok_v3, seq_len=seq_len, max_windows_per_doc=2)

    v4_tr_w, v4_tr_s, v4_tr_stats = _tokenize_windows(train_docs, tok_v4, seq_len=seq_len, max_windows_per_doc=5)
    v4_va_w, _, v4_va_stats = _tokenize_windows(val_docs, tok_v4, seq_len=seq_len, max_windows_per_doc=2)
    v4_te_w, _, v4_te_stats = _tokenize_windows(test_docs, tok_v4, seq_len=seq_len, max_windows_per_doc=2)

    tok_comparison = {
        "v3": {"train": v3_tr_stats, "val": v3_va_stats, "test": v3_te_stats, "status": "PRODUCTION_BASELINE_PRESERVED"},
        "v4": {"train": v4_tr_stats, "val": v4_va_stats, "test": v4_te_stats, "status": "EXPERIMENTAL_NOT_PROMOTED", "path": str(v4_path)},
        "why_v4_differs": (
            "Tokenizer V3 encodes standalone ASCII space ' ' as a dedicated frequent token (id=264, ~33% of tokens), "
            "inflating sequence length and rewarding argmax space collapse under small-model cross-entropy. "
            "Experimental V4 uses GPT-2-style pre-tokenization that attaches leading spaces to words, raising "
            "bytes/token compression and eliminating standalone-space probability domination."
        ),
    }
    print("TOK COMPARE:", json.dumps({"v3_bpt": v3_tr_stats["bytes_per_token"], "v3_sp": v3_tr_stats["space_token_fraction"], "v4_bpt": v4_tr_stats["bytes_per_token"], "v4_sp": v4_tr_stats["space_token_fraction"]}), flush=True)

    runs = [
        _run_one("major_v3_dense_160s", "dense", "tokenizer_v3", tok_v3, v3_tr_w, v3_tr_s, v3_va_w, v3_te_w, v3_va_stats["bytes_per_token"], v3_te_stats["bytes_per_token"], max_steps=160, seed=42),
        _run_one("major_v4_dense_160s", "dense", "tokenizer_v4_exp", tok_v4, v4_tr_w, v4_tr_s, v4_va_w, v4_te_w, v4_va_stats["bytes_per_token"], v4_te_stats["bytes_per_token"], max_steps=160, seed=42),
        _run_one("major_v4_moe_160s", "moe", "tokenizer_v4_exp", tok_v4, v4_tr_w, v4_tr_s, v4_va_w, v4_te_w, v4_va_stats["bytes_per_token"], v4_te_stats["bytes_per_token"], max_steps=160, seed=42),
        _run_one("major_v3_dense_320s", "dense", "tokenizer_v3", tok_v3, v3_tr_w, v3_tr_s, v3_va_w, v3_te_w, v3_va_stats["bytes_per_token"], v3_te_stats["bytes_per_token"], max_steps=320, seed=42),
        _run_one("major_v4_dense_320s", "dense", "tokenizer_v4_exp", tok_v4, v4_tr_w, v4_tr_s, v4_va_w, v4_te_w, v4_va_stats["bytes_per_token"], v4_te_stats["bytes_per_token"], max_steps=320, seed=42),
    ]

    summary = {
        "experiment_suite": "major_execution_49subj_v3_vs_v4_dense_vs_moe",
        "hardware": hw,
        "data_audit": audit,
        "tokenizer_comparison": tok_comparison,
        "runs": runs,
    }
    out_file = OUT_ROOT / "experiments_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {out_file}", flush=True)


if __name__ == "__main__":
    main()
