"""Brainstine Model Lab — Phase 5 Actual Bounded CPU Training & Deep Comparative Evaluation.

Resumes strictly via exact continuation from the verified Phase 4 checkpoint:
  `checkpoints/phase4_lm/brainstine_step_002200.pt`
  (SHA-256: 364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666)

Honest Hardware Policy:
  Uses CUDA automatically if available; on this CPU-only container executes a
  bounded 2-leg continuation (Step 2,200 -> 2,275 -> 2,350 = 150 AdamW optimizer
  steps, ~153,600 non-padding tokens) on the Phase 5 Stage 1–6 Curriculum + V3
  Replay dataset (`data/corpus_phase5_curriculum/shards/`), proves mid-run resume,
  and explicitly labels the run CPU-only (never claiming GPU training).

Saves:
  - `checkpoints/phase5_lm/brainstine_step_002350.pt` (+ `.sha256`)
  - `checkpoints/phase5_lm/best_val_phase5.pt` (+ `.sha256`)
  - `docs/PHASE_5_TRAINING_RUN.json`
  - `docs/PHASE_5_INTELLIGENCE_EVAL_RESULTS.json`
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List

import torch

from brainstine.checkpoint import (
    build_tokenizer_metadata,
    load_checkpoint,
    validate_checkpoint_compatibility,
    verify_checkpoint_integrity,
)
from brainstine.config import BrainstineConfig
from brainstine.dataset import ShardedTokenDataset
from brainstine.model import BrainstineLM
from brainstine.phase2_intelligence_eval import (
    PHASE2_GENERALIZATION_CASES,
    evaluate_phase2_intelligence,
)
from brainstine.phase2_training import run_phase2_training
from brainstine.phase5_curriculum import (
    PHASE5_UNSEEN_EVAL_CASES,
    audit_phase5_curriculum,
    diagnose_mcq_scoring,
    evaluate_reasoning_ood_subset,
)
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.training import TrainingConfig, evaluate_batches

REPO_ROOT = Path(__file__).resolve().parent.parent

START_CKPT = REPO_ROOT / "checkpoints" / "phase4_lm" / "brainstine_step_002200.pt"
EXPECTED_START_SHA256 = "364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666"
BASE_V3_CKPT = REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt"
EXPECTED_BASE_V3_SHA256 = "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d"
P3_CKPT = REPO_ROOT / "checkpoints" / "phase3_lm" / "brainstine_step_002050.pt"
EXPECTED_P3_SHA256 = "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4"

TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
EXPECTED_TOK_VOCAB_SHA256 = "4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7"

CURR_DIR = REPO_ROOT / "data" / "corpus_phase5_curriculum" / "shards"
EXPECTED_CURR_MANIFEST_SHA256 = "5d6b2fab69a7bdf2b2be96c841acde47aa63d01368403a6210b271cd635ea828"
P5_MAIN_DIR = REPO_ROOT / "data" / "corpus_phase5" / "shards"
V3_TRAIN_DOCS = REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl"
REASONING_TEST_OOD = REPO_ROOT / "data" / "reasoning_suite_phase5" / "test_ood.jsonl"

OUT_DIR = REPO_ROOT / "checkpoints" / "phase5_lm"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sidecar(path: Path, sha: str) -> None:
    path.with_name(path.name + ".sha256").write_text(f"{sha}  {path.name}\n", encoding="utf-8")


@torch.no_grad()
def eval_shard_split(
    model: BrainstineLM,
    dataset_dir: Path,
    split: str,
    *,
    seq_len: int = 128,
    batch_size: int = 4,
    max_batches: int = 24,
    device: str = "cpu",
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    ds = ShardedTokenDataset(dataset_dir, split=split, seq_len=seq_len, pad_token_id=pad_token_id)
    try:
        batches = list(
            itertools.islice(
                ds.iter_batches(batch_size=batch_size, shuffle=False, device=device, mask_cross_document_targets=True),
                max_batches,
            )
        )
        em = evaluate_batches(model, batches, ignore_index=pad_token_id, isolate_documents=True)
        out = asdict(em)
        return {
            "loss": round(float(out.get("loss", 0.0)), 6),
            "perplexity": round(float(out.get("perplexity", 0.0)), 4),
            "accuracy": round(float(out.get("accuracy", 0.0)), 6),
            "correct_tokens": int(out.get("correct_tokens", 0)),
            "num_non_pad_tokens": int(out.get("num_non_pad_tokens", 0)),
            "batches": len(batches),
        }
    finally:
        ds.close()


def main() -> None:
    t0 = time.time()
    cuda_ok = bool(torch.cuda.is_available())
    device = "cuda" if cuda_ok else "cpu"
    amp_mode = "bf16" if (cuda_ok and torch.cuda.is_bf16_supported()) else ("fp16" if cuda_ok else "none")
    print(f"=== Phase 5 Training Hardware: device={device}, cuda={cuda_ok}, amp={amp_mode} ===", flush=True)

    # Hard-stop verification of preserved anchors and curriculum cleanliness.
    assert START_CKPT.is_file(), f"HARD STOP: missing {START_CKPT}"
    start_sha = sha256_file(START_CKPT)
    assert start_sha == EXPECTED_START_SHA256, f"HARD STOP: Step 2,200 SHA mismatch {start_sha}"
    assert sha256_file(BASE_V3_CKPT) == EXPECTED_BASE_V3_SHA256, "HARD STOP: Step 2,000 SHA mismatch"
    assert sha256_file(P3_CKPT) == EXPECTED_P3_SHA256, "HARD STOP: Step 2,050 SHA mismatch"

    audit = audit_phase5_curriculum(REPO_ROOT)
    assert audit["contamination_free"], f"HARD STOP: curriculum contamination: {audit['heldout_eval_leakage_hits']}"

    tok = BrainstineTokenizer.load(TOK_PATH)
    assert tok.vocab_sha256 == EXPECTED_TOK_VOCAB_SHA256, "HARD STOP: Tokenizer V3 vocab hash mismatch"

    assert verify_checkpoint_integrity(START_CKPT).get("valid") is True
    start_raw = load_checkpoint(START_CKPT, map_location="cpu")
    model_cfg = BrainstineConfig.from_dict(start_raw["model_config"])
    validate_checkpoint_compatibility(
        start_raw,
        model=BrainstineLM(model_cfg),
        expected_tokenizer_metadata=build_tokenizer_metadata(tok),
    )
    prior_cum_tokens = int(start_raw.get("metrics", {}).get("total_non_pad_tokens_seen", 2_252_213))
    start_state = {k: v.detach().cpu().clone() for k, v in start_raw["model_state_dict"].items()}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in OUT_DIR.glob("*"):
        if old_f.is_file():
            old_f.unlink()

    best_val_loss = float("inf")
    best_val_step = 2200
    best_val_path = OUT_DIR / "best_val_phase5.pt"

    def _make_on_eval(label: str):
        def _cb(ev: Dict[str, Any]) -> None:
            print(
                f"[{label}] step={ev.get('step')} val_loss={ev.get('val_loss', 0):.4f} "
                f"ppl={ev.get('val_perplexity', 0):.2f} acc={ev.get('val_accuracy', 0):.4f}",
                flush=True,
            )
        return _cb

    def _make_on_log(label: str):
        def _cb(ev: Dict[str, Any]) -> None:
            print(
                f"[{label}] step={ev.get('step')} loss={ev.get('loss', 0):.4f} "
                f"lr={ev.get('learning_rate', 0):.6g} tok/s={ev.get('tokens_per_sec', 0):.1f}",
                flush=True,
            )
        return _cb

    # LEG 1: Step 2,200 -> 2,275 (75 steps on Stage 1–6 Curriculum + V3 Replay)
    cfg_leg1 = TrainingConfig(
        batch_size=4,
        seq_len=128,
        grad_accum_steps=2,
        learning_rate=1.5e-4,
        min_learning_rate=3.0e-5,
        warmup_steps=10,
        lr_schedule="cosine",
        weight_decay=0.1,
        max_grad_norm=1.0,
        max_steps=2275,
        eval_interval=25,
        checkpoint_interval=75,
        log_interval=25,
        seed=5005,
        dataset_dir=str(CURR_DIR),
        tokenizer_path=str(TOK_PATH),
        checkpoint_dir=str(OUT_DIR),
        device=device,
        mixed_precision=amp_mode,
        isolate_documents=True,
    )
    print("=== LEG 1: Exact Continuation 2200 -> 2275 ===", flush=True)
    res1 = run_phase2_training(
        model_config=model_cfg,
        training_config=cfg_leg1,
        tokenizer=tok,
        expected_manifest_sha256=EXPECTED_CURR_MANIFEST_SHA256,
        expected_tokenizer_vocab_sha256=EXPECTED_TOK_VOCAB_SHA256,
        resume_from=START_CKPT,
        allow_transfer=False,
        max_val_batches=24,
        on_log=_make_on_log("LEG1"),
        on_eval=_make_on_eval("LEG1"),
    )
    r1 = res1["run_result"]
    leg1_ckpt = Path(r1.latest_checkpoint)
    leg1_val = float(r1.final_val_metrics.get("val_loss", 1e9))
    if leg1_val < best_val_loss:
        best_val_loss = leg1_val
        best_val_step = int(r1.final_step)
        shutil.copy2(leg1_ckpt, best_val_path)

    # LEG 2: Exact Resumption — Step 2,275 -> 2,350 (75 steps)
    cfg_leg2 = TrainingConfig(
        batch_size=4,
        seq_len=128,
        grad_accum_steps=2,
        learning_rate=1.0e-4,
        min_learning_rate=2.0e-5,
        warmup_steps=5,
        lr_schedule="cosine",
        weight_decay=0.1,
        max_grad_norm=1.0,
        max_steps=2350,
        eval_interval=25,
        checkpoint_interval=75,
        log_interval=25,
        seed=5006,
        dataset_dir=str(CURR_DIR),
        tokenizer_path=str(TOK_PATH),
        checkpoint_dir=str(OUT_DIR),
        device=device,
        mixed_precision=amp_mode,
        isolate_documents=True,
    )
    print(f"=== LEG 2: Exact Resumption from {leg1_ckpt.name} (2275 -> 2350) ===", flush=True)
    res2 = run_phase2_training(
        model_config=model_cfg,
        training_config=cfg_leg2,
        tokenizer=tok,
        expected_manifest_sha256=EXPECTED_CURR_MANIFEST_SHA256,
        expected_tokenizer_vocab_sha256=EXPECTED_TOK_VOCAB_SHA256,
        resume_from=leg1_ckpt,
        allow_transfer=False,
        max_val_batches=24,
        on_log=_make_on_log("LEG2"),
        on_eval=_make_on_eval("LEG2"),
    )
    r2 = res2["run_result"]
    final_ckpt = Path(r2.latest_checkpoint)
    leg2_val = float(r2.final_val_metrics.get("val_loss", 1e9))
    if leg2_val <= best_val_loss:
        best_val_loss = leg2_val
        best_val_step = int(r2.final_step)
        shutil.copy2(final_ckpt, best_val_path)

    # Confirm Phase 1, 3, 4 historical anchors remained byte-for-byte untouched.
    assert sha256_file(START_CKPT) == EXPECTED_START_SHA256
    assert sha256_file(BASE_V3_CKPT) == EXPECTED_BASE_V3_SHA256
    assert sha256_file(P3_CKPT) == EXPECTED_P3_SHA256

    final_sha = sha256_file(final_ckpt)
    _write_sidecar(final_ckpt, final_sha)
    best_sha = sha256_file(best_val_path)
    _write_sidecar(best_val_path, best_sha)

    keep_names = {final_ckpt.name, best_val_path.name}
    pruned: List[str] = []
    for p in sorted(OUT_DIR.glob("*.pt")):
        if p.name not in keep_names:
            pruned.append(p.name)
            p.unlink(missing_ok=True)

    # Exact weight mutation measurement vs Step 2,200.
    final_raw = load_checkpoint(final_ckpt, map_location="cpu")
    changed_tensors = 0
    total_tensors = len(start_state)
    sq_diff = 0.0
    for k, v0 in start_state.items():
        v1 = final_raw["model_state_dict"][k].detach().cpu()
        diff = (v1 - v0).float()
        if float(diff.abs().max().item()) > 0.0:
            changed_tensors += 1
        sq_diff += float((diff * diff).sum().item())
    l2_delta = sq_diff ** 0.5

    toks_this_run = max(0, int(r2.total_non_pad_tokens_seen) - prior_cum_tokens)
    run_report = {
        "schema_version": "phase5_training_run_v1",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 2),
        "actual_hardware": {
            "device": device,
            "cuda_available": cuda_ok,
            "mixed_precision": amp_mode,
            "cpu_threads": torch.get_num_threads(),
            "honest_label": "GPU_TRAINING" if cuda_ok else "CPU_ONLY_TRAINING_NO_GPU_IN_CONTAINER",
        },
        "start_checkpoint": str(START_CKPT.relative_to(REPO_ROOT)),
        "start_sha256": start_sha,
        "historical_anchors_preserved_unchanged": True,
        "dataset_dir": str(CURR_DIR.relative_to(REPO_ROOT)),
        "dataset_manifest_sha256": EXPECTED_CURR_MANIFEST_SHA256,
        "tokenizer_vocab_sha256": EXPECTED_TOK_VOCAB_SHA256,
        "legs": [
            {
                "leg": 1,
                "run_mode": res1["preflight"]["run_mode"],
                "use_fresh_optimizer": res1["preflight"]["use_fresh_optimizer"],
                "reset_scheduler_on_resume": res1["preflight"]["reset_scheduler_on_resume"],
                "start_step": int(r1.start_step),
                "final_step": int(r1.final_step),
                "mean_tokens_per_sec": round(float(r1.mean_tokens_per_sec), 2),
                "initial_val_metrics": r1.initial_val_metrics,
                "final_val_metrics": r1.final_val_metrics,
                "eval_history": r1.eval_history,
                "health_report": r1.health_report,
            },
            {
                "leg": 2,
                "resumed_from_leg1": leg1_ckpt.name,
                "run_mode": res2["preflight"]["run_mode"],
                "use_fresh_optimizer": res2["preflight"]["use_fresh_optimizer"],
                "reset_scheduler_on_resume": res2["preflight"]["reset_scheduler_on_resume"],
                "start_step": int(r2.start_step),
                "final_step": int(r2.final_step),
                "mean_tokens_per_sec": round(float(r2.mean_tokens_per_sec), 2),
                "initial_val_metrics": r2.initial_val_metrics,
                "final_val_metrics": r2.final_val_metrics,
                "eval_history": r2.eval_history,
                "health_report": r2.health_report,
            },
        ],
        "start_step": 2200,
        "final_step": int(r2.final_step),
        "completed_optimizer_steps_this_run": int(r2.final_step) - 2200,
        "tokens_processed_this_run_non_pad": toks_this_run,
        "cumulative_tokens_processed_at_step_2350": int(r2.total_non_pad_tokens_seen),
        "changed_tensors_vs_2200": changed_tensors,
        "total_tensors": total_tensors,
        "weight_l2_delta_vs_2200": round(l2_delta, 6),
        "final_checkpoint": str(final_ckpt.relative_to(REPO_ROOT)),
        "final_checkpoint_bytes": final_ckpt.stat().st_size,
        "final_checkpoint_sha256": final_sha,
        "best_val_checkpoint": str(best_val_path.relative_to(REPO_ROOT)),
        "best_val_step": best_val_step,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_bytes": best_val_path.stat().st_size,
        "best_val_sha256": best_sha,
        "pruned_intermediate_checkpoints": pruned,
    }
    (REPO_ROOT / "docs" / "PHASE_5_TRAINING_RUN.json").write_text(json.dumps(run_report, indent=2) + "\n", encoding="utf-8")
    print(f"=== Phase 5 Training Complete: step 2200 -> {r2.final_step}, changed={changed_tensors}/{total_tensors}, L2={l2_delta:.4f} ===", flush=True)

    # Full Comparative Evaluation & MCQ Diagnostic: Step 2,000 vs Step 2,200 vs Step 2,350
    print("=== Evaluating Step 2,000 vs Step 2,200 vs Step 2,350 + MCQ Diagnostics ===", flush=True)
    eval_results: Dict[str, Any] = {
        "schema_version": "phase5_eval_comparison_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "curriculum_audit": audit,
        "checkpoints": {},
    }
    for label, ck_path in [
        ("step_2000_best_val", BASE_V3_CKPT),
        ("step_2200_phase4", START_CKPT),
        ("step_2350_phase5", final_ckpt),
    ]:
        ck = load_checkpoint(ck_path, map_location="cpu")
        m = BrainstineLM(BrainstineConfig.from_dict(ck["model_config"]))
        m.load_state_dict(ck["model_state_dict"])
        m.eval()

        v3_val = eval_shard_split(m, CURR_DIR, "val", pad_token_id=tok.pad_token_id)
        v3_test = eval_shard_split(m, CURR_DIR, "test", pad_token_id=tok.pad_token_id)
        p5_val = eval_shard_split(m, P5_MAIN_DIR, "val", pad_token_id=tok.pad_token_id)
        intel_p2 = evaluate_phase2_intelligence(
            m,
            tok,
            label=label,
            train_docs_path=V3_TRAIN_DOCS,
            generalization_cases=PHASE2_GENERALIZATION_CASES,
            num_memorization_probes=10,
            max_new_tokens=24,
        )
        unseen_p5 = evaluate_phase2_intelligence(
            m,
            tok,
            label=f"{label}_p5_unseen",
            train_docs_path=None,
            generalization_cases=PHASE5_UNSEEN_EVAL_CASES,
            num_memorization_probes=0,
            max_new_tokens=24,
        )
        mcq_p2 = diagnose_mcq_scoring(m, tok, PHASE2_GENERALIZATION_CASES, label=f"{label}_phase2_20")
        mcq_p5 = diagnose_mcq_scoring(m, tok, PHASE5_UNSEEN_EVAL_CASES, label=f"{label}_phase5_unseen_11")
        ood = evaluate_reasoning_ood_subset(m, tok, REASONING_TEST_OOD, max_items=39)

        eval_results["checkpoints"][label] = {
            "path": str(ck_path.relative_to(REPO_ROOT)),
            "sha256": sha256_file(ck_path),
            "step": int(ck["step"]),
            "v3_val_isolated": v3_val,
            "v3_test_isolated": v3_test,
            "phase5_main_val_isolated": p5_val,
            "phase2_10domain_generalization": intel_p2["generalization_summary"],
            "phase2_memorization": intel_p2["memorization_summary"],
            "phase2_leakage_audit": intel_p2["leakage_audit"],
            "phase5_unseen_11cap_generalization": unseen_p5["generalization_summary"],
            "phase5_unseen_by_capability": unseen_p5["by_domain_generalization"],
            "phase5_unseen_sample_cases": unseen_p5["cases"][:5],
            "mcq_diagnosis_phase2": mcq_p2,
            "mcq_diagnosis_phase5_unseen": mcq_p5,
            "reasoning_phase5_test_ood": ood,
        }
        print(
            f"  [{label}] v3_val={v3_val['loss']:.4f} | v3_test={v3_test['loss']:.4f} | p5_val={p5_val['loss']:.4f} | "
            f"p2_mcq(mean/sum/pmi)={mcq_p2['mean_nll_accuracy']}/{mcq_p2['sum_nll_accuracy']}/{mcq_p2['pmi_nll_accuracy']} | "
            f"p5_unseen_mcq(mean/sum/pmi)={mcq_p5['mean_nll_accuracy']}/{mcq_p5['sum_nll_accuracy']}/{mcq_p5['pmi_nll_accuracy']} | "
            f"ood_ans_loss={ood['mean_answer_loss_nats']:.4f}",
            flush=True,
        )

    (REPO_ROOT / "docs" / "PHASE_5_INTELLIGENCE_EVAL_RESULTS.json").write_text(
        json.dumps(eval_results, indent=2) + "\n", encoding="utf-8"
    )
    print("=== PHASE 5 TRAINING & EVAL COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
