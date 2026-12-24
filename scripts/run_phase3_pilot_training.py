"""Brainstine Model Lab — Phase 3 Bounded Continuation Training & 10-Domain Evaluation.

Continues from the preserved authoritative Phase 1/2 checkpoint
(`checkpoints/phase1_lm/best_val.pt`, Step 2,000) into a NEW directory
(`checkpoints/phase3_lm/`) using `brainstine.phase2_training.run_phase2_training`
on the newly materialized unique Phase 3 delta corpus (`data/corpus_phase3/shards/`).

Guarantees:
- Never modifies or overwrites `checkpoints/phase1_lm/`.
- Verifies tokenizer vocab SHA-256, dataset manifest SHA-256, and zero split leakage.
- Measures exact weight mutations (changed tensors, L2 norm) and start/end SHA-256.
- Runs reproducible 10-domain evaluation separating memorization vs generalization.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import torch

from brainstine.checkpoint import load_checkpoint
from brainstine.config import BrainstineConfig
from brainstine.model import BrainstineLM
from brainstine.phase2_intelligence_eval import evaluate_phase2_intelligence
from brainstine.phase2_training import run_phase2_training
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.training import TrainingConfig

REPO_ROOT = Path(__file__).resolve().parent.parent

PHASE1_BEST_CKPT = REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt"
PHASE1_BEST_EXPECTED_SHA256 = "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d"

TOKENIZER_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
TOKENIZER_EXPECTED_VOCAB_SHA256 = "4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7"

PHASE3_DATASET_DIR = REPO_ROOT / "data" / "corpus_phase3" / "shards"
PHASE3_EXPECTED_MANIFEST_SHA256 = "83256a319e55eeb695cbe3eb1b64df6fe7625a1813bdd89c8da2d12e3808cba9"

PHASE3_CKPT_DIR = REPO_ROOT / "checkpoints" / "phase3_lm"
V3_TRAIN_DOCS = REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    assert PHASE1_BEST_CKPT.is_file(), f"Missing baseline checkpoint: {PHASE1_BEST_CKPT}"
    start_sha_before = _sha256_file(PHASE1_BEST_CKPT)
    assert start_sha_before == PHASE1_BEST_EXPECTED_SHA256, (
        f"Baseline SHA mismatch: {start_sha_before} != {PHASE1_BEST_EXPECTED_SHA256}"
    )

    tokenizer = BrainstineTokenizer.load(TOKENIZER_PATH)
    base_ckpt = load_checkpoint(PHASE1_BEST_CKPT, map_location="cpu")
    model_cfg = BrainstineConfig.from_dict(base_ckpt["model_config"])
    base_state = {k: v.detach().cpu().clone() for k, v in base_ckpt["model_state_dict"].items()}

    # 50 real optimizer continuation steps (2000 -> 2050) on unseen Phase 3 delta shards.
    # batch_size=4 * seq_len=128 * grad_accum_steps=2 = 1,024 tokens/step => 51,200 tokens processed.
    train_cfg = TrainingConfig(
        batch_size=4,
        seq_len=128,
        grad_accum_steps=2,
        learning_rate=2.0e-4,
        min_learning_rate=5.0e-5,
        warmup_steps=5,
        lr_schedule="cosine",
        weight_decay=0.1,
        max_grad_norm=1.0,
        max_steps=2050,
        eval_interval=25,
        checkpoint_interval=50,
        log_interval=10,
        seed=3003,
        dataset_dir=str(PHASE3_DATASET_DIR),
        tokenizer_path=str(TOKENIZER_PATH),
        checkpoint_dir=str(PHASE3_CKPT_DIR),
        device="cpu",
        mixed_precision="none",
        isolate_documents=True,
    )

    log_events = []
    eval_events = []

    def _on_log(ev):
        log_events.append(ev)
        print(
            f"[TRAIN] step={ev.get('step')} loss={ev.get('loss', 0.0):.4f} "
            f"lr={ev.get('lr', 0.0):.6g} tok/s={ev.get('tokens_per_sec', 0.0):.1f}",
            flush=True,
        )

    def _on_eval(ev):
        eval_events.append(ev)
        print(
            f"[EVAL]  step={ev.get('step')} val_loss={ev.get('val_loss', 0.0):.4f} "
            f"ppl={ev.get('perplexity', 0.0):.2f} acc={ev.get('accuracy', 0.0):.4f}",
            flush=True,
        )

    print("=== Launching Phase 3 Exact Continuation (2000 -> 2050) ===", flush=True)
    res = run_phase2_training(
        model_config=model_cfg,
        training_config=train_cfg,
        tokenizer=tokenizer,
        expected_manifest_sha256=PHASE3_EXPECTED_MANIFEST_SHA256,
        expected_tokenizer_vocab_sha256=TOKENIZER_EXPECTED_VOCAB_SHA256,
        resume_from=PHASE1_BEST_CKPT,
        allow_transfer=False,
        max_val_batches=16,
        on_log=_on_log,
        on_eval=_on_eval,
    )

    run_res = res["run_result"]
    final_ckpt_path = Path(run_res.latest_checkpoint)
    final_ckpt_sha = _sha256_file(final_ckpt_path)

    # Confirm preserved Phase 1/2 baseline is byte-for-byte untouched.
    start_sha_after = _sha256_file(PHASE1_BEST_CKPT)
    assert start_sha_after == PHASE1_BEST_EXPECTED_SHA256, "Phase 1/2 baseline checkpoint was modified!"

    # Measure exact tensor mutations across all trainable parameters.
    final_ckpt = load_checkpoint(final_ckpt_path, map_location="cpu")
    final_state = final_ckpt["model_state_dict"]
    changed_tensors = 0
    total_tensors = len(base_state)
    sq_diff = 0.0
    for k, v0 in base_state.items():
        v1 = final_state[k].detach().cpu()
        diff = (v1 - v0).float()
        if float(diff.abs().max().item()) > 0.0:
            changed_tensors += 1
        sq_diff += float((diff * diff).sum().item())
    l2_delta = sq_diff ** 0.5

    # Read Phase 3 unique corpus token count for honest processed-vs-unique accounting.
    p3_manifest = json.loads((PHASE3_DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    unique_train_tokens_phase3 = sum(
        int(s.get("num_tokens", s.get("token_count", 0))) for s in p3_manifest.get("splits", {}).get("train", [])
    )

    # Keep only the authoritative step checkpoint + provenance json inside checkpoints/phase3_lm
    # to conserve 4 GiB tmpfs RAM.
    pruned = []
    for p in sorted(PHASE3_CKPT_DIR.glob("*.pt")):
        if p.resolve() != final_ckpt_path.resolve():
            pruned.append(p.name)
            p.unlink(missing_ok=True)

    run_report = {
        "schema_version": "phase3_training_run_v1",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 2),
        "run_mode": res["preflight"]["run_mode"],
        "use_fresh_optimizer": res["preflight"]["use_fresh_optimizer"],
        "reset_scheduler_on_resume": res["preflight"]["reset_scheduler_on_resume"],
        "baseline_checkpoint": str(PHASE1_BEST_CKPT.relative_to(REPO_ROOT)),
        "baseline_sha256": start_sha_before,
        "baseline_preserved_unchanged": start_sha_after == PHASE1_BEST_EXPECTED_SHA256,
        "final_checkpoint": str(final_ckpt_path.relative_to(REPO_ROOT)),
        "final_checkpoint_sha256": final_ckpt_sha,
        "final_checkpoint_bytes": final_ckpt_path.stat().st_size,
        "pruned_duplicate_checkpoints": pruned,
        "dataset_dir": str(PHASE3_DATASET_DIR.relative_to(REPO_ROOT)),
        "dataset_manifest_sha256": PHASE3_EXPECTED_MANIFEST_SHA256,
        "tokenizer_vocab_sha256": TOKENIZER_EXPECTED_VOCAB_SHA256,
        "unique_corpus_train_tokens_phase3_delta": unique_train_tokens_phase3,
        "unique_corpus_train_tokens_combined_v3_plus_phase3": 9_534_881 + unique_train_tokens_phase3,
        "start_step": int(run_res.start_step),
        "final_step": int(run_res.final_step),
        "optimizer_steps_executed": int(run_res.final_step) - int(run_res.start_step),
        "tokens_processed_this_run_non_pad": int(run_res.total_non_pad_tokens_seen),
        "mean_tokens_per_sec": round(float(run_res.mean_tokens_per_sec), 2),
        "changed_tensors": changed_tensors,
        "total_tensors": total_tensors,
        "weight_l2_delta": round(l2_delta, 6),
        "initial_val_metrics": run_res.initial_val_metrics,
        "final_val_metrics": run_res.final_val_metrics,
        "log_events": log_events,
        "eval_events": eval_events,
        "health_report": run_res.health_report,
        "stop_reason": run_res.stop_reason,
    }
    (REPO_ROOT / "docs" / "PHASE_3_TRAINING_RUN.json").write_text(
        json.dumps(run_report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"=== Phase 3 Training Complete: step {run_res.start_step} -> {run_res.final_step}, "
        f"changed={changed_tensors}/{total_tensors}, L2={l2_delta:.4f}, "
        f"tok/s={run_res.mean_tokens_per_sec:.1f} ===",
        flush=True,
    )

    # Evaluate BOTH baseline Step 2,000 and Phase 3 Step 2,050 on the 10-domain suite.
    print("=== Evaluating Baseline (Step 2,000) & Phase 3 (Step 2,050) ===", flush=True)
    m_base = BrainstineLM(model_cfg)
    m_base.load_state_dict(base_ckpt["model_state_dict"])
    eval_base = evaluate_phase2_intelligence(
        m_base,
        tokenizer,
        label="phase1_2_step_002000_best_val",
        train_docs_path=V3_TRAIN_DOCS,
        num_memorization_probes=10,
        max_new_tokens=24,
    )

    m_p3 = BrainstineLM(model_cfg)
    m_p3.load_state_dict(final_ckpt["model_state_dict"])
    eval_p3 = evaluate_phase2_intelligence(
        m_p3,
        tokenizer,
        label="phase3_step_002050",
        train_docs_path=V3_TRAIN_DOCS,
        num_memorization_probes=10,
        max_new_tokens=24,
    )

    combined_eval = {
        "schema_version": "phase3_intelligence_eval_comparison_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_step_2000": eval_base,
        "phase3_step_2050": eval_p3,
        "deltas": {
            "generalization_loss_delta_nats": round(
                eval_p3["generalization_summary"]["mean_loss_nats"]
                - eval_base["generalization_summary"]["mean_loss_nats"],
                6,
            ),
            "generalization_ppl_delta": round(
                eval_p3["generalization_summary"]["mean_perplexity"]
                - eval_base["generalization_summary"]["mean_perplexity"],
                4,
            ),
            "generalization_mcq_acc_delta": round(
                (eval_p3["generalization_summary"]["mcq_accuracy"] or 0.0)
                - (eval_base["generalization_summary"]["mcq_accuracy"] or 0.0),
                4,
            ),
            "generalization_keyword_hit_delta": round(
                eval_p3["generalization_summary"]["mean_keyword_hit_rate"]
                - eval_base["generalization_summary"]["mean_keyword_hit_rate"],
                4,
            ),
            "memorization_loss_delta_nats": round(
                eval_p3["memorization_summary"]["mean_loss_nats"]
                - eval_base["memorization_summary"]["mean_loss_nats"],
                6,
            ),
            "memorization_ppl_delta": round(
                eval_p3["memorization_summary"]["mean_perplexity"]
                - eval_base["memorization_summary"]["mean_perplexity"],
                4,
            ),
        },
    }
    (REPO_ROOT / "docs" / "PHASE_3_INTELLIGENCE_EVAL_RESULTS.json").write_text(
        json.dumps(combined_eval, indent=2) + "\n", encoding="utf-8"
    )
    print("EVAL_DELTAS:", json.dumps(combined_eval["deltas"], indent=2), flush=True)


if __name__ == "__main__":
    main()
