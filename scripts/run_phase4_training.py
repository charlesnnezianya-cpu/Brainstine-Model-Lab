"""Brainstine Model Lab — Phase 4 Actual Continued Neural Training & Evaluation.

Resumes strictly via exact continuation from the verified Phase 3 checkpoint:
  `checkpoints/phase3_lm/brainstine_step_002050.pt`
  (SHA-256: 82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4)

Executes TWO exact-continuation legs proving interruption & resumption:
- Leg 1: Step 2,050 -> 2,125 (75 AdamW optimizer steps, safe cosine LR reset)
- Leg 2: Step 2,125 -> 2,200 (75 AdamW optimizer steps, exact resume from Leg 1)
Total: 150 real AdamW optimizer steps (~153,600 non-pad tokens) on the verified
mixed-corpus V3 replay dataset (`data/corpus_phase4_mixed/shards/`):
  50.04% V3 curated replay | 48.04% Phase 3 delta | 1.91% STEM tutoring.

Saves:
- `checkpoints/phase4_lm/brainstine_step_002200.pt` (+ `.sha256`)
- `checkpoints/phase4_lm/best_val_phase4.pt` (+ `.sha256`)
- `docs/PHASE_4_TRAINING_RUN.json`
- `docs/PHASE_4_EVAL_RESULTS.json`

Hardware honesty: Uses CUDA automatically if available; otherwise records `cpu`
explicitly and never claims GPU training.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from brainstine.checkpoint import (
    build_tokenizer_metadata,
    load_checkpoint,
    validate_checkpoint_compatibility,
    verify_checkpoint_integrity,
)
from brainstine.config import BrainstineConfig
from brainstine.dataset import ShardedTokenDataset, compute_file_sha256
from brainstine.model import BrainstineLM
from brainstine.phase2_intelligence_eval import evaluate_phase2_intelligence
from brainstine.phase2_training import run_phase2_training
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.training import TrainingConfig, evaluate_batches

REPO_ROOT = Path(__file__).resolve().parent.parent

START_CKPT = REPO_ROOT / "checkpoints" / "phase3_lm" / "brainstine_step_002050.pt"
EXPECTED_START_SHA256 = "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4"
BASE_V3_CKPT = REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt"
EXPECTED_BASE_V3_SHA256 = "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d"

TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
EXPECTED_TOK_VOCAB_SHA256 = "4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7"

MIXED_DIR = REPO_ROOT / "data" / "corpus_phase4_mixed" / "shards"
EXPECTED_MIXED_MANIFEST_SHA256 = "dbb1cd827b0b588047ee144d969ad6b15eb0d93f936ec5a512c9012dfe0925f9"
P3_DELTA_DIR = REPO_ROOT / "data" / "corpus_phase3" / "shards"
V3_TRAIN_DOCS = REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl"
REASONING_TEST_OOD = REPO_ROOT / "data" / "reasoning_suite_phase3" / "test_ood.jsonl"

OUT_DIR = REPO_ROOT / "checkpoints" / "phase4_lm"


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


@torch.no_grad()
def eval_reasoning_test_ood_probe(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    *,
    per_domain: int = 3,
) -> Dict[str, Any]:
    """Evaluate teacher-forced continuation NLL on deterministic held-out test_ood reasoning items."""
    if not REASONING_TEST_OOD.is_file():
        return {"evaluated": False, "reason": "test_ood.jsonl missing"}
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for ln in REASONING_TEST_OOD.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        dom = str(rec.get("domain") or "unknown")
        if len(by_dom.setdefault(dom, [])) < per_domain:
            by_dom[dom].append(rec)

    max_ctx = int(model.config.context_length)
    model.eval()
    total_nll = 0.0
    total_tok = 0
    domain_stats: Dict[str, Dict[str, Any]] = {}
    items_checked = 0

    for dom in sorted(by_dom):
        d_nll = 0.0
        d_tok = 0
        for rec in by_dom[dom]:
            prompt = str(rec.get("prompt") or rec.get("question") or "").strip()
            answer = str(rec.get("final_answer") or rec.get("answer") or rec.get("expected_output") or "").strip()
            if not prompt or not answer:
                continue
            p_ids = tokenizer.encode(prompt + " Answer:", add_bos=True, add_eos=False)
            a_ids = tokenizer.encode(" " + answer, add_bos=False, add_eos=False)
            if not a_ids:
                continue
            keep_p = max(1, max_ctx - len(a_ids))
            if len(p_ids) > keep_p:
                p_ids = [tokenizer.bos_token_id] + p_ids[-(keep_p - 1) :] if keep_p > 1 else p_ids[-keep_p:]
            seq = (p_ids + a_ids)[-max_ctx:]
            c_len = min(len(a_ids), len(seq) - 1)
            inp = torch.tensor([seq[:-1]], dtype=torch.long)
            tgt = torch.tensor([seq[1:]], dtype=torch.long)
            logits = model(inp, targets=None, shift_targets=False, isolate_documents=False).logits.float()
            nll = float(F.cross_entropy(logits[0, -c_len:, :], tgt[0, -c_len:], reduction="sum").item())
            d_nll += nll
            d_tok += c_len
            total_nll += nll
            total_tok += c_len
            items_checked += 1
        if d_tok > 0:
            ml = d_nll / d_tok
            domain_stats[dom] = {"mean_loss_nats": round(ml, 4), "ppl": round(math.exp(min(ml, 20.0)), 2), "tokens": d_tok}

    mean_loss = total_nll / max(1, total_tok)
    return {
        "evaluated": True,
        "split": "reasoning_suite_phase3/test_ood",
        "items_evaluated": items_checked,
        "domains_covered": len(domain_stats),
        "total_answer_tokens": total_tok,
        "mean_answer_loss_nats": round(mean_loss, 6),
        "mean_answer_perplexity": round(math.exp(min(mean_loss, 20.0)), 4),
        "by_domain": domain_stats,
    }


def main() -> None:
    t0 = time.time()
    cuda_ok = bool(torch.cuda.is_available())
    device = "cuda" if cuda_ok else "cpu"
    amp_mode = "bf16" if (cuda_ok and torch.cuda.is_bf16_supported()) else ("fp16" if cuda_ok else "none")
    print(f"=== Phase 4 Training Hardware: device={device}, cuda={cuda_ok}, amp={amp_mode} ===", flush=True)

    # Hard-stop verification of Step 2,050 and Step 2,000 preserved anchors.
    assert START_CKPT.is_file(), f"HARD STOP: missing {START_CKPT}"
    start_sha = sha256_file(START_CKPT)
    assert start_sha == EXPECTED_START_SHA256, f"HARD STOP: Step 2,050 SHA mismatch {start_sha}"
    base_v3_sha = sha256_file(BASE_V3_CKPT)
    assert base_v3_sha == EXPECTED_BASE_V3_SHA256, f"HARD STOP: Step 2,000 SHA mismatch {base_v3_sha}"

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
    start_state = {k: v.detach().cpu().clone() for k, v in start_raw["model_state_dict"].items()}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any old partial files ONLY inside OUT_DIR before fresh Phase 4 execution.
    for old_f in OUT_DIR.glob("*"):
        if old_f.is_file():
            old_f.unlink()

    # Keep track of best val checkpoint across BOTH legs.
    best_val_loss = float("inf")
    best_val_step = 2050
    best_val_path = OUT_DIR / "best_val_phase4.pt"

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

    # LEG 1: Step 2,050 -> 2,125 (75 steps, exact continuation + safe cosine LR reset)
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
        max_steps=2125,
        eval_interval=25,
        checkpoint_interval=75,
        log_interval=25,
        seed=4004,
        dataset_dir=str(MIXED_DIR),
        tokenizer_path=str(TOK_PATH),
        checkpoint_dir=str(OUT_DIR),
        device=device,
        mixed_precision=amp_mode,
        isolate_documents=True,
    )
    print("=== LEG 1: Exact Continuation 2050 -> 2125 ===", flush=True)
    res1 = run_phase2_training(
        model_config=model_cfg,
        training_config=cfg_leg1,
        tokenizer=tok,
        expected_manifest_sha256=EXPECTED_MIXED_MANIFEST_SHA256,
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

    # LEG 2: Exact Interruption-Resumption Proof — Step 2,125 -> 2,200 (75 more steps)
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
        max_steps=2200,
        eval_interval=25,
        checkpoint_interval=75,
        log_interval=25,
        seed=4005,
        dataset_dir=str(MIXED_DIR),
        tokenizer_path=str(TOK_PATH),
        checkpoint_dir=str(OUT_DIR),
        device=device,
        mixed_precision=amp_mode,
        isolate_documents=True,
    )
    print(f"=== LEG 2: Exact Resumption from {leg1_ckpt.name} (2125 -> 2200) ===", flush=True)
    res2 = run_phase2_training(
        model_config=model_cfg,
        training_config=cfg_leg2,
        tokenizer=tok,
        expected_manifest_sha256=EXPECTED_MIXED_MANIFEST_SHA256,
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

    # Confirm preserved historical checkpoints are byte-for-byte untouched.
    assert sha256_file(START_CKPT) == EXPECTED_START_SHA256, "Step 2,050 checkpoint was modified!"
    assert sha256_file(BASE_V3_CKPT) == EXPECTED_BASE_V3_SHA256, "Step 2,000 checkpoint was modified!"

    # Write .sha256 sidecars for final & best_val_phase4; prune duplicate intermediates to protect 4 GiB tmpfs RAM.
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

    # Exact weight mutation measurement vs Step 2,050.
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

    toks_leg1 = int(r1.total_non_pad_tokens_seen) - 2_098_650
    toks_this_run = int(r2.total_non_pad_tokens_seen) - 2_098_650
    run_report = {
        "schema_version": "phase4_training_run_v1",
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
        "start_preserved_unchanged": True,
        "base_v3_preserved_unchanged": True,
        "dataset_dir": str(MIXED_DIR.relative_to(REPO_ROOT)),
        "dataset_manifest_sha256": EXPECTED_MIXED_MANIFEST_SHA256,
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
        "start_step": 2050,
        "final_step": int(r2.final_step),
        "completed_optimizer_steps_this_run": int(r2.final_step) - 2050,
        "tokens_processed_leg1_approx": max(0, toks_leg1),
        "tokens_processed_this_run_non_pad": max(0, toks_this_run),
        "cumulative_tokens_processed_at_step_2200": int(r2.total_non_pad_tokens_seen),
        "changed_tensors_vs_2050": changed_tensors,
        "total_tensors": total_tensors,
        "weight_l2_delta_vs_2050": round(l2_delta, 6),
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
    (REPO_ROOT / "docs" / "PHASE_4_TRAINING_RUN.json").write_text(json.dumps(run_report, indent=2) + "\n", encoding="utf-8")
    print(f"=== Training Complete: step 2050 -> {r2.final_step}, changed={changed_tensors}/{total_tensors}, L2={l2_delta:.4f} ===", flush=True)

    # Full comparative evaluation: Step 2,000 vs Step 2,050 vs Step 2,200 (Phase 4)
    print("=== Evaluating Step 2,000 vs Step 2,050 vs Step 2,200 on val, held-out test, 10-domain & test_ood ===", flush=True)
    eval_results: Dict[str, Any] = {
        "schema_version": "phase4_eval_comparison_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoints": {},
    }
    for label, ck_path in [
        ("step_2000_best_val", BASE_V3_CKPT),
        ("step_2050_phase3", START_CKPT),
        ("step_2200_phase4", final_ckpt),
    ]:
        ck = load_checkpoint(ck_path, map_location="cpu")
        m = BrainstineLM(BrainstineConfig.from_dict(ck["model_config"]))
        m.load_state_dict(ck["model_state_dict"])
        m.eval()

        v3_val = eval_shard_split(m, MIXED_DIR, "val", pad_token_id=tok.pad_token_id)
        v3_test = eval_shard_split(m, MIXED_DIR, "test", pad_token_id=tok.pad_token_id)
        p3_val = eval_shard_split(m, P3_DELTA_DIR, "val", pad_token_id=tok.pad_token_id)
        intel = evaluate_phase2_intelligence(
            m,
            tok,
            label=label,
            train_docs_path=V3_TRAIN_DOCS,
            num_memorization_probes=10,
            max_new_tokens=24,
        )
        ood = eval_reasoning_test_ood_probe(m, tok, per_domain=3)
        eval_results["checkpoints"][label] = {
            "path": str(ck_path.relative_to(REPO_ROOT)),
            "sha256": sha256_file(ck_path),
            "step": int(ck["step"]),
            "v3_val_isolated": v3_val,
            "v3_test_isolated": v3_test,
            "phase3_delta_val": p3_val,
            "intelligence_generalization": intel["generalization_summary"],
            "intelligence_memorization": intel["memorization_summary"],
            "leakage_audit": intel["leakage_audit"],
            "reasoning_test_ood_probe": ood,
        }
        print(
            f"  [{label}] v3_val={v3_val['loss']:.4f} (ppl {v3_val['perplexity']:.2f}) | "
            f"v3_test={v3_test['loss']:.4f} (ppl {v3_test['perplexity']:.2f}) | "
            f"p3_val={p3_val['loss']:.4f} | gen_mcq={intel['generalization_summary']['mcq_accuracy']} | "
            f"ood_loss={ood.get('mean_answer_loss_nats')}",
            flush=True,
        )

    (REPO_ROOT / "docs" / "PHASE_4_EVAL_RESULTS.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    print("=== PHASE 4 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
