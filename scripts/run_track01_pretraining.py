"""Brainstine AI — Training Track 01 Official Pretraining Runner.

Wraps (does NOT duplicate) the authoritative Brainstine training system:
  - brainstine.pretraining.verify_pretraining_dataset
  - brainstine.engine.run_training_pipeline
  - brainstine.checkpoint.{verify_checkpoint_integrity, load_model_from_checkpoint}
  - brainstine.generation.generate_text
  - brainstine.config.{BrainstineConfig, TrainingConfig, estimate_memory_bytes}
  - brainstine.training.get_device_info
  - brainstine.corpus_engineering.AUTHORITATIVE_CORPUS_TARGET_TOKENS

Guarantees:
  - Fresh random initialization (never resumes from Phase 11 / Phase 13 pilot checkpoints).
  - Refuses to write inside protected pilot/dataset directories.
  - Enforces immutable dataset snapshots (SHA-256 manifest verification) on start and resume.
  - Enforces explicit document-boundary attention masking (isolate_documents=True).
  - Records full provenance in run_manifest.json and checkpoint SHA-256 hashes.
  - Compares step-0 baseline vs post-run validation metrics and generated samples.
  - Honestly distinguishes CPU-only controlled runs from cloud GPU runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from brainstine.checkpoint import (
    load_model_from_checkpoint,
    verify_checkpoint_integrity,
)
from brainstine.config import BrainstineConfig, TrainingConfig, estimate_memory_bytes
from brainstine.corpus_engineering import AUTHORITATIVE_CORPUS_TARGET_TOKENS
from brainstine.engine import TrainingRunResult, run_training_pipeline
from brainstine.generation import generate_text
from brainstine.model import BrainstineLM
from brainstine.pretraining import verify_pretraining_dataset
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.training import get_device_info


DEFAULT_DATASET_DIR = "data/corpus_phase14/shards"
DEFAULT_TOKENIZER_PATH = "data/corpus_phase10/tokenizer_v3.json"
DEFAULT_SNAPSHOT_ID = "corpus_phase14_v1"
DEFAULT_OUTPUT_DIR = "artifacts/runs/track01_p14_v1"

PROTECTED_DIR_SUBSTRINGS = (
    "corpus_phase10",
    "corpus_phase11",
    "corpus_phase12",
    "corpus_phase13",
    "corpus_phase14",
    "corpus_phase16_v1",
    "corpus_phase18_v1",
    "corpus_phase19_v1",
    "pilot_test_ckpt",
    "progress_pilot_ckpt",
)

DEFAULT_EVAL_PROMPTS: Tuple[str, ...] = (
    "Water is a chemical compound that",
    "The Solar System consists of",
    "A computer program is",
    "Plants produce food through",
    "History is the study of",
)

TRACK01_PROFILES: Dict[str, Dict[str, Any]] = {
    # Conservative initial Colab GPU budget for ~304K verified train tokens:
    # 8 * 256 * 4 = 8,192 tokens/step; 160 steps = 1,310,720 tokens (~4.31 epochs).
    "colab_gpu": {
        "batch_size": 8,
        "seq_len": 256,
        "grad_accum_steps": 4,
        "max_steps": 160,
        "learning_rate": 3e-4,
        "min_learning_rate": 3e-5,
        "warmup_steps": 20,
        "lr_schedule": "cosine",
        "weight_decay": 0.1,
        "betas": (0.9, 0.95),
        "adam_eps": 1e-8,
        "max_grad_norm": 1.0,
        "eval_interval": 20,
        "checkpoint_interval": 40,
        "log_interval": 10,
        "seed": 42,
        "device": "auto",
        "mixed_precision": "auto",
        "isolate_documents": True,
        "description": (
            "Primary Track 01 profile intended for a Google Colab GPU runtime "
            "(T4/L4/A100). Conservative ~4.3 epochs over 304K train tokens with "
            "frequent validation to catch overfitting early."
        ),
    },
    # Honest bounded initial baseline for CPU-only verification/debugging:
    # 4 * 128 * 2 = 1,024 tokens/step; 32 steps = 32,768 tokens (~0.11 epoch).
    "cpu_controlled": {
        "batch_size": 4,
        "seq_len": 128,
        "grad_accum_steps": 2,
        "max_steps": 32,
        "learning_rate": 3e-4,
        "min_learning_rate": 3e-5,
        "warmup_steps": 4,
        "lr_schedule": "cosine",
        "weight_decay": 0.1,
        "betas": (0.9, 0.95),
        "adam_eps": 1e-8,
        "max_grad_norm": 1.0,
        "eval_interval": 8,
        "checkpoint_interval": 16,
        "log_interval": 4,
        "seed": 42,
        "device": "cpu",
        "mixed_precision": "none",
        "isolate_documents": True,
        "description": (
            "Bounded CPU-only controlled initial run profile (~32K tokens) to "
            "verify end-to-end training, evaluation, atomic v2 checkpointing, "
            "resume compatibility, and generation without cloud GPU claims."
        ),
    },
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def assert_safe_output_dir(output_dir: Path) -> None:
    """Refuse to write into protected historical datasets or pilot checkpoints."""
    resolved_str = str(output_dir.resolve()).replace("\\", "/")
    raw_str = str(output_dir).replace("\\", "/")
    for token in PROTECTED_DIR_SUBSTRINGS:
        if f"/{token}" in resolved_str or resolved_str.endswith(token) or token in raw_str.split("/"):
            raise ValueError(
                f"Refusing to write Track 01 artifacts inside protected path '{output_dir}' "
                f"(matched '{token}'). Choose a separate directory such as artifacts/runs/track01_p14_v1."
            )


def compute_snapshot_hashes(dataset_dir: Path) -> Dict[str, Any]:
    """Compute immutable SHA-256 fingerprint for a dataset shard snapshot."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {manifest_path}")
    manifest_train_path = dataset_dir / "manifest_train.json"
    manifest_val_path = dataset_dir / "manifest_val.json"
    shard_sha256s: Dict[str, str] = {}
    for p in sorted(dataset_dir.glob("*.bin")):
        shard_sha256s[p.name] = sha256_file(p)

    return {
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_train_sha256": sha256_file(manifest_train_path) if manifest_train_path.is_file() else None,
        "manifest_val_sha256": sha256_file(manifest_val_path) if manifest_val_path.is_file() else None,
        "shard_sha256s": shard_sha256s,
    }


def compute_compatibility_fingerprint(
    model_config: Dict[str, Any],
    tokenizer_vocab_sha256: str,
    manifest_sha256: str,
) -> str:
    canonical = json.dumps(
        {
            "model_config": model_config,
            "tokenizer_vocab_sha256": tokenizer_vocab_sha256,
            "manifest_sha256": manifest_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_resume_compatibility(
    existing_manifest: Dict[str, Any],
    *,
    snapshot_id: str,
    manifest_sha256: str,
    shard_sha256s: Dict[str, str],
    model_config_dict: Dict[str, Any],
    tokenizer_vocab_sha256: str,
) -> None:
    """Strictly verify run provenance before allowing checkpoint resume."""
    checks = [
        ("snapshot_id", existing_manifest.get("snapshot_id"), snapshot_id),
        ("manifest_sha256", existing_manifest.get("manifest_sha256"), manifest_sha256),
        ("shard_sha256s", existing_manifest.get("shard_sha256s"), shard_sha256s),
        ("model_config", existing_manifest.get("model_config"), model_config_dict),
        (
            "tokenizer_vocab_sha256",
            existing_manifest.get("tokenizer_vocab_sha256"),
            tokenizer_vocab_sha256,
        ),
    ]
    mismatches = []
    for name, expected, actual in checks:
        if expected != actual:
            mismatches.append(f"{name}: expected={expected!r} actual={actual!r}")
    if mismatches:
        raise RuntimeError(
            "Resume compatibility check FAILED. Active corpus snapshot or config "
            "differs from run_manifest.json:\n  - " + "\n  - ".join(mismatches)
        )


def analyze_generated_text(prompt: str, text: str, tokenizer: BrainstineTokenizer) -> Dict[str, Any]:
    """Compute objective surface statistics (never conflated with semantic quality)."""
    continuation = text[len(prompt):] if text.startswith(prompt) else text
    toks = tokenizer.encode(continuation, add_bos=False, add_eos=False)
    n_toks = len(toks)
    unique_ratio = (len(set(toks)) / n_toks) if n_toks > 0 else 0.0
    trigrams = [tuple(toks[i : i + 3]) for i in range(max(0, n_toks - 2))]
    rep_trigram_rate = 0.0
    if trigrams:
        counts = Counter(trigrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        rep_trigram_rate = repeated / len(trigrams)
    replacement_chars = continuation.count("\ufffd")
    return {
        "continuation_token_count": n_toks,
        "continuation_char_count": len(continuation),
        "unique_token_ratio": round(unique_ratio, 4),
        "repeated_trigram_rate": round(rep_trigram_rate, 4),
        "replacement_char_count": replacement_chars,
        "empty_continuation": len(continuation.strip()) == 0,
    }


def collect_generation_samples(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 48,
    seed: int = 1234,
) -> List[Dict[str, Any]]:
    """Run greedy + lightly sampled generation on a fixed prompt set."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    results: List[Dict[str, Any]] = []
    try:
        for idx, prompt in enumerate(prompts):
            greedy = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                add_bos=True,
                stop_on_eos=True,
                skip_special_tokens=True,
            )
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + idx)
            sampled = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_k=40,
                repetition_penalty=1.1,
                do_sample=True,
                add_bos=True,
                stop_on_eos=True,
                skip_special_tokens=True,
                generator=gen,
            )
            results.append(
                {
                    "prompt": prompt,
                    "greedy_output": greedy,
                    "greedy_stats": analyze_generated_text(prompt, greedy, tokenizer),
                    "sampled_output": sampled,
                    "sampled_stats": analyze_generated_text(prompt, sampled, tokenizer),
                }
            )
    finally:
        if was_training:
            model.train()
    return results


def assess_overfitting(
    train_history: Sequence[Dict[str, Any]],
    eval_history: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare validation trajectory against train loss; flag meaningful worsening."""
    if not eval_history:
        return {"status": "no_eval_data", "val_loss_worsened": False}
    val_losses = [
        float(e["val_loss"] if "val_loss" in e else e["loss"])
        for e in eval_history
        if (e.get("val_loss") is not None or e.get("loss") is not None)
    ]
    if not val_losses:
        return {"status": "no_eval_loss", "val_loss_worsened": False}
    best_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
    best_val_loss = val_losses[best_idx]
    best_step = eval_history[best_idx].get("step")
    first_val_loss = val_losses[0]
    last_val_loss = val_losses[-1]
    last_train_loss = float(train_history[-1]["loss"]) if train_history else None
    gap = (last_val_loss - last_train_loss) if last_train_loss is not None else None
    worsened_from_best = last_val_loss > (best_val_loss + 0.05)
    worsened_from_start = last_val_loss > (first_val_loss + 0.05)
    status = "worsened" if (worsened_from_best or worsened_from_start) else (
        "improving" if last_val_loss < first_val_loss else "flat"
    )
    return {
        "status": status,
        "first_val_loss": round(first_val_loss, 6),
        "best_val_loss": round(best_val_loss, 6),
        "best_val_step": best_step,
        "final_val_loss": round(last_val_loss, 6),
        "final_train_loss": round(last_train_loss, 6) if last_train_loss is not None else None,
        "val_minus_train_gap": round(gap, 6) if gap is not None else None,
        "val_loss_worsened": bool(worsened_from_best or worsened_from_start),
        "recommendation": (
            "Stop and inspect corpus diversity / LR / regularization before increasing steps."
            if (worsened_from_best or worsened_from_start)
            else "No significant overfitting regression detected in this window."
        ),
    }


def render_evaluation_report(
    manifest: Dict[str, Any],
    samples_payload: Dict[str, Any],
) -> str:
    """Create human-readable markdown evaluation report for Track 01."""
    track_heading = (
        "Track 02 Evaluation Report"
        if manifest.get("track") == "track_02_phase16_continued"
        else "Track 01 Evaluation Report"
    )
    lines = [
        f"# {track_heading} — `{manifest['run_id']}`",
        "",
        f"- **Execution mode**: `{manifest['execution_mode']}` (profile `{manifest['profile']}`)",
        f"- **Model**: `BrainstineConfig.colab_starter(vocab_size={manifest['model_config']['vocab_size']})` "
        f"({manifest['exact_trainable_params']:,} unique trainable params, tied weights={manifest['tied_weights']})",
        f"- **Dataset snapshot**: `{manifest['snapshot_id']}` (`{manifest['dataset_dir']}`)",
        f"- **Manifest SHA-256**: `{manifest['manifest_sha256']}`",
        f"- **Tokens**: train={manifest['train_tokens']:,}, val={manifest['val_tokens']:,}, test={manifest['test_tokens']:,}",
        f"- **Steps completed**: {manifest.get('final_step', 0)} (stop reason: `{manifest.get('stop_reason', 'n/a')}`)",
        f"- **Non-pad tokens processed**: {manifest.get('total_non_pad_tokens_seen', 0):,} (`{manifest.get('epochs_seen_exact', 0.0):.4f}` epochs of `{manifest['train_tokens']:,}` train tokens)",
        f"- **Mean throughput**: {manifest.get('mean_tokens_per_sec', 0.0):.2f} tok/s",
        "",
        "## Validation Trajectory",
        "",
    ]
    init_v = manifest.get("initial_val_metrics") or {}
    final_v = manifest.get("final_val_metrics") or {}
    if init_v:
        iv_loss = init_v.get("val_loss", init_v.get("loss"))
        iv_ppl = init_v.get("val_perplexity", init_v.get("perplexity"))
        if iv_loss is not None and iv_ppl is not None:
            lines.append(
                f"- **Step 0 (random init)**: loss={iv_loss:.4f}, ppl={iv_ppl:.2f}"
            )
    if final_v:
        fv_loss = final_v.get("val_loss", final_v.get("loss"))
        fv_ppl = final_v.get("val_perplexity", final_v.get("perplexity"))
        if fv_loss is not None and fv_ppl is not None:
            lines.append(
                f"- **Final (step {manifest.get('final_step', 0)})**: loss={fv_loss:.4f}, ppl={fv_ppl:.2f}"
            )
    ov = manifest.get("overfitting_assessment") or {}
    if ov:
        lines.append(f"- **Overfitting assessment**: `{ov.get('status')}` — {ov.get('recommendation')}")
    lines.extend(["", "## Important Qualification", ""])
    lines.append(
        "Execution success (clean loss decrease, valid checkpoints, reproducible resume) "
        "is **not** equivalent to mature general-purpose language capability. "
        "Small-model, short-budget runs "
        f"(snapshot train={manifest['train_tokens']:,} tokens, run budget={manifest.get('total_non_pad_tokens_seen', 0):,} tokens) "
        "are expected to remain repetitive "
        "or incoherent while demonstrating genuine parameter learning versus step-0 random init."
    )
    lines.extend(["", "## Step-0 vs Post-Run Samples", ""])
    before = {item["prompt"]: item for item in samples_payload.get("step0_samples", [])}
    after = {item["prompt"]: item for item in samples_payload.get("post_run_samples", [])}
    for prompt in samples_payload.get("prompts", []):
        lines.append(f"### Prompt: `{prompt}`")
        if prompt in before:
            b = before[prompt]
            lines.append(f"- **Step 0 greedy** (rep3={b['greedy_stats']['repeated_trigram_rate']}): `{b['greedy_output'][:240]}`")
        if prompt in after:
            a = after[prompt]
            lines.append(f"- **Post-run greedy** (rep3={a['greedy_stats']['repeated_trigram_rate']}): `{a['greedy_output'][:240]}`")
            lines.append(f"- **Post-run sampled** (rep3={a['sampled_stats']['repeated_trigram_rate']}): `{a['sampled_output'][:240]}`")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_training_config(args: argparse.Namespace) -> TrainingConfig:
    profile = TRACK01_PROFILES[args.profile]
    return TrainingConfig(
        batch_size=args.batch_size if args.batch_size is not None else profile["batch_size"],
        seq_len=args.seq_len if args.seq_len is not None else profile["seq_len"],
        grad_accum_steps=(
            args.grad_accum_steps if args.grad_accum_steps is not None else profile["grad_accum_steps"]
        ),
        max_steps=args.max_steps if args.max_steps is not None else profile["max_steps"],
        learning_rate=args.learning_rate if args.learning_rate is not None else profile["learning_rate"],
        min_learning_rate=profile["min_learning_rate"],
        warmup_steps=args.warmup_steps if args.warmup_steps is not None else profile["warmup_steps"],
        lr_schedule=profile["lr_schedule"],
        weight_decay=profile["weight_decay"],
        betas=profile["betas"],
        adam_eps=profile["adam_eps"],
        max_grad_norm=profile["max_grad_norm"],
        eval_interval=args.eval_interval if args.eval_interval is not None else profile["eval_interval"],
        checkpoint_interval=(
            args.checkpoint_interval
            if args.checkpoint_interval is not None
            else profile["checkpoint_interval"]
        ),
        log_interval=args.log_interval if args.log_interval is not None else profile["log_interval"],
        seed=args.seed if args.seed is not None else profile["seed"],
        dataset_dir=args.dataset_dir,
        tokenizer_path=args.tokenizer_path,
        checkpoint_dir=args.output_dir,
        device=args.device if args.device is not None else profile["device"],
        mixed_precision=args.mixed_precision if args.mixed_precision is not None else profile["mixed_precision"],
        isolate_documents=True,  # Mandatory for Track 01: zero cross-doc attention leakage
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Brainstine AI — Training Track 01 Official Pretraining Runner"
    )
    parser.add_argument(
        "--profile",
        choices=sorted(TRACK01_PROFILES.keys()),
        default="colab_gpu",
        help="Execution profile (default: colab_gpu).",
    )
    parser.add_argument("--run-id", default=None, help="Explicit run identifier.")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR, help="Immutable shard snapshot dir.")
    parser.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID, help="Immutable snapshot label.")
    parser.add_argument("--tokenizer-path", default=DEFAULT_TOKENIZER_PATH, help="Tokenizer v3 JSON path.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Run artifact/checkpoint dir.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mixed-precision", default=None, choices=["auto", "none", "fp16", "bf16"])
    parser.add_argument(
        "--resume",
        default=None,
        help="Checkpoint path or 'latest' to resume strictly from inside --output-dir on the same snapshot.",
    )
    parser.add_argument(
        "--continue-from",
        default=None,
        help="Verified checkpoint path from an earlier snapshot/run to continue into a NEW --output-dir (enforces tokenizer & model compatibility).",
    )
    parser.add_argument(
        "--reset-scheduler",
        action="store_true",
        help="Re-horizon cosine LR scheduler when resuming or continuing onto a new run/snapshot.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run full dataset, snapshot, hardware, memory, and compatibility preflight without training.",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Abort cleanly if CUDA GPU is unavailable (recommended on cloud GPU jobs).",
    )
    parser.add_argument(
        "--skip-eval-samples",
        action="store_true",
        help="Skip step-0 and post-run text generation samples.",
    )
    parser.add_argument(
        "--eval-max-new-tokens",
        type=int,
        default=48,
        help="Max tokens to generate per evaluation prompt.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    tokenizer_path = Path(args.tokenizer_path)

    assert_safe_output_dir(output_dir)
    if args.resume is not None and args.continue_from is not None:
        raise ValueError("Pass either --resume or --continue-from, not both.")
    active_resume_ref = args.resume if args.resume is not None else args.continue_from
    if active_resume_ref and active_resume_ref.lower() != "latest":
        resume_p = Path(active_resume_ref)
        for token in ("corpus_phase11", "corpus_phase13", "pilot_test_ckpt", "progress_pilot_ckpt"):
            if token in str(resume_p).replace("\\", "/"):
                raise ValueError(
                    f"Refusing to resume official run from pilot checkpoint '{resume_p}'. "
                    "Track runs must never mix with Phase 11/13 pilot checkpoints."
                )

    tokenizer = BrainstineTokenizer.load(str(tokenizer_path))
    model_config = BrainstineConfig.colab_starter(vocab_size=tokenizer.vocab_size)
    training_config = build_training_config(args)

    # 1. Independently verify dataset snapshot & immutable hashes
    dataset_audit = verify_pretraining_dataset(
        dataset_dir,
        tokenizer=tokenizer,
        model_config=model_config,
        require_documented_permissions=True,
        check_leakage=True,
        require_eos_boundaries=True,
        verify_checksums=True,
    )
    snapshot_hashes = compute_snapshot_hashes(dataset_dir)

    # 2. Hardware, memory, and disk preflight
    device_info = get_device_info(training_config.device)
    if args.require_cuda and not device_info.get("cuda_available", False):
        print(
            "ERROR: --require-cuda was requested, but CUDA is unavailable. "
            f"Detected device_info={device_info}. Aborting without starting training.",
            file=sys.stderr,
        )
        return 2

    execution_mode = "cuda_gpu" if device_info.get("device") == "cuda" else "cpu_only_controlled"
    precision_bytes = 2 if (execution_mode == "cuda_gpu" and training_config.mixed_precision in ("auto", "fp16", "bf16")) else 4
    memory_estimate = estimate_memory_bytes(
        model_config,
        batch_size=training_config.batch_size,
        seq_len=training_config.seq_len,
        precision_bytes=precision_bytes,
    )
    disk_target = output_dir if output_dir.exists() else Path(".")
    disk = shutil.disk_usage(disk_target)

    # Exact parameter count & weight-tying verification
    probe_model = BrainstineLM(model_config)
    exact_trainable_params = sum(p.numel() for p in probe_model.parameters() if p.requires_grad)
    exact_total_params = sum(p.numel() for p in probe_model.parameters())
    tied_weights = bool(
        probe_model.lm_head.weight.data_ptr() == probe_model.token_emb.weight.data_ptr()
    )
    del probe_model

    model_config_dict = model_config.to_dict()
    compatibility_fp = compute_compatibility_fingerprint(
        model_config_dict,
        tokenizer.vocab_sha256,
        snapshot_hashes["manifest_sha256"],
    )

    run_manifest_path = output_dir / "run_manifest.json"
    existing_manifest: Optional[Dict[str, Any]] = None
    continued_from_sha256: Optional[str] = None
    if args.resume is not None:
        if not run_manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot safely resume without provenance file: {run_manifest_path}"
            )
        existing_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        verify_resume_compatibility(
            existing_manifest,
            snapshot_id=args.snapshot_id,
            manifest_sha256=snapshot_hashes["manifest_sha256"],
            shard_sha256s=snapshot_hashes["shard_sha256s"],
            model_config_dict=model_config_dict,
            tokenizer_vocab_sha256=tokenizer.vocab_sha256,
        )
    elif args.continue_from is not None:
        src_cont = Path(args.continue_from)
        verify_checkpoint_integrity(src_cont)
        continued_from_sha256 = sha256_file(src_cont)
        if existing_manifest is None and run_manifest_path.is_file():
            existing_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))

    run_id = (
        args.run_id
        or (existing_manifest["run_id"] if existing_manifest else None)
        or f"track01_{args.profile}_{args.snapshot_id}"
    )
    eff_batch_tokens = (
        training_config.batch_size * training_config.seq_len * training_config.grad_accum_steps
    )
    train_tokens = int(dataset_audit["train_tokens"])
    val_tokens = int(dataset_audit["val_tokens"])
    manifest_raw = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    test_tokens = int(manifest_raw.get("total_test_tokens", 0))
    planned_tokens = eff_batch_tokens * training_config.max_steps
    epochs_approx = planned_tokens / train_tokens if train_tokens > 0 else 0.0
    track_label = "track_02_phase16_continued" if "track02" in run_id.lower() else "track_01_initial_pretraining"

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "track": track_label,
        "profile": args.profile,
        "profile_description": TRACK01_PROFILES[args.profile]["description"],
        "execution_mode": execution_mode,
        "status": "verified_preflight" if args.verify_only else "running",
        "created_at_utc": existing_manifest["created_at_utc"] if existing_manifest else utc_now_iso(),
        "updated_at_utc": utc_now_iso(),
        "authoritative_corpus_target_tokens": AUTHORITATIVE_CORPUS_TARGET_TOKENS,
        "model_config": model_config_dict,
        "exact_trainable_params": exact_trainable_params,
        "exact_total_params": exact_total_params,
        "tied_weights": tied_weights,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_format_version": getattr(tokenizer, "format_version", None),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "snapshot_id": args.snapshot_id,
        "dataset_dir": str(dataset_dir),
        "manifest_sha256": snapshot_hashes["manifest_sha256"],
        "manifest_train_sha256": snapshot_hashes["manifest_train_sha256"],
        "manifest_val_sha256": snapshot_hashes["manifest_val_sha256"],
        "shard_sha256s": snapshot_hashes["shard_sha256s"],
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "test_tokens": test_tokens,
        "train_documents": int(dataset_audit["train_documents"]),
        "val_documents": int(dataset_audit["val_documents"]),
        "eos_boundaries_train": int(dataset_audit["eos_boundaries_train"]),
        "eos_boundaries_val": int(dataset_audit["eos_boundaries_val"]),
        "leakage_report": dataset_audit["leakage_report"],
        "permissions_verified": bool(dataset_audit["permissions"]["permissions_verified"]),
        "licenses": dataset_audit["permissions"]["licenses"],
        "compatibility_fingerprint": compatibility_fp,
        "training_config": asdict(training_config),
        "optimizer_config": {
            "type": "AdamW",
            "learning_rate": training_config.learning_rate,
            "min_learning_rate": training_config.min_learning_rate,
            "weight_decay": training_config.weight_decay,
            "betas": list(training_config.betas),
            "eps": training_config.adam_eps,
            "max_grad_norm": training_config.max_grad_norm,
        },
        "lr_schedule": {
            "type": training_config.lr_schedule,
            "warmup_steps": training_config.warmup_steps,
            "max_steps": training_config.max_steps,
            "peak_lr": training_config.learning_rate,
            "min_lr": training_config.min_learning_rate,
        },
        "effective_batch_tokens": eff_batch_tokens,
        "planned_total_tokens": planned_tokens,
        "planned_epochs_approx": round(epochs_approx, 4),
        "device_info": device_info,
        "memory_estimate": memory_estimate,
        "disk_free_bytes": int(disk.free),
        "disk_free_gib": round(disk.free / (1024**3), 2),
        "resumed_from": args.resume,
        "continued_from": args.continue_from,
        "continued_from_sha256": continued_from_sha256,
        "reset_scheduler": bool(args.reset_scheduler or args.continue_from is not None),
        "checkpoint_history": existing_manifest.get("checkpoint_history", []) if existing_manifest else [],
    }

    print("=== BRAINSTINE TRACK 01 PREFLIGHT ===", flush=True)
    print(f"  run_id:           {run_id}", flush=True)
    print(f"  profile:          {args.profile} ({execution_mode})", flush=True)
    print(f"  model:            colab_starter ({exact_trainable_params:,} params, tied={tied_weights})", flush=True)
    print(f"  tokenizer:        v{manifest['tokenizer_format_version']} vocab={tokenizer.vocab_size} sha={tokenizer.vocab_sha256[:16]}...", flush=True)
    print(f"  snapshot:         {args.snapshot_id} manifest_sha={snapshot_hashes['manifest_sha256'][:16]}...", flush=True)
    print(f"  dataset:          train={train_tokens:,} val={val_tokens:,} test={test_tokens:,} (leakage={dataset_audit['leakage_report']['leakage_detected']})", flush=True)
    print(f"  budget:           {training_config.max_steps} steps * {eff_batch_tokens:,} tok/step = {planned_tokens:,} toks (~{epochs_approx:.2f} epochs)", flush=True)
    print(f"  isolate_docs:     {training_config.isolate_documents}", flush=True)
    print(f"  est_memory_mib:   {memory_estimate['estimated_total_mib']:.2f} MiB", flush=True)
    print(f"  disk_free_gib:    {disk.free / (1024**3):.2f} GiB", flush=True)
    print(f"  device_info:      {device_info}", flush=True)
    print(f"  output_dir:       {output_dir}", flush=True)

    if args.verify_only:
        print("Preflight verification PASSED (--verify-only). No training started.", flush=True)
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    samples_path = output_dir / "evaluation_samples.json"
    report_path = output_dir / "evaluation_report.md"

    # 3. Capture step-0 baseline generation samples BEFORE training (fresh run only)
    step0_samples: List[Dict[str, Any]] = []
    if args.resume is None and args.continue_from is None and not args.skip_eval_samples:
        torch.manual_seed(training_config.seed)
        baseline_model = BrainstineLM(model_config)
        step0_samples = collect_generation_samples(
            baseline_model,
            tokenizer,
            DEFAULT_EVAL_PROMPTS,
            max_new_tokens=args.eval_max_new_tokens,
            seed=1234,
        )
        del baseline_model
        atomic_write_json(
            samples_path,
            {
                "run_id": run_id,
                "prompts": list(DEFAULT_EVAL_PROMPTS),
                "step0_samples": step0_samples,
                "post_run_samples": [],
            },
        )
    elif args.continue_from is not None and not args.skip_eval_samples and not samples_path.is_file():
        cont_model, _ = load_model_from_checkpoint(args.continue_from, device="cpu")
        step0_samples = collect_generation_samples(
            cont_model,
            tokenizer,
            DEFAULT_EVAL_PROMPTS,
            max_new_tokens=args.eval_max_new_tokens,
            seed=1234,
        )
        del cont_model
        atomic_write_json(
            samples_path,
            {
                "run_id": run_id,
                "prompts": list(DEFAULT_EVAL_PROMPTS),
                "step0_samples": step0_samples,
                "post_run_samples": [],
            },
        )
    elif samples_path.is_file():
        prev_samples = json.loads(samples_path.read_text(encoding="utf-8"))
        step0_samples = prev_samples.get("step0_samples", [])

    atomic_write_json(run_manifest_path, manifest)

    # 4. Run authoritative training pipeline
    def _on_log(entry: Dict[str, Any]) -> None:
        print(
            f"[step {entry.get('step', 0):04d}] loss={entry.get('loss', 0.0):.4f} "
            f"lr={entry.get('learning_rate', 0.0):.2e} grad={entry.get('grad_norm', 0.0):.3f} "
            f"tok/s={entry.get('tokens_per_sec', 0.0):.1f}",
            flush=True,
        )

    def _on_eval(entry: Dict[str, Any]) -> None:
        vloss = entry.get("val_loss", entry.get("loss", 0.0))
        vppl = entry.get("val_perplexity", entry.get("perplexity", 0.0))
        vacc = entry.get("val_accuracy", entry.get("accuracy", 0.0))
        print(
            f"[EVAL step {entry.get('step', 0):04d}] val_loss={vloss:.4f} "
            f"ppl={vppl:.2f} acc={vacc:.4f}",
            flush=True,
        )

    def _on_ckpt(step: int, path: Path) -> None:
        print(f"[CKPT step {step:04d}] saved {path.name}", flush=True)

    result: TrainingRunResult = run_training_pipeline(
        model_config=model_config,
        training_config=training_config,
        dataset_dir=dataset_dir,
        checkpoint_dir=output_dir,
        tokenizer=tokenizer,
        resume_from=active_resume_ref,
        verify_checksums=True,
        check_leakage=True,
        max_val_batches=args.max_val_batches,
        stop_after_step=args.stop_after_step,
        reset_scheduler_on_resume=bool(args.reset_scheduler or args.continue_from is not None),
        on_log=_on_log,
        on_eval=_on_eval,
        on_checkpoint=_on_ckpt,
    )

    # 5. Independently verify every checkpoint and record SHA-256 hashes
    ckpt_records: List[Dict[str, Any]] = []
    seen_paths = set()
    for p in sorted(output_dir.glob("brainstine_step_*.pt")):
        if str(p) in seen_paths:
            continue
        seen_paths.add(str(p))
        integrity = verify_checkpoint_integrity(p)
        ckpt_records.append(
            {
                "filename": p.name,
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "integrity": integrity,
            }
        )

    # Load full accumulated train/eval histories from train_metrics.jsonl so resumed runs
    # assess overfitting over the entire trajectory rather than only the latest segment.
    full_train_history = list(result.train_history)
    full_eval_history = list(result.eval_history)
    if result.metrics_log_path and Path(result.metrics_log_path).is_file():
        loaded_train: List[Dict[str, Any]] = []
        loaded_eval: List[Dict[str, Any]] = []
        for raw_line in Path(result.metrics_log_path).read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            if rec.get("event") == "train_step":
                loaded_train.append(rec)
            elif rec.get("event") == "eval":
                loaded_eval.append(rec)
        if loaded_train:
            full_train_history = loaded_train
        if loaded_eval:
            full_eval_history = loaded_eval

    overfitting = assess_overfitting(full_train_history, full_eval_history)

    # Preserve the true step-0 initial_val_metrics from an earlier leg when resuming.
    preserved_initial_val = (
        existing_manifest.get("initial_val_metrics")
        if (existing_manifest and existing_manifest.get("initial_val_metrics"))
        else result.initial_val_metrics
    )

    manifest.update(
        {
            "status": "completed" if result.stop_reason in ("max_steps_reached", "stop_after_step_reached") else result.stop_reason,
            "updated_at_utc": utc_now_iso(),
            "start_step": result.start_step,
            "final_step": result.final_step,
            "final_epoch": result.final_epoch,
            "epochs_seen_exact": round(result.total_non_pad_tokens_seen / float(max(1, train_tokens)), 6),
            "total_micro_steps": result.total_micro_steps,
            "total_non_pad_tokens_seen": result.total_non_pad_tokens_seen,
            "elapsed_sec": round(result.elapsed_sec, 3),
            "mean_tokens_per_sec": round(result.mean_tokens_per_sec, 2),
            "resolved_device": result.resolved_device,
            "resolved_precision": result.resolved_precision,
            "fallback_reason": result.fallback_reason,
            "peak_memory_mib": result.peak_memory_mib,
            "initial_val_metrics": preserved_initial_val,
            "final_val_metrics": result.final_val_metrics,
            "latest_checkpoint": result.latest_checkpoint,
            "metrics_log_path": result.metrics_log_path,
            "summary_path": result.summary_path,
            "stop_reason": result.stop_reason,
            "health_report": result.health_report,
            "overfitting_assessment": overfitting,
            "checkpoint_history": ckpt_records,
        }
    )

    # 6. Post-run generation evaluation from verified latest checkpoint
    post_run_samples: List[Dict[str, Any]] = []
    if result.latest_checkpoint and not args.skip_eval_samples:
        eval_model, _ = load_model_from_checkpoint(result.latest_checkpoint, device="cpu")
        post_run_samples = collect_generation_samples(
            eval_model,
            tokenizer,
            DEFAULT_EVAL_PROMPTS,
            max_new_tokens=args.eval_max_new_tokens,
            seed=1234,
        )
        del eval_model

    samples_payload = {
        "run_id": run_id,
        "execution_mode": execution_mode,
        "final_step": result.final_step,
        "latest_checkpoint": result.latest_checkpoint,
        "prompts": list(DEFAULT_EVAL_PROMPTS),
        "step0_samples": step0_samples,
        "post_run_samples": post_run_samples,
    }
    atomic_write_json(samples_path, samples_payload)
    atomic_write_text(report_path, render_evaluation_report(manifest, samples_payload))
    atomic_write_json(run_manifest_path, manifest)

    print("=== TRACK 01 RUN COMPLETE ===", flush=True)
    print(f"  final_step:      {result.final_step} ({result.stop_reason})", flush=True)
    print(f"  tokens_seen:     {result.total_non_pad_tokens_seen:,}", flush=True)
    print(f"  elapsed_sec:     {result.elapsed_sec:.2f}s ({result.mean_tokens_per_sec:.1f} tok/s)", flush=True)
    print(f"  overfitting:     {overfitting['status']} ({overfitting['recommendation']})", flush=True)
    print(f"  run_manifest:    {run_manifest_path}", flush=True)
    print(f"  eval_report:     {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
