#!/usr/bin/env python3
"""Brainstine Stage B — Continued Pretraining Pipeline.

Distinct from Stage A (random-init base pretraining) and distinct from instruction tuning.
Requires a verified Stage A checkpoint, checks strict architecture/tokenizer/hash
compatibility, preserves the Stage A checkpoint intact, and saves Stage B checkpoints
to a separate output directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.phase8_2_model import (  # noqa: E402
    count_unique_parameters,
    load_full_checkpoint,
    rotate_step_checkpoints,
    save_full_checkpoint,
)
from brainstine.phase8_2_tokenizer import assert_model_tokenizer_compatible  # noqa: E402
from brainstine.phase8_2_trainer import (  # noqa: E402
    ShardStreamDataset,
    build_cosine_scheduler,
    build_optimizer,
    evaluate_loss_on_batches,
    get_peak_rss_mib,
    resolve_device_and_precision,
)
from training.final_pretraining import _sync_to_drive, load_model_and_tokenizer_from_config  # noqa: E402


def run_stage_b_continued_pretraining(
    *,
    model_config_path: Union[str, Path],
    stage_a_checkpoint: Union[str, Path],
    output_dir: Union[str, Path],
    continued_train_manifest: Optional[Union[str, Path]] = None,
    val_manifest: Optional[Union[str, Path]] = None,
    drive_sync_dir: Optional[Union[str, Path]] = None,
    seq_len: Optional[int] = None,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
    additional_steps: int = 100,
    warmup_steps: int = 10,
    learning_rate: float = 1e-4,
    min_learning_rate: float = 1e-5,
    weight_decay: float = 0.1,
    max_grad_norm: float = 1.0,
    eval_interval: int = 25,
    eval_batches: int = 4,
    checkpoint_interval: int = 50,
    keep_last_checkpoints: int = 2,
    seed: int = 142,
    device: str = "auto",
    mixed_precision: str = "auto",
    isolate_documents: bool = True,
    save_best_checkpoint: bool = True,
    save_step_checkpoints: bool = True,
) -> Dict[str, Any]:
    spec, arch_cfg, tokenizer, _ = load_model_and_tokenizer_from_config(model_config_path)
    family = spec["model_family"]
    model_id = spec["model_id"]

    stage_a_p = Path(stage_a_checkpoint)
    if not stage_a_p.is_absolute():
        stage_a_p = REPO_ROOT / stage_a_p
    if not stage_a_p.is_file():
        raise FileNotFoundError(f"STAGE_A_CHECKPOINT_MISSING: {stage_a_p}")

    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    if stage_a_p.resolve().parent == out_dir.resolve():
        raise ValueError(
            "STAGE_A_PRESERVATION_ERROR: Stage B output_dir must be separate from Stage A checkpoint directory."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(drive_sync_dir) if drive_sync_dir else None

    eff_seq_len = int(seq_len or min(arch_cfg.context_length, 512))
    dev, prec = resolve_device_and_precision(device, mixed_precision)
    autocast_dtype: Optional[torch.dtype] = (
        torch.bfloat16 if prec == "bf16" else (torch.float16 if prec == "fp16" else None)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16" and dev.startswith("cuda")))

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    shards_dir = REPO_ROOT / spec["shards_dir"]
    t_manifest = Path(continued_train_manifest) if continued_train_manifest else (shards_dir / "train/manifest.json")
    v_manifest = Path(val_manifest) if val_manifest else (shards_dir / "val/manifest.json")
    if not t_manifest.is_absolute():
        t_manifest = REPO_ROOT / t_manifest
    if not v_manifest.is_absolute():
        v_manifest = REPO_ROOT / v_manifest

    train_ds = ShardStreamDataset(t_manifest, seq_len=eff_seq_len, seed=seed)
    val_ds = ShardStreamDataset(v_manifest, seq_len=eff_seq_len, seed=seed + 1)
    val_batches = val_ds.deterministic_eval_batches(batch_size, eval_batches, device=dev)

    manifest_tok_sha = train_ds.manifest.get("tokenizer_vocab_sha256")
    if manifest_tok_sha and manifest_tok_sha != tokenizer.vocab_sha256:
        raise ValueError(
            f"TOKENIZER_SHARD_MISMATCH: shard manifest vocab_sha256={manifest_tok_sha} != tokenizer={tokenizer.vocab_sha256}"
        )

    # Strictly validate Stage A checkpoint architecture + tokenizer SHA before loading weights
    model, stage_a_meta = load_full_checkpoint(
        stage_a_p,
        expected_family=family,
        expected_config=arch_cfg,
        expected_tokenizer_sha256=tokenizer.vocab_sha256,
        restore_rng=False,
        device=dev,
        require_optimizer_state=False,
    )
    assert_model_tokenizer_compatible(model, tokenizer)

    base_step = int(stage_a_meta["global_step"])
    base_tokens = int(stage_a_meta["tokens_seen"])
    best_val_loss = stage_a_meta.get("best_val_loss")

    # Stage B uses fresh LR cosine schedule & AdamW tailored to continued pretraining
    optimizer = build_optimizer(model, lr=learning_rate, weight_decay=weight_decay)
    scheduler = build_cosine_scheduler(
        optimizer,
        max_steps=additional_steps,
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
    )

    prefix = f"{model_id}_stage_b"
    metrics_log = out_dir / f"{prefix}_metrics.jsonl"
    stage_b_cfg_dict = {
        "training_stage": "stage_b_continued_pretraining",
        "not_instruction_tuning": True,
        "parent_stage_a_checkpoint": str(stage_a_p),
        "parent_stage_a_sha256": stage_a_meta["sha256"],
        "parent_stage_a_step": base_step,
        "parent_stage_a_tokens_seen": base_tokens,
        "model_id": model_id,
        "seq_len": eff_seq_len,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "additional_steps": additional_steps,
        "learning_rate": learning_rate,
        "isolate_documents": isolate_documents,
        "device": dev,
        "mixed_precision": prec,
    }

    init_val = evaluate_loss_on_batches(
        model, val_batches, isolate_documents=isolate_documents, autocast_dtype=autocast_dtype
    )
    if best_val_loss is None or init_val["loss"] < best_val_loss:
        best_val_loss = init_val["loss"]

    latest_ckpt_path = out_dir / f"{prefix}_latest.pt"
    best_ckpt_path = out_dir / f"{prefix}_best_val.pt"
    tokens_seen = base_tokens
    tokens_per_step = batch_size * grad_accum_steps * eff_seq_len
    final_val = dict(init_val)
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    model.train()
    for local_step in range(1, additional_steps + 1):
        global_step = base_step + local_step
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            x, y = train_ds.sample_batch(batch_size, device=dev)
            if autocast_dtype is not None:
                with torch.autocast(device_type=torch.device(dev).type, dtype=autocast_dtype):
                    out = model(x, targets=y, isolate_documents=isolate_documents, shift_targets=False)
                    loss = out.loss / float(grad_accum_steps)
            else:
                out = model(x, targets=y, isolate_documents=isolate_documents, shift_targets=False)
                loss = out.loss / float(grad_accum_steps)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at Stage B step {global_step}: {loss.item()}")
            accum_loss += float(loss.item())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        tokens_seen += tokens_per_step

        rec: Dict[str, Any] = {
            "stage": "stage_b_continued_pretraining",
            "local_step": local_step,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "train_loss": round(accum_loss, 6),
            "grad_norm": round(grad_norm, 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }

        if local_step % eval_interval == 0 or local_step == additional_steps:
            final_val = evaluate_loss_on_batches(
                model, val_batches, isolate_documents=isolate_documents, autocast_dtype=autocast_dtype
            )
            rec["val_loss"] = final_val["loss"]
            rec["val_perplexity"] = final_val["perplexity"]
            if best_val_loss is None or final_val["loss"] < best_val_loss:
                best_val_loss = final_val["loss"]
                if save_best_checkpoint:
                    meta_b = save_full_checkpoint(
                        best_ckpt_path,
                        family=family, model=model, optimizer=optimizer, scheduler=scheduler,
                        scaler=scaler if scaler.is_enabled() else None,
                        global_step=global_step, tokens_seen=tokens_seen, best_val_loss=best_val_loss,
                        tokenizer_version=spec["tokenizer_id"], tokenizer_sha256=tokenizer.vocab_sha256,
                        dataset_manifest_sha256=train_ds.manifest_sha256,
                        training_config=stage_b_cfg_dict, run_mode="resume",
                        metrics=rec,
                    )
                    _sync_to_drive(Path(meta_b["path"]), drive_dir)

        history.append(rec)
        with metrics_log.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if local_step % checkpoint_interval == 0 or local_step == additional_steps:
            if save_step_checkpoints:
                step_path = out_dir / f"{prefix}_step_{global_step:06d}.pt"
                meta_s = save_full_checkpoint(
                    step_path,
                    family=family, model=model, optimizer=optimizer, scheduler=scheduler,
                    scaler=scaler if scaler.is_enabled() else None,
                    global_step=global_step, tokens_seen=tokens_seen, best_val_loss=best_val_loss,
                    tokenizer_version=spec["tokenizer_id"], tokenizer_sha256=tokenizer.vocab_sha256,
                    dataset_manifest_sha256=train_ds.manifest_sha256,
                    training_config=stage_b_cfg_dict, run_mode="resume",
                    metrics=rec,
                )
                rotate_step_checkpoints(out_dir, prefix=prefix, keep_last=keep_last_checkpoints)
                _sync_to_drive(Path(meta_s["path"]), drive_dir)
            meta_l = save_full_checkpoint(
                latest_ckpt_path,
                family=family, model=model, optimizer=optimizer, scheduler=scheduler,
                scaler=scaler if scaler.is_enabled() else None,
                global_step=global_step, tokens_seen=tokens_seen, best_val_loss=best_val_loss,
                tokenizer_version=spec["tokenizer_id"], tokenizer_sha256=tokenizer.vocab_sha256,
                dataset_manifest_sha256=train_ds.manifest_sha256,
                training_config=stage_b_cfg_dict, run_mode="resume",
                metrics=rec,
            )
            _sync_to_drive(Path(meta_l["path"]), drive_dir)

    elapsed_s = round(time.perf_counter() - t0, 3)
    summary = {
        "schema_version": "brainstine_stage_b_summary_v1",
        "training_stage": "stage_b_continued_pretraining",
        "not_instruction_tuning": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_family": family,
        "num_parameters": count_unique_parameters(model, trainable_only=False),
        "parent_stage_a_checkpoint": str(stage_a_p),
        "parent_stage_a_sha256": stage_a_meta["sha256"],
        "stage_a_preserved_intact": stage_a_p.is_file(),
        "device": dev,
        "precision": prec,
        "base_step": base_step,
        "end_step": base_step + additional_steps,
        "tokens_seen_total": tokens_seen,
        "stage_b_tokens_processed": additional_steps * tokens_per_step,
        "elapsed_seconds": elapsed_s,
        "peak_rss_mib": get_peak_rss_mib(),
        "init_val": init_val,
        "final_val": final_val,
        "best_val_loss": best_val_loss,
        "latest_checkpoint": str(latest_ckpt_path),
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else str(latest_ckpt_path),
        "external_ai_apis_used": False,
        "history_tail": history[-5:],
    }
    (out_dir / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Brainstine Stage B Continued Pretraining Pipeline")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--stage-a-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--continued-train-manifest", default=None)
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--drive-sync-dir", default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--additional-steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mixed-precision", default="auto")
    args = parser.parse_args()

    res = run_stage_b_continued_pretraining(
        model_config_path=args.model_config,
        stage_a_checkpoint=args.stage_a_checkpoint,
        output_dir=args.output_dir,
        continued_train_manifest=args.continued_train_manifest,
        val_manifest=args.val_manifest,
        drive_sync_dir=args.drive_sync_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        additional_steps=args.additional_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        checkpoint_interval=args.checkpoint_interval,
        keep_last_checkpoints=args.keep_last,
        seed=args.seed,
        device=args.device,
        mixed_precision=args.mixed_precision,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
