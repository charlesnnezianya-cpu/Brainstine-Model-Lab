#!/usr/bin/env python3
"""Brainstine Final Stage A — Base Causal LM Pretraining Pipeline.

Trains Brainstine V1-20M, V2-Comparable-20M, or V2-150M from random initialization
on verified uint16 tokenized corpus shards (strictly preserving historical checkpoints
and zero external/commercial LLM APIs).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.config import BrainstineConfig  # noqa: E402
from brainstine.lm_v2 import BrainstineLMv2Config  # noqa: E402
from brainstine.phase8_2_model import (  # noqa: E402
    build_model,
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
    get_disk_free_gib,
    get_peak_rss_mib,
    resolve_device_and_precision,
)
from brainstine.tokenizer import BrainstineTokenizer  # noqa: E402
from brainstine.tokenizer_v4 import BrainstineTokenizerV4  # noqa: E402


def load_model_and_tokenizer_from_config(
    model_config_path: Union[str, Path],
) -> Tuple[Dict[str, Any], Union[BrainstineConfig, BrainstineLMv2Config], Any, Dict[str, Any]]:
    mc_p = Path(model_config_path)
    if not mc_p.is_absolute():
        mc_p = REPO_ROOT / mc_p
    spec = json.loads(mc_p.read_text(encoding="utf-8"))

    family = spec["model_family"]
    arch_cfg = (
        BrainstineConfig.from_dict(spec["architecture_config"])
        if family == "v1"
        else BrainstineLMv2Config.from_dict(spec["architecture_config"])
    )

    tc_p = REPO_ROOT / spec["tokenizer_config_path"]
    tok_spec = json.loads(tc_p.read_text(encoding="utf-8"))
    tok_file = REPO_ROOT / spec["tokenizer_path"]
    if not tok_file.is_file():
        raise FileNotFoundError(f"TOKENIZER_MISSING: {tok_file}")

    tok_cls = tok_spec.get("tokenizer_class", "")
    tokenizer = (
        BrainstineTokenizerV4.load(tok_file)
        if tok_cls == "BrainstineTokenizerV4"
        else BrainstineTokenizer.load(tok_file)
    )
    return spec, arch_cfg, tokenizer, tok_spec


def _sync_to_drive(local_file: Path, drive_dir: Optional[Path]) -> None:
    if drive_dir is None or not local_file.is_file():
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    for aux in (
        local_file,
        local_file.with_name(local_file.name + ".sha256"),
        local_file.with_suffix(".config.json"),
    ):
        if aux.is_file():
            shutil.copy2(aux, drive_dir / aux.name)


def run_stage_a_pretraining(
    *,
    model_config_path: Union[str, Path],
    output_dir: Union[str, Path],
    run_mode: str = "fresh",
    resume_checkpoint: Optional[str] = None,
    drive_sync_dir: Optional[Union[str, Path]] = None,
    seq_len: Optional[int] = None,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
    max_steps: int = 200,
    warmup_steps: int = 20,
    learning_rate: float = 3e-4,
    min_learning_rate: float = 3e-5,
    weight_decay: float = 0.1,
    max_grad_norm: float = 1.0,
    eval_interval: int = 50,
    eval_batches: int = 4,
    checkpoint_interval: int = 100,
    keep_last_checkpoints: int = 2,
    seed: int = 42,
    device: str = "auto",
    mixed_precision: str = "auto",
    isolate_documents: bool = True,
    train_manifest_override: Optional[str] = None,
    val_manifest_override: Optional[str] = None,
    save_init_checkpoint: bool = True,
    save_best_checkpoint: bool = True,
    save_step_checkpoints: bool = True,
) -> Dict[str, Any]:
    if run_mode not in ("fresh", "resume"):
        raise ValueError(f"run_mode must be 'fresh' or 'resume', got {run_mode!r}")
    if run_mode == "fresh" and resume_checkpoint:
        raise ValueError("MODE_CONFLICT: Stage A run_mode='fresh' cannot specify resume_checkpoint.")
    if run_mode == "resume" and not resume_checkpoint:
        raise ValueError("RESUME_CHECKPOINT_REQUIRED: Stage A run_mode='resume' requires resume_checkpoint.")

    spec, arch_cfg, tokenizer, _ = load_model_and_tokenizer_from_config(model_config_path)
    family = spec["model_family"]
    model_id = spec["model_id"]

    eff_seq_len = int(seq_len or min(arch_cfg.context_length, 512))
    if eff_seq_len > arch_cfg.context_length:
        raise ValueError(f"seq_len={eff_seq_len} exceeds model context_length={arch_cfg.context_length}")

    dev, prec = resolve_device_and_precision(device, mixed_precision)
    autocast_dtype: Optional[torch.dtype] = (
        torch.bfloat16 if prec == "bf16" else (torch.float16 if prec == "fp16" else None)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16" and dev.startswith("cuda")))

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    if get_disk_free_gib(".") < 0.25:
        raise RuntimeError("DISK_SPACE_LOW: At least 0.25 GiB free required.")

    shards_dir = REPO_ROOT / spec["shards_dir"]
    train_manifest = Path(train_manifest_override) if train_manifest_override else (shards_dir / "train/manifest.json")
    val_manifest = Path(val_manifest_override) if val_manifest_override else (shards_dir / "val/manifest.json")
    if not train_manifest.is_absolute():
        train_manifest = REPO_ROOT / train_manifest
    if not val_manifest.is_absolute():
        val_manifest = REPO_ROOT / val_manifest

    train_ds = ShardStreamDataset(train_manifest, seq_len=eff_seq_len, seed=seed)
    val_ds = ShardStreamDataset(val_manifest, seq_len=eff_seq_len, seed=seed + 1)
    val_batches = val_ds.deterministic_eval_batches(batch_size, eval_batches, device=dev)

    # Verify shard manifest matches tokenizer vocab SHA when recorded
    manifest_tok_sha = train_ds.manifest.get("tokenizer_vocab_sha256")
    if manifest_tok_sha and manifest_tok_sha != tokenizer.vocab_sha256:
        raise ValueError(
            f"TOKENIZER_SHARD_MISMATCH: shard manifest vocab_sha256={manifest_tok_sha} != tokenizer={tokenizer.vocab_sha256}"
        )

    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(drive_sync_dir) if drive_sync_dir else None
    prefix = f"{model_id}_stage_a"
    metrics_log = out_dir / f"{prefix}_metrics.jsonl"

    start_step = 0
    tokens_seen = 0
    best_val_loss: Optional[float] = None
    continuation_type = "fresh_random_init"

    if run_mode == "fresh":
        model = build_model(family, arch_cfg, device=dev)
        assert_model_tokenizer_compatible(model, tokenizer)
        optimizer = build_optimizer(model, lr=learning_rate, weight_decay=weight_decay)
        scheduler = build_cosine_scheduler(
            optimizer, max_steps=max_steps, warmup_steps=warmup_steps,
            learning_rate=learning_rate, min_learning_rate=min_learning_rate,
        )
    else:
        ckpt_p = Path(str(resume_checkpoint))
        if not ckpt_p.is_absolute():
            ckpt_p = REPO_ROOT / ckpt_p
        model, ckpt_meta = load_full_checkpoint(
            ckpt_p,
            expected_family=family,
            expected_config=arch_cfg,
            expected_tokenizer_sha256=tokenizer.vocab_sha256,
            restore_rng=True,
            device=dev,
        )
        assert_model_tokenizer_compatible(model, tokenizer)
        optimizer = build_optimizer(model, lr=learning_rate, weight_decay=weight_decay)
        scheduler = build_cosine_scheduler(
            optimizer, max_steps=max_steps, warmup_steps=warmup_steps,
            learning_rate=learning_rate, min_learning_rate=min_learning_rate,
        )
        raw_payload = torch.load(ckpt_p, map_location=dev, weights_only=False)
        if raw_payload.get("optimizer_state_dict") is None:
            raise ValueError(f"OPTIMIZER_STATE_MISSING: Exact continuation requested but absent in {ckpt_p}")
        optimizer.load_state_dict(raw_payload["optimizer_state_dict"])
        if raw_payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(raw_payload["scheduler_state_dict"])
        if scaler.is_enabled() and raw_payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(raw_payload["scaler_state_dict"])
        del raw_payload
        start_step = int(ckpt_meta["global_step"])
        tokens_seen = int(ckpt_meta["tokens_seen"])
        best_val_loss = ckpt_meta.get("best_val_loss")
        continuation_type = "exact_continuation"

    param_count = count_unique_parameters(model, trainable_only=False)
    train_cfg_dict = {
        "training_stage": "stage_a_base_pretraining",
        "model_id": model_id,
        "seq_len": eff_seq_len,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "max_steps": max_steps,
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
    if run_mode == "fresh" and save_init_checkpoint:
        meta_init = save_full_checkpoint(
            out_dir / f"{prefix}_step_000000_init.pt",
            family=family, model=model, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler if scaler.is_enabled() else None,
            global_step=0, tokens_seen=0, best_val_loss=best_val_loss,
            tokenizer_version=spec["tokenizer_id"], tokenizer_sha256=tokenizer.vocab_sha256,
            dataset_manifest_sha256=train_ds.manifest_sha256,
            training_config=train_cfg_dict, run_mode="fresh",
            metrics={"val": init_val},
        )
        _sync_to_drive(Path(meta_init["path"]), drive_dir)

    t_start = time.perf_counter()
    tokens_per_step = batch_size * grad_accum_steps * eff_seq_len
    history: List[Dict[str, Any]] = []
    final_val = dict(init_val)

    model.train()
    for step in range(start_step + 1, max_steps + 1):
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
                raise FloatingPointError(f"Non-finite training loss at Stage A step {step}: {loss.item()}")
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
            "stage": "stage_a",
            "step": step,
            "tokens_seen": tokens_seen,
            "train_loss": round(accum_loss, 6),
            "grad_norm": round(grad_norm, 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }

        if step % eval_interval == 0 or step == max_steps:
            final_val = evaluate_loss_on_batches(
                model, val_batches, isolate_documents=isolate_documents, autocast_dtype=autocast_dtype
            )
            rec["val_loss"] = final_val["loss"]
            rec["val_perplexity"] = final_val["perplexity"]
            if best_val_loss is None or final_val["loss"] < best_val_loss:
                best_val_loss = final_val["loss"]
                if save_best_checkpoint:
                    meta_best = save_full_checkpoint(
                        best_ckpt_path,
                        family=family, model=model, optimizer=optimizer, scheduler=scheduler,
                        scaler=scaler if scaler.is_enabled() else None,
                        global_step=step, tokens_seen=tokens_seen, best_val_loss=best_val_loss,
                        tokenizer_version=spec["tokenizer_id"], tokenizer_sha256=tokenizer.vocab_sha256,
                        dataset_manifest_sha256=train_ds.manifest_sha256,
                        training_config=train_cfg_dict, run_mode=run_mode,
                        metrics=rec,
                    )
                    _sync_to_drive(Path(meta_best["path"]), drive_dir)

        history.append(rec)
        with metrics_log.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if step % checkpoint_interval == 0 or step == max_steps:
            if save_step_checkpoints:
                step_path = out_dir / f"{prefix}_step_{step:06d}.pt"
                meta_s = save_full_checkpoint(
                    step_path,
                    family=family, model=model, optimizer=optimizer, scheduler=scheduler,
                    scaler=scaler if scaler.is_enabled() else None,
                    global_step=step, tokens_seen=tokens_seen, best_val_loss=best_val_loss,
                    tokenizer_version=spec["tokenizer_id"], tokenizer_sha256=tokenizer.vocab_sha256,
                    dataset_manifest_sha256=train_ds.manifest_sha256,
                    training_config=train_cfg_dict, run_mode=run_mode,
                    metrics=rec,
                )
                rotate_step_checkpoints(out_dir, prefix=prefix, keep_last=keep_last_checkpoints)
                _sync_to_drive(Path(meta_s["path"]), drive_dir)
            meta_l = save_full_checkpoint(
                latest_ckpt_path,
                family=family, model=model, optimizer=optimizer, scheduler=scheduler,
                scaler=scaler if scaler.is_enabled() else None,
                global_step=step, tokens_seen=tokens_seen, best_val_loss=best_val_loss,
                tokenizer_version=spec["tokenizer_id"], tokenizer_sha256=tokenizer.vocab_sha256,
                dataset_manifest_sha256=train_ds.manifest_sha256,
                training_config=train_cfg_dict, run_mode=run_mode,
                metrics=rec,
            )
            _sync_to_drive(Path(meta_l["path"]), drive_dir)

    elapsed_s = round(time.perf_counter() - t_start, 3)
    steps_done = max_steps - start_step
    tokens_delta = steps_done * tokens_per_step

    summary = {
        "schema_version": "brainstine_stage_a_summary_v1",
        "training_stage": "stage_a_base_pretraining",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_family": family,
        "num_parameters": param_count,
        "run_mode": run_mode,
        "continuation_type": continuation_type,
        "device": dev,
        "precision": prec,
        "seq_len": eff_seq_len,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "start_step": start_step,
        "end_step": max_steps,
        "tokens_seen_total": tokens_seen,
        "tokens_per_sec": round(tokens_delta / max(1e-6, elapsed_s), 2),
        "elapsed_seconds": elapsed_s,
        "peak_rss_mib": get_peak_rss_mib(),
        "init_val": init_val,
        "final_val": final_val,
        "best_val_loss": best_val_loss,
        "latest_checkpoint": str(latest_ckpt_path),
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else str(latest_ckpt_path),
        "tokenizer_id": spec["tokenizer_id"],
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "external_ai_apis_used": False,
        "history_tail": history[-5:],
    }
    (out_dir / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Brainstine Stage A Base Pretraining Pipeline")
    parser.add_argument("--model-config", required=True, help="e.g. configs/brainstine_v1_20m.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-mode", choices=["fresh", "resume"], default="fresh")
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--drive-sync-dir", default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mixed-precision", default="auto")
    args = parser.parse_args()

    res = run_stage_a_pretraining(
        model_config_path=args.model_config,
        output_dir=args.output_dir,
        run_mode=args.run_mode,
        resume_checkpoint=args.resume_checkpoint,
        drive_sync_dir=args.drive_sync_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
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
