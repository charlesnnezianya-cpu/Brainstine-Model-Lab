#!/usr/bin/env python3
"""LIGHTNING (formerly Brainstine) Final Stage A — Base Causal LM Pretraining Pipeline.

Trains LIGHTNING V1/V2 models from random initialization on verified uint16 tokenized
corpus shards (strictly preserving historical checkpoints and zero external LLM APIs).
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
    sha256_file,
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


def resolve_corpus_target(spec: Dict[str, Any]) -> int:
    targets = spec.get("corpus_targets")
    if isinstance(targets, dict) and targets.get("immediate_train_tokens_target") is not None:
        return int(targets["immediate_train_tokens_target"])
    tok_id = str(spec.get("tokenizer_id", ""))
    if "v3_15k" in tok_id:
        return 120_000_000
    if "v2_30k" in tok_id or "v2_16k" in tok_id:
        return 100_000_000
    return 0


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
    require_full_corpus: bool = False,
    allow_reduced_corpus: bool = False,
    interrupt_at_step: Optional[int] = None,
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

    train_ds = ShardStreamDataset(train_manifest, seq_len=eff_seq_len, seed=seed, vocab_size=tokenizer.vocab_size)
    val_ds = ShardStreamDataset(val_manifest, seq_len=eff_seq_len, seed=seed + 1, vocab_size=tokenizer.vocab_size)
    val_batches = val_ds.deterministic_eval_batches(batch_size, eval_batches, device=dev)

    # Verify shard manifest matches tokenizer vocab SHA when recorded
    manifest_tok_sha = train_ds.manifest.get("tokenizer_vocab_sha256")
    if manifest_tok_sha and manifest_tok_sha != tokenizer.vocab_sha256:
        raise ValueError(
            f"TOKENIZER_SHARD_MISMATCH: shard manifest vocab_sha256={manifest_tok_sha} != tokenizer={tokenizer.vocab_sha256}"
        )

    corpus_target = resolve_corpus_target(spec)
    corpus_target_met = (corpus_target == 0) or (train_ds.total_tokens >= corpus_target)
    if require_full_corpus and not corpus_target_met and not allow_reduced_corpus:
        raise RuntimeError(
            f"CORPUS_TARGET_NOT_MET: {spec['tokenizer_id']} has {train_ds.total_tokens:,} train tokens "
            f"< required {corpus_target:,}. Pass allow_reduced_corpus=True to authorize a reduced-corpus experiment."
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

    dataset_state_restored = False
    optimizer_restored = False
    scheduler_restored = False
    rng_restored = False
    scaler_restored = False
    resumed_from_sha: Optional[str] = None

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
        # Single disk load: verify SHA-256, architecture, tokenizer, optimizer, scheduler, scaler, RNG & dataset_state
        raw_payload = torch.load(ckpt_p, map_location=dev, weights_only=False)
        if not isinstance(raw_payload, dict) or "model_state_dict" not in raw_payload:
            raise ValueError(f"CHECKPOINT_INVALID: Missing model_state_dict in {ckpt_p}")
        from brainstine.phase8_2_model import verify_sha256_sidecar
        sc = verify_sha256_sidecar(ckpt_p)
        if not sc["ok"]:
            raise ValueError(f"CHECKPOINT_CORRUPT: SHA-256 mismatch for {ckpt_p}: {sc}")
        if raw_payload.get("model_family") != family:
            raise ValueError(f"ARCHITECTURE_MISMATCH: ckpt family={raw_payload.get('model_family')!r} != {family!r}")
        saved_cfg = raw_payload.get("architecture_config")
        if saved_cfg != arch_cfg.to_dict():
            raise ValueError("ARCHITECTURE_MISMATCH: Checkpoint architecture_config differs from requested config.")
        saved_tok_sha = raw_payload.get("tokenizer_sha256")
        if saved_tok_sha and saved_tok_sha != tokenizer.vocab_sha256:
            raise ValueError(f"TOKENIZER_MISMATCH: ckpt={saved_tok_sha} != {tokenizer.vocab_sha256}")
        if raw_payload.get("optimizer_state_dict") is None:
            raise ValueError(f"OPTIMIZER_STATE_MISSING: Exact continuation requested but absent in {ckpt_p}")
        model = build_model(family, arch_cfg, device=dev)
        model.load_state_dict(raw_payload["model_state_dict"], strict=True)
        if arch_cfg.tie_weights:
            model.lm_head.weight = model.token_emb.weight  # type: ignore[union-attr]
        assert_model_tokenizer_compatible(model, tokenizer)
        optimizer = build_optimizer(model, lr=learning_rate, weight_decay=weight_decay)
        optimizer.load_state_dict(raw_payload["optimizer_state_dict"])
        optimizer_restored = True
        scheduler = build_cosine_scheduler(
            optimizer, max_steps=max_steps, warmup_steps=warmup_steps,
            learning_rate=learning_rate, min_learning_rate=min_learning_rate,
        )
        if raw_payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(raw_payload["scheduler_state_dict"])
            if getattr(scheduler, "_last_lr", None):
                for pg, restored_lr in zip(optimizer.param_groups, scheduler._last_lr):
                    pg["lr"] = float(restored_lr)
            scheduler_restored = True
        if scaler.is_enabled() and raw_payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(raw_payload["scaler_state_dict"])
            scaler_restored = True
        from brainstine.phase8_2_model import restore_rng_states
        if raw_payload.get("rng_states") is not None:
            rng_restored = restore_rng_states(raw_payload["rng_states"])
        saved_ds = raw_payload.get("dataset_state")
        if isinstance(saved_ds, dict) and saved_ds:
            train_ds.set_state(saved_ds, verify_manifest=True)
            dataset_state_restored = True
        start_step = int(raw_payload["global_step"])
        tokens_seen = int(raw_payload["tokens_seen"])
        best_val_loss = raw_payload.get("best_val_loss")
        resumed_from_sha = str(sc["sha256"])
        del raw_payload
        continuation_type = (
            "exact_continuation"
            if (optimizer_restored and scheduler_restored and rng_restored and dataset_state_restored)
            else "partial_continuation_missing_stream_or_rng_state"
        )

    param_count = count_unique_parameters(model, trainable_only=False)
    expected_exact = spec.get("exact_parameters")
    if expected_exact is not None and param_count != int(expected_exact):
        raise ValueError(
            f"EXACT_PARAMETER_COUNT_MISMATCH: model {model_id} has {param_count:,} params != config exact_parameters {int(expected_exact):,}"
        )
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
            dataset_state=train_ds.get_state(),
        )
        _sync_to_drive(Path(meta_init["path"]), drive_dir)

    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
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
                        dataset_state=train_ds.get_state(),
                    )
                    _sync_to_drive(Path(meta_best["path"]), drive_dir)

        history.append(rec)
        with metrics_log.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if step % checkpoint_interval == 0 or step == max_steps or (interrupt_at_step is not None and step == interrupt_at_step):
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
                    dataset_state=train_ds.get_state(),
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
                dataset_state=train_ds.get_state(),
            )
            _sync_to_drive(Path(meta_l["path"]), drive_dir)
        if interrupt_at_step is not None and step >= interrupt_at_step:
            break

    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed_s = round(time.perf_counter() - t_start, 3)
    actual_end_step = int(history[-1]["step"]) if history else start_step
    steps_done = actual_end_step - start_step
    tokens_delta = steps_done * tokens_per_step
    latest_sha = sha256_file(latest_ckpt_path) if latest_ckpt_path.is_file() else None
    gpu_name = torch.cuda.get_device_name(0) if dev.startswith("cuda") else None
    cuda_total_vram_mib = (
        round(torch.cuda.get_device_properties(0).total_memory / float(1024 ** 2), 2)
        if dev.startswith("cuda") else None
    )
    peak_cuda_alloc_mib = (
        round(torch.cuda.max_memory_allocated() / float(1024 ** 2), 2)
        if dev.startswith("cuda") else None
    )
    peak_cuda_res_mib = (
        round(torch.cuda.max_memory_reserved() / float(1024 ** 2), 2)
        if dev.startswith("cuda") else None
    )

    summary = {
        "schema_version": "brainstine_stage_a_summary_v3",
        "training_stage": "stage_a_base_pretraining",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_family": family,
        "num_parameters": param_count,
        "run_mode": run_mode,
        "continuation_type": continuation_type,
        "resumed_from_sha256": resumed_from_sha,
        "latest_checkpoint_sha256": latest_sha,
        "optimizer_restored": optimizer_restored,
        "scheduler_restored": scheduler_restored,
        "scaler_restored": scaler_restored,
        "rng_restored": rng_restored,
        "dataset_state_restored": dataset_state_restored,
        "corpus_target": corpus_target,
        "corpus_train_tokens": train_ds.total_tokens,
        "corpus_target_met": corpus_target_met,
        "allow_reduced_corpus": allow_reduced_corpus,
        "train_manifest_sha256": train_ds.manifest_sha256,
        "device": dev,
        "gpu_name": gpu_name,
        "cuda_total_vram_mib": cuda_total_vram_mib,
        "precision": prec,
        "peak_cuda_mib": peak_cuda_alloc_mib,
        "peak_cuda_allocated_mib": peak_cuda_alloc_mib,
        "peak_cuda_reserved_mib": peak_cuda_res_mib,
        "seq_len": eff_seq_len,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "start_step": start_step,
        "end_step": actual_end_step,
        "tokens_processed_this_run": tokens_delta,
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
    parser = argparse.ArgumentParser(description="LIGHTNING Stage A Base Pretraining Pipeline")
    parser.add_argument("--model-config", required=True, help="e.g. configs/brainstine_v1_20m.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-mode", choices=["fresh", "resume"], default="fresh")
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--drive-sync-dir", default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--min-learning-rate", type=float, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mixed-precision", default="auto")
    parser.add_argument("--require-full-corpus", action="store_true")
    parser.add_argument("--allow-reduced-corpus", action="store_true")
    args = parser.parse_args()

    mc_p = Path(args.model_config)
    if not mc_p.is_absolute():
        mc_p = REPO_ROOT / mc_p
    tcfg = json.loads(mc_p.read_text(encoding="utf-8")).get("training_config", {})

    res = run_stage_a_pretraining(
        model_config_path=args.model_config,
        output_dir=args.output_dir,
        run_mode=args.run_mode,
        resume_checkpoint=args.resume_checkpoint,
        drive_sync_dir=args.drive_sync_dir,
        seq_len=args.seq_len if args.seq_len is not None else tcfg.get("seq_len"),
        batch_size=int(args.batch_size if args.batch_size is not None else tcfg.get("batch_size", 2)),
        grad_accum_steps=int(args.grad_accum_steps if args.grad_accum_steps is not None else tcfg.get("grad_accum_steps", 4)),
        max_steps=int(args.max_steps if args.max_steps is not None else tcfg.get("max_steps", 200)),
        warmup_steps=int(args.warmup_steps if args.warmup_steps is not None else tcfg.get("warmup_steps", 20)),
        learning_rate=float(args.learning_rate if args.learning_rate is not None else tcfg.get("learning_rate", 3e-4)),
        min_learning_rate=float(args.min_learning_rate if args.min_learning_rate is not None else tcfg.get("min_learning_rate", 3e-5)),
        eval_interval=int(args.eval_interval if args.eval_interval is not None else tcfg.get("eval_interval", 50)),
        eval_batches=args.eval_batches,
        checkpoint_interval=int(args.checkpoint_interval if args.checkpoint_interval is not None else tcfg.get("checkpoint_interval", 100)),
        keep_last_checkpoints=args.keep_last,
        seed=args.seed,
        device=args.device,
        mixed_precision=args.mixed_precision,
        require_full_corpus=args.require_full_corpus,
        allow_reduced_corpus=args.allow_reduced_corpus,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
