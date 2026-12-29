#!/usr/bin/env python3
"""LIGHTNING (formerly Brainstine) Stage B — Continued Pretraining Pipeline with Full Resumption & Stage A SHA-256 Guard.

Distinct from Stage A (random-init base pretraining) and distinct from instruction tuning.
Features:
- Full Stage B `run_mode="fresh"` (from Stage A) and `run_mode="resume"` (from latest Stage B ckpt)
- Exact Python/NumPy/PyTorch RNG + dataset stream state + optimizer/scheduler/scaler restoration
- Stage A SHA-256 verification BEFORE and AFTER Stage B (never overwrites Stage A)
- Corpus-target enforcement with explicit documented override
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
    build_model,
    count_unique_parameters,
    load_full_checkpoint,
    restore_rng_states,
    rotate_step_checkpoints,
    save_full_checkpoint,
    sha256_file,
    verify_sha256_sidecar,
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
from training.final_pretraining import _sync_to_drive, load_model_and_tokenizer_from_config, resolve_corpus_target  # noqa: E402


def run_stage_b_continued_pretraining(
    *,
    model_config_path: Union[str, Path],
    stage_a_checkpoint: Union[str, Path],
    output_dir: Union[str, Path],
    run_mode: str = "fresh",
    resume_checkpoint: Optional[Union[str, Path]] = None,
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
    require_full_corpus: bool = False,
    allow_reduced_corpus: bool = False,
    interrupt_at_local_step: Optional[int] = None,
) -> Dict[str, Any]:
    if run_mode not in ("fresh", "resume"):
        raise ValueError(f"Stage B run_mode must be 'fresh' or 'resume', got {run_mode!r}")
    if run_mode == "fresh" and resume_checkpoint:
        raise ValueError("MODE_CONFLICT: Stage B run_mode='fresh' cannot specify resume_checkpoint.")
    if run_mode == "resume" and not resume_checkpoint:
        raise ValueError("RESUME_CHECKPOINT_REQUIRED: Stage B run_mode='resume' requires resume_checkpoint.")

    spec, arch_cfg, tokenizer, _ = load_model_and_tokenizer_from_config(model_config_path)
    family = spec["model_family"]
    model_id = spec["model_id"]

    stage_a_p = Path(stage_a_checkpoint)
    if not stage_a_p.is_absolute():
        stage_a_p = REPO_ROOT / stage_a_p
    if not stage_a_p.is_file():
        raise FileNotFoundError(f"STAGE_A_CHECKPOINT_MISSING: {stage_a_p}")

    stage_a_sha_before = sha256_file(stage_a_p)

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

    train_ds = ShardStreamDataset(t_manifest, seq_len=eff_seq_len, seed=seed, vocab_size=tokenizer.vocab_size)
    val_ds = ShardStreamDataset(v_manifest, seq_len=eff_seq_len, seed=seed + 1, vocab_size=tokenizer.vocab_size)
    val_batches = val_ds.deterministic_eval_batches(batch_size, eval_batches, device=dev)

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

    optimizer_restored = False
    scheduler_restored = False
    scaler_restored = False
    rng_restored = False
    dataset_state_restored = False
    resumed_from_sha: Optional[str] = None
    start_local_step = 0

    if run_mode == "fresh":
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
        tokens_seen = base_tokens
        best_val_loss = stage_a_meta.get("best_val_loss")
        optimizer = build_optimizer(model, lr=learning_rate, weight_decay=weight_decay)
        scheduler = build_cosine_scheduler(
            optimizer,
            max_steps=additional_steps,
            warmup_steps=warmup_steps,
            learning_rate=learning_rate,
            min_learning_rate=min_learning_rate,
        )
        continuation_type = "stage_b_fresh_from_stage_a"
        parent_sha = stage_a_sha_before
    else:
        ckpt_p = Path(str(resume_checkpoint))
        if not ckpt_p.is_absolute():
            ckpt_p = REPO_ROOT / ckpt_p
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"STAGE_B_CHECKPOINT_MISSING: {ckpt_p}")
        sc = verify_sha256_sidecar(ckpt_p)
        if not sc["ok"]:
            raise ValueError(f"CHECKPOINT_CORRUPT: SHA-256 mismatch for {ckpt_p}: {sc}")
        raw_payload = torch.load(ckpt_p, map_location=dev, weights_only=False)
        if not isinstance(raw_payload, dict) or "model_state_dict" not in raw_payload:
            raise ValueError(f"CHECKPOINT_INVALID: Missing model_state_dict in {ckpt_p}")
        if raw_payload.get("model_family") != family:
            raise ValueError(f"ARCHITECTURE_MISMATCH: ckpt family={raw_payload.get('model_family')!r} != {family!r}")
        if raw_payload.get("architecture_config") != arch_cfg.to_dict():
            raise ValueError("ARCHITECTURE_MISMATCH: Stage B checkpoint architecture_config differs.")
        saved_tok_sha = raw_payload.get("tokenizer_sha256")
        if saved_tok_sha and saved_tok_sha != tokenizer.vocab_sha256:
            raise ValueError(f"TOKENIZER_MISMATCH: ckpt={saved_tok_sha} != {tokenizer.vocab_sha256}")
        tcfg = raw_payload.get("training_config") or {}
        if tcfg.get("training_stage") != "stage_b_continued_pretraining":
            raise ValueError(
                f"STAGE_MISMATCH: Expected stage_b_continued_pretraining checkpoint, got {tcfg.get('training_stage')!r}"
            )
        parent_sha = str(tcfg.get("parent_stage_a_sha256") or "")
        if parent_sha and parent_sha != stage_a_sha_before:
            raise ValueError(
                f"STAGE_A_PARENT_MISMATCH: Stage B checkpoint parent={parent_sha} != live Stage A={stage_a_sha_before}"
            )
        if raw_payload.get("optimizer_state_dict") is None:
            raise ValueError(f"OPTIMIZER_STATE_MISSING: Stage B resume requires optimizer state in {ckpt_p}")

        model = build_model(family, arch_cfg, device=dev)
        model.load_state_dict(raw_payload["model_state_dict"], strict=True)
        if arch_cfg.tie_weights:
            model.lm_head.weight = model.token_emb.weight  # type: ignore[union-attr]
        assert_model_tokenizer_compatible(model, tokenizer)
        optimizer = build_optimizer(model, lr=learning_rate, weight_decay=weight_decay)
        optimizer.load_state_dict(raw_payload["optimizer_state_dict"])
        optimizer_restored = True
        scheduler = build_cosine_scheduler(
            optimizer,
            max_steps=additional_steps,
            warmup_steps=warmup_steps,
            learning_rate=learning_rate,
            min_learning_rate=min_learning_rate,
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
        if raw_payload.get("rng_states") is not None:
            rng_restored = restore_rng_states(raw_payload["rng_states"])
        saved_ds = raw_payload.get("dataset_state")
        if isinstance(saved_ds, dict) and saved_ds:
            train_ds.set_state(saved_ds, verify_manifest=True)
            dataset_state_restored = True

        base_step = int(tcfg.get("parent_stage_a_step", 0))
        base_tokens = int(tcfg.get("parent_stage_a_tokens_seen", 0))
        start_local_step = int(raw_payload["global_step"]) - base_step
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
    prefix = f"{model_id}_stage_b"
    metrics_log = out_dir / f"{prefix}_metrics.jsonl"
    stage_b_cfg_dict = {
        "training_stage": "stage_b_continued_pretraining",
        "not_instruction_tuning": True,
        "parent_stage_a_checkpoint": str(stage_a_p),
        "parent_stage_a_sha256": parent_sha or stage_a_sha_before,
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
    tokens_per_step = batch_size * grad_accum_steps * eff_seq_len
    final_val = dict(init_val)
    history: List[Dict[str, Any]] = []

    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.train()
    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    for local_step in range(start_local_step + 1, additional_steps + 1):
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

        if local_step % eval_interval == 0 or local_step == additional_steps or (interrupt_at_local_step is not None and local_step == interrupt_at_local_step):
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
                        dataset_state=train_ds.get_state(),
                    )
                    _sync_to_drive(Path(meta_b["path"]), drive_dir)

        history.append(rec)
        with metrics_log.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if local_step % checkpoint_interval == 0 or local_step == additional_steps or (interrupt_at_local_step is not None and local_step == interrupt_at_local_step):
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
                    dataset_state=train_ds.get_state(),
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
                dataset_state=train_ds.get_state(),
            )
            _sync_to_drive(Path(meta_l["path"]), drive_dir)
        if interrupt_at_local_step is not None and local_step >= interrupt_at_local_step:
            break

    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed_s = round(time.perf_counter() - t0, 3)
    stage_a_sha_after = sha256_file(stage_a_p) if stage_a_p.is_file() else ""
    stage_a_preserved = bool(stage_a_sha_after and stage_a_sha_after == stage_a_sha_before)
    actual_local_end = int(history[-1]["local_step"]) if history else start_local_step
    actual_global_end = base_step + actual_local_end
    stage_b_tokens_delta = (actual_local_end - start_local_step) * tokens_per_step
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
        "schema_version": "brainstine_stage_b_summary_v3",
        "training_stage": "stage_b_continued_pretraining",
        "not_instruction_tuning": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_family": family,
        "num_parameters": count_unique_parameters(model, trainable_only=False),
        "run_mode": run_mode,
        "continuation_type": continuation_type,
        "resumed_from_sha256": resumed_from_sha,
        "latest_checkpoint_sha256": latest_sha,
        "optimizer_restored": optimizer_restored,
        "scheduler_restored": scheduler_restored,
        "scaler_restored": scaler_restored,
        "rng_restored": rng_restored,
        "dataset_state_restored": dataset_state_restored,
        "parent_stage_a_checkpoint": str(stage_a_p),
        "parent_stage_a_sha256": stage_a_sha_before,
        "stage_a_sha256_before": stage_a_sha_before,
        "stage_a_sha256_after": stage_a_sha_after,
        "stage_a_preserved_intact": stage_a_preserved,
        "device": dev,
        "gpu_name": gpu_name,
        "cuda_total_vram_mib": cuda_total_vram_mib,
        "precision": prec,
        "peak_cuda_mib": peak_cuda_alloc_mib,
        "peak_cuda_allocated_mib": peak_cuda_alloc_mib,
        "peak_cuda_reserved_mib": peak_cuda_res_mib,
        "base_step": base_step,
        "start_step": base_step + start_local_step,
        "end_step": actual_global_end,
        "tokens_seen_total": tokens_seen,
        "stage_b_tokens_processed": stage_b_tokens_delta,
        "tokens_per_sec": round(stage_b_tokens_delta / max(1e-6, elapsed_s), 2),
        "corpus_target": corpus_target,
        "corpus_train_tokens": train_ds.total_tokens,
        "corpus_target_met": corpus_target_met,
        "allow_reduced_corpus": allow_reduced_corpus,
        "train_manifest_sha256": train_ds.manifest_sha256,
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
    parser = argparse.ArgumentParser(description="LIGHTNING Stage B Continued Pretraining Pipeline")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--stage-a-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-mode", choices=["fresh", "resume"], default="fresh")
    parser.add_argument("--resume-checkpoint", default=None)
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
    parser.add_argument("--require-full-corpus", action="store_true")
    parser.add_argument("--allow-reduced-corpus", action="store_true")
    args = parser.parse_args()

    res = run_stage_b_continued_pretraining(
        model_config_path=args.model_config,
        stage_a_checkpoint=args.stage_a_checkpoint,
        output_dir=args.output_dir,
        run_mode=args.run_mode,
        resume_checkpoint=args.resume_checkpoint,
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
        require_full_corpus=args.require_full_corpus,
        allow_reduced_corpus=args.allow_reduced_corpus,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
