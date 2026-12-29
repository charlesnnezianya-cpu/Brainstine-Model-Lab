"""LIGHTNING (formerly Brainstine) Phase 8.2 — Production-Grade Trainer (V1 & V2) with Full Recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import resource
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .config import BrainstineConfig
from .lm_v2 import BrainstineLMv2Config
from .phase8_2_model import (
    ModelFamily,
    RunMode,
    build_model,
    count_unique_parameters,
    load_full_checkpoint,
    rotate_step_checkpoints,
    save_full_checkpoint,
    sha256_file,
)


@dataclass
class Phase82TrainConfig:
    model_family: ModelFamily = "v1"
    run_mode: RunMode = "fresh"
    resume_checkpoint: Optional[str] = None
    output_dir: str = "checkpoints/phase8_2_run"
    checkpoint_prefix: str = "brainstine_p8_2"
    train_manifest: str = ""
    val_manifest: str = ""
    test_manifest: str = ""
    tokenizer_version: str = "v3"
    tokenizer_sha256: str = ""
    seq_len: int = 256
    batch_size: int = 4
    grad_accum_steps: int = 1
    max_steps: int = 100
    warmup_steps: int = 10
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    eval_interval: int = 25
    eval_batches: int = 8
    checkpoint_interval: int = 50
    keep_last_checkpoints: int = 2
    log_interval: int = 10
    seed: int = 42
    device: str = "auto"
    mixed_precision: str = "auto"
    isolate_documents: bool = True
    divergence_loss_factor: float = 3.0
    require_optimizer_on_resume: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_peak_rss_mib() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def get_disk_free_gib(path: Union[str, Path] = ".") -> float:
    _, _, free = shutil.disk_usage(Path(path))
    return round(free / float(1024 ** 3), 2)


def resolve_device_and_precision(device_req: str, mp_req: str) -> Tuple[str, str]:
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device_req == "auto" else device_req
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if mp_req == "auto":
        prec = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if dev.startswith("cuda") else "none"
    else:
        prec = mp_req
    if dev == "cpu" and prec in ("fp16", "bf16"):
        prec = "none"
    return dev, prec


class ShardStreamDataset:
    def __init__(
        self,
        manifest_path: Union[str, Path],
        *,
        seq_len: int,
        seed: int = 42,
        vocab_size: Optional[int] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"SHARD_MANIFEST_MISSING: {self.manifest_path}")
        self.manifest_sha256 = sha256_file(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size or self.manifest.get("tokenizer_vocab_size") or 0)
        self._rng = np.random.default_rng(int(seed))
        self.arrays: List[np.ndarray] = []
        self.shard_lengths: List[int] = []
        for entry in self.manifest.get("shards", []):
            sp = Path(entry["path"])
            if not sp.is_file():
                raise FileNotFoundError(f"SHARD_FILE_MISSING: {sp}")
            arr = np.memmap(sp, dtype=np.uint16, mode="r")
            if self.vocab_size > 0 and arr.size > 0:
                max_tok = int(arr.max())
                if max_tok >= self.vocab_size:
                    raise ValueError(
                        f"SHARD_TOKEN_OUT_OF_RANGE: {sp} contains token id {max_tok} >= vocab_size {self.vocab_size}"
                    )
            if arr.size >= self.seq_len + 1:
                self.arrays.append(arr)
                self.shard_lengths.append(int(arr.size))
        if not self.arrays:
            raise ValueError(f"SHARD_DATASET_TOO_SMALL: No shard in {self.manifest_path} has >= {self.seq_len + 1} tokens.")
        total = float(sum(self.shard_lengths))
        self.shard_probs = np.asarray([n / total for n in self.shard_lengths], dtype=np.float64)
        self.total_tokens = int(self.manifest.get("total_tokens", int(total)))
        self.batches_drawn = 0
        self.tokens_emitted = 0

    def get_state(self) -> Dict[str, Any]:
        return {
            "manifest_sha256": self.manifest_sha256,
            "seq_len": self.seq_len,
            "num_shards": len(self.arrays),
            "batches_drawn": int(self.batches_drawn),
            "tokens_emitted": int(self.tokens_emitted),
            "rng_bit_generator_state": self._rng.bit_generator.state,
        }

    def set_state(self, state: Dict[str, Any], *, verify_manifest: bool = True) -> None:
        if not isinstance(state, dict):
            raise ValueError("DATASET_STATE_INVALID: expected dict")
        if verify_manifest and state.get("manifest_sha256") and state["manifest_sha256"] != self.manifest_sha256:
            raise ValueError(
                f"DATASET_MANIFEST_MISMATCH: ckpt={state['manifest_sha256']} != live={self.manifest_sha256}"
            )
        if state.get("seq_len") is not None and int(state["seq_len"]) != self.seq_len:
            raise ValueError(f"DATASET_SEQ_LEN_MISMATCH: ckpt={state['seq_len']} != live={self.seq_len}")
        if state.get("num_shards") is not None and int(state["num_shards"]) != len(self.arrays):
            raise ValueError(f"DATASET_SHARD_COUNT_MISMATCH: ckpt={state['num_shards']} != live={len(self.arrays)}")
        bg_state = state.get("rng_bit_generator_state")
        if bg_state is None:
            raise ValueError("DATASET_RNG_STATE_MISSING: rng_bit_generator_state missing from checkpoint")
        self._rng.bit_generator.state = bg_state
        self.batches_drawn = int(state.get("batches_drawn", 0))
        self.tokens_emitted = int(state.get("tokens_emitted", 0))

    def sample_batch(self, batch_size: int, *, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i in range(batch_size):
            si = int(self._rng.choice(len(self.arrays), p=self.shard_probs))
            arr = self.arrays[si]
            start = int(self._rng.integers(0, arr.size - self.seq_len))
            chunk = arr[start : start + self.seq_len + 1].astype(np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        self.batches_drawn += 1
        self.tokens_emitted += int(batch_size * self.seq_len)
        return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)

    def deterministic_eval_batches(self, batch_size: int, num_batches: int, *, device: str = "cpu") -> List[Tuple[torch.Tensor, torch.Tensor]]:
        batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        arr = self.arrays[0]
        span = arr.size - self.seq_len - 1
        stride = max(1, span // max(1, batch_size * num_batches))
        cursor = 0
        for _ in range(num_batches):
            xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
            ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
            for i in range(batch_size):
                pos = (cursor * stride) % max(1, span + 1)
                cursor += 1
                chunk = arr[pos : pos + self.seq_len + 1].astype(np.int64)
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]
            batches.append((torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)))
        return batches


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay, seen = [], [], set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and "norm" not in name.lower() and "emb" not in name.lower():
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), eps=1e-8,
    )


def build_cosine_scheduler(optimizer: torch.optim.Optimizer, *, max_steps: int, warmup_steps: int, learning_rate: float, min_learning_rate: float) -> torch.optim.lr_scheduler.LambdaLR:
    min_ratio = min_learning_rate / max(1e-12, learning_rate)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if max_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, max_steps - warmup_steps))))
        return min_ratio + (1.0 - min_ratio) * (0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


@torch.no_grad()
def evaluate_loss_on_batches(model: nn.Module, batches: List[Tuple[torch.Tensor, torch.Tensor]], *, isolate_documents: bool = True, autocast_dtype: Optional[torch.dtype] = None) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    for x, y in batches:
        if autocast_dtype is not None:
            with torch.autocast(device_type=x.device.type, dtype=autocast_dtype):
                out = model(x, targets=y, isolate_documents=isolate_documents, shift_targets=False)
        else:
            out = model(x, targets=y, isolate_documents=isolate_documents, shift_targets=False)
        if out.loss is None or not torch.isfinite(out.loss):
            raise FloatingPointError("Non-finite validation loss encountered.")
        losses.append(float(out.loss.item()))
    mean_loss = sum(losses) / max(1, len(losses))
    model.train()
    return {"loss": round(mean_loss, 6), "perplexity": round(math.exp(min(20.0, mean_loss)), 4), "batches": len(losses)}


def run_training(cfg: Phase82TrainConfig, model_config: Union[BrainstineConfig, BrainstineLMv2Config], *, interrupt_at_step: Optional[int] = None) -> Dict[str, Any]:
    if cfg.run_mode not in ("fresh", "resume"):
        raise ValueError(f"run_mode must be 'fresh' or 'resume', got {cfg.run_mode!r}")
    if cfg.run_mode == "fresh" and cfg.resume_checkpoint:
        raise ValueError("MODE_CONFLICT: run_mode='fresh' must NEVER specify resume_checkpoint.")
    if cfg.run_mode == "resume" and not cfg.resume_checkpoint:
        raise ValueError("RESUME_CHECKPOINT_REQUIRED: run_mode='resume' requires resume_checkpoint path.")

    dev, prec = resolve_device_and_precision(cfg.device, cfg.mixed_precision)
    autocast_dtype: Optional[torch.dtype] = torch.bfloat16 if prec == "bf16" else (torch.float16 if prec == "fp16" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16" and dev.startswith("cuda")))

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if get_disk_free_gib(".") < 0.25:
        raise RuntimeError("DISK_SPACE_LOW")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{cfg.checkpoint_prefix}_metrics.jsonl"

    train_ds = ShardStreamDataset(cfg.train_manifest, seq_len=cfg.seq_len, seed=cfg.seed)
    val_ds = ShardStreamDataset(cfg.val_manifest, seq_len=cfg.seq_len, seed=cfg.seed + 1)
    test_ds = ShardStreamDataset(cfg.test_manifest, seq_len=cfg.seq_len, seed=cfg.seed + 2) if cfg.test_manifest and Path(cfg.test_manifest).is_file() else None
    val_batches = val_ds.deterministic_eval_batches(cfg.batch_size, cfg.eval_batches, device=dev)
    test_batches = test_ds.deterministic_eval_batches(cfg.batch_size, cfg.eval_batches, device=dev) if test_ds is not None else []

    start_step = tokens_seen = 0
    best_val_loss: Optional[float] = None
    continuation_type = "fresh_from_scratch"
    resumed_from_sha: Optional[str] = None

    if cfg.run_mode == "fresh":
        model = build_model(cfg.model_family, model_config, device=dev)
        optimizer = build_optimizer(model, cfg.learning_rate, cfg.weight_decay)
        scheduler = build_cosine_scheduler(optimizer, max_steps=cfg.max_steps, warmup_steps=cfg.warmup_steps, learning_rate=cfg.learning_rate, min_learning_rate=cfg.min_learning_rate)
    else:
        assert cfg.resume_checkpoint is not None
        model, ckpt_meta = load_full_checkpoint(
            cfg.resume_checkpoint, expected_family=cfg.model_family, expected_config=model_config,
            expected_tokenizer_sha256=cfg.tokenizer_sha256 or None, device=dev, restore_rng=False,
        )
        optimizer = build_optimizer(model, cfg.learning_rate, cfg.weight_decay)
        scheduler = build_cosine_scheduler(optimizer, max_steps=cfg.max_steps, warmup_steps=cfg.warmup_steps, learning_rate=cfg.learning_rate, min_learning_rate=cfg.min_learning_rate)
        _, ckpt_meta = load_full_checkpoint(
            cfg.resume_checkpoint, expected_family=cfg.model_family, expected_config=model_config,
            expected_tokenizer_sha256=cfg.tokenizer_sha256 or None, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, restore_rng=True, device=dev, require_optimizer_state=cfg.require_optimizer_on_resume,
        )
        ds_state = ckpt_meta.get("dataset_state")
        ds_restored = False
        if ds_state is not None:
            train_ds.set_state(ds_state, verify_manifest=True)
            ds_restored = True
        start_step = int(ckpt_meta["global_step"])
        tokens_seen = int(ckpt_meta["tokens_seen"])
        best_val_loss = ckpt_meta.get("best_val_loss")
        continuation_type = (
            "exact_continuation"
            if (ckpt_meta.get("optimizer_restored") and ckpt_meta.get("scheduler_restored") and ckpt_meta.get("rng_restored") and ds_restored)
            else "partial_continuation_missing_stream_or_rng_state"
        )
        resumed_from_sha = str(ckpt_meta["sha256"])

    init_weights = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    param_count = count_unique_parameters(model, trainable_only=True)
    init_val = evaluate_loss_on_batches(model, val_batches, isolate_documents=cfg.isolate_documents, autocast_dtype=autocast_dtype)
    if best_val_loss is None:
        best_val_loss = init_val["loss"]

    if cfg.run_mode == "fresh":
        save_full_checkpoint(
            out_dir / f"{cfg.checkpoint_prefix}_step_000000_init.pt",
            family=cfg.model_family, model=model, optimizer=None, scheduler=None, scaler=None,
            global_step=0, tokens_seen=0, best_val_loss=init_val["loss"],
            tokenizer_version=cfg.tokenizer_version, tokenizer_sha256=cfg.tokenizer_sha256,
            dataset_manifest_sha256=train_ds.manifest_sha256, training_config=cfg.to_dict(),
            run_mode="fresh", is_authentic_phase7_continuation=False, metrics={"val_loss": init_val["loss"]},
            dataset_state=train_ds.get_state(),
        )

    t0 = time.perf_counter()
    step_losses: List[float] = []
    val_history: List[Dict[str, Any]] = [{"step": start_step, **init_val}]
    grad_norms: List[float] = []
    warnings: List[str] = []
    tokens_this_run = 0
    current_step = start_step
    interrupted = False
    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    model.train()
    with log_path.open("a", encoding="utf-8") as log_f:
        for step in range(start_step + 1, cfg.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(cfg.grad_accum_steps):
                x, y = train_ds.sample_batch(cfg.batch_size, device=dev)
                if autocast_dtype is not None:
                    with torch.autocast(device_type=x.device.type, dtype=autocast_dtype):
                        raw_loss = model(x, targets=y, isolate_documents=cfg.isolate_documents, shift_targets=False).loss
                else:
                    raw_loss = model(x, targets=y, isolate_documents=cfg.isolate_documents, shift_targets=False).loss
                assert raw_loss is not None
                if not torch.isfinite(raw_loss):
                    raise FloatingPointError(f"Non-finite train loss at step {step}: {raw_loss.item()}")
                scaled_loss = raw_loss / float(cfg.grad_accum_steps)
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accum_loss += float(raw_loss.item()) / float(cfg.grad_accum_steps)
                tokens_this_run += int(x.numel())
                tokens_seen += int(x.numel())

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
            if not math.isfinite(gnorm):
                raise FloatingPointError(f"Non-finite gradient norm at step {step}: {gnorm}")
            grad_norms.append(gnorm)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            current_step = step
            step_losses.append(accum_loss)

            if len(step_losses) >= 5 and accum_loss > init_val["loss"] * cfg.divergence_loss_factor:
                warnings.append(f"DIVERGENCE_WARNING step={step} loss={accum_loss:.4f}")

            rec: Dict[str, Any] = {
                "ts_utc": datetime.now(timezone.utc).isoformat(), "step": step,
                "train_loss": round(accum_loss, 6), "grad_norm": round(gnorm, 5),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 8), "tokens_seen": tokens_seen,
            }
            if cfg.eval_interval > 0 and (step % cfg.eval_interval == 0 or step == cfg.max_steps):
                val_m = evaluate_loss_on_batches(model, val_batches, isolate_documents=cfg.isolate_documents, autocast_dtype=autocast_dtype)
                val_history.append({"step": step, **val_m})
                rec["val_loss"] = val_m["loss"]
                rec["val_ppl"] = val_m["perplexity"]
                if val_m["loss"] < (best_val_loss if best_val_loss is not None else float("inf")):
                    best_val_loss = val_m["loss"]
                    save_full_checkpoint(
                        out_dir / f"{cfg.checkpoint_prefix}_best_val.pt",
                        family=cfg.model_family, model=model, optimizer=optimizer, scheduler=scheduler,
                        scaler=scaler if scaler.is_enabled() else None, global_step=step, tokens_seen=tokens_seen,
                        best_val_loss=best_val_loss, tokenizer_version=cfg.tokenizer_version,
                        tokenizer_sha256=cfg.tokenizer_sha256, dataset_manifest_sha256=train_ds.manifest_sha256,
                        training_config=cfg.to_dict(), run_mode=cfg.run_mode,
                        is_authentic_phase7_continuation=False, metrics={"val_loss": val_m["loss"], "train_loss": accum_loss},
                        dataset_state=train_ds.get_state(),
                    )
            if cfg.checkpoint_interval > 0 and (step % cfg.checkpoint_interval == 0 or step == cfg.max_steps):
                cm = save_full_checkpoint(
                    out_dir / f"{cfg.checkpoint_prefix}_step_{step:06d}.pt",
                    family=cfg.model_family, model=model, optimizer=optimizer, scheduler=scheduler,
                    scaler=scaler if scaler.is_enabled() else None, global_step=step, tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss, tokenizer_version=cfg.tokenizer_version,
                    tokenizer_sha256=cfg.tokenizer_sha256, dataset_manifest_sha256=train_ds.manifest_sha256,
                    training_config=cfg.to_dict(), run_mode=cfg.run_mode,
                    is_authentic_phase7_continuation=False, metrics={"train_loss": accum_loss},
                    dataset_state=train_ds.get_state(),
                )
                rotate_step_checkpoints(out_dir, prefix=cfg.checkpoint_prefix, keep_last=cfg.keep_last_checkpoints)
                rec["checkpoint_saved"] = cm["path"]
            if cfg.log_interval > 0 and (step % cfg.log_interval == 0 or step == cfg.max_steps or step == start_step + 1):
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            if interrupt_at_step is not None and step >= interrupt_at_step:
                interrupted = True
                break

    elapsed_s = max(1e-6, time.perf_counter() - t0)
    latest_meta = save_full_checkpoint(
        out_dir / f"{cfg.checkpoint_prefix}_latest.pt",
        family=cfg.model_family, model=model, optimizer=optimizer, scheduler=scheduler,
        scaler=scaler if scaler.is_enabled() else None, global_step=current_step, tokens_seen=tokens_seen,
        best_val_loss=best_val_loss, tokenizer_version=cfg.tokenizer_version,
        tokenizer_sha256=cfg.tokenizer_sha256, dataset_manifest_sha256=train_ds.manifest_sha256,
        training_config=cfg.to_dict(), run_mode=cfg.run_mode,
        is_authentic_phase7_continuation=False, metrics={"last_train_loss": step_losses[-1] if step_losses else None},
        dataset_state=train_ds.get_state(),
    )

    updated = total_t = 0
    l2_sq = 0.0
    all_finite = True
    for k, v in model.state_dict().items():
        if not v.is_floating_point():
            continue
        total_t += 1
        if not bool(torch.isfinite(v).all().item()):
            all_finite = False
        l2 = float((v.detach().cpu().float() - init_weights[k].float()).pow(2).sum().item())
        l2_sq += l2
        if l2 > 0.0:
            updated += 1

    test_eval = evaluate_loss_on_batches(model, test_batches, isolate_documents=cfg.isolate_documents, autocast_dtype=autocast_dtype) if test_batches else None
    return {
        "model_family": cfg.model_family, "run_mode": cfg.run_mode, "continuation_type": continuation_type,
        "is_authentic_phase7_continuation": False, "resumed_from_sha256": resumed_from_sha,
        "device": dev, "mixed_precision": prec, "num_parameters": param_count,
        "start_step": start_step, "end_step": current_step, "steps_executed": current_step - start_step,
        "interrupted": interrupted, "tokens_this_run": tokens_this_run, "total_tokens_seen": tokens_seen,
        "elapsed_seconds": round(elapsed_s, 3), "tokens_per_second": round(tokens_this_run / elapsed_s, 2),
        "train_loss_first": round(step_losses[0], 6) if step_losses else None,
        "train_loss_last": round(step_losses[-1], 6) if step_losses else None,
        "train_loss_last_10_mean": round(sum(step_losses[-10:]) / len(step_losses[-10:]), 6) if step_losses else None,
        "init_val": init_val, "best_val_loss": round(best_val_loss, 6) if best_val_loss is not None else None,
        "final_val": val_history[-1], "val_history": val_history, "held_out_test": test_eval,
        "updated_floating_tensors": updated, "total_floating_tensors": total_t,
        "global_weight_l2_delta": round(math.sqrt(l2_sq), 6), "all_weights_finite": all_finite,
        "grad_norm_mean": round(sum(grad_norms) / max(1, len(grad_norms)), 5),
        "grad_norm_max": round(max(grad_norms), 5) if grad_norms else None,
        "peak_rss_mib": get_peak_rss_mib(),
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / float(1024 ** 2), 2) if dev.startswith("cuda") else None,
        "disk_free_gib": get_disk_free_gib("."), "train_manifest_sha256": train_ds.manifest_sha256,
        "latest_checkpoint": latest_meta, "metrics_log_path": str(log_path), "warnings": warnings,
    }
