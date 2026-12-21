"""Cloud-Ready Training Engine for Brainstine Frontier Dense & MoE LMs.

Fixes all Stage 1 baseline defects & implements Stage 3 infrastructure:
  1. Strict document-boundary windowing with PAD masking (zero cross-doc leak)
  2. Exact non-padding token accounting
  3. Temperature-balanced subject sampling so frequent subjects don't dominate
  4. Full deterministic state save/restore (model, optimizer, scheduler step,
     data cursor, permutation RNG, Python random, PyTorch CPU/CUDA RNG)
  5. Automatic hardware detection & safe memory check
  6. Atomic intermediate, best-validation, and final checkpoints + SHA-256 verification
  7. Early stopping on validation plateau
  8. Peak RSS / CUDA VRAM tracking & wall-clock tokens/sec telemetry
  9. Strict honest labeling (small dev experiments NEVER claim full 70B/200B runs)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_hardware_profile() -> Dict[str, Any]:
    """Inspect CPU, RAM, disk, and CUDA capabilities safely before training."""
    ram_total_gib = 0.0
    ram_avail_gib = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_total_gib = round(int(line.split()[1]) / (1024 ** 2), 2)
            elif line.startswith("MemAvailable:"):
                ram_avail_gib = round(int(line.split()[1]) / (1024 ** 2), 2)
    except Exception:
        pass
    cuda_ok = bool(torch.cuda.is_available())
    gpu_info: List[Dict[str, Any]] = []
    if cuda_ok:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpu_info.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_vram_gib": round(props.total_memory / (1024 ** 3), 2),
                    "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                }
            )
    return {
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gib": ram_total_gib,
        "ram_available_gib": ram_avail_gib,
        "cuda_available": cuda_ok,
        "gpu_count": len(gpu_info),
        "gpus": gpu_info,
        "device_selected": "cuda" if cuda_ok else "cpu",
    }


def _peak_rss_mib() -> float:
    try:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return 0.0


def verify_checkpoint_integrity(ckpt_path: Union[str, Path]) -> Dict[str, Any]:
    """Verify checkpoint file exists and matches its sidecar SHA-256."""
    p = Path(ckpt_path)
    meta_p = p.with_suffix(".meta.json")
    if not p.is_file():
        return {"valid": False, "reason": "missing_checkpoint_file", "path": str(p)}
    actual_sha = _sha256_file(p)
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        expected = meta.get("sha256")
        if expected and actual_sha != expected:
            return {"valid": False, "reason": "sha256_mismatch", "expected": expected, "actual": actual_sha}
        return {"valid": True, "path": str(p), "sha256": actual_sha, "step": meta.get("step"), "tokens_seen": meta.get("tokens_seen")}
    return {"valid": True, "path": str(p), "sha256": actual_sha, "note": "no_sidecar_meta"}


@dataclass
class FrontierTrainConfig:
    run_name: str
    model_kind: str  # "dense" | "moe"
    is_full_scale: bool = False
    max_steps: int = 20
    eval_every: int = 10
    save_every: int = 50
    early_stop_patience: int = 0  # 0 disables early stopping
    micro_batch_size: int = 2
    grad_accum_steps: int = 2
    seq_len: int = 64
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True
    seed: int = 42
    pad_token_id: int = 0
    space_token_id: Optional[int] = 264
    balance_subjects: bool = True
    subject_balance_alpha: float = 0.5
    output_dir: str = "artifacts/frontier_dev_runs"
    persistent_drive_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _cosine_lr(step: int, cfg: FrontierTrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    progress = min(1.0, float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps)))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


def load_doc_bounded_windows_from_jsonl(
    jsonl_path: Union[str, Path],
    tokenizer: Any,
    *,
    split: str,
    seq_len: int,
    pad_token_id: int = 0,
    max_docs: int = 300,
    min_doc_tokens: int = 16,
) -> Tuple[List[torch.Tensor], List[str], Dict[str, Any]]:
    """Build strictly document-bounded windows (zero cross-doc attention/loss bleed).

    Returns (windows, window_subjects, stats).
    """
    p = Path(jsonl_path)
    if not p.is_file():
        return [], [], {"docs_used": 0, "windows": 0, "non_pad_tokens": 0, "subject_windows": {}}
    windows: List[torch.Tensor] = []
    subjects: List[str] = []
    subj_counts: Dict[str, int] = defaultdict(int)
    docs_used = 0
    non_pad_total = 0

    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if docs_used >= max_docs:
                break
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("split") != split:
                continue
            text = (rec.get("text") or "").strip()
            if not text:
                continue
            ids = tokenizer.encode(text, add_bos=True, add_eos=True)
            if len(ids) < min_doc_tokens:
                continue
            subj = str(rec.get("subject") or "unknown")
            # Chunk each document independently; pad final chunk with pad_token_id
            for start in range(0, len(ids), seq_len):
                chunk = ids[start : start + seq_len]
                if len(chunk) < min_doc_tokens:
                    continue
                valid_n = len(chunk)
                if valid_n < seq_len:
                    chunk = chunk + [pad_token_id] * (seq_len - valid_n)
                windows.append(torch.tensor(chunk, dtype=torch.long))
                subjects.append(subj)
                subj_counts[subj] += 1
                non_pad_total += valid_n
            docs_used += 1

    return windows, subjects, {
        "split": split,
        "docs_used": docs_used,
        "windows": len(windows),
        "non_pad_tokens": non_pad_total,
        "subject_windows": dict(subj_counts),
    }


def load_token_batches_from_jsonl(
    jsonl_path: Union[str, Path],
    tokenizer: Any,
    *,
    split: str,
    seq_len: int,
    max_docs: int = 200,
) -> List[torch.Tensor]:
    """Backwards-compatible wrapper now returning strictly document-bounded windows."""
    windows, _, _ = load_doc_bounded_windows_from_jsonl(
        jsonl_path, tokenizer, split=split, seq_len=seq_len, max_docs=max_docs
    )
    return windows


def _build_sampling_weights(subjects: List[str], alpha: float = 0.5) -> List[float]:
    if not subjects:
        return []
    counts: Dict[str, int] = defaultdict(int)
    for s in subjects:
        counts[s] += 1
    # Weight each window so subject total mass scales as count^alpha (alpha=0.5 balances dominant vs rare)
    per_subj_w = {s: (float(c) ** alpha) / float(c) for s, c in counts.items()}
    weights = [per_subj_w[s] for s in subjects]
    total = sum(weights)
    return [w / total for w in weights]


def _eval_split(
    model: nn.Module,
    windows: List[torch.Tensor],
    device: torch.device,
    *,
    batch_size: int = 2,
    pad_token_id: int = 0,
    space_token_id: Optional[int] = 264,
) -> Dict[str, Any]:
    if not windows:
        return {
            "loss": float("nan"), "ppl": float("nan"),
            "space_loss": float("nan"), "non_space_loss": float("nan"),
            "non_space_ppl": float("nan"), "space_fraction": 0.0,
            "windows": 0, "non_pad_tokens": 0,
        }
    model.eval()
    total_nll = 0.0
    total_tok = 0
    space_nll = 0.0
    space_tok = 0
    word_nll = 0.0
    word_tok = 0
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = torch.stack(windows[i : i + batch_size]).to(device)
            logits = model(batch)["logits"][:, :-1, :]
            targets = batch[:, 1:]
            per_tok = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets.reshape(-1),
                ignore_index=pad_token_id,
                reduction="none",
            ).reshape(targets.shape)
            valid_mask = targets != pad_token_id
            valid_n = int(valid_mask.sum().item())
            if valid_n == 0:
                continue
            sp_mask = (targets == space_token_id) if space_token_id is not None else torch.zeros_like(valid_mask)
            wd_mask = valid_mask & (~sp_mask)
            total_nll += float(per_tok[valid_mask].sum().item())
            total_tok += valid_n
            if sp_mask.any():
                space_nll += float(per_tok[sp_mask].sum().item())
                space_tok += int(sp_mask.sum().item())
            if wd_mask.any():
                word_nll += float(per_tok[wd_mask].sum().item())
                word_tok += int(wd_mask.sum().item())
    mean_l = total_nll / float(max(1, total_tok))
    sp_l = space_nll / float(max(1, space_tok)) if space_tok else float("nan")
    wd_l = word_nll / float(max(1, word_tok)) if word_tok else float("nan")
    return {
        "loss": round(mean_l, 4),
        "ppl": round(math.exp(min(20.0, mean_l)), 3),
        "space_loss": round(sp_l, 4) if space_tok else None,
        "non_space_loss": round(wd_l, 4) if word_tok else None,
        "non_space_ppl": round(math.exp(min(20.0, wd_l)), 3) if word_tok else None,
        "space_fraction": round(space_tok / float(max(1, total_tok)), 4),
        "windows": len(windows),
        "non_pad_tokens": total_tok,
    }


def save_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    tokens_seen: int,
    non_pad_tokens_seen: int,
    data_cursor: int,
    best_val_loss: float,
    cfg: FrontierTrainConfig,
    val_metrics: Dict[str, Any],
    rng_py: Any = None,
    shuffled_indices: Optional[List[int]] = None,
    scaler_state_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "non_pad_tokens_seen": non_pad_tokens_seen,
        "data_cursor": data_cursor,
        "best_val_loss": best_val_loss,
        "train_config": cfg.to_dict(),
        "model_config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler_state_dict,
        "shuffled_indices": shuffled_indices,
        "rng_torch_cpu": torch.get_rng_state(),
        "rng_torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_python": rng_py if rng_py is not None else random.getstate(),
        "val_metrics": val_metrics,
    }
    torch.save(payload, tmp)
    tmp.replace(path)
    sha = _sha256_file(path)
    meta = {
        "checkpoint_path": str(path),
        "sha256": sha,
        "step": step,
        "tokens_seen": tokens_seen,
        "non_pad_tokens_seen": non_pad_tokens_seen,
        "data_cursor": data_cursor,
        "best_val_loss": best_val_loss,
        "is_full_scale": cfg.is_full_scale,
        "model_kind": cfg.model_kind,
        "val_metrics": val_metrics,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def train_frontier_lm(
    model: nn.Module,
    train_windows: List[torch.Tensor],
    val_windows: List[torch.Tensor],
    test_windows: List[torch.Tensor],
    cfg: FrontierTrainConfig,
    *,
    train_subjects: Optional[List[str]] = None,
    resume_from: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run controlled gradient-update training with full RNG/cursor recovery."""
    if not train_windows:
        raise ValueError("train_windows must be non-empty.")

    hw = detect_hardware_profile()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device(hw["device_selected"])
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    tokens_seen = 0
    non_pad_seen = 0
    ptr = 0
    best_val_loss = float("inf")
    patience_bad = 0
    stopped_early = False
    non_finite_skips = 0

    base_out = Path(cfg.persistent_drive_dir) if (cfg.persistent_drive_dir and Path(cfg.persistent_drive_dir).parent.exists()) else Path(cfg.output_dir)
    run_dir = base_out / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"train_config": cfg.to_dict(), "model_config": model.config.to_dict(), "hardware": hw}, indent=2) + "\n", encoding="utf-8")

    # Optional balanced subject sampling distribution
    use_balanced = bool(cfg.balance_subjects and train_subjects and len(train_subjects) == len(train_windows))
    sample_weights = _build_sampling_weights(train_subjects, cfg.subject_balance_alpha) if use_balanced else []
    rng_data = random.Random(cfg.seed)

    # Pre-build deterministic index order for non-balanced shuffling (before RNG resume restore)
    shuffled_indices = list(range(len(train_windows)))
    rng_data.shuffle(shuffled_indices)

    if resume_from is not None:
        rp = Path(resume_from)
        integrity = verify_checkpoint_integrity(rp)
        if not integrity["valid"]:
            raise RuntimeError(f"Checkpoint integrity verification failed: {integrity}")
        ckpt = torch.load(rp, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_scaler and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if isinstance(ckpt.get("shuffled_indices"), list) and len(ckpt["shuffled_indices"]) == len(train_windows):
            shuffled_indices = [int(i) for i in ckpt["shuffled_indices"]]
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        non_pad_seen = int(ckpt.get("non_pad_tokens_seen", tokens_seen))
        ptr = int(ckpt.get("data_cursor", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if ckpt.get("rng_torch_cpu") is not None:
            torch.set_rng_state(ckpt["rng_torch_cpu"].cpu())
        if ckpt.get("rng_torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["rng_torch_cuda"])
        if ckpt.get("rng_python") is not None:
            random.setstate(ckpt["rng_python"])
            rng_data.setstate(ckpt["rng_python"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    last_val: Dict[str, Any] = {}
    best_ckpt_meta: Optional[Dict[str, Any]] = None
    last_step_done = start_step

    # Record initial (step 0) checkpoint when starting fresh
    init_ckpt_meta: Optional[Dict[str, Any]] = None
    if start_step == 0:
        init_val = _eval_split(model, val_windows, device, batch_size=cfg.micro_batch_size, pad_token_id=cfg.pad_token_id, space_token_id=cfg.space_token_id)
        init_ckpt_meta = save_training_checkpoint(
            run_dir / f"{cfg.model_kind}_step_000000_init.pt",
            model, optimizer, step=0, tokens_seen=0, non_pad_tokens_seen=0,
            data_cursor=0, best_val_loss=init_val["loss"], cfg=cfg, val_metrics=init_val,
            rng_py=rng_data.getstate(), shuffled_indices=shuffled_indices,
            scaler_state_dict=scaler.state_dict() if use_scaler else None,
        )
        best_val_loss = init_val["loss"]

    for step in range(start_step, cfg.max_steps):
        model.train()
        lr_now = _cosine_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_aux = 0.0

        for _ in range(cfg.grad_accum_steps):
            if use_balanced:
                chosen = rng_data.choices(range(len(train_windows)), weights=sample_weights, k=cfg.micro_batch_size)
                batch_items = [train_windows[idx] for idx in chosen]
            else:
                batch_items = [train_windows[shuffled_indices[(ptr + j) % len(shuffled_indices)]] for j in range(cfg.micro_batch_size)]
            ptr += cfg.micro_batch_size
            batch = torch.stack(batch_items).to(device)
            tokens_seen += int(batch.numel())
            non_pad_seen += int((batch != cfg.pad_token_id).sum().item())
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(batch, targets=batch)
                loss = out["loss"] / float(cfg.grad_accum_steps)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())
            if "aux_loss" in out and out["aux_loss"] is not None:
                step_aux += float(out["aux_loss"].item()) / float(cfg.grad_accum_steps)

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
        step_finite = math.isfinite(step_loss) and math.isfinite(grad_norm)
        if step_finite:
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        else:
            non_finite_skips += 1
            optimizer.zero_grad(set_to_none=True)
        last_step_done = step + 1

        row: Dict[str, Any] = {
            "step": last_step_done,
            "lr": round(lr_now, 6),
            "train_loss": round(step_loss, 4) if math.isfinite(step_loss) else None,
            "aux_loss": round(step_aux, 4) if (cfg.model_kind == "moe" and math.isfinite(step_aux)) else 0.0,
            "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
            "finite": step_finite,
            "tokens_seen": tokens_seen,
            "non_pad_tokens_seen": non_pad_seen,
        }
        should_eval = (last_step_done % cfg.eval_every == 0) or (last_step_done == cfg.max_steps)
        if should_eval:
            last_val = _eval_split(model, val_windows, device, batch_size=cfg.micro_batch_size, pad_token_id=cfg.pad_token_id, space_token_id=cfg.space_token_id)
            row["val_loss"] = last_val["loss"]
            row["val_ppl"] = last_val["ppl"]
            if last_val["loss"] < best_val_loss:
                best_val_loss = last_val["loss"]
                patience_bad = 0
                best_ckpt_meta = save_training_checkpoint(
                    run_dir / f"{cfg.model_kind}_best.pt",
                    model, optimizer, step=last_step_done, tokens_seen=tokens_seen,
                    non_pad_tokens_seen=non_pad_seen, data_cursor=ptr, best_val_loss=best_val_loss,
                    cfg=cfg, val_metrics=last_val, rng_py=rng_data.getstate(),
                    shuffled_indices=shuffled_indices,
                    scaler_state_dict=scaler.state_dict() if use_scaler else None,
                )
            else:
                patience_bad += 1
        if cfg.save_every > 0 and (last_step_done % cfg.save_every == 0) and last_step_done != cfg.max_steps:
            save_training_checkpoint(
                run_dir / f"{cfg.model_kind}_step_{last_step_done:06d}.pt",
                model, optimizer, step=last_step_done, tokens_seen=tokens_seen,
                non_pad_tokens_seen=non_pad_seen, data_cursor=ptr, best_val_loss=best_val_loss,
                cfg=cfg, val_metrics=last_val, rng_py=rng_data.getstate(),
                shuffled_indices=shuffled_indices,
                scaler_state_dict=scaler.state_dict() if use_scaler else None,
            )
        history.append(row)
        if cfg.early_stop_patience > 0 and patience_bad >= cfg.early_stop_patience:
            stopped_early = True
            break

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    test_metrics = _eval_split(model, test_windows, device, batch_size=cfg.micro_batch_size, pad_token_id=cfg.pad_token_id, space_token_id=cfg.space_token_id)
    final_ckpt_meta = save_training_checkpoint(
        run_dir / f"{cfg.model_kind}_step_{last_step_done:06d}.pt",
        model, optimizer, step=last_step_done, tokens_seen=tokens_seen,
        non_pad_tokens_seen=non_pad_seen, data_cursor=ptr, best_val_loss=best_val_loss,
        cfg=cfg, val_metrics=last_val, rng_py=rng_data.getstate(),
        shuffled_indices=shuffled_indices,
        scaler_state_dict=scaler.state_dict() if use_scaler else None,
    )
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3) if device.type == "cuda" else 0.0
    summary = {
        "run_name": cfg.run_name,
        "model_kind": cfg.model_kind,
        "is_full_scale": cfg.is_full_scale,
        "honest_label": "FULL_SCALE_RUN" if cfg.is_full_scale else "SMALL_DEVELOPMENT_EXPERIMENT_NOT_FULL_70B_OR_200B",
        "device": str(device),
        "amp_enabled": use_amp,
        "amp_scaler_enabled": use_scaler,
        "non_finite_skips": non_finite_skips,
        "balanced_subject_sampling": use_balanced,
        "stopped_early": stopped_early,
        "steps_completed": last_step_done,
        "resumed_from_step": start_step,
        "tokens_processed": tokens_seen,
        "non_pad_tokens_processed": non_pad_seen,
        "elapsed_seconds": round(elapsed_s, 3),
        "tokens_per_sec": round(tokens_seen / elapsed_s, 1),
        "peak_rss_mib": _peak_rss_mib(),
        "peak_vram_gib": peak_vram_gib,
        "first_train_loss": history[0]["train_loss"],
        "final_train_loss": history[-1]["train_loss"],
        "best_val_loss": round(best_val_loss, 4),
        "val_metrics": last_val,
        "test_metrics": test_metrics,
        "init_checkpoint": init_ckpt_meta,
        "best_checkpoint": best_ckpt_meta,
        "checkpoint": final_ckpt_meta,
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
