"""Brainstine Stage 8.2 — Deterministic Resumable Training, Checkpointing & Evaluation Engine.

Features:
  - Deterministic training with full RNG capture (Python, NumPy, PyTorch CPU/CUDA)
  - Full optimizer + LR scheduler + AMP GradScaler + epoch/batch cursor resumption
  - Gradient accumulation, AMP (CUDA fp16/bf16 or CPU safe skip), label smoothing, Mixup
  - Class-balanced WeightedRandomSampler & cosine LR schedule with linear warmup
  - Non-finite loss detection & gradient norm clipping
  - Atomic SHA-256 checkpointing strictly isolated from Stage 7 and Stage 8.1 directories
  - Strict reload & prediction parity verification (`load_state_dict(..., strict=True)`)
  - Comprehensive evaluation: Loss, Top-1 (with Wilson 95% CI), Top-5, Macro-F1,
    per-class precision/recall/F1, confusion matrix, generalisation gap,
    representation separability margin, unseen-speaker accuracy, and SNR noise sweep.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .stage8_1 import (
    DEFAULT_STAGE7_CKPT_DIR,
    DEFAULT_STAGE8_1_OUT_DIR,
    CheckpointCompatibilityError,
    sha256_file,
)
from .stage8_2_models import build_stage8_2_audio_model, build_stage8_2_vision_model


class TrainingInstabilityError(RuntimeError):
    """Raised when loss or gradients become NaN/Inf during training."""


@dataclass
class Stage82TrainConfig:
    run_name: str = "stage8_2_run"
    seed: int = 42
    tier: str = "tiny_cpu"  # "tiny_cpu" | "intermediate"
    modality: str = "vision"  # "vision" | "audio"
    output_dir: str = "artifacts/stage8_2"
    cpu_only: bool = True

    epochs: int = 12
    batch_size: int = 16
    grad_accum_steps: int = 1
    lr: float = 2e-3
    min_lr: float = 2e-5
    warmup_ratio: float = 0.12
    weight_decay: float = 1e-2
    label_smoothing: float = 0.08
    mixup_alpha: float = 0.15
    class_balanced_sampling: bool = True
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    early_stopping_patience: int = 6

    resume_from: Optional[str] = None
    stop_after_steps: Optional[int] = None  # Used to simulate/verify interrupted resumption cleanly
    strict_reload_atol: float = 1e-5

    def resolve_run_dir(self) -> Path:
        run_dir = Path(self.output_dir) / self.run_name
        resolved = run_dir.resolve()
        for protected in (DEFAULT_STAGE7_CKPT_DIR.resolve(), DEFAULT_STAGE8_1_OUT_DIR.resolve()):
            if resolved == protected or protected in resolved.parents:
                raise ValueError(
                    f"Stage 8.2 output directory ({run_dir}) collides with protected directory ({protected})."
                )
        return run_dir

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_runtime_device(cpu_only: bool = False) -> Tuple[torch.device, Dict[str, Any]]:
    if not cpu_only and torch.cuda.is_available():
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        vram_gib = round(float(props.total_memory) / float(1024 ** 3), 2)
        return dev, {
            "device": "cuda",
            "gpu_name": props.name,
            "vram_gib": vram_gib,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        }
    return torch.device("cpu"), {
        "device": "cpu",
        "gpu_name": None,
        "vram_gib": 0.0,
        "bf16_supported": False,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        cpu_rng = state["torch_cpu"]
        if isinstance(cpu_rng, torch.Tensor):
            torch.set_rng_state(cpu_rng.cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup = max(1, min(int(warmup_steps), total))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(total - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _build_train_dataloader(
    dataset: Any,
    *,
    batch_size: int,
    seed: int,
    class_balanced_sampling: bool,
) -> DataLoader:
    if len(dataset) == 0:
        raise ValueError("Cannot build DataLoader on empty Stage 8.2 training dataset.")
    gen = torch.Generator()
    gen.manual_seed(seed)
    if class_balanced_sampling and hasattr(dataset, "records"):
        labels = [int(r.class_id) for r in dataset.records]
        counts = Counter(labels)
        weights = torch.tensor([1.0 / max(1, counts[y]) for y in labels], dtype=torch.double)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(labels), replacement=True, generator=gen)
        return DataLoader(dataset, batch_size=int(batch_size), sampler=sampler, drop_last=False, num_workers=0)
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=True, generator=gen, drop_last=False, num_workers=0)


def _build_eval_dataloader(dataset: Any, *, batch_size: int) -> DataLoader:
    if len(dataset) == 0:
        raise ValueError("Cannot build DataLoader on empty Stage 8.2 eval dataset.")
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=False, drop_last=False, num_workers=0)


def _wilson_ci95(correct: int, total: int) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = float(correct) / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def _forward_model_batch(model: nn.Module, batch: Tuple[Any, ...], device: torch.device) -> Tuple[Dict[str, Any], torch.Tensor]:
    if len(batch) == 2:
        xb, yb = batch
        out = model(xb.to(device))
        return out, yb.to(device)
    if len(batch) == 3:
        xb, mask_b, yb = batch
        out = model(xb.to(device), frame_mask=mask_b.to(device))
        return out, yb.to(device)
    raise ValueError(f"Unexpected Stage 8.2 batch tuple length: {len(batch)}")


# =============================================================================
# Atomic Resumable Checkpointing + Integrity + Reload Verification
# =============================================================================


def save_stage8_2_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    *,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    scaler: Optional[Any],
    progress: Mapping[str, Any],
    modality: str,
    tier: str,
    class_to_idx: Mapping[str, int],
    idx_to_class: Mapping[str, str],
    train_config: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> Dict[str, Any]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")

    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model_cfg = model.config.to_dict() if hasattr(model, "config") and hasattr(model.config, "to_dict") else {}
    payload = {
        "schema_version": "brainstine_stage8_2_ckpt_v1",
        "modality": modality,
        "tier": tier,
        "num_classes": int(getattr(model, "num_classes", len(class_to_idx))),
        "in_dim": int(getattr(model, "in_dim", 128)),
        "model_config": model_cfg,
        "model_state": sd,
        "model_state_dict": sd,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "rng_state": _capture_rng_state(),
        "progress": dict(progress),
        "class_to_idx": dict(class_to_idx),
        "idx_to_class": dict(idx_to_class),
        "train_config": dict(train_config),
        "metrics": dict(metrics),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, tmp)
    tmp.replace(p)
    sha = sha256_file(p)
    meta = {
        "path": str(p),
        "sha256": sha,
        "size_bytes": p.stat().st_size,
        "modality": modality,
        "tier": tier,
        "num_classes": payload["num_classes"],
        "progress": dict(progress),
        "saved_at_utc": payload["saved_at_utc"],
    }
    p.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_stage8_2_checkpoint(
    ckpt_path: Union[str, Path],
    *,
    verify_sha256: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage 8.2 checkpoint missing: {p}")

    actual_sha = sha256_file(p)
    meta_p = p.with_suffix(".meta.json")
    if verify_sha256 and meta_p.is_file():
        expected = json.loads(meta_p.read_text(encoding="utf-8")).get("sha256")
        if expected and expected != actual_sha:
            raise CheckpointCompatibilityError(
                f"SHA-256 checksum mismatch for {p}: expected={expected}, actual={actual_sha}"
            )

    payload = torch.load(p, map_location="cpu", weights_only=False)
    modality = str(payload["modality"])
    tier = str(payload["tier"])
    num_classes = int(payload["num_classes"])
    mcfg = payload.get("model_config") or {}

    if modality == "vision":
        model = build_stage8_2_vision_model(
            num_classes,
            tier=tier,
            image_size=int(mcfg.get("image_size", 96)),
            dropout=float(mcfg.get("dropout", 0.15)),
            gradient_checkpointing=bool(mcfg.get("gradient_checkpointing", False)),
        )
    elif modality == "audio":
        model = build_stage8_2_audio_model(
            num_classes,
            tier=tier,
            n_mels=int(mcfg.get("n_mels", 64)),
            use_deltas=bool(mcfg.get("use_deltas", True)),
            dropout=float(mcfg.get("dropout", 0.15)),
            gradient_checkpointing=bool(mcfg.get("gradient_checkpointing", False)),
        )
    else:
        raise ValueError(f"Unknown Stage 8.2 modality in checkpoint {p}: {modality!r}")

    sd = payload.get("model_state") or payload.get("model_state_dict")
    if not isinstance(sd, Mapping):
        raise CheckpointCompatibilityError(f"Checkpoint {p} lacks model_state dictionary.")
    model.load_state_dict(sd, strict=True)
    return model, payload


def verify_stage8_2_reload_parity(
    ckpt_path: Union[str, Path],
    original_model: nn.Module,
    probe_batch: Tuple[Any, ...],
    *,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    fresh_model, payload = load_stage8_2_checkpoint(ckpt_path, verify_sha256=True)
    orig_sd = original_model.state_dict()
    reloaded_sd = fresh_model.state_dict()
    mismatches = [k for k in orig_sd if not torch.equal(orig_sd[k].detach().cpu(), reloaded_sd[k].detach().cpu())]
    if mismatches:
        raise CheckpointCompatibilityError(f"Reloaded Stage 8.2 weights mismatch on keys: {mismatches[:5]}")

    original_model.eval()
    fresh_model.eval()
    orig_dev = next(original_model.parameters()).device
    with torch.no_grad():
        cpu_batch = tuple(x.detach().cpu() if isinstance(x, torch.Tensor) else x for x in probe_batch)
        orig_out, _ = _forward_model_batch(original_model, cpu_batch, orig_dev)
        new_out, _ = _forward_model_batch(fresh_model, cpu_batch, torch.device("cpu"))
        orig_logits = orig_out["logits"].detach().cpu().float()
        new_logits = new_out["logits"].detach().cpu().float()

    max_diff = float((orig_logits - new_logits).abs().max().item())
    logits_close = bool(torch.allclose(orig_logits, new_logits, atol=atol, rtol=atol))
    preds_equal = bool((orig_logits.argmax(dim=-1) == new_logits.argmax(dim=-1)).all().item())
    if not (logits_close and preds_equal):
        raise RuntimeError(
            f"Stage 8.2 reload prediction mismatch on {ckpt_path}: max_diff={max_diff}, "
            f"logits_close={logits_close}, preds_equal={preds_equal}"
        )

    return {
        "checkpoint_path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "strict_reload_passed": True,
        "weights_exact_match": True,
        "max_abs_logit_diff": max_diff,
        "predictions_identical": preds_equal,
        "has_optimizer_state": payload.get("optimizer_state") is not None,
        "has_scheduler_state": payload.get("scheduler_state") is not None,
        "has_rng_state": payload.get("rng_state") is not None,
    }


# =============================================================================
# Rich Evaluation Engine
# =============================================================================


def evaluate_classification_metrics(
    model: nn.Module,
    dataset: Any,
    *,
    idx_to_class: Mapping[str, str],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate loss, Top-1 (with 95% CI), Top-5, Macro-F1, per-class metrics, confusion, separability, and speaker breakdown."""
    loader = _build_eval_dataloader(dataset, batch_size=batch_size)
    num_classes = len(idx_to_class)
    model.eval()

    total_loss = 0.0
    total = 0
    correct_top1 = 0
    correct_top5 = 0
    k_top = min(5, num_classes)

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_embs: List[torch.Tensor] = []
    probe_batch: Optional[Tuple[Any, ...]] = None

    with torch.no_grad():
        for batch in loader:
            if probe_batch is None:
                probe_batch = tuple(x.detach().cpu() if isinstance(x, torch.Tensor) else x for x in batch)
            out, yb = _forward_model_batch(model, batch, device)
            logits = out["logits"].float()
            loss = F.cross_entropy(logits, yb, reduction="sum")
            total_loss += float(loss.item())
            bsz = int(yb.numel())
            total += bsz

            preds = logits.argmax(dim=-1)
            correct_top1 += int((preds == yb).sum().item())
            _, topk_idx = torch.topk(logits, k=k_top, dim=-1)
            correct_top5 += int((topk_idx == yb.unsqueeze(1)).any(dim=1).sum().item())

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(yb.cpu().tolist())
            all_embs.append(out["pooled_normalized"].detach().cpu())

    if total == 0:
        raise ValueError("Evaluation dataset yielded 0 samples.")

    # Confusion matrix (rows=true, cols=pred)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_i, p_i in zip(all_targets, all_preds):
        cm[t_i, p_i] += 1

    per_class: List[Dict[str, Any]] = []
    f1_sum = 0.0
    recall_sum = 0.0
    active_classes = 0

    for cid in range(num_classes):
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        support = int(cm[cid, :].sum())
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1_sum += f1
            recall_sum += rec
            active_classes += 1
        per_class.append(
            {
                "class_id": cid,
                "class_name": idx_to_class.get(str(cid), str(cid)),
                "support": support,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
            }
        )

    macro_f1 = f1_sum / float(max(1, active_classes))
    balanced_acc = recall_sum / float(max(1, active_classes))
    ci_lo, ci_hi = _wilson_ci95(correct_top1, total)

    # Representation cosine separability: intra-class mean similarity vs inter-class centroid similarity
    embs = torch.cat(all_embs, dim=0)  # (N, D), already L2-normalized
    targets_t = torch.tensor(all_targets, dtype=torch.long)
    centroids: List[torch.Tensor] = []
    intra_sims: List[float] = []
    for cid in range(num_classes):
        mask = targets_t == cid
        if int(mask.sum().item()) > 0:
            cls_embs = embs[mask]
            c = F.normalize(cls_embs.mean(dim=0), dim=-1)
            centroids.append(c)
            intra_sims.append(float((cls_embs @ c).mean().item()))
    intra_mean = sum(intra_sims) / float(max(1, len(intra_sims)))
    if len(centroids) >= 2:
        c_mat = torch.stack(centroids, dim=0)
        c_sim = c_mat @ c_mat.t()
        off_diag = c_sim[~torch.eye(len(centroids), dtype=torch.bool)]
        inter_mean = float(off_diag.mean().item())
    else:
        inter_mean = 0.0

    # Per-speaker breakdown if AudioRecords
    speaker_breakdown: Dict[str, Dict[str, Any]] = {}
    if hasattr(dataset, "records") and dataset.records and hasattr(dataset.records[0], "speaker_id"):
        by_spk: Dict[str, List[int]] = defaultdict(list)
        for i, rec in enumerate(dataset.records):
            by_spk[rec.speaker_id].append(i)
        for spk in sorted(by_spk):
            idxs = by_spk[spk]
            spk_corr = sum(1 for i in idxs if all_preds[i] == all_targets[i])
            speaker_breakdown[spk] = {
                "samples": len(idxs),
                "correct": spk_corr,
                "accuracy": round(spk_corr / float(len(idxs)), 6),
            }

    # Extract top off-diagonal confusions for diagnostic transparency
    confusions: List[Dict[str, Any]] = []
    for r in range(num_classes):
        for c in range(num_classes):
            if r != c and cm[r, c] > 0:
                confusions.append(
                    {
                        "true_class": idx_to_class.get(str(r), str(r)),
                        "pred_class": idx_to_class.get(str(c), str(c)),
                        "count": int(cm[r, c]),
                    }
                )
    confusions.sort(key=lambda d: -d["count"])

    sorted_cls = sorted(per_class, key=lambda d: (-d["f1"], -d["support"]))

    return {
        "loss": round(total_loss / float(total), 6),
        "top1_accuracy": round(correct_top1 / float(total), 6),
        "top1_correct": correct_top1,
        "top5_accuracy": round(correct_top5 / float(total), 6),
        "top5_correct": correct_top5,
        "macro_f1": round(macro_f1, 6),
        "balanced_accuracy": round(balanced_acc, 6),
        "samples": total,
        "top1_wilson_95ci": [ci_lo, ci_hi],
        "embedding_intra_cosine": round(intra_mean, 6),
        "embedding_inter_cosine": round(inter_mean, 6),
        "embedding_separability_margin": round(intra_mean - inter_mean, 6),
        "top_performing_classes": sorted_cls[:5],
        "lowest_performing_classes": sorted(per_class, key=lambda d: (d["f1"], d["support"]))[:5],
        "top_confusions": confusions[:10],
        "confusion_matrix": cm.tolist() if num_classes <= 12 else None,
        "speaker_breakdown": speaker_breakdown or None,
        "_probe_batch": probe_batch,
    }


def _strip_private(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


# =============================================================================
# Core Deterministic Resumable Training Loop
# =============================================================================


def train_stage8_2_classifier(
    cfg: Stage82TrainConfig,
    *,
    train_dataset: Any,
    val_dataset: Any,
    test_dataset: Any,
    idx_to_class: Mapping[str, str],
    class_to_idx: Mapping[str, int],
    noisy_test_datasets: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Train, validate, save atomic checkpoints, optionally resume, evaluate, and verify reload parity."""
    t_start = time.perf_counter()
    _seed_everything(cfg.seed)
    device, device_info = resolve_runtime_device(cpu_only=cfg.cpu_only)

    run_dir = cfg.resolve_run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_to_idx)

    # Build model
    if cfg.modality == "vision":
        model: nn.Module = build_stage8_2_vision_model(
            num_classes,
            tier=cfg.tier,
            image_size=getattr(train_dataset, "image_size", None),
            gradient_checkpointing=(device.type == "cuda" and cfg.tier == "intermediate"),
        )
    elif cfg.modality == "audio":
        model = build_stage8_2_audio_model(
            num_classes,
            tier=cfg.tier,
            n_mels=getattr(train_dataset, "n_mels", None),
            use_deltas=getattr(train_dataset, "use_deltas", True),
            gradient_checkpointing=(device.type == "cuda" and cfg.tier == "intermediate"),
        )
    else:
        raise ValueError(f"Unsupported modality: {cfg.modality!r}")

    model = model.to(device)
    train_loader = _build_train_dataloader(
        train_dataset,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        class_balanced_sampling=cfg.class_balanced_sampling,
    )
    batches_per_epoch = len(train_loader)
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / max(1, cfg.grad_accum_steps)))
    total_optim_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(total_optim_steps * cfg.warmup_ratio)))
    min_lr_ratio = max(1e-4, float(cfg.min_lr) / max(1e-9, float(cfg.lr)))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
        betas=(0.9, 0.999),
    )
    scheduler = _build_cosine_warmup_scheduler(
        optimizer,
        total_steps=total_optim_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and device_info.get("bf16_supported")) else torch.float16
    use_scaler = amp_enabled and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if hasattr(torch, "amp") else None

    start_epoch = 1
    resume_batch_idx = 0
    global_step = 0
    best_score = (-1.0, -1.0, float("inf"))  # (val_acc, val_macro_f1, -val_loss)
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    resumed_from_info: Optional[Dict[str, Any]] = None

    if cfg.resume_from is not None:
        res_p = Path(cfg.resume_from)
        payload = torch.load(res_p, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state"], strict=True)
        model = model.to(device)
        if payload.get("optimizer_state") is not None:
            optimizer.load_state_dict(payload["optimizer_state"])
        if payload.get("scheduler_state") is not None:
            scheduler.load_state_dict(payload["scheduler_state"])
        if scaler is not None and payload.get("scaler_state") is not None:
            scaler.load_state_dict(payload["scaler_state"])
        if payload.get("rng_state") is not None:
            _restore_rng_state(payload["rng_state"])
        prog = payload.get("progress") or {}
        start_epoch = int(prog.get("epoch", 1))
        resume_batch_idx = int(prog.get("batch_idx", 0))
        global_step = int(prog.get("global_step", 0))
        best_score = tuple(prog.get("best_score", [-1.0, -1.0, float("inf")]))  # type: ignore[assignment]
        epochs_no_improve = int(prog.get("epochs_no_improve", 0))
        history = list(payload.get("metrics", {}).get("history", []))
        resumed_from_info = {
            "resumed_checkpoint": str(res_p),
            "sha256": sha256_file(res_p),
            "restored_epoch": start_epoch,
            "restored_batch_idx": resume_batch_idx,
            "restored_global_step": global_step,
        }

    # Baseline before training (only if starting fresh)
    baseline_val_raw = evaluate_classification_metrics(
        model, val_dataset, idx_to_class=idx_to_class, device=device, batch_size=max(16, cfg.batch_size)
    )
    baseline_val = _strip_private(baseline_val_raw)

    best_ckpt_path = run_dir / f"stage8_2_{cfg.modality}_best.pt"
    latest_ckpt_path = run_dir / f"stage8_2_{cfg.modality}_latest.pt"
    final_ckpt_path = run_dir / f"stage8_2_{cfg.modality}_final.pt"
    best_ckpt_meta: Optional[Dict[str, Any]] = None
    stopped_early_by_step_budget = False

    grad_accum = max(1, int(cfg.grad_accum_steps))

    for epoch in range(start_epoch, int(cfg.epochs) + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_loss_sum = 0.0
        ep_correct = 0
        ep_total = 0
        optimizer.zero_grad(set_to_none=True)

        # Deterministic per-epoch loader ordering when not mid-epoch resuming
        ep_loader = _build_train_dataloader(
            train_dataset,
            batch_size=cfg.batch_size,
            seed=cfg.seed + epoch * 131,
            class_balanced_sampling=cfg.class_balanced_sampling,
        )

        for b_idx, batch in enumerate(ep_loader):
            if epoch == start_epoch and b_idx < resume_batch_idx:
                continue

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                xb = batch[0].to(device)
                yb = batch[-1].to(device)
                use_mixup = (
                    cfg.modality == "vision"
                    and cfg.mixup_alpha > 0.0
                    and xb.shape[0] >= 2
                )
                if use_mixup:
                    lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                    perm = torch.randperm(xb.shape[0], device=device)
                    mixed_x = lam * xb + (1.0 - lam) * xb[perm]
                    out = model(mixed_x)
                    logits = out["logits"].float()
                    loss_raw = lam * F.cross_entropy(
                        logits, yb, label_smoothing=cfg.label_smoothing
                    ) + (1.0 - lam) * F.cross_entropy(
                        logits, yb[perm], label_smoothing=cfg.label_smoothing
                    )
                else:
                    if len(batch) == 3:
                        out = model(xb, frame_mask=batch[1].to(device))
                    else:
                        out = model(xb)
                    logits = out["logits"].float()
                    loss_raw = F.cross_entropy(logits, yb, label_smoothing=cfg.label_smoothing)

            if not torch.isfinite(loss_raw):
                raise TrainingInstabilityError(
                    f"Non-finite loss ({loss_raw.item()}) observed in {cfg.modality} epoch={epoch}, step={global_step}."
                )

            scaled_loss = loss_raw / float(grad_accum)
            if use_scaler and scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            bsz = int(yb.numel())
            ep_loss_sum += float(loss_raw.item()) * bsz
            ep_correct += int((logits.argmax(dim=-1) == yb).sum().item())
            ep_total += bsz

            is_accum_boundary = ((b_idx + 1) % grad_accum == 0) or ((b_idx + 1) == len(ep_loader))
            if is_accum_boundary:
                if use_scaler and scaler is not None:
                    scaler.unscale_(optimizer)
                if cfg.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip_norm))
                if use_scaler and scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if cfg.stop_after_steps is not None and global_step >= int(cfg.stop_after_steps):
                    next_b = b_idx + 1
                    next_ep = epoch + 1 if next_b >= len(ep_loader) else epoch
                    next_cursor = 0 if next_b >= len(ep_loader) else next_b
                    save_stage8_2_checkpoint(
                        latest_ckpt_path,
                        model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler if use_scaler else None,
                        progress={
                            "epoch": next_ep,
                            "batch_idx": next_cursor,
                            "global_step": global_step,
                            "best_score": list(best_score),
                            "epochs_without_improvement": epochs_no_improve,
                        },
                        modality=cfg.modality,
                        tier=cfg.tier,
                        class_to_idx=class_to_idx,
                        idx_to_class=idx_to_class,
                        train_config=cfg.to_dict(),
                        metrics={"history": history},
                    )
                    stopped_early_by_step_budget = True
                    break

        resume_batch_idx = 0
        if stopped_early_by_step_budget:
            break

        val_raw = evaluate_classification_metrics(
            model, val_dataset, idx_to_class=idx_to_class, device=device, batch_size=max(16, cfg.batch_size)
        )
        val_clean = _strip_private(val_raw)
        tr_acc = float(ep_correct) / float(max(1, ep_total))
        tr_loss = ep_loss_sum / float(max(1, ep_total))

        ep_row = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_loss": round(tr_loss, 6),
            "train_accuracy": round(tr_acc, 6),
            "val_loss": val_clean["loss"],
            "val_top1_accuracy": val_clean["top1_accuracy"],
            "val_top5_accuracy": val_clean["top5_accuracy"],
            "val_macro_f1": val_clean["macro_f1"],
            "elapsed_sec": round(time.perf_counter() - ep_t0, 3),
        }
        history.append(ep_row)

        cand_score = (val_clean["top1_accuracy"], val_clean["macro_f1"], -val_clean["loss"])
        if cand_score > best_score:
            best_score = cand_score
            epochs_no_improve = 0
            best_ckpt_meta = save_stage8_2_checkpoint(
                best_ckpt_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler if use_scaler else None,
                progress={
                    "epoch": epoch,
                    "batch_idx": 0,
                    "global_step": global_step,
                    "best_score": list(best_score),
                    "epochs_without_improvement": 0,
                },
                modality=cfg.modality,
                tier=cfg.tier,
                class_to_idx=class_to_idx,
                idx_to_class=idx_to_class,
                train_config=cfg.to_dict(),
                metrics={"epoch": epoch, "val": val_clean, "history": history},
            )
        else:
            epochs_no_improve += 1

        save_stage8_2_checkpoint(
            latest_ckpt_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_scaler else None,
            progress={
                "epoch": epoch + 1,
                "batch_idx": 0,
                "global_step": global_step,
                "best_score": list(best_score),
                "epochs_without_improvement": epochs_no_improve,
            },
            modality=cfg.modality,
            tier=cfg.tier,
            class_to_idx=class_to_idx,
            idx_to_class=idx_to_class,
            train_config=cfg.to_dict(),
            metrics={"epoch": epoch, "val": val_clean, "history": history},
        )

        if cfg.early_stopping_patience > 0 and epochs_no_improve >= cfg.early_stopping_patience:
            break

    if stopped_early_by_step_budget:
        return {
            "status": "paused_at_step_budget",
            "modality": cfg.modality,
            "tier": cfg.tier,
            "global_step": global_step,
            "latest_checkpoint": str(latest_ckpt_path),
            "sha256": sha256_file(latest_ckpt_path),
        }

    # Evaluate BEST validation checkpoint cleanly for generalisation + held-out test metrics
    eval_model = model
    selected_source = "final"
    if best_ckpt_path.is_file():
        best_model_loaded, _ = load_stage8_2_checkpoint(best_ckpt_path, verify_sha256=True)
        eval_model = best_model_loaded.to(device)
        selected_source = "best_validation_checkpoint"

    final_train_eval = _strip_private(
        evaluate_classification_metrics(
            eval_model, train_dataset, idx_to_class=idx_to_class, device=device, batch_size=max(16, cfg.batch_size)
        )
    )
    best_val_eval_raw = evaluate_classification_metrics(
        eval_model, val_dataset, idx_to_class=idx_to_class, device=device, batch_size=max(16, cfg.batch_size)
    )
    best_val_eval = _strip_private(best_val_eval_raw)

    test_eval_raw = evaluate_classification_metrics(
        eval_model, test_dataset, idx_to_class=idx_to_class, device=device, batch_size=max(16, cfg.batch_size)
    )
    probe_batch = test_eval_raw.pop("_probe_batch")
    test_eval = _strip_private(test_eval_raw)

    noisy_results: Dict[str, Any] = {}
    if noisy_test_datasets:
        for label_key, nds in noisy_test_datasets.items():
            n_eval = evaluate_classification_metrics(
                eval_model, nds, idx_to_class=idx_to_class, device=device, batch_size=max(16, cfg.batch_size)
            )
            noisy_results[label_key] = {
                "loss": n_eval["loss"],
                "top1_accuracy": n_eval["top1_accuracy"],
                "top1_correct": n_eval["top1_correct"],
                "samples": n_eval["samples"],
                "macro_f1": n_eval["macro_f1"],
            }

    final_ckpt_meta = save_stage8_2_checkpoint(
        final_ckpt_path,
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler if use_scaler else None,
        progress={
            "epoch": history[-1]["epoch"] if history else 0,
            "batch_idx": 0,
            "global_step": global_step,
            "best_score": list(best_score),
            "epochs_without_improvement": epochs_no_improve,
        },
        modality=cfg.modality,
        tier=cfg.tier,
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        train_config=cfg.to_dict(),
        metrics={
            "baseline_val": baseline_val,
            "best_val": best_val_eval,
            "test": test_eval,
            "history": history,
        },
    )

    reload_target = best_ckpt_path if best_ckpt_path.is_file() else final_ckpt_path
    reload_parity = verify_stage8_2_reload_parity(
        reload_target,
        eval_model,
        probe_batch,
        atol=cfg.strict_reload_atol,
    )

    gen_gap_val = round(final_train_eval["top1_accuracy"] - best_val_eval["top1_accuracy"], 6)
    gen_gap_test = round(final_train_eval["top1_accuracy"] - test_eval["top1_accuracy"], 6)

    result = {
        "status": "completed",
        "modality": cfg.modality,
        "tier": cfg.tier,
        "architecture_version": eval_model.config.architecture_version,
        "num_parameters": eval_model.count_parameters(),
        "run_dir": str(run_dir),
        "device_info": device_info,
        "seed": cfg.seed,
        "selected_checkpoint_for_test": selected_source,
        "resumed_from": resumed_from_info,
        "total_epochs_ran": len(history),
        "total_optimizer_steps": global_step,
        "wall_time_sec": round(time.perf_counter() - t_start, 3),
        "baseline_val": baseline_val,
        "train_eval_at_selected": final_train_eval,
        "best_val": best_val_eval,
        "test": test_eval,
        "generalisation_gap": {
            "train_minus_val_top1": gen_gap_val,
            "train_minus_test_top1": gen_gap_test,
        },
        "noise_robustness_eval": noisy_results or None,
        "history": history,
        "checkpoints": {
            "best": best_ckpt_meta,
            "final": final_ckpt_meta,
            "latest_path": str(latest_ckpt_path),
            "latest_sha256": sha256_file(latest_ckpt_path),
        },
        "reload_verification": reload_parity,
    }
    (run_dir / f"stage8_2_{cfg.modality}_results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
