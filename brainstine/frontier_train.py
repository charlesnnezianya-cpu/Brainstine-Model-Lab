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


def _forward_model(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> Dict[str, Any]:
    """Unified forward pass supporting FrontierDense/MoE dicts and BrainstineLMv2 ModelOutput."""
    arch = str(getattr(getattr(model, "config", None), "architecture_version", ""))
    if "lm_v2" in arch:
        out = model(input_ids, targets=targets, shift_targets=True) if targets is not None else model(input_ids)
    else:
        kwargs: Dict[str, Any] = {}
        if doc_ids is not None:
            kwargs["doc_ids"] = doc_ids
        if targets is not None and label_smoothing > 0.0:
            kwargs["label_smoothing"] = label_smoothing
        out = model(input_ids, targets=targets, **kwargs) if targets is not None else model(input_ids, **({"doc_ids": doc_ids} if doc_ids is not None else {}))
    if isinstance(out, dict):
        return out
    return {
        "logits": out.logits,
        "loss": getattr(out, "loss", None),
        "aux_loss": getattr(out, "aux_loss", None),
        "z_loss": getattr(out, "z_loss", None),
    }


def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> List[Dict[str, Any]]:
    """Split parameters so biases, 1D norm scales, and LayerNorm/RMSNorm weights get zero decay."""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if param.ndim < 2 or lname.endswith(".bias") or "norm" in lname:
            no_decay.append(param)
        else:
            decay.append(param)
    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


class ModelEMA:
    """Lightweight Exponential Moving Average shadow weights tracker."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.float())


def pack_doc_sequences(
    tokenized_docs: List[List[int]],
    seq_len: int,
    *,
    pad_token_id: int = 0,
    min_doc_tokens: int = 8,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, Any]]:
    """Pack multiple variable-length documents into full `seq_len` tensors with doc_id boundaries.

    Returns `(packed_tokens, packed_doc_ids, stats)` where padding uses `doc_id = -1`.
    Prevents cross-document attention and loss bleed while maximizing real-token utilization.
    """
    packed_toks: List[torch.Tensor] = []
    packed_dids: List[torch.Tensor] = []
    cur_t: List[int] = []
    cur_d: List[int] = []
    next_doc = 0
    real_tokens = 0
    padded_tokens = 0

    def _flush() -> None:
        nonlocal cur_t, cur_d, padded_tokens
        if not cur_t:
            return
        pad_n = seq_len - len(cur_t)
        padded_tokens += pad_n
        packed_toks.append(torch.tensor(cur_t + [pad_token_id] * pad_n, dtype=torch.long))
        packed_dids.append(torch.tensor(cur_d + [-1] * pad_n, dtype=torch.long))
        cur_t = []
        cur_d = []

    for doc in tokenized_docs:
        if len(doc) < min_doc_tokens:
            continue
        pos = 0
        did = next_doc
        next_doc += 1
        while pos < len(doc):
            space = seq_len - len(cur_t)
            if space == 0:
                _flush()
                space = seq_len
            take = min(space, len(doc) - pos)
            if take < min_doc_tokens and len(cur_t) > 0 and (len(doc) - pos) >= min_doc_tokens:
                _flush()
                continue
            cur_t.extend(doc[pos : pos + take])
            cur_d.extend([did] * take)
            real_tokens += take
            pos += take
            if len(cur_t) == seq_len:
                _flush()
    _flush()

    total_slots = max(1, len(packed_toks) * seq_len)
    return packed_toks, packed_dids, {
        "docs_packed": next_doc,
        "packed_windows": len(packed_toks),
        "real_tokens": real_tokens,
        "padded_tokens": padded_tokens,
        "packing_efficiency": round(real_tokens / float(total_slots), 4) if packed_toks else 0.0,
    }


def sort_windows_by_curriculum(
    windows: List[torch.Tensor],
    subjects: Optional[List[str]] = None,
    *,
    pad_token_id: int = 0,
    doc_ids: Optional[List[torch.Tensor]] = None,
) -> Union[
    Tuple[List[torch.Tensor], Optional[List[str]]],
    Tuple[List[torch.Tensor], Optional[List[str]], List[torch.Tensor]],
]:
    """Order windows from shorter/denser foundations to full-length complex sequences."""
    scored = [((w != pad_token_id).sum().item(), i) for i, w in enumerate(windows)]
    scored.sort(key=lambda pair: (pair[0], pair[1]))
    idxs = [i for _, i in scored]
    new_w = [windows[i] for i in idxs]
    new_s = [subjects[i] for i in idxs] if (subjects is not None and len(subjects) == len(windows)) else subjects
    if doc_ids is not None and len(doc_ids) == len(windows):
        return new_w, new_s, [doc_ids[i] for i in idxs]
    return new_w, new_s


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


def load_verified_checkpoint(
    ckpt_path: Union[str, Path],
    model: Optional[nn.Module] = None,
    *,
    expected_vocab_size: Optional[int] = None,
    expected_model_kind: Optional[str] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Verify SHA-256 and metadata compatibility before loading any checkpoint."""
    p = Path(ckpt_path)
    integrity = verify_checkpoint_integrity(p)
    if not integrity.get("valid"):
        raise RuntimeError(f"Checkpoint integrity check failed for {p}: {integrity}")
    payload = torch.load(p, map_location=map_location, weights_only=False)
    tcfg = payload.get("train_config") or {}
    mcfg = payload.get("model_config") or {}
    if expected_model_kind and tcfg.get("model_kind") and tcfg.get("model_kind") != expected_model_kind:
        raise ValueError(f"Model kind mismatch: expected {expected_model_kind!r}, got {tcfg.get('model_kind')!r}")
    if expected_vocab_size is not None and mcfg.get("vocab_size") and int(mcfg["vocab_size"]) < int(expected_vocab_size):
        raise ValueError(
            f"Checkpoint vocab_size={mcfg.get('vocab_size')} smaller than required {expected_vocab_size}"
        )
    if model is not None:
        sd = payload.get("model_state_dict") or payload.get("state_dict")
        if sd is None:
            raise ValueError(f"Checkpoint {p} contains no model weights.")
        model.load_state_dict(sd)
    return {"integrity": integrity, "payload": payload}


def find_max_safe_micro_batch(
    model: nn.Module,
    seq_len: int,
    *,
    candidates: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    device: Optional[torch.device] = None,
    vocab_size: Optional[int] = None,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Probe the largest power-of-two micro-batch size that runs forward+backward cleanly without OOM."""
    dev = device or next(model.parameters()).device
    vsize = int(vocab_size or getattr(getattr(model, "config", None), "vocab_size", 4096))
    was_training = model.training
    model.train()
    amp_ok = bool(use_amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    safe_bs = 1
    tested: List[Dict[str, Any]] = []
    for bs in sorted(set(candidates)):
        try:
            model.zero_grad(set_to_none=True)
            x = torch.randint(1, max(4, vsize), (bs, seq_len), device=dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_ok):
                out = _forward_model(model, x, targets=x)
                loss = out["loss"]
            loss.backward()
            model.zero_grad(set_to_none=True)
            safe_bs = bs
            tested.append({"batch_size": bs, "ok": True})
        except RuntimeError as exc:
            msg = str(exc).lower()
            tested.append({"batch_size": bs, "ok": False, "error": str(exc)[:140]})
            if "out of memory" in msg or "cuda" in msg or "alloc" in msg:
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                break
            raise
    model.train(was_training)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"device": str(dev), "seq_len": seq_len, "max_safe_micro_batch_size": safe_bs, "tested": tested}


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
    initial_seq_len: Optional[int] = None
    seq_len_warmup_steps: int = 0
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 4
    lr_schedule: str = "cosine"  # "cosine" | "wsd"
    weight_decay: float = 0.1
    label_smoothing: float = 0.0
    ema_decay: float = 0.0  # >0 enables EMA shadow weights tracking (e.g., 0.999)
    curriculum_order: bool = False
    grad_clip: float = 1.0
    use_amp: bool = True
    activation_checkpointing: bool = False
    oom_auto_backoff: bool = True
    seed: int = 42
    pad_token_id: int = 0
    space_token_id: Optional[int] = 264
    balance_subjects: bool = True
    subject_balance_alpha: float = 0.5
    output_dir: str = "artifacts/frontier_dev_runs"
    persistent_drive_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _schedule_lr(step: int, cfg: FrontierTrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    if cfg.lr_schedule == "wsd":
        # Warmup -> Stable (first 80% post-warmup) -> Linear-Cosine Decay (final 20%)
        decay_start = max(cfg.warmup_steps, int(0.8 * cfg.max_steps))
        if step < decay_start:
            return cfg.lr
        progress = min(1.0, float(step - decay_start) / float(max(1, cfg.max_steps - decay_start)))
        return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))
    progress = min(1.0, float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps)))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


def _effective_seq_len(step: int, batch_seq_len: int, cfg: FrontierTrainConfig) -> int:
    if cfg.initial_seq_len is None or cfg.seq_len_warmup_steps <= 0 or step >= cfg.seq_len_warmup_steps:
        return batch_seq_len
    start_l = max(8, min(int(cfg.initial_seq_len), batch_seq_len))
    frac = float(step + 1) / float(cfg.seq_len_warmup_steps)
    cur = start_l + int(round((batch_seq_len - start_l) * min(1.0, max(0.0, frac))))
    # Round to multiple of 8 for clean tensor core / RoPE alignment
    return max(8, min(batch_seq_len, ((cur + 7) // 8) * 8))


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
            logits = _forward_model(model, batch)["logits"][:, :-1, :]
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
    ema_state_dict: Optional[Dict[str, Any]] = None,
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
        "ema_state_dict": ema_state_dict,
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
    train_doc_ids: Optional[List[torch.Tensor]] = None,
    resume_from: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run controlled gradient-update training with full RNG/cursor recovery."""
    if not train_windows:
        raise ValueError("train_windows must be non-empty.")
    if train_doc_ids is not None and len(train_doc_ids) != len(train_windows):
        raise ValueError("train_doc_ids length must match train_windows length.")

    hw = detect_hardware_profile()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device(hw["device_selected"])
    model = model.to(device)
    param_groups = build_adamw_param_groups(model, cfg.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr, betas=(0.9, 0.95))
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0.0 else None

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

    if cfg.curriculum_order:
        if train_doc_ids is not None:
            train_windows, train_subjects, train_doc_ids = sort_windows_by_curriculum(
                train_windows, train_subjects, pad_token_id=cfg.pad_token_id, doc_ids=train_doc_ids
            )
        else:
            train_windows, train_subjects = sort_windows_by_curriculum(
                train_windows, train_subjects, pad_token_id=cfg.pad_token_id
            )

    # Optional balanced subject sampling distribution
    use_balanced = bool(cfg.balance_subjects and train_subjects and len(train_subjects) == len(train_windows))
    sample_weights = _build_sampling_weights(train_subjects, cfg.subject_balance_alpha) if use_balanced else []
    rng_data = random.Random(cfg.seed)

    # Pre-build deterministic index order for non-balanced shuffling (before RNG resume restore)
    shuffled_indices = list(range(len(train_windows)))
    if not cfg.curriculum_order:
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
        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(ckpt["ema_state_dict"])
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

    if cfg.activation_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(True)
    elif hasattr(model, "config") and hasattr(model.config, "gradient_checkpointing") and cfg.activation_checkpointing:
        model.config.gradient_checkpointing = True

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    last_val: Dict[str, Any] = {}
    best_ckpt_meta: Optional[Dict[str, Any]] = None
    last_step_done = start_step
    oom_backoff_events = 0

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

    def _backward_microbatch(
        batch_tensor: torch.Tensor,
        scale_div: float,
        batch_doc_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float]:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = _forward_model(
                model,
                batch_tensor,
                targets=batch_tensor,
                doc_ids=batch_doc_ids,
                label_smoothing=cfg.label_smoothing,
            )
            loss = out["loss"] / scale_div
        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        aux_v = float(out["aux_loss"].item()) / scale_div if ("aux_loss" in out and out["aux_loss"] is not None) else 0.0
        return float(loss.item()), aux_v

    for step in range(start_step, cfg.max_steps):
        model.train()
        lr_now = _schedule_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_aux = 0.0
        step_seq_len = cfg.seq_len

        for _ in range(cfg.grad_accum_steps):
            if use_balanced:
                chosen = rng_data.choices(range(len(train_windows)), weights=sample_weights, k=cfg.micro_batch_size)
            else:
                chosen = [shuffled_indices[(ptr + j) % len(shuffled_indices)] for j in range(cfg.micro_batch_size)]
            batch_items = [train_windows[idx] for idx in chosen]
            batch_did_items = [train_doc_ids[idx] for idx in chosen] if train_doc_ids is not None else None
            ptr += cfg.micro_batch_size
            batch = torch.stack(batch_items).to(device)
            batch_dids = torch.stack(batch_did_items).to(device) if batch_did_items is not None else None
            eff_len = _effective_seq_len(step, batch.shape[1], cfg)
            step_seq_len = eff_len
            if eff_len < batch.shape[1]:
                batch = batch[:, :eff_len]
                if batch_dids is not None:
                    batch_dids = batch_dids[:, :eff_len]
            tokens_seen += int(batch.numel())
            non_pad_seen += int((batch != cfg.pad_token_id).sum().item())

            try:
                l_val, a_val = _backward_microbatch(batch, float(cfg.grad_accum_steps), batch_dids)
                step_loss += l_val
                step_aux += a_val
            except RuntimeError as exc:
                if cfg.oom_auto_backoff and batch.shape[0] > 1 and ("out of memory" in str(exc).lower() or "alloc" in str(exc).lower()):
                    oom_backoff_events += 1
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    chunks = torch.chunk(batch, batch.shape[0], dim=0)
                    did_chunks = torch.chunk(batch_dids, batch.shape[0], dim=0) if batch_dids is not None else (None,) * len(chunks)
                    sub_div = float(cfg.grad_accum_steps * len(chunks))
                    for ch, dch in zip(chunks, did_chunks):
                        l_c, a_c = _backward_microbatch(ch, sub_div, dch)
                        step_loss += l_c
                        step_aux += a_c
                else:
                    raise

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
            if ema is not None:
                ema.update(model)
        else:
            non_finite_skips += 1
            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                # Reset GradScaler unscale state cleanly on skipped non-finite steps.
                scaler.update()
        last_step_done = step + 1

        row: Dict[str, Any] = {
            "step": last_step_done,
            "lr": round(lr_now, 6),
            "seq_len": step_seq_len,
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
                    ema_state_dict=ema.state_dict() if ema is not None else None,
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
                ema_state_dict=ema.state_dict() if ema is not None else None,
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
        ema_state_dict=ema.state_dict() if ema is not None else None,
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
        "lr_schedule": cfg.lr_schedule,
        "label_smoothing": cfg.label_smoothing,
        "ema_enabled": ema is not None,
        "ema_decay": cfg.ema_decay,
        "curriculum_order": cfg.curriculum_order,
        "adamw_norm_bias_no_decay": True,
        "activation_checkpointing": cfg.activation_checkpointing,
        "oom_backoff_events": oom_backoff_events,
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
        "first_train_loss": history[0]["train_loss"] if history else None,
        "final_train_loss": history[-1]["train_loss"] if history else None,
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
