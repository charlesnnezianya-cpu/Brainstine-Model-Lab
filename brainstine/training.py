"""Training, scheduling, gradient accumulation, evaluation, and device utilities.

This module is completely independent of Google Drive and never launches
full pretraining automatically when imported.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .config import TrainingConfig
from .model import BrainstineLM


@dataclass
class AmpSettings:
    """Resolved mixed-precision execution settings for the active device."""

    requested_mode: str
    resolved_mode: str  # "fp32", "fp16", or "bf16"
    enabled: bool
    dtype: Optional[torch.dtype]
    use_scaler: bool
    fallback_reason: Optional[str] = None


@dataclass
class PreparedBatch:
    """Causal language-modelling batch with next-token target shifting applied."""

    input_ids: torch.Tensor
    targets: torch.Tensor
    attention_mask: torch.Tensor
    document_ids: Optional[torch.Tensor] = None


@dataclass
class TrainingStepMetrics:
    """Measurable metrics from a single optimizer update (1 or more micro-batches)."""

    loss: float
    perplexity: float
    grad_norm: float
    learning_rate: float
    num_tokens: int
    num_non_pad_tokens: int
    num_micro_batches: int = 1
    optimizer_stepped: bool = True
    step_time_sec: float = 0.0
    tokens_per_sec: float = 0.0
    precision: str = "fp32"
    peak_memory_mib: Optional[float] = None


@dataclass
class EvalMetrics:
    """Evaluation metrics collected with gradients disabled."""

    loss: float
    perplexity: float
    num_non_pad_tokens: int
    correct_tokens: int = 0
    accuracy: float = 0.0
    eval_time_sec: float = 0.0
    tokens_per_sec: float = 0.0


class CosineWarmupScheduler:
    """Deterministic linear-warmup + cosine-decay learning-rate scheduler.

    Stores plain JSON-compatible state so checkpoints remain compatible with
    ``torch.load(..., weights_only=True)`` and resume seamlessly without
    restarting the schedule.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_steps: int,
        warmup_steps: int = 0,
        min_learning_rate: float = 0.0,
        schedule: str = "cosine",
        last_step: int = 0,
    ) -> None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}.")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")
        if warmup_steps > max_steps:
            raise ValueError(
                f"warmup_steps ({warmup_steps}) cannot exceed max_steps ({max_steps})."
            )
        if schedule not in ("cosine", "constant"):
            raise ValueError(f"schedule must be 'cosine' or 'constant', got {schedule!r}.")
        if last_step < 0:
            raise ValueError(f"last_step must be non-negative, got {last_step}.")

        self.optimizer = optimizer
        self.base_lrs: List[float] = [float(group["lr"]) for group in optimizer.param_groups]
        if not self.base_lrs:
            raise ValueError("Optimizer has no parameter groups.")
        self.max_lr = max(self.base_lrs)
        if min_learning_rate < 0.0 or min_learning_rate > self.max_lr:
            raise ValueError(
                f"min_learning_rate ({min_learning_rate}) must be in [0.0, max_lr={self.max_lr}]."
            )

        self.max_steps = int(max_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_learning_rate = float(min_learning_rate)
        self.schedule = schedule
        self.current_step = int(last_step)
        self._last_lrs: List[float] = []
        self._apply_lrs_for_step(self.current_step)

    def lr_multiplier(self, step: int) -> float:
        """Return scaling ratio for a 0-indexed upcoming optimizer step."""
        s = max(0, int(step))
        min_ratio = self.min_learning_rate / self.max_lr if self.max_lr > 0.0 else 0.0

        if self.warmup_steps > 0 and s < self.warmup_steps:
            return (s + 1) / float(self.warmup_steps)

        if self.schedule == "constant":
            return 1.0

        if s >= self.max_steps:
            return min_ratio

        if self.warmup_steps == 0:
            if self.max_steps <= 1:
                return 1.0
            progress = min(1.0, s / float(self.max_steps - 1))
        else:
            decay_steps = self.max_steps - self.warmup_steps
            if decay_steps <= 0:
                return min_ratio
            progress = min(1.0, (s - self.warmup_steps + 1) / float(decay_steps))

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    def _compute_lrs(self, step: int) -> List[float]:
        mult = self.lr_multiplier(step)
        return [base_lr * mult for base_lr in self.base_lrs]

    def _apply_lrs_for_step(self, step: int) -> List[float]:
        lrs = self._compute_lrs(step)
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self._last_lrs = list(lrs)
        return lrs

    def get_last_lr(self) -> List[float]:
        """Return the learning rates currently applied to each parameter group."""
        return list(self._last_lrs)

    def step(self) -> List[float]:
        """Advance scheduler by one optimizer step and apply the next LR."""
        self.current_step += 1
        return self._apply_lrs_for_step(self.current_step)

    def state_dict(self) -> Dict[str, Any]:
        """Serialize scheduler state to plain JSON-safe primitives."""
        return {
            "scheduler_type": "cosine_warmup",
            "base_lrs": list(self.base_lrs),
            "max_lr": float(self.max_lr),
            "min_learning_rate": float(self.min_learning_rate),
            "max_steps": int(self.max_steps),
            "warmup_steps": int(self.warmup_steps),
            "schedule": str(self.schedule),
            "current_step": int(self.current_step),
            "last_lrs": list(self._last_lrs),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore scheduler state and immediately synchronize optimizer LRs."""
        required = {
            "base_lrs",
            "max_lr",
            "min_learning_rate",
            "max_steps",
            "warmup_steps",
            "schedule",
            "current_step",
        }
        missing = sorted(required - set(state.keys()))
        if missing:
            raise ValueError(f"Scheduler state_dict is missing required keys: {missing}.")

        self.base_lrs = [float(x) for x in state["base_lrs"]]
        self.max_lr = float(state["max_lr"])
        self.min_learning_rate = float(state["min_learning_rate"])
        self.max_steps = int(state["max_steps"])
        self.warmup_steps = int(state["warmup_steps"])
        self.schedule = str(state["schedule"])
        self.current_step = int(state["current_step"])
        self._apply_lrs_for_step(self.current_step)


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
) -> CosineWarmupScheduler:
    """Create a :class:`CosineWarmupScheduler` from a :class:`TrainingConfig`."""
    return CosineWarmupScheduler(
        optimizer=optimizer,
        max_steps=max(1, config.max_steps),
        warmup_steps=config.warmup_steps,
        min_learning_rate=config.min_learning_rate,
        schedule=config.lr_schedule,
    )


def select_device(preferred: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Select the best available execution device (CUDA, MPS, or CPU)."""
    if isinstance(preferred, torch.device):
        return preferred

    if preferred is None or preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    choice = str(preferred).lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested, but CUDA is not available.")
        return torch.device(choice)
    if choice == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS device was requested, but MPS is not available.")
        return torch.device("mps")

    raise ValueError(f"Unsupported device selection: {preferred!r}.")


def get_device_info(device: Optional[Union[str, torch.device]] = None) -> Dict[str, Any]:
    """Return structured hardware info for logging in scripts and Colab notebooks."""
    selected = select_device(device)
    info: Dict[str, Any] = {
        "device": str(selected),
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
    }
    if selected.type == "cuda":
        idx = selected.index if selected.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_gib"] = props.total_memory / float(1024**3)
        info["cuda_version"] = torch.version.cuda
        bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
        info["bf16_supported"] = bool(bf16_fn()) if callable(bf16_fn) else False
    else:
        info["bf16_supported"] = False
    return info


def resolve_amp_settings(
    device: Union[str, torch.device],
    mixed_precision: str = "none",
) -> AmpSettings:
    """Resolve requested mixed-precision mode safely for the target device.

    - On CPU/MPS, always falls back gracefully to FP32 so scripts never crash.
    - On CUDA, selects BF16 (without GradScaler) when supported or FP16 (with
      GradScaler) when requested or when BF16 is unavailable.
    """
    dev = select_device(device)
    mode = str(mixed_precision).lower()
    if mode not in ("none", "auto", "fp16", "bf16"):
        raise ValueError(
            f"mixed_precision must be 'none', 'auto', 'fp16', or 'bf16', got {mixed_precision!r}."
        )

    if mode == "none":
        return AmpSettings(
            requested_mode=mode,
            resolved_mode="fp32",
            enabled=False,
            dtype=None,
            use_scaler=False,
        )

    if dev.type != "cuda":
        return AmpSettings(
            requested_mode=mode,
            resolved_mode="fp32",
            enabled=False,
            dtype=None,
            use_scaler=False,
            fallback_reason=f"Requested {mode!r} mixed precision on {dev.type}; falling back to fp32.",
        )

    bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
    bf16_ok = bool(bf16_fn()) if callable(bf16_fn) else False

    if mode == "bf16":
        if bf16_ok:
            return AmpSettings(
                requested_mode=mode,
                resolved_mode="bf16",
                enabled=True,
                dtype=torch.bfloat16,
                use_scaler=False,
            )
        return AmpSettings(
            requested_mode=mode,
            resolved_mode="fp16",
            enabled=True,
            dtype=torch.float16,
            use_scaler=True,
            fallback_reason="BF16 is not supported on this CUDA GPU; falling back to fp16 with GradScaler.",
        )

    if mode == "fp16":
        return AmpSettings(
            requested_mode=mode,
            resolved_mode="fp16",
            enabled=True,
            dtype=torch.float16,
            use_scaler=True,
        )

    # mode == "auto"
    if bf16_ok:
        return AmpSettings(
            requested_mode=mode,
            resolved_mode="bf16",
            enabled=True,
            dtype=torch.bfloat16,
            use_scaler=False,
        )
    return AmpSettings(
        requested_mode=mode,
        resolved_mode="fp16",
        enabled=True,
        dtype=torch.float16,
        use_scaler=True,
    )


def get_memory_stats(device: Union[str, torch.device]) -> Dict[str, Any]:
    """Return runtime memory metrics (exact on CUDA, gracefully empty on CPU/MPS)."""
    dev = torch.device(device)
    mib = float(1024 * 1024)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return {
            "device": str(dev),
            "allocated_mib": torch.cuda.memory_allocated(idx) / mib,
            "reserved_mib": torch.cuda.memory_reserved(idx) / mib,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(idx) / mib,
        }
    return {
        "device": str(dev),
        "allocated_mib": None,
        "reserved_mib": None,
        "peak_allocated_mib": None,
    }


def mask_cross_document_targets_and_padding(
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    eos_token_id: Optional[int] = None,
    ignore_index: int = 0,
    mask_cross_document: bool = False,
) -> torch.Tensor:
    """Return targets with padding and cross-document ``EOS -> next_token`` positions masked to ``ignore_index``.

    Packed causal-LM sequences concatenate multiple documents as ``[..., EOS, BOS, ...]``.
    Setting ``targets`` to ``ignore_index`` wherever ``input_ids == eos_token_id`` eliminates
    spurious cross-document prediction targets while leaving ``attention_mask`` intact.
    """
    masked = targets.long().clone()
    if attention_mask is not None:
        masked = masked.masked_fill(attention_mask.to(device=masked.device) == 0, ignore_index)
    if mask_cross_document and eos_token_id is not None:
        masked = masked.masked_fill(input_ids.to(device=masked.device) == int(eos_token_id), ignore_index)
    return masked


def prepare_causal_lm_batch(
    token_sequences: Sequence[Sequence[int] | torch.Tensor],
    pad_token_id: int = 0,
    max_seq_len: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    eos_token_id: Optional[int] = None,
    mask_cross_document_targets: bool = False,
    ignore_index: Optional[int] = None,
) -> PreparedBatch:
    """Pad sequences and shift targets right by one position for next-token prediction.

    For each sequence ``[t0, t1, t2, t3]``:
    - ``input_ids``      = ``[t0, t1, t2]``
    - ``targets``        = ``[t1, t2, t3]``
    - ``attention_mask`` = ``[1,  1,  1]``

    When ``mask_cross_document_targets=True`` and ``eos_token_id`` is provided,
    target positions immediately following an ``eos_token_id`` in ``input_ids`` are
    set to ``ignore_index`` (defaulting to ``pad_token_id``) so cross-document
    transitions never contribute to training or validation loss.
    """
    if not token_sequences:
        raise ValueError("token_sequences must contain at least one sequence.")
    if max_seq_len is not None and max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}.")

    eff_ignore = pad_token_id if ignore_index is None else int(ignore_index)
    trimmed_inputs: List[List[int]] = []
    trimmed_targets: List[List[int]] = []
    for raw_seq in token_sequences:
        seq = raw_seq.tolist() if isinstance(raw_seq, torch.Tensor) else [int(tok) for tok in raw_seq]
        if len(seq) < 2:
            raise ValueError(
                f"Each sequence must have at least 2 tokens for next-token shifting, got {len(seq)}."
            )
        if max_seq_len is not None and len(seq) > max_seq_len + 1:
            seq = seq[: max_seq_len + 1]
        trimmed_inputs.append(seq[:-1])
        trimmed_targets.append(seq[1:])

    batch_len = max(len(x) for x in trimmed_inputs)
    batch_size = len(trimmed_inputs)

    input_ids = torch.full((batch_size, batch_len), pad_token_id, dtype=torch.long)
    targets = torch.full((batch_size, batch_len), eff_ignore, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, batch_len), dtype=torch.long)

    for row, (inp, tgt) in enumerate(zip(trimmed_inputs, trimmed_targets)):
        length = len(inp)
        input_ids[row, :length] = torch.tensor(inp, dtype=torch.long)
        targets[row, :length] = torch.tensor(tgt, dtype=torch.long)
        attention_mask[row, :length] = 1

    if mask_cross_document_targets and eos_token_id is not None:
        targets = mask_cross_document_targets_and_padding(
            input_ids=input_ids,
            targets=targets,
            attention_mask=attention_mask,
            eos_token_id=eos_token_id,
            ignore_index=eff_ignore,
            mask_cross_document=True,
        )

    if device is not None:
        target_device = torch.device(device)
        input_ids = input_ids.to(target_device)
        targets = targets.to(target_device)
        attention_mask = attention_mask.to(target_device)

    return PreparedBatch(
        input_ids=input_ids,
        targets=targets,
        attention_mask=attention_mask,
    )


def create_optimizer(
    model: nn.Module,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Create an AdamW optimizer with weight decay applied only to 2D+ matrices."""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    seen: set[int] = set()

    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas, eps=eps)


def _safe_perplexity(loss_value: float) -> float:
    return math.exp(min(loss_value, 20.0))


def train_accumulation_step(
    model: BrainstineLM,
    optimizer: torch.optim.Optimizer,
    micro_batches: Sequence[PreparedBatch],
    max_grad_norm: float = 1.0,
    ignore_index: Optional[int] = None,
    isolate_documents: bool = False,
    scheduler: Optional[CosineWarmupScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    amp_dtype: Optional[torch.dtype] = None,
    use_amp: Optional[bool] = None,
) -> TrainingStepMetrics:
    """Accumulate normalized gradients over one or more micro-batches and step once.

    Each micro-batch's backward pass frees its computation graph immediately
    before processing the next micro-batch, keeping peak VRAM bounded.
    Loss contributions are weighted by each micro-batch's non-padding token
    count so even uneven or incomplete final accumulation groups produce the
    exact same gradient as a single combined batch.
    """
    if not micro_batches:
        raise ValueError("micro_batches must contain at least one PreparedBatch.")
    if max_grad_norm <= 0.0:
        raise ValueError(f"max_grad_norm must be positive, got {max_grad_norm}.")

    t_start = time.perf_counter()
    device = next(model.parameters()).device
    effective_ignore = model.config.pad_token_id if ignore_index is None else ignore_index
    masked_batches: List[torch.Tensor] = [
        mask_cross_document_targets_and_padding(
            input_ids=mb.input_ids,
            targets=mb.targets,
            attention_mask=mb.attention_mask,
            eos_token_id=model.config.eos_token_id,
            ignore_index=effective_ignore,
            mask_cross_document=bool(isolate_documents),
        )
        for mb in micro_batches
    ]
    token_counts = [int((m_tgt != effective_ignore).sum().item()) for m_tgt in masked_batches]
    total_non_pad = sum(token_counts)
    if total_non_pad == 0:
        raise ValueError("All micro-batch target tokens match ignore_index; cannot train.")

    total_tokens = sum(int(mb.targets.numel()) for mb in micro_batches)
    current_lr = float(optimizer.param_groups[0]["lr"])

    model.train()
    optimizer.zero_grad(set_to_none=True)

    scaler_enabled = scaler is not None and scaler.is_enabled() and device.type == "cuda"
    amp_enabled = (
        bool(use_amp) if use_amp is not None else scaler_enabled
    ) and device.type == "cuda"
    effective_dtype = amp_dtype if amp_dtype is not None else (torch.float16 if amp_enabled else None)
    precision_label = (
        "bf16"
        if amp_enabled and effective_dtype == torch.bfloat16
        else "fp16" if amp_enabled else "fp32"
    )

    weighted_loss_sum = 0.0
    for mb, masked_tgt, mb_non_pad in zip(micro_batches, masked_batches, token_counts):
        if mb_non_pad == 0:
            continue
        input_ids = mb.input_ids.to(device, non_blocking=device.type == "cuda")
        targets = masked_tgt.to(device, non_blocking=device.type == "cuda")
        attention_mask = (
            mb.attention_mask.to(device, non_blocking=device.type == "cuda")
            if mb.attention_mask is not None
            else None
        )
        document_ids = (
            mb.document_ids.to(device, non_blocking=device.type == "cuda")
            if mb.document_ids is not None
            else None
        )
        weight = mb_non_pad / float(total_non_pad)

        autocast_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=effective_dtype, enabled=True)
            if amp_enabled
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            output = model(
                input_ids=input_ids,
                targets=targets,
                attention_mask=attention_mask,
                document_ids=document_ids,
                isolate_documents=isolate_documents if document_ids is None else False,
                ignore_index=effective_ignore,
                shift_targets=False,
            )
            assert output.loss is not None
            scaled_loss = output.loss * weight

        weighted_loss_sum += float(scaled_loss.detach().item())
        if scaler_enabled and scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

    optimizer_stepped = True
    if scaler_enabled and scaler is not None:
        scale_before = float(scaler.get_scale())
        scaler.unscale_(optimizer)
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        # PyTorch GradScaler decreases its scale factor if and only if it skipped
        # optimizer.step() due to non-finite (inf/NaN) scaled gradients.
        optimizer_stepped = scale_after >= scale_before
    else:
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    if scheduler is not None and optimizer_stepped:
        scheduler.step()

    elapsed = max(time.perf_counter() - t_start, 1e-9)
    mem_stats = get_memory_stats(device)
    grad_norm_value = float(grad_norm_tensor.detach().item())
    return TrainingStepMetrics(
        loss=weighted_loss_sum,
        perplexity=_safe_perplexity(weighted_loss_sum),
        grad_norm=grad_norm_value,
        learning_rate=current_lr,
        num_tokens=total_tokens,
        num_non_pad_tokens=total_non_pad,
        num_micro_batches=len(micro_batches),
        optimizer_stepped=optimizer_stepped,
        step_time_sec=elapsed,
        tokens_per_sec=total_non_pad / elapsed,
        precision=precision_label,
        peak_memory_mib=mem_stats["peak_allocated_mib"],
    )


def train_step(
    model: BrainstineLM,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    max_grad_norm: float = 1.0,
    ignore_index: Optional[int] = None,
    isolate_documents: bool = False,
    scheduler: Optional[CosineWarmupScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    amp_dtype: Optional[torch.dtype] = None,
    use_amp: Optional[bool] = None,
) -> TrainingStepMetrics:
    """Execute one forward-backward-clip-step update and return metrics."""
    mask = (
        attention_mask
        if attention_mask is not None
        else torch.ones_like(input_ids, dtype=torch.long)
    )
    batch = PreparedBatch(input_ids=input_ids, targets=targets, attention_mask=mask)
    return train_accumulation_step(
        model=model,
        optimizer=optimizer,
        micro_batches=[batch],
        max_grad_norm=max_grad_norm,
        ignore_index=ignore_index,
        isolate_documents=isolate_documents,
        scheduler=scheduler,
        scaler=scaler,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
    )


@torch.no_grad()
def evaluate_step(
    model: BrainstineLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    document_ids: Optional[torch.Tensor] = None,
    ignore_index: Optional[int] = None,
    isolate_documents: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    use_amp: bool = False,
) -> EvalMetrics:
    """Evaluate a single batch without tracking gradients or modifying weights."""
    t_start = time.perf_counter()
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    targets = targets.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    if document_ids is not None:
        document_ids = document_ids.to(device)

    effective_ignore = model.config.pad_token_id if ignore_index is None else ignore_index
    masked_targets = mask_cross_document_targets_and_padding(
        input_ids=input_ids,
        targets=targets,
        attention_mask=attention_mask,
        eos_token_id=model.config.eos_token_id,
        ignore_index=effective_ignore,
        mask_cross_document=bool(isolate_documents),
    )
    amp_enabled = bool(use_amp) and device.type == "cuda"
    autocast_ctx = (
        torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype if amp_dtype is not None else torch.float16,
            enabled=True,
        )
        if amp_enabled
        else contextlib.nullcontext()
    )

    was_training = model.training
    model.eval()
    try:
        valid_mask = masked_targets != effective_ignore
        non_pad_tokens = int(valid_mask.sum().item())
        if non_pad_tokens == 0:
            return EvalMetrics(
                loss=0.0,
                perplexity=1.0,
                num_non_pad_tokens=0,
                correct_tokens=0,
                accuracy=0.0,
                eval_time_sec=max(time.perf_counter() - t_start, 1e-9),
                tokens_per_sec=0.0,
            )
        with autocast_ctx:
            output = model(
                input_ids=input_ids,
                targets=masked_targets,
                attention_mask=attention_mask,
                document_ids=document_ids,
                isolate_documents=isolate_documents if document_ids is None else False,
                ignore_index=effective_ignore,
                shift_targets=False,
            )
        assert output.loss is not None
        loss_value = float(output.loss.item())
        preds = output.logits.argmax(dim=-1)
        correct_tokens = int(((preds == masked_targets) & valid_mask).sum().item())
    finally:
        if was_training:
            model.train()

    elapsed = max(time.perf_counter() - t_start, 1e-9)
    accuracy = (correct_tokens / float(non_pad_tokens)) if non_pad_tokens > 0 else 0.0
    return EvalMetrics(
        loss=loss_value,
        perplexity=_safe_perplexity(loss_value),
        num_non_pad_tokens=non_pad_tokens,
        correct_tokens=correct_tokens,
        accuracy=accuracy,
        eval_time_sec=elapsed,
        tokens_per_sec=non_pad_tokens / elapsed,
    )


@torch.no_grad()
def evaluate_batches(
    model: BrainstineLM,
    batches: Iterable[PreparedBatch],
    ignore_index: Optional[int] = None,
    isolate_documents: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    use_amp: bool = False,
) -> EvalMetrics:
    """Compute token-weighted evaluation loss, perplexity, and accuracy across batches."""
    t_start = time.perf_counter()
    total_loss_sum = 0.0
    total_tokens = 0
    total_correct = 0

    for batch in batches:
        metrics = evaluate_step(
            model=model,
            input_ids=batch.input_ids,
            targets=batch.targets,
            attention_mask=batch.attention_mask,
            document_ids=batch.document_ids,
            ignore_index=ignore_index,
            isolate_documents=isolate_documents,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        total_loss_sum += metrics.loss * metrics.num_non_pad_tokens
        total_tokens += metrics.num_non_pad_tokens
        total_correct += metrics.correct_tokens

    if total_tokens == 0:
        raise ValueError("Cannot evaluate: no non-padding target tokens found.")

    elapsed = max(time.perf_counter() - t_start, 1e-9)
    avg_loss = total_loss_sum / total_tokens
    return EvalMetrics(
        loss=avg_loss,
        perplexity=_safe_perplexity(avg_loss),
        num_non_pad_tokens=total_tokens,
        correct_tokens=total_correct,
        accuracy=total_correct / float(total_tokens),
        eval_time_sec=elapsed,
        tokens_per_sec=total_tokens / elapsed,
    )


def run_training_loop(
    model: BrainstineLM,
    optimizer: torch.optim.Optimizer,
    batch_provider: Callable[[int], Optional[PreparedBatch]],
    config: TrainingConfig,
    start_step: int = 0,
    scheduler: Optional[CosineWarmupScheduler] = None,
    eval_batches: Optional[Sequence[PreparedBatch]] = None,
    on_eval: Optional[Callable[[int, EvalMetrics], None]] = None,
    on_checkpoint: Optional[Callable[[int, TrainingStepMetrics], None]] = None,
    on_log: Optional[Callable[[int, TrainingStepMetrics], None]] = None,
    isolate_documents: Optional[bool] = None,
    ignore_index: Optional[int] = None,
    use_amp_if_cuda: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> List[TrainingStepMetrics]:
    """Run a configurable, resumable training loop with LR scheduling, AMP, and grad accumulation.

    If ``batch_provider`` returns ``None``, any accumulated partial micro-batch
    group is normalized and stepped once before stopping cleanly.
    """
    device = next(model.parameters()).device
    effective_isolate = (
        config.isolate_documents if isolate_documents is None else bool(isolate_documents)
    )
    requested_precision = (
        config.mixed_precision
        if config.mixed_precision != "none"
        else ("auto" if use_amp_if_cuda else "none")
    )
    amp = resolve_amp_settings(device, requested_precision)
    effective_scaler = scaler
    if effective_scaler is None and amp.use_scaler and device.type == "cuda":
        effective_scaler = torch.amp.GradScaler("cuda", enabled=True)

    history: List[TrainingStepMetrics] = []
    micro_counter = start_step * config.grad_accum_steps

    for step in range(start_step + 1, config.max_steps + 1):
        micro_batches: List[PreparedBatch] = []
        exhausted = False
        for _ in range(config.grad_accum_steps):
            micro_counter += 1
            next_batch = batch_provider(micro_counter)
            if next_batch is None:
                exhausted = True
                break
            micro_batches.append(next_batch)

        if not micro_batches:
            break

        metrics = train_accumulation_step(
            model=model,
            optimizer=optimizer,
            micro_batches=micro_batches,
            max_grad_norm=config.max_grad_norm,
            ignore_index=ignore_index,
            isolate_documents=effective_isolate,
            scheduler=scheduler,
            scaler=effective_scaler,
            amp_dtype=amp.dtype,
            use_amp=amp.enabled,
        )
        history.append(metrics)

        if on_log is not None:
            is_log_step = config.log_interval > 0 and step % config.log_interval == 0
            if is_log_step or step == config.max_steps or exhausted:
                on_log(step, metrics)

        if eval_batches and config.eval_interval > 0 and step % config.eval_interval == 0:
            eval_metrics = evaluate_batches(
                model,
                eval_batches,
                ignore_index=ignore_index,
                isolate_documents=effective_isolate,
                amp_dtype=amp.dtype,
                use_amp=amp.enabled,
            )
            if on_eval is not None:
                on_eval(step, eval_metrics)

        if on_checkpoint is not None:
            is_interval = config.checkpoint_interval > 0 and step % config.checkpoint_interval == 0
            if is_interval or step == config.max_steps or exhausted:
                on_checkpoint(step, metrics)

        if exhausted:
            break

    return history
