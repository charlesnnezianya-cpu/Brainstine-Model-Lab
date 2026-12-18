"""Training, batching, evaluation, and device-selection utilities for Brainstine.

This module is completely independent of Google Drive and never launches
full pretraining automatically when imported.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .config import TrainingConfig
from .model import BrainstineLM


@dataclass
class PreparedBatch:
    """Causal language-modelling batch with next-token target shifting applied."""

    input_ids: torch.Tensor
    targets: torch.Tensor
    attention_mask: torch.Tensor


@dataclass
class TrainingStepMetrics:
    """Measurable metrics from a single optimization step."""

    loss: float
    perplexity: float
    grad_norm: float
    learning_rate: float
    num_tokens: int
    num_non_pad_tokens: int


@dataclass
class EvalMetrics:
    """Evaluation metrics collected with gradients disabled."""

    loss: float
    perplexity: float
    num_non_pad_tokens: int


def select_device(preferred: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Select the best available execution device (CUDA, MPS, or CPU).

    Args:
        preferred: ``None`` or ``"auto"`` selects CUDA if available, else MPS
            if available, else CPU. Passing ``"cuda"`` or ``"mps"`` raises a
            ``RuntimeError`` if that accelerator is unavailable.
    """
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
    return info


def prepare_causal_lm_batch(
    token_sequences: Sequence[Sequence[int] | torch.Tensor],
    pad_token_id: int = 0,
    max_seq_len: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> PreparedBatch:
    """Pad sequences and shift targets right by one position for next-token prediction.

    For each sequence ``[t0, t1, t2, t3]``:
    - ``input_ids``      = ``[t0, t1, t2]``
    - ``targets``        = ``[t1, t2, t3]``
    - ``attention_mask`` = ``[1,  1,  1]``

    Padding positions use ``pad_token_id`` in both ``input_ids`` and ``targets``
    and ``0`` in ``attention_mask``.
    """
    if not token_sequences:
        raise ValueError("token_sequences must contain at least one sequence.")
    if max_seq_len is not None and max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}.")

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
    targets = torch.full((batch_size, batch_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, batch_len), dtype=torch.long)

    for row, (inp, tgt) in enumerate(zip(trimmed_inputs, trimmed_targets)):
        length = len(inp)
        input_ids[row, :length] = torch.tensor(inp, dtype=torch.long)
        targets[row, :length] = torch.tensor(tgt, dtype=torch.long)
        attention_mask[row, :length] = 1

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


def train_step(
    model: BrainstineLM,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    max_grad_norm: float = 1.0,
    ignore_index: Optional[int] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> TrainingStepMetrics:
    """Execute one forward-backward-clip-step update and return metrics."""
    if max_grad_norm <= 0.0:
        raise ValueError(f"max_grad_norm must be positive, got {max_grad_norm}.")

    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    targets = targets.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    effective_ignore = model.config.pad_token_id if ignore_index is None else ignore_index

    model.train()
    optimizer.zero_grad(set_to_none=True)

    use_amp = scaler is not None and scaler.is_enabled() and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        output = model(
            input_ids=input_ids,
            targets=targets,
            attention_mask=attention_mask,
            ignore_index=effective_ignore,
            shift_targets=False,
        )
        assert output.loss is not None
        loss = output.loss

    if use_amp and scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    loss_value = float(loss.detach().item())
    grad_norm_value = float(grad_norm_tensor.detach().item())
    non_pad_tokens = int((targets != effective_ignore).sum().item())
    current_lr = float(optimizer.param_groups[0]["lr"])

    return TrainingStepMetrics(
        loss=loss_value,
        perplexity=_safe_perplexity(loss_value),
        grad_norm=grad_norm_value,
        learning_rate=current_lr,
        num_tokens=int(targets.numel()),
        num_non_pad_tokens=non_pad_tokens,
    )


@torch.no_grad()
def evaluate_step(
    model: BrainstineLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    ignore_index: Optional[int] = None,
) -> EvalMetrics:
    """Evaluate a single batch without tracking gradients or modifying weights."""
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    targets = targets.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    effective_ignore = model.config.pad_token_id if ignore_index is None else ignore_index
    was_training = model.training
    model.eval()
    try:
        output = model(
            input_ids=input_ids,
            targets=targets,
            attention_mask=attention_mask,
            ignore_index=effective_ignore,
            shift_targets=False,
        )
        assert output.loss is not None
        loss_value = float(output.loss.item())
        non_pad_tokens = int((targets != effective_ignore).sum().item())
    finally:
        if was_training:
            model.train()

    return EvalMetrics(
        loss=loss_value,
        perplexity=_safe_perplexity(loss_value),
        num_non_pad_tokens=non_pad_tokens,
    )


@torch.no_grad()
def evaluate_batches(
    model: BrainstineLM,
    batches: Iterable[PreparedBatch],
    ignore_index: Optional[int] = None,
) -> EvalMetrics:
    """Compute token-weighted evaluation loss across an iterable of batches."""
    total_loss_sum = 0.0
    total_tokens = 0

    for batch in batches:
        metrics = evaluate_step(
            model=model,
            input_ids=batch.input_ids,
            targets=batch.targets,
            attention_mask=batch.attention_mask,
            ignore_index=ignore_index,
        )
        total_loss_sum += metrics.loss * metrics.num_non_pad_tokens
        total_tokens += metrics.num_non_pad_tokens

    if total_tokens == 0:
        raise ValueError("Cannot evaluate: no non-padding target tokens found.")

    avg_loss = total_loss_sum / total_tokens
    return EvalMetrics(
        loss=avg_loss,
        perplexity=_safe_perplexity(avg_loss),
        num_non_pad_tokens=total_tokens,
    )


def run_training_loop(
    model: BrainstineLM,
    optimizer: torch.optim.Optimizer,
    batch_provider: Callable[[int], PreparedBatch],
    config: TrainingConfig,
    start_step: int = 0,
    eval_batches: Optional[Sequence[PreparedBatch]] = None,
    on_checkpoint: Optional[Callable[[int, TrainingStepMetrics], None]] = None,
    use_amp_if_cuda: bool = False,
) -> List[TrainingStepMetrics]:
    """Run a configurable, resumable training loop (never called automatically).

    Args:
        model: BrainstineLM instance placed on the target device.
        optimizer: Configured optimizer (e.g. from :func:`create_optimizer`).
        batch_provider: Callable receiving ``step`` index and returning ``PreparedBatch``.
        config: ``TrainingConfig`` defining ``max_steps``, clipping, and intervals.
        start_step: Step to resume from (0 for fresh runs).
        eval_batches: Optional held-out batches for periodic evaluation.
        on_checkpoint: Optional callback invoked every ``checkpoint_interval`` steps
            and at the final step.
        use_amp_if_cuda: Enable FP16 GradScaler when running on a CUDA GPU.
    """
    device = next(model.parameters()).device
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if use_amp_if_cuda and device.type == "cuda"
        else None
    )
    history: List[TrainingStepMetrics] = []

    for step in range(start_step + 1, config.max_steps + 1):
        batch = batch_provider(step)
        metrics = train_step(
            model=model,
            optimizer=optimizer,
            input_ids=batch.input_ids,
            targets=batch.targets,
            attention_mask=batch.attention_mask,
            max_grad_norm=config.max_grad_norm,
            scaler=scaler,
        )
        history.append(metrics)

        if eval_batches and config.eval_interval > 0 and step % config.eval_interval == 0:
            evaluate_batches(model, eval_batches)

        if on_checkpoint is not None:
            is_interval = config.checkpoint_interval > 0 and step % config.checkpoint_interval == 0
            if is_interval or step == config.max_steps:
                on_checkpoint(step, metrics)

    return history
