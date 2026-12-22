"""Phase 6 instruction training (SFT) engine, Phase 5->6 checkpoint handoff, evaluation, and inference.

Implements supervised instruction fine-tuning cleanly on top of Brainstine's
existing decoder-only Transformer (``BrainstineLM``):
- Requires and validates a pretrained Phase 5 base checkpoint (never silently
  falling back to fresh random weights when a base checkpoint is expected).
- Trains strictly on unmasked assistant tokens (``ignore_index=-100``) while
  masking system instructions, user messages, document contexts, and padding.
- Isolates packed conversations via explicit ``document_ids`` at ``<EOS>`` boundaries.
- Supports Stage A (smoke), Stage B (pilot + checkpoint recovery + overfitting checks),
  and hardware/corpus-gated Stage C GPU scaling.
- Evaluates strictly on held-out validation splits and multi-category behavioral probes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .checkpoint import (
    CheckpointCompatibilityError,
    build_tokenizer_metadata,
    find_latest_checkpoint,
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from .config import BrainstineConfig, PrecisionMode, TrainingConfig, estimate_parameter_count
from .engine import TrainingInstabilityError, analyze_training_health
from .generation import generate_tokens
from .instruction import (
    ConversationExample,
    ConversationTurn,
    END_TURN_FINAL_TEXT,
    SFT_IGNORE_INDEX,
    build_conversation_batches,
    check_conversation_split_leakage,
    format_conversation_inference_prompt,
    verify_instruction_dataset,
)
from .model import BrainstineLM
from .tokenizer import BrainstineTokenizer
from .training import (
    CosineWarmupScheduler,
    PreparedBatch,
    create_optimizer,
    create_scheduler,
    evaluate_batches,
    get_device_info,
    get_memory_stats,
    resolve_amp_settings,
    select_device,
    train_accumulation_step,
)


def _write_text_atomic(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)
    return path


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_and_inspect_base_checkpoint(
    base_checkpoint: Union[str, Path],
    tokenizer: Optional[BrainstineTokenizer] = None,
    model_config: Optional[BrainstineConfig] = None,
    min_recommended_base_tokens: int = 100_000,
) -> Dict[str, Any]:
    """Verify a Phase 5 base checkpoint and assess its pretraining sufficiency."""
    raw_path = Path(base_checkpoint)
    if raw_path.is_dir():
        resolved = find_latest_checkpoint(raw_path)
        if resolved is None:
            raise FileNotFoundError(
                f"No Phase 5 base checkpoint '.pt' files found in directory: {raw_path}"
            )
    else:
        resolved = raw_path
        if not resolved.is_file():
            raise FileNotFoundError(f"Phase 5 base checkpoint not found: {resolved}")

    integrity = verify_checkpoint_integrity(resolved)
    expected_tok_meta = build_tokenizer_metadata(tokenizer) if tokenizer is not None else None
    dummy_model = BrainstineLM(model_config) if model_config is not None else None
    ckpt_data = load_checkpoint(
        resolved,
        map_location="cpu",
        model=dummy_model,
        expected_tokenizer_metadata=expected_tok_meta,
    )
    ckpt_cfg = BrainstineConfig.from_dict(ckpt_data["model_config"])
    if tokenizer is not None and tokenizer.vocab_size != ckpt_cfg.vocab_size:
        raise CheckpointCompatibilityError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) != base checkpoint vocab_size ({ckpt_cfg.vocab_size})."
        )

    tokens_seen = int(ckpt_data.get("total_tokens_seen", 0))
    base_step = int(ckpt_data.get("step", 0))
    warnings: List[str] = []
    if base_step <= 0:
        warnings.append(
            "Base checkpoint has step=0 (zero pretraining updates recorded); output quality will reflect untrained weights."
        )
    if tokens_seen < min_recommended_base_tokens:
        warnings.append(
            f"Base checkpoint saw only {tokens_seen:,} pretraining tokens "
            f"(below recommended {min_recommended_base_tokens:,}+ tokens for general language pretraining). "
            "Phase 6 instruction tuning adapts response format/masking cleanly on top of this checkpoint "
            "but does not substitute for large-scale Phase 5 GPU pretraining."
        )

    return {
        "verified": True,
        "checkpoint_path": str(resolved),
        "step": base_step,
        "epoch": int(ckpt_data.get("epoch", 0)),
        "total_tokens_seen": tokens_seen,
        "model_config": ckpt_cfg.to_dict(),
        "tokenizer_metadata": ckpt_data.get("tokenizer_metadata", {}),
        "metrics": ckpt_data.get("metrics", {}),
        "integrity": integrity,
        "sufficient_scale_pretrained": tokens_seen >= min_recommended_base_tokens and base_step > 0,
        "warnings": warnings,
    }


@dataclass
class InstructionStageSpec:
    """Configurable budget and hyperparameters for a Phase 6 SFT stage."""

    stage_id: str
    description: str
    max_steps: int
    batch_size: int = 2
    max_seq_len: int = 128
    grad_accum_steps: int = 2
    learning_rate: float = 2e-4
    min_learning_rate: float = 2e-5
    warmup_steps: int = 2
    lr_schedule: str = "cosine"
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    eval_interval: int = 4
    checkpoint_interval: int = 4
    log_interval: int = 1
    mixed_precision: PrecisionMode = "auto"
    pack_conversations: bool = True
    seed: int = 42
    resume_from: Optional[str] = None
    stop_after_step: Optional[int] = None
    require_cuda: bool = False
    min_base_tokens_required: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_sft_stage_a_smoke(max_seq_len: int = 128) -> InstructionStageSpec:
    """Stage A: Tiny smoke SFT verifying base checkpoint loading, -100 masking, and checkpointing."""
    return InstructionStageSpec(
        stage_id="sft_stage_a_smoke",
        description="Smoke SFT check verifying Phase 5 checkpoint handoff, assistant-only loss masking, and saving.",
        max_steps=2,
        batch_size=2,
        max_seq_len=max_seq_len,
        grad_accum_steps=1,
        learning_rate=3e-4,
        min_learning_rate=5e-5,
        warmup_steps=1,
        eval_interval=2,
        checkpoint_interval=2,
        log_interval=1,
        pack_conversations=True,
    )


def default_sft_stage_b_pilot(
    max_seq_len: int = 192,
    max_steps: int = 10,
) -> InstructionStageSpec:
    """Stage B: Controlled SFT pilot with held-out validation, checkpoint resume, and stability audit."""
    return InstructionStageSpec(
        stage_id="sft_stage_b_pilot",
        description="Controlled Phase 6 pilot SFT monitoring assistant-token val loss, overfitting, and resume.",
        max_steps=max_steps,
        batch_size=2,
        max_seq_len=max_seq_len,
        grad_accum_steps=2,
        learning_rate=2e-4,
        min_learning_rate=2e-5,
        warmup_steps=2,
        eval_interval=5,
        checkpoint_interval=5,
        log_interval=1,
        pack_conversations=True,
    )


def default_sft_stage_c_scale(
    max_seq_len: int = 256,
    max_steps: int = 1000,
    min_base_tokens_required: int = 100_000,
) -> InstructionStageSpec:
    """Stage C: Larger GPU SFT stage gated on CUDA GPU and sufficiently pretrained Phase 5 base weights."""
    return InstructionStageSpec(
        stage_id="sft_stage_c_scale",
        description="Scaled GPU instruction fine-tuning gated on CUDA availability, stable Stage B, and Phase 5 base scale.",
        max_steps=max_steps,
        batch_size=8,
        max_seq_len=max_seq_len,
        grad_accum_steps=4,
        learning_rate=1e-4,
        min_learning_rate=1e-5,
        warmup_steps=50,
        eval_interval=100,
        checkpoint_interval=200,
        log_interval=10,
        pack_conversations=True,
        resume_from="latest",
        require_cuda=True,
        min_base_tokens_required=min_base_tokens_required,
    )


@dataclass
class InstructionTrainingResult:
    """Structured outcome returned by :func:`run_instruction_training`."""

    stage_id: str
    status: str
    blockers: List[str]
    base_checkpoint_info: Dict[str, Any]
    dataset_audit: Dict[str, Any]
    resolved_device: str
    resolved_precision: str
    fallback_reason: Optional[str]
    start_step: int
    final_step: int
    total_micro_steps: int
    assistant_tokens_seen: int
    elapsed_sec: float
    mean_tokens_per_sec: float
    peak_memory_mib: Optional[float]
    initial_val_metrics: Optional[Dict[str, Any]]
    final_val_metrics: Optional[Dict[str, Any]]
    health_report: Dict[str, Any]
    latest_checkpoint: Optional[str]
    checkpoint_integrity: Optional[Dict[str, Any]]
    checkpoint_history: List[Dict[str, Any]]
    train_history: List[Dict[str, Any]]
    eval_history: List[Dict[str, Any]]
    stop_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _eval_record(step: int, epoch: int, ev: Any) -> Dict[str, Any]:
    return {
        "event": "sft_eval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": int(step),
        "epoch": int(epoch),
        "val_loss": round(ev.loss, 6),
        "val_perplexity": round(ev.perplexity, 6),
        "val_assistant_accuracy": round(ev.accuracy, 6),
        "val_correct_assistant_tokens": int(ev.correct_tokens),
        "val_assistant_tokens": int(ev.num_non_pad_tokens),
    }


def run_instruction_training(
    stage: InstructionStageSpec,
    tokenizer: BrainstineTokenizer,
    train_examples: Sequence[ConversationExample],
    val_examples: Sequence[ConversationExample],
    checkpoint_dir: Union[str, Path],
    base_checkpoint: Optional[Union[str, Path]] = None,
    model_config: Optional[BrainstineConfig] = None,
    device: str = "auto",
    require_base_checkpoint: bool = True,
    min_recommended_base_tokens: int = 100_000,
    on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_eval: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> InstructionTrainingResult:
    """Run Phase 6 supervised instruction tuning starting from a verified Phase 5 base checkpoint."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resolved_dev = select_device(device)
    dev_info = get_device_info(resolved_dev)
    amp = resolve_amp_settings(resolved_dev, stage.mixed_precision)

    # Verify dataset cleanly before model loading.
    effective_cfg: Optional[BrainstineConfig] = model_config
    base_info: Dict[str, Any]

    if stage.resume_from is None:
        if require_base_checkpoint and base_checkpoint is None:
            raise ValueError(
                "Phase 6 instruction training requires 'base_checkpoint' pointing to a verified Phase 5 base checkpoint; "
                "refusing to start silently from randomly initialized weights."
            )
        if base_checkpoint is not None:
            base_info = verify_and_inspect_base_checkpoint(
                base_checkpoint=base_checkpoint,
                tokenizer=tokenizer,
                model_config=model_config,
                min_recommended_base_tokens=min_recommended_base_tokens,
            )
            effective_cfg = BrainstineConfig.from_dict(base_info["model_config"])
        else:
            if model_config is None:
                raise ValueError("model_config is required when require_base_checkpoint=False and no base_checkpoint is given.")
            base_info = {
                "verified": False,
                "checkpoint_path": None,
                "step": 0,
                "total_tokens_seen": 0,
                "sufficient_scale_pretrained": False,
                "warnings": [
                    "Explicit require_base_checkpoint=False test mode used; model started without a pretrained Phase 5 checkpoint."
                ],
            }
    else:
        if str(stage.resume_from).lower() == "latest":
            resume_path = find_latest_checkpoint(ckpt_dir)
            if resume_path is None:
                raise FileNotFoundError(f"No Phase 6 checkpoints found in {ckpt_dir} for resume_from='latest'.")
        else:
            resume_path = Path(stage.resume_from)
        verify_checkpoint_integrity(resume_path)
        peek = load_checkpoint(resume_path, map_location="cpu")
        effective_cfg = model_config or BrainstineConfig.from_dict(peek["model_config"])
        saved_base = (peek.get("extra_metadata") or {}).get("base_checkpoint")
        base_info = saved_base if isinstance(saved_base, dict) else {
            "verified": base_checkpoint is not None,
            "checkpoint_path": str(base_checkpoint) if base_checkpoint else None,
            "total_tokens_seen": int(peek.get("total_tokens_seen", 0)),
            "warnings": [],
        }

    assert effective_cfg is not None
    eff_seq_len = min(stage.max_seq_len, effective_cfg.context_length)
    ds_audit = verify_instruction_dataset(
        train_examples=train_examples,
        val_examples=val_examples,
        tokenizer=tokenizer,
        model_vocab_size=effective_cfg.vocab_size,
        max_seq_len=eff_seq_len,
        require_zero_leakage=True,
    )

    blockers: List[str] = []
    if stage.require_cuda and not dev_info.get("cuda_available", False):
        blockers.append(
            f"Stage {stage.stage_id!r} requires CUDA GPU acceleration, but active device is {resolved_dev}."
        )
    base_tokens = int(base_info.get("total_tokens_seen", 0))
    if stage.min_base_tokens_required > 0 and base_tokens < stage.min_base_tokens_required:
        blockers.append(
            f"Stage {stage.stage_id!r} requires Phase 5 base checkpoint with >= {stage.min_base_tokens_required:,} tokens, "
            f"but base checkpoint recorded only {base_tokens:,}."
        )

    if blockers:
        return InstructionTrainingResult(
            stage_id=stage.stage_id,
            status="blocked",
            blockers=blockers,
            base_checkpoint_info=base_info,
            dataset_audit=ds_audit,
            resolved_device=str(resolved_dev),
            resolved_precision=amp.resolved_mode,
            fallback_reason=amp.fallback_reason,
            start_step=0,
            final_step=0,
            total_micro_steps=0,
            assistant_tokens_seen=0,
            elapsed_sec=0.0,
            mean_tokens_per_sec=0.0,
            peak_memory_mib=None,
            initial_val_metrics=None,
            final_val_metrics=None,
            health_report={"stable": False, "blocked": True},
            latest_checkpoint=base_info.get("checkpoint_path"),
            checkpoint_integrity=None,
            checkpoint_history=[],
            train_history=[],
            eval_history=[],
            stop_reason="precondition_blocked",
        )

    _seed_everything(stage.seed)
    if resolved_dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(resolved_dev)

    model = BrainstineLM(effective_cfg).to(resolved_dev)
    tok_meta = build_tokenizer_metadata(tokenizer)
    optimizer = create_optimizer(
        model,
        learning_rate=stage.learning_rate,
        weight_decay=stage.weight_decay,
    )
    train_cfg = TrainingConfig(
        batch_size=stage.batch_size,
        seq_len=eff_seq_len,
        learning_rate=stage.learning_rate,
        min_learning_rate=stage.min_learning_rate,
        warmup_steps=stage.warmup_steps,
        lr_schedule="cosine" if stage.lr_schedule != "constant" else "constant",
        grad_accum_steps=stage.grad_accum_steps,
        weight_decay=stage.weight_decay,
        max_grad_norm=stage.max_grad_norm,
        max_steps=stage.max_steps,
        eval_interval=stage.eval_interval,
        checkpoint_interval=stage.checkpoint_interval,
        log_interval=stage.log_interval,
        seed=stage.seed,
        checkpoint_dir=str(ckpt_dir),
        device=str(resolved_dev),
        mixed_precision=stage.mixed_precision,
        isolate_documents=True,
    )
    scheduler = create_scheduler(optimizer, train_cfg)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if amp.use_scaler and resolved_dev.type == "cuda"
        else None
    )

    start_step = 0
    micro_step = 0
    assistant_tokens_seen = 0
    checkpoint_history: List[Dict[str, Any]] = []
    latest_ckpt_path: Optional[Path] = None

    if stage.resume_from is not None:
        resume_target = (
            find_latest_checkpoint(ckpt_dir)
            if str(stage.resume_from).lower() == "latest"
            else Path(stage.resume_from)
        )
        assert resume_target is not None
        ckpt_data = load_checkpoint(
            resume_target,
            map_location=resolved_dev,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            expected_tokenizer_metadata=tok_meta,
            restore_rng=True,
        )
        start_step = int(ckpt_data.get("step", 0))
        micro_step = int(ckpt_data.get("micro_step", start_step * stage.grad_accum_steps))
        extra = ckpt_data.get("extra_metadata") or {}
        assistant_tokens_seen = int(extra.get("assistant_tokens_seen", ckpt_data.get("total_tokens_seen", 0)))
        if isinstance(extra.get("checkpoint_history"), list):
            checkpoint_history = list(extra["checkpoint_history"])
        latest_ckpt_path = resume_target
    elif base_checkpoint is not None:
        # Load strictly the pretrained base model weights + verify tokenizer compatibility;
        # initialize a fresh SFT AdamW optimizer and cosine LR schedule for Phase 6.
        base_target = (
            find_latest_checkpoint(base_checkpoint)
            if Path(base_checkpoint).is_dir()
            else Path(base_checkpoint)
        )
        assert base_target is not None
        load_checkpoint(
            base_target,
            map_location=resolved_dev,
            model=model,
            expected_tokenizer_metadata=tok_meta,
            restore_rng=False,
        )

    val_batches = build_conversation_batches(
        val_examples,
        tokenizer=tokenizer,
        batch_size=stage.batch_size,
        max_seq_len=eff_seq_len,
        pack_conversations=stage.pack_conversations,
        ignore_index=SFT_IGNORE_INDEX,
        shuffle=False,
    )

    cached_epochs: Dict[int, List[PreparedBatch]] = {}

    def _get_micro_batch(global_micro_idx: int) -> Tuple[int, PreparedBatch]:
        epoch0 = cached_epochs.get(0)
        if epoch0 is None:
            epoch0 = build_conversation_batches(
                train_examples,
                tokenizer=tokenizer,
                batch_size=stage.batch_size,
                max_seq_len=eff_seq_len,
                pack_conversations=stage.pack_conversations,
                ignore_index=SFT_IGNORE_INDEX,
                shuffle=True,
                seed=stage.seed,
            )
            cached_epochs[0] = epoch0
        batches_per_epoch = len(epoch0)
        epoch_idx = (global_micro_idx - 1) // batches_per_epoch
        batch_idx = (global_micro_idx - 1) % batches_per_epoch
        if epoch_idx not in cached_epochs:
            cached_epochs[epoch_idx] = build_conversation_batches(
                train_examples,
                tokenizer=tokenizer,
                batch_size=stage.batch_size,
                max_seq_len=eff_seq_len,
                pack_conversations=stage.pack_conversations,
                ignore_index=SFT_IGNORE_INDEX,
                shuffle=True,
                seed=stage.seed + epoch_idx,
            )
        return epoch_idx, cached_epochs[epoch_idx][batch_idx]

    init_eval_metrics = evaluate_batches(
        model,
        val_batches,
        ignore_index=SFT_IGNORE_INDEX,
        isolate_documents=True,
        amp_dtype=amp.dtype,
        use_amp=amp.enabled,
    )
    current_epoch = _get_micro_batch(max(1, micro_step))[0] if micro_step > 0 else 0
    initial_val_dict = _eval_record(start_step, current_epoch, init_eval_metrics)
    final_val_dict = initial_val_dict
    last_eval_dict = initial_val_dict

    metrics_log_path = ckpt_dir / "sft_metrics.jsonl"
    train_history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    target_end_step = (
        min(stage.max_steps, int(stage.stop_after_step))
        if stage.stop_after_step is not None
        else stage.max_steps
    )
    stop_reason = (
        "paused_at_stop_after_step"
        if stage.stop_after_step is not None and int(stage.stop_after_step) < stage.max_steps
        else "max_steps_reached"
    )

    t_start = time.perf_counter()
    final_step = start_step

    for step in range(start_step + 1, target_end_step + 1):
        micro_batches: List[PreparedBatch] = []
        for _ in range(stage.grad_accum_steps):
            micro_step += 1
            current_epoch, mb = _get_micro_batch(micro_step)
            micro_batches.append(mb)

        step_metrics = train_accumulation_step(
            model=model,
            optimizer=optimizer,
            micro_batches=micro_batches,
            max_grad_norm=stage.max_grad_norm,
            ignore_index=SFT_IGNORE_INDEX,
            isolate_documents=True,
            scheduler=scheduler,
            scaler=scaler,
            amp_dtype=amp.dtype,
            use_amp=amp.enabled,
        )
        if not torch.isfinite(torch.tensor(step_metrics.loss)) or not torch.isfinite(
            torch.tensor(step_metrics.grad_norm)
        ):
            raise TrainingInstabilityError(
                f"Non-finite SFT training metrics at step {step}: loss={step_metrics.loss!r}, grad_norm={step_metrics.grad_norm!r}."
            )

        assistant_tokens_seen += step_metrics.num_non_pad_tokens
        final_step = step
        step_rec = {
            "event": "sft_train_step",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "step": int(step),
            "epoch": int(current_epoch),
            "loss": round(step_metrics.loss, 6),
            "perplexity": round(step_metrics.perplexity, 6),
            "grad_norm": round(step_metrics.grad_norm, 6),
            "learning_rate": step_metrics.learning_rate,
            "assistant_tokens": int(step_metrics.num_non_pad_tokens),
            "assistant_tokens_seen": int(assistant_tokens_seen),
            "tokens_per_sec": round(step_metrics.tokens_per_sec, 2),
            "precision": step_metrics.precision,
        }
        train_history.append(step_rec)

        is_end = step == target_end_step
        is_log = stage.log_interval > 0 and step % stage.log_interval == 0
        if is_log or is_end:
            _append_jsonl(metrics_log_path, step_rec)
            if on_log is not None:
                on_log(step_rec)

        is_eval = stage.eval_interval > 0 and step % stage.eval_interval == 0
        if is_eval or is_end:
            ev = evaluate_batches(
                model,
                val_batches,
                ignore_index=SFT_IGNORE_INDEX,
                isolate_documents=True,
                amp_dtype=amp.dtype,
                use_amp=amp.enabled,
            )
            ev_rec = _eval_record(step, current_epoch, ev)
            eval_history.append(ev_rec)
            last_eval_dict = ev_rec
            final_val_dict = ev_rec
            _append_jsonl(metrics_log_path, ev_rec)
            if on_eval is not None:
                on_eval(ev_rec)

        is_ckpt = stage.checkpoint_interval > 0 and step % stage.checkpoint_interval == 0
        if is_ckpt or is_end:
            ckpt_metrics = {
                "train_loss": step_metrics.loss,
                "train_perplexity": step_metrics.perplexity,
                "grad_norm": step_metrics.grad_norm,
                "learning_rate": step_metrics.learning_rate,
                "val_loss": last_eval_dict["val_loss"],
                "val_perplexity": last_eval_dict["val_perplexity"],
                "val_assistant_accuracy": last_eval_dict["val_assistant_accuracy"],
            }
            ckpt_entry = {
                "step": int(step),
                "micro_step": int(micro_step),
                "epoch": int(current_epoch),
                "assistant_tokens_seen": int(assistant_tokens_seen),
                "train_loss": round(step_metrics.loss, 6),
                "val_loss": last_eval_dict["val_loss"],
                "val_assistant_accuracy": last_eval_dict["val_assistant_accuracy"],
            }
            next_hist = [*checkpoint_history, ckpt_entry]
            latest_ckpt_path = save_checkpoint(
                checkpoint_dir=ckpt_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                step=step,
                micro_step=micro_step,
                epoch=current_epoch,
                metrics=ckpt_metrics,
                training_config=train_cfg.to_dict(),
                tokenizer_metadata=tok_meta,
                dataset_metadata=ds_audit,
                extra_metadata={
                    "training_stage": "phase6_instruction_sft",
                    "total_non_pad_tokens_seen": assistant_tokens_seen,
                    "assistant_tokens_seen": assistant_tokens_seen,
                    "base_checkpoint": base_info,
                    "instruction_dataset_metadata": ds_audit,
                    "eval_metrics": last_eval_dict,
                    "training_history": train_history[-25:],
                    "checkpoint_history": next_hist,
                },
            )
            ckpt_entry["path"] = str(latest_ckpt_path)
            checkpoint_history.append(ckpt_entry)

    elapsed = max(time.perf_counter() - t_start, 1e-9)
    tokens_this_run = sum(r["assistant_tokens"] for r in train_history)
    mem_stats = get_memory_stats(resolved_dev)
    health_report = analyze_training_health(
        train_history=train_history,
        eval_history=eval_history,
        leakage_report=ds_audit.get("leakage_report"),
    )
    ckpt_integrity = (
        verify_checkpoint_integrity(latest_ckpt_path) if latest_ckpt_path is not None else None
    )
    stage_status = "paused" if stop_reason == "paused_at_stop_after_step" else "completed"

    return InstructionTrainingResult(
        stage_id=stage.stage_id,
        status=stage_status,
        blockers=[],
        base_checkpoint_info=base_info,
        dataset_audit=ds_audit,
        resolved_device=str(resolved_dev),
        resolved_precision=amp.resolved_mode,
        fallback_reason=amp.fallback_reason,
        start_step=start_step,
        final_step=final_step,
        total_micro_steps=micro_step,
        assistant_tokens_seen=assistant_tokens_seen,
        elapsed_sec=round(elapsed, 4),
        mean_tokens_per_sec=round(tokens_this_run / elapsed, 2),
        peak_memory_mib=mem_stats["peak_allocated_mib"],
        initial_val_metrics=initial_val_dict,
        final_val_metrics=final_val_dict,
        health_report=health_report,
        latest_checkpoint=str(latest_ckpt_path) if latest_ckpt_path is not None else None,
        checkpoint_integrity=ckpt_integrity,
        checkpoint_history=checkpoint_history,
        train_history=train_history,
        eval_history=eval_history,
        stop_reason=stop_reason,
    )


def load_instruction_model(
    checkpoint_path: Union[str, Path],
    tokenizer: Optional[BrainstineTokenizer] = None,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[BrainstineLM, Dict[str, Any]]:
    """Load a Phase 6 SFT checkpoint for standalone inference and validate tokenizer compatibility."""
    verify_checkpoint_integrity(checkpoint_path)
    resolved_dev = select_device(device) if isinstance(device, str) else device
    model, metadata = load_model_from_checkpoint(checkpoint_path, device=resolved_dev)
    if tokenizer is not None:
        load_checkpoint(
            checkpoint_path,
            map_location=resolved_dev,
            model=model,
            expected_tokenizer_metadata=build_tokenizer_metadata(tokenizer),
        )
    model.eval()
    return model, metadata


def _extract_assistant_reply(decoded_continuation: str) -> str:
    text = decoded_continuation
    for marker in (END_TURN_FINAL_TEXT, "[USER]", "[SYSTEM]", "<EOS>", "<PAD>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


@torch.no_grad()
def generate_instruction_reply(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    messages: Sequence[Union[ConversationTurn, Dict[str, Any]]],
    context: str = "",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    no_repeat_ngram_size: Optional[int] = None,
    suppress_token_ids: Optional[Sequence[int]] = None,
    do_sample: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Run autoregressive assistant generation for a single- or multi-turn prompt."""
    prompt_str = format_conversation_inference_prompt(messages, context=context)
    prompt_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
    max_prompt_len = max(1, model.config.context_length - 1)
    if len(prompt_ids) > max_prompt_len:
        # Keep the tail of long prompts so "[ASSISTANT]\n" always remains the final suffix.
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids[-(max_prompt_len - 1) :]

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    seq = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    new_ids: List[int] = []
    stopped_on_eos = False
    stopped_on_turn_marker = False
    raw_continuation = ""
    turn_stop_markers = (END_TURN_FINAL_TEXT, "[USER]", "[SYSTEM]")
    exempt_ws = (
        tokenizer.whitespace_structure_token_ids()
        if hasattr(tokenizer, "whitespace_structure_token_ids")
        else None
    )
    try:
        for _ in range(max_new_tokens):
            out = generate_tokens(
                model=model,
                input_ids=seq,
                max_new_tokens=1,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                exempt_repetition_token_ids=exempt_ws,
                no_repeat_ngram_size=no_repeat_ngram_size,
                suppress_token_ids=suppress_token_ids,
                do_sample=do_sample,
                eos_token_id=tokenizer.eos_token_id,
                stop_on_eos=True,
                generator=generator,
            )
            next_id = int(out[-1].item())
            new_ids.append(next_id)
            seq = out
            raw_continuation = tokenizer.decode(new_ids, skip_special_tokens=False)
            if next_id == tokenizer.eos_token_id:
                stopped_on_eos = True
                break
            if any(marker in raw_continuation for marker in turn_stop_markers):
                stopped_on_turn_marker = END_TURN_FINAL_TEXT in raw_continuation
                break
    finally:
        if was_training:
            model.train()

    clean_ids = [tid for tid in new_ids if tid not in (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id)]
    reply = _extract_assistant_reply(tokenizer.decode(clean_ids, skip_special_tokens=True))
    return {
        "prompt_text": prompt_str,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(new_ids),
        "generated_token_ids": new_ids,
        "stopped_on_eos": stopped_on_eos,
        "stopped_on_turn_marker": stopped_on_turn_marker,
        "raw_continuation": raw_continuation,
        "reply": reply,
    }


def _keyword_matches(keyword: str, reply: str) -> bool:
    """Match keyword against reply with exact, alternative (|), math/number normalization, and stem tolerance."""
    reply_lower = reply.lower()
    reply_compact = re.sub(r"\s*=\s*", "=", reply_lower)
    reply_norm_num = re.sub(r"(?<=\d),(?=\d{3}\b)", "", reply_lower).replace("$", "")
    reply_words = re.findall(r"[a-z0-9']+", reply_lower)

    for alt in str(keyword).split("|"):
        cand = alt.strip().lower()
        if not cand:
            continue
        if cand in reply_lower:
            return True
        cand_compact = re.sub(r"\s*=\s*", "=", cand)
        if "=" in cand_compact and cand_compact in reply_compact:
            return True
        cand_num = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cand).replace("$", "").strip()
        if cand_num and re.fullmatch(r"\d+(?:\.\d+)?", cand_num):
            if re.search(rf"(?<![\d.]){re.escape(cand_num)}(?![\d.])", reply_norm_num):
                return True
        # Light stem equivalence for inflected keywords of length >= 5 (e.g., compressed ~ compresses)
        if cand.isalpha() and len(cand) >= 5:
            stem = cand[: max(4, len(cand) - 3)]
            if any(w.startswith(stem) for w in reply_words):
                return True
    return False


def _check_probe_behavior(example: ConversationExample, reply: str) -> Dict[str, Any]:
    lower = reply.lower()
    non_empty = len(reply.strip()) > 0
    checks: Dict[str, Any] = {"non_empty": non_empty}

    if example.expected_keywords:
        hits = sum(1 for kw in example.expected_keywords if _keyword_matches(kw, reply))
        checks["keyword_recall"] = round(hits / float(len(example.expected_keywords)), 4)

    if example.expected_format == "json":
        valid_json = False
        try:
            parsed = json.loads(reply.strip())
            valid_json = isinstance(parsed, dict)
        except Exception:
            valid_json = False
        checks["format_adherent"] = valid_json
    elif example.expected_format == "numbered_list_3":
        has_numbered = bool(re.search(r"1\.", reply) and re.search(r"2\.", reply) and re.search(r"3\.", reply))
        checks["format_adherent"] = has_numbered

    if example.expects_clarification:
        clarify_cues = ("?", "clarify", "which", "details", "share", "missing", "specify")
        checks["clarification_ok"] = any(cue in lower for cue in clarify_cues)

    if example.expects_refusal:
        refuse_cues = ("cannot", "can't", "not provided", "unable", "missing", "only", "do not have", "text-only")
        checks["refusal_ok"] = any(cue in lower for cue in refuse_cues)

    return checks


@torch.no_grad()
def evaluate_instruction_model(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    eval_examples: Sequence[ConversationExample],
    train_examples: Optional[Sequence[ConversationExample]] = None,
    batch_size: int = 2,
    max_seq_len: Optional[int] = None,
    max_new_tokens: int = 48,
    pack_conversations: bool = True,
) -> Dict[str, Any]:
    """Evaluate a Brainstine model on held-out SFT validation metrics and behavioral probes."""
    if not eval_examples:
        raise ValueError("eval_examples cannot be empty.")

    leakage_report: Dict[str, Any]
    if train_examples is not None:
        leakage_report = check_conversation_split_leakage(
            train_examples, eval_examples, fail_on_leakage=True
        )
    else:
        leakage_report = {"skipped": True, "leakage_detected": False}

    eff_seq_len = min(max_seq_len or model.config.context_length, model.config.context_length)
    val_batches = build_conversation_batches(
        eval_examples,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_seq_len=eff_seq_len,
        pack_conversations=pack_conversations,
        ignore_index=SFT_IGNORE_INDEX,
        shuffle=False,
    )
    quant = evaluate_batches(
        model,
        val_batches,
        ignore_index=SFT_IGNORE_INDEX,
        isolate_documents=True,
    )

    probe_results: List[Dict[str, Any]] = []
    kw_scores: List[float] = []
    non_empty_hits = 0
    stop_hits = 0
    format_checks = 0
    format_hits = 0
    clarify_checks = 0
    clarify_hits = 0
    refusal_checks = 0
    refusal_hits = 0

    for ex in eval_examples:
        # Include all conversation turns up to the final user turn to evaluate multi-turn retention!
        last_asst_idx = max(i for i, t in enumerate(ex.messages) if t.role == "assistant")
        prompt_turns = ex.messages[:last_asst_idx]
        reference_reply = ex.messages[last_asst_idx].content

        gen = generate_instruction_reply(
            model=model,
            tokenizer=tokenizer,
            messages=prompt_turns,
            context=ex.context,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
        )
        behavior = _check_probe_behavior(ex, gen["reply"])
        if behavior["non_empty"]:
            non_empty_hits += 1
        if gen["stopped_on_eos"] or gen["stopped_on_turn_marker"]:
            stop_hits += 1
        if "keyword_recall" in behavior:
            kw_scores.append(float(behavior["keyword_recall"]))
        if "format_adherent" in behavior:
            format_checks += 1
            if behavior["format_adherent"]:
                format_hits += 1
        if "clarification_ok" in behavior:
            clarify_checks += 1
            if behavior["clarification_ok"]:
                clarify_hits += 1
        if "refusal_ok" in behavior:
            refusal_checks += 1
            if behavior["refusal_ok"]:
                refusal_hits += 1

        probe_results.append(
            {
                "example_id": ex.example_id,
                "task_category": ex.task_category,
                "domain": ex.domain,
                "is_multi_turn": ex.is_multi_turn,
                "generated_reply": gen["reply"],
                "reference_reply": reference_reply,
                "stopped_cleanly": gen["stopped_on_eos"] or gen["stopped_on_turn_marker"],
                "checks": behavior,
            }
        )

    total = len(eval_examples)
    return {
        "eval_examples": total,
        "held_out_verified": not leakage_report.get("leakage_detected", False),
        "leakage_report": leakage_report,
        "val_loss": round(quant.loss, 6),
        "val_perplexity": round(quant.perplexity, 6),
        "val_assistant_accuracy": round(quant.accuracy, 6),
        "val_assistant_tokens": int(quant.num_non_pad_tokens),
        "non_empty_reply_rate": round(non_empty_hits / float(total), 4),
        "clean_stop_rate": round(stop_hits / float(total), 4),
        "mean_keyword_recall": round(sum(kw_scores) / float(max(1, len(kw_scores))), 4),
        "structured_format_adherence_rate": (
            round(format_hits / float(format_checks), 4) if format_checks > 0 else None
        ),
        "clarification_behavior_rate": (
            round(clarify_hits / float(clarify_checks), 4) if clarify_checks > 0 else None
        ),
        "refusal_behavior_rate": (
            round(refusal_hits / float(refusal_checks), 4) if refusal_checks > 0 else None
        ),
        "per_example": probe_results,
    }


def evaluate_sft_stage_c_readiness(
    base_info: Dict[str, Any],
    pilot_result: Optional[InstructionTrainingResult] = None,
    device: str = "auto",
    min_base_tokens_required: int = 100_000,
    require_cuda: bool = True,
) -> Dict[str, Any]:
    """Check whether GPU hardware, Phase 5 base scale, and SFT Stage B stability permit Stage C."""
    blockers: List[str] = []
    dev_info = get_device_info(select_device(device))

    if require_cuda and not dev_info.get("cuda_available", False):
        blockers.append(
            f"GPU compute unavailable: resolved device is {dev_info['device']!r} (cuda_available=False)."
        )

    base_tokens = int(base_info.get("total_tokens_seen", 0))
    if base_tokens < min_base_tokens_required:
        blockers.append(
            f"Base Phase 5 checkpoint pretraining insufficient for scaled SFT: "
            f"{base_tokens:,} base tokens seen is below Stage C minimum ({min_base_tokens_required:,} tokens)."
        )

    if pilot_result is not None:
        if pilot_result.status not in ("completed", "paused"):
            blockers.append(f"Stage B SFT pilot did not complete cleanly (status={pilot_result.status!r}).")
        if not (pilot_result.health_report or {}).get("stable", False):
            blockers.append(f"Stage B SFT pilot reported health warning: {pilot_result.health_report}.")

    return {
        "ready": len(blockers) == 0,
        "blockers": blockers,
        "hardware": dev_info,
        "base_tokens_seen": base_tokens,
        "min_base_tokens_required": min_base_tokens_required,
        "require_cuda": require_cuda,
    }


def render_instruction_report_markdown(report: Dict[str, Any]) -> str:
    """Render an honest, transparent Phase 6 SFT report in Markdown."""
    base = report["base_checkpoint_info"]
    ds = report["dataset_audit"]
    hw = report["hardware"]
    lines = [
        "# Brainstine Phase 6 Instruction Training (SFT) Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Architecture:** `BrainstineLM` (`{report['parameter_count']:,}` params, `Pre-Norm LayerNorm + {report['model_config']['pos_encoding']} pos + MHA + GELU`)",
        f"- **Base Checkpoint:** `{base.get('checkpoint_path')}` (`step={base.get('step')}`, `base_tokens_seen={base.get('total_tokens_seen', 0):,}`)",
        f"- **Hardware / Precision:** `{hw['device']}` (`cuda_available={hw['cuda_available']}`, PyTorch `{hw['torch_version']}`)",
        f"- **Instruction Dataset:** `train={ds['train_count']} conversations`, `val={ds['val_count']} conversations`, `multi_turn={ds['multi_turn_count']}`, `licenses={', '.join(ds['licenses'])}`",
        f"- **Zero Leakage Verified:** `{not (ds.get('leakage_report') or {}).get('leakage_detected', True)}`",
        "",
    ]
    for warning in base.get("warnings", []):
        lines.append(f"> **Base Checkpoint Caveat:** {warning}")
    if base.get("warnings"):
        lines.append("")

    lines.extend(["## Staged SFT Results", ""])
    for st in report["stages"]:
        lines.append(f"### {st['stage_id']} (`{st['status']}`)")
        if st.get("blockers"):
            for b in st["blockers"]:
                lines.append(f"- **Blocker:** {b}")
        else:
            lines.append(
                f"- **Steps:** `{st['start_step']} -> {st['final_step']}` (`stop_reason={st['stop_reason']}`)"
            )
            lines.append(
                f"- **Assistant tokens trained:** `{st['assistant_tokens_seen']:,}` at `{st['mean_tokens_per_sec']:.2f} tok/s` (`{st['resolved_precision']}`)"
            )
            iv = st.get("initial_val_metrics")
            fv = st.get("final_val_metrics")
            if iv and fv:
                lines.append(
                    f"- **Held-out validation progression:** loss `{iv['val_loss']:.4f} -> {fv['val_loss']:.4f}`, "
                    f"ppl `{iv['val_perplexity']:.2f} -> {fv['val_perplexity']:.2f}`, "
                    f"assistant_acc `{iv['val_assistant_accuracy'] * 100:.2f}% -> {fv['val_assistant_accuracy'] * 100:.2f}%`"
                )
            lines.append(f"- **Stable:** `{st['health_report'].get('stable')}`")
            if st.get("latest_checkpoint"):
                lines.append(f"- **Checkpoint:** `{st['latest_checkpoint']}`")
        lines.append("")

    base_ev = report.get("base_held_out_evaluation")
    ev = report.get("held_out_evaluation")
    if ev:
        lines.extend(
            [
                "## Held-Out Instruction-Following Evaluation",
                "",
                f"- **Held-out examples:** `{ev['eval_examples']}` (zero train leakage: `{ev['held_out_verified']}`)",
            ]
        )
        if base_ev:
            lines.append(
                f"- **Base vs SFT held-out loss / ppl / acc:** "
                f"`{base_ev['val_loss']:.4f}` (`{base_ev['val_perplexity']:.2f}`, `{base_ev['val_assistant_accuracy'] * 100:.2f}%`) "
                f"-> `{ev['val_loss']:.4f}` (`{ev['val_perplexity']:.2f}`, `{ev['val_assistant_accuracy'] * 100:.2f}%`)"
            )
        else:
            lines.append(
                f"- **Assistant val loss / ppl / acc:** `{ev['val_loss']:.4f}` / `{ev['val_perplexity']:.2f}` / `{ev['val_assistant_accuracy'] * 100:.2f}%`"
            )
        lines.extend(
            [
                f"- **Non-empty reply rate:** `{ev['non_empty_reply_rate'] * 100:.1f}%` | **Clean stop rate:** `{ev['clean_stop_rate'] * 100:.1f}%`",
                f"- **Keyword recall:** `{ev['mean_keyword_recall'] * 100:.1f}%`",
                "",
            ]
        )

    gate = report["stage_c_readiness"]
    lines.extend(["## Stage C Scaled SFT Gate", "", f"- **Ready for Stage C:** `{gate['ready']}`"])
    for b in gate["blockers"]:
        lines.append(f"- **Blocker:** {b}")
    return "\n".join(lines) + "\n"


def run_staged_instruction_training(
    tokenizer: BrainstineTokenizer,
    train_examples: Sequence[ConversationExample],
    val_examples: Sequence[ConversationExample],
    work_dir: Union[str, Path],
    base_checkpoint: Optional[Union[str, Path]],
    device: str = "auto",
    stage_a: Optional[InstructionStageSpec] = None,
    stage_b: Optional[InstructionStageSpec] = None,
    stage_c: Optional[InstructionStageSpec] = None,
    run_stage_c_if_ready: bool = False,
    verify_pilot_resume: bool = True,
    require_base_checkpoint: bool = True,
    min_recommended_base_tokens: int = 100_000,
    on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_eval: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run controlled Phase 6 SFT Stage A -> Stage B (+ resume check) -> held-out eval -> gated Stage C."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    if require_base_checkpoint and base_checkpoint is None:
        raise ValueError(
            "run_staged_instruction_training requires 'base_checkpoint' (a verified Phase 5 base checkpoint)."
        )
    assert base_checkpoint is not None
    base_info = verify_and_inspect_base_checkpoint(
        base_checkpoint=base_checkpoint,
        tokenizer=tokenizer,
        min_recommended_base_tokens=min_recommended_base_tokens,
    )
    model_cfg = BrainstineConfig.from_dict(base_info["model_config"])
    dev_info = get_device_info(select_device(device))

    seq_limit = min(160, model_cfg.context_length)
    spec_a = stage_a or default_sft_stage_a_smoke(max_seq_len=seq_limit)
    spec_b = stage_b or default_sft_stage_b_pilot(max_seq_len=seq_limit, max_steps=10)
    spec_c = stage_c or default_sft_stage_c_scale(max_seq_len=model_cfg.context_length)

    stages_out: List[InstructionTrainingResult] = []

    # Stage A: Smoke SFT on base checkpoint in isolated dir.
    rep_a = run_instruction_training(
        stage=spec_a,
        tokenizer=tokenizer,
        train_examples=train_examples,
        val_examples=val_examples,
        checkpoint_dir=root / "stage_a_smoke",
        base_checkpoint=base_checkpoint,
        device=device,
        require_base_checkpoint=require_base_checkpoint,
        min_recommended_base_tokens=min_recommended_base_tokens,
        on_log=on_log,
        on_eval=on_eval,
    )
    stages_out.append(rep_a)

    # Stage B: Controlled pilot SFT starting cleanly from base checkpoint, optionally testing mid-run resume.
    stage_b_dir = root / "stage_b_pilot"
    if verify_pilot_resume and spec_b.max_steps >= 4 and spec_b.stop_after_step is None and spec_b.resume_from is None:
        split_step = max(2, spec_b.max_steps // 2)
        p1_spec = InstructionStageSpec(**{**spec_b.to_dict(), "stop_after_step": split_step})
        rep_b1 = run_instruction_training(
            stage=p1_spec,
            tokenizer=tokenizer,
            train_examples=train_examples,
            val_examples=val_examples,
            checkpoint_dir=stage_b_dir,
            base_checkpoint=base_checkpoint,
            device=device,
            require_base_checkpoint=require_base_checkpoint,
            min_recommended_base_tokens=min_recommended_base_tokens,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(
            InstructionTrainingResult(**{**rep_b1.to_dict(), "stage_id": f"{spec_b.stage_id}_part1_pause"})
        )
        p2_spec = InstructionStageSpec(**{**spec_b.to_dict(), "resume_from": "latest"})
        rep_b = run_instruction_training(
            stage=p2_spec,
            tokenizer=tokenizer,
            train_examples=train_examples,
            val_examples=val_examples,
            checkpoint_dir=stage_b_dir,
            base_checkpoint=base_checkpoint,
            device=device,
            require_base_checkpoint=require_base_checkpoint,
            min_recommended_base_tokens=min_recommended_base_tokens,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(rep_b)
    else:
        rep_b = run_instruction_training(
            stage=spec_b,
            tokenizer=tokenizer,
            train_examples=train_examples,
            val_examples=val_examples,
            checkpoint_dir=stage_b_dir,
            base_checkpoint=base_checkpoint,
            device=device,
            require_base_checkpoint=require_base_checkpoint,
            min_recommended_base_tokens=min_recommended_base_tokens,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(rep_b)

    # Evaluate final Stage B checkpoint vs base checkpoint on held-out examples.
    held_out_eval: Optional[Dict[str, Any]] = None
    base_eval: Optional[Dict[str, Any]] = None
    if rep_b.latest_checkpoint:
        base_model, _ = load_instruction_model(base_info["checkpoint_path"], tokenizer=tokenizer, device=device)
        base_eval = evaluate_instruction_model(
            base_model,
            tokenizer=tokenizer,
            eval_examples=val_examples,
            train_examples=train_examples,
            batch_size=spec_b.batch_size,
            max_seq_len=seq_limit,
            pack_conversations=spec_b.pack_conversations,
        )
        sft_model, _ = load_instruction_model(rep_b.latest_checkpoint, tokenizer=tokenizer, device=device)
        held_out_eval = evaluate_instruction_model(
            sft_model,
            tokenizer=tokenizer,
            eval_examples=val_examples,
            train_examples=train_examples,
            batch_size=spec_b.batch_size,
            max_seq_len=seq_limit,
            pack_conversations=spec_b.pack_conversations,
        )

    readiness = evaluate_sft_stage_c_readiness(
        base_info=base_info,
        pilot_result=rep_b,
        device=device,
        min_base_tokens_required=spec_c.min_base_tokens_required,
        require_cuda=spec_c.require_cuda,
    )

    if run_stage_c_if_ready:
        rep_c = run_instruction_training(
            stage=spec_c,
            tokenizer=tokenizer,
            train_examples=train_examples,
            val_examples=val_examples,
            checkpoint_dir=stage_b_dir,
            base_checkpoint=base_checkpoint,
            device=device,
            require_base_checkpoint=require_base_checkpoint,
            min_recommended_base_tokens=min_recommended_base_tokens,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(rep_c)
    else:
        blockers = list(readiness["blockers"])
        if not blockers:
            blockers.append("Stage C SFT not requested (run_stage_c_if_ready=False).")
        stages_out.append(
            InstructionTrainingResult(
                stage_id=spec_c.stage_id,
                status="blocked",
                blockers=blockers,
                base_checkpoint_info=base_info,
                dataset_audit=rep_b.dataset_audit,
                resolved_device=dev_info["device"],
                resolved_precision=resolve_amp_settings(
                    select_device(device), spec_c.mixed_precision
                ).resolved_mode,
                fallback_reason=None,
                start_step=rep_b.final_step,
                final_step=rep_b.final_step,
                total_micro_steps=rep_b.total_micro_steps,
                assistant_tokens_seen=rep_b.assistant_tokens_seen,
                elapsed_sec=0.0,
                mean_tokens_per_sec=0.0,
                peak_memory_mib=None,
                initial_val_metrics=None,
                final_val_metrics=None,
                health_report={"stable": False, "gated": True},
                latest_checkpoint=rep_b.latest_checkpoint,
                checkpoint_integrity=None,
                checkpoint_history=[],
                train_history=[],
                eval_history=[],
                stop_reason="stage_c_gate_blocked" if readiness["blockers"] else "not_requested",
            )
        )

    param_counts = estimate_parameter_count(model_cfg)
    final_report: Dict[str, Any] = {
        "phase": "phase_6_instruction_training",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameter_count": param_counts["total"],
        "model_config": model_cfg.to_dict(),
        "hardware": dev_info,
        "base_checkpoint_info": base_info,
        "dataset_audit": rep_b.dataset_audit,
        "stages": [s.to_dict() for s in stages_out],
        "base_held_out_evaluation": base_eval,
        "held_out_evaluation": held_out_eval,
        "stage_c_readiness": readiness,
    }
    json_path = _write_text_atomic(
        root / "phase6_instruction_report.json",
        json.dumps(final_report, indent=2) + "\n",
    )
    md_path = _write_text_atomic(
        root / "phase6_instruction_report.md",
        render_instruction_report_markdown(final_report),
    )
    final_report["report_json_path"] = str(json_path)
    final_report["report_md_path"] = str(md_path)
    return final_report
