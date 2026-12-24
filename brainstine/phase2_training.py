"""Brainstine Model Lab — Phase 2 Reliable Neural Language Model Training Workflow.

Extends the preserved Phase 1 training stack (``brainstine.engine``,
``brainstine.checkpoint``, ``brainstine.dataset``, ``brainstine.tokenizer``)
without changing model dimensions, tokenizer IDs, or checkpoint format.

Key invariants:
- Never bypasses failed dataset, tokenizer, hash, or leakage validation checks.
- Automatically detects exact continuation compatibility against a prior checkpoint:
  - Compatible -> ``run_mode="exact_continuation"`` (preserves weights & AdamW state).
  - Incompatible -> requires ``allow_transfer=True``, labels ``run_mode="transfer_or_reinit"``,
    records every incompatibility reason, and initializes a **fresh optimizer**.
- Records complete provenance metadata (SHA-256 hashes, config, environment,
  mode, step/token/loss/PPL/acc/throughput history) atomically to disk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

from .checkpoint import (
    CheckpointCompatibilityError,
    build_tokenizer_metadata,
    load_checkpoint,
    validate_checkpoint_compatibility,
    verify_checkpoint_integrity,
)
from .config import BrainstineConfig
from .dataset import compute_file_sha256, validate_dataset_dir
from .engine import TrainingRunResult, check_split_leakage, run_training_pipeline
from .model import BrainstineLM
from .tokenizer import BrainstineTokenizer
from .training import TrainingConfig


class Phase2ValidationError(RuntimeError):
    """Raised when any mandatory Phase 2 preflight validation check fails."""


@dataclass
class Phase2PreflightReport:
    """Verified preflight state prior to launching Phase 2 neural training."""

    timestamp_utc: str
    dataset_dir: str
    manifest_sha256: str
    expected_manifest_sha256: Optional[str]
    tokenizer_path: str
    tokenizer_file_sha256: str
    tokenizer_vocab_sha256: str
    expected_tokenizer_vocab_sha256: Optional[str]
    dataset_valid: bool
    leakage_detected: bool
    leakage_summary: Dict[str, Any]
    checkpoint_path: Optional[str]
    checkpoint_sha256: Optional[str]
    run_mode: str  # "fresh_init" | "exact_continuation" | "transfer_or_reinit"
    incompatibility_reasons: List[str] = field(default_factory=list)
    resume_step: int = 0
    reset_scheduler_on_resume: bool = False
    use_fresh_optimizer: bool = True
    environment: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _collect_environment_info() -> Dict[str, Any]:
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = None
    gpu_vram_gib = None
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        gpu_vram_gib = round(props.total_memory / float(1024 ** 3), 2)
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "gpu_vram_gib": gpu_vram_gib,
    }


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _safe_transfer_state_dict(
    target_model: BrainstineLM,
    saved_state: Dict[str, torch.Tensor],
) -> Tuple[List[str], List[str]]:
    """Copy shape-matching tensors only; report transferred and skipped keys."""
    model_state = target_model.state_dict()
    transferred: List[str] = []
    skipped: List[str] = []
    with torch.no_grad():
        for key, target_tensor in model_state.items():
            src = saved_state.get(key)
            if src is not None and tuple(src.shape) == tuple(target_tensor.shape):
                target_tensor.copy_(src.to(device=target_tensor.device, dtype=target_tensor.dtype))
                transferred.append(key)
            else:
                skipped.append(key)
    return transferred, skipped


def run_phase2_preflight(
    model_config: BrainstineConfig,
    training_config: TrainingConfig,
    tokenizer: BrainstineTokenizer,
    *,
    expected_manifest_sha256: Optional[str] = None,
    expected_tokenizer_vocab_sha256: Optional[str] = None,
    resume_from: Optional[Union[str, Path]] = None,
    allow_transfer: bool = False,
    ngram_leakage_size: int = 16,
    verify_shard_checksums: bool = True,
    verify_token_bounds: bool = True,
) -> Phase2PreflightReport:
    """Validate dataset, tokenizer, split isolation, and checkpoint compatibility.

    Never bypasses failed checks. Raises ``Phase2ValidationError`` on any
    hash mismatch, invalid shard, cross-split leakage, corrupt checkpoint, or
    incompatible checkpoint when ``allow_transfer=False``.
    """
    if not training_config.dataset_dir:
        raise Phase2ValidationError("training_config.dataset_dir is required for Phase 2 training.")
    if not training_config.tokenizer_path:
        raise Phase2ValidationError("training_config.tokenizer_path is required for Phase 2 training.")

    ds_dir = Path(training_config.dataset_dir)
    manifest_path = ds_dir / "manifest.json"
    tok_path = Path(training_config.tokenizer_path)

    if not manifest_path.is_file():
        raise Phase2ValidationError(f"Dataset manifest not found: {manifest_path}")
    if not tok_path.is_file():
        raise Phase2ValidationError(f"Tokenizer file not found: {tok_path}")

    # 1. Verify tokenizer hash & special-token compatibility with model config.
    tok_file_sha = compute_file_sha256(tok_path)
    tok_vocab_sha = str(getattr(tokenizer, "vocab_sha256", ""))
    if expected_tokenizer_vocab_sha256 and tok_vocab_sha != expected_tokenizer_vocab_sha256:
        raise Phase2ValidationError(
            f"Tokenizer vocab_sha256 mismatch: expected={expected_tokenizer_vocab_sha256}, "
            f"actual={tok_vocab_sha}."
        )
    if tokenizer.vocab_size != model_config.vocab_size:
        raise Phase2ValidationError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"model_config.vocab_size ({model_config.vocab_size})."
        )
    if tokenizer.pad_token_id != model_config.pad_token_id:
        raise Phase2ValidationError(
            f"pad_token_id mismatch: tokenizer={tokenizer.pad_token_id}, model={model_config.pad_token_id}."
        )
    if tokenizer.bos_token_id != model_config.bos_token_id:
        raise Phase2ValidationError(
            f"bos_token_id mismatch: tokenizer={tokenizer.bos_token_id}, model={model_config.bos_token_id}."
        )
    if tokenizer.eos_token_id != model_config.eos_token_id:
        raise Phase2ValidationError(
            f"eos_token_id mismatch: tokenizer={tokenizer.eos_token_id}, model={model_config.eos_token_id}."
        )

    # 2. Verify dataset manifest SHA-256 & shard integrity.
    manifest_sha = compute_file_sha256(manifest_path)
    if expected_manifest_sha256 and manifest_sha != expected_manifest_sha256:
        raise Phase2ValidationError(
            f"Dataset manifest SHA-256 mismatch: expected={expected_manifest_sha256}, "
            f"actual={manifest_sha}."
        )

    ds_validation = validate_dataset_dir(
        ds_dir,
        expected_vocab_size=tokenizer.vocab_size,
        verify_checksums=verify_shard_checksums,
        verify_token_bounds=verify_token_bounds,
    )
    if not ds_validation.get("valid", False):
        raise Phase2ValidationError(
            f"Dataset shard validation failed: {ds_validation.get('errors') or ds_validation}"
        )

    # 3. Verify zero cross-split contamination (train vs val / test).
    leakage = check_split_leakage(
        ds_dir,
        ngram_size=ngram_leakage_size,
        fail_on_doc_overlap=True,
    )
    if leakage.get("leakage_detected", False):
        raise Phase2ValidationError(f"Cross-split leakage detected: {leakage}")

    # 4. Also check doc-level three-way isolation if split JSONLs exist alongside shards.
    splits_dir = ds_dir.parent / "splits"
    doc_overlap: Dict[str, int] = {}
    if splits_dir.is_dir():
        split_hashes: Dict[str, set] = {}
        for split in ("train", "val", "test"):
            fp = splits_dir / f"{split}_docs.jsonl"
            if fp.is_file():
                s = set()
                for ln in fp.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        txt = json.loads(ln).get("text", "")
                        s.add(hashlib.sha256(" ".join(txt.lower().split()).encode("utf-8")).hexdigest())
                split_hashes[split] = s
        pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        for a, b in pairs:
            if a in split_hashes and b in split_hashes:
                cnt = len(split_hashes[a] & split_hashes[b])
                doc_overlap[f"{a}_{b}"] = cnt
                if cnt > 0:
                    raise Phase2ValidationError(
                        f"Three-way document overlap detected between {a} and {b}: {cnt} shared documents."
                    )
    leakage_summary = {**leakage, "three_way_doc_overlap": doc_overlap}

    # 5. Checkpoint integrity & exact continuation vs transfer/reinitialization check.
    run_mode = "fresh_init"
    incompatibility_reasons: List[str] = []
    ckpt_sha: Optional[str] = None
    ckpt_str: Optional[str] = None
    resume_step = 0
    reset_sched = False
    use_fresh_optimizer = True

    if resume_from is not None:
        ckpt_path = Path(resume_from)
        if not ckpt_path.is_file():
            raise Phase2ValidationError(f"Checkpoint not found: {ckpt_path}")
        ckpt_str = str(ckpt_path.resolve())
        integrity = verify_checkpoint_integrity(ckpt_path)
        if not integrity.get("valid", False):
            raise Phase2ValidationError(
                f"Checkpoint integrity check failed for {ckpt_path}: {integrity}"
            )
        ckpt_sha = compute_file_sha256(ckpt_path)
        raw_ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        resume_step = int(raw_ckpt.get("step", 0))

        expected_tok_meta = build_tokenizer_metadata(tokenizer)
        probe_model = BrainstineLM(model_config)
        try:
            validate_checkpoint_compatibility(
                raw_ckpt,
                model=probe_model,
                expected_tokenizer_metadata=expected_tok_meta,
            )
            run_mode = "exact_continuation"
            use_fresh_optimizer = False
            sched_state = raw_ckpt.get("scheduler_state_dict") or {}
            prev_max = int(sched_state.get("max_steps", resume_step))
            prev_cur = int(sched_state.get("current_step", resume_step))
            if training_config.max_steps > resume_step and prev_cur >= prev_max:
                reset_sched = True
        except CheckpointCompatibilityError as exc:
            incompatibility_reasons.append(str(exc))
            if not allow_transfer:
                raise Phase2ValidationError(
                    "Checkpoint is incompatible with target config/tokenizer and allow_transfer=False. "
                    f"Reason: {exc}"
                ) from exc
            run_mode = "transfer_or_reinit"
            use_fresh_optimizer = True
            reset_sched = True

    return Phase2PreflightReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        dataset_dir=str(ds_dir.resolve()),
        manifest_sha256=manifest_sha,
        expected_manifest_sha256=expected_manifest_sha256,
        tokenizer_path=str(tok_path.resolve()),
        tokenizer_file_sha256=tok_file_sha,
        tokenizer_vocab_sha256=tok_vocab_sha,
        expected_tokenizer_vocab_sha256=expected_tokenizer_vocab_sha256,
        dataset_valid=True,
        leakage_detected=False,
        leakage_summary=leakage_summary,
        checkpoint_path=ckpt_str,
        checkpoint_sha256=ckpt_sha,
        run_mode=run_mode,
        incompatibility_reasons=incompatibility_reasons,
        resume_step=resume_step,
        reset_scheduler_on_resume=reset_sched,
        use_fresh_optimizer=use_fresh_optimizer,
        environment=_collect_environment_info(),
    )


def run_phase2_training(
    model_config: BrainstineConfig,
    training_config: TrainingConfig,
    tokenizer: BrainstineTokenizer,
    *,
    expected_manifest_sha256: Optional[str] = None,
    expected_tokenizer_vocab_sha256: Optional[str] = None,
    resume_from: Optional[Union[str, Path]] = None,
    allow_transfer: bool = False,
    stop_after_step: Optional[int] = None,
    max_val_batches: Optional[int] = 24,
    on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_eval: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute a verified, provenance-tracked Phase 2 training run.

    When ``run_mode == "exact_continuation"``, resumes directly via
    ``run_training_pipeline`` preserving weights and AdamW optimizer state.
    When ``run_mode == "transfer_or_reinit"`` (only allowed if
    ``allow_transfer=True``), transfers any shape-matching weights into a new
    ``BrainstineLM`` and explicitly starts with a **fresh optimizer** and step 0.
    """
    preflight = run_phase2_preflight(
        model_config,
        training_config,
        tokenizer,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_tokenizer_vocab_sha256=expected_tokenizer_vocab_sha256,
        resume_from=resume_from,
        allow_transfer=allow_transfer,
    )

    ckpt_dir = Path(training_config.checkpoint_dir or "checkpoints/phase2_lm")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = ckpt_dir / "phase2_provenance.json"

    transferred_keys: List[str] = []
    skipped_keys: List[str] = []
    preloaded_model: Optional[BrainstineLM] = None
    pipeline_resume: Optional[str] = None

    if preflight.run_mode == "exact_continuation":
        pipeline_resume = preflight.checkpoint_path
    elif preflight.run_mode == "transfer_or_reinit" and preflight.checkpoint_path is not None:
        raw_ckpt = load_checkpoint(preflight.checkpoint_path, map_location="cpu")
        preloaded_model = BrainstineLM(model_config)
        transferred_keys, skipped_keys = _safe_transfer_state_dict(
            preloaded_model,
            raw_ckpt.get("model_state_dict", {}),
        )
        # Explicitly fresh optimizer & step 0 for transfer/reinit runs.
        pipeline_resume = None

    # Save preflight provenance before stepping so interrupted runs retain provenance.
    provenance: Dict[str, Any] = {
        "schema_version": "phase2_training_provenance_v1",
        "status": "running",
        "preflight": preflight.to_dict(),
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
        "transfer_details": {
            "applied": preflight.run_mode == "transfer_or_reinit",
            "fresh_optimizer_used": preflight.use_fresh_optimizer,
            "transferred_tensor_count": len(transferred_keys),
            "skipped_tensor_count": len(skipped_keys),
            "skipped_keys": skipped_keys,
        },
        "result": None,
    }
    _write_json_atomic(provenance_path, provenance)

    run_res: TrainingRunResult
    if preloaded_model is not None:
        # Transfer path: pass an initial seed checkpoint inside ckpt_dir? No — save
        # clean transfer seed checkpoint with NO optimizer state so run_training_pipeline
        # initializes a fresh optimizer while preserving exact interruption/recovery support!
        from .checkpoint import save_checkpoint
        from .training import create_optimizer

        fresh_opt = create_optimizer(
            preloaded_model,
            learning_rate=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
            betas=training_config.betas,
            eps=training_config.adam_eps,
        )
        seed_ckpt = save_checkpoint(
            ckpt_dir,
            model=preloaded_model,
            optimizer=fresh_opt,
            scheduler=None,
            step=0,
            metrics={"transfer_source": preflight.checkpoint_path, "run_mode": "transfer_or_reinit"},
            tokenizer_metadata=build_tokenizer_metadata(tokenizer),
            training_config=training_config.to_dict(),
            name="phase2_transfer_init",
        )
        run_res = run_training_pipeline(
            model_config=model_config,
            training_config=training_config,
            tokenizer=tokenizer,
            resume_from=str(seed_ckpt),
            reset_scheduler_on_resume=True,
            stop_after_step=stop_after_step,
            max_val_batches=max_val_batches,
            on_log=on_log,
            on_eval=on_eval,
        )
    else:
        run_res = run_training_pipeline(
            model_config=model_config,
            training_config=training_config,
            tokenizer=tokenizer,
            resume_from=pipeline_resume,
            reset_scheduler_on_resume=preflight.reset_scheduler_on_resume,
            stop_after_step=stop_after_step,
            max_val_batches=max_val_batches,
            on_log=on_log,
            on_eval=on_eval,
        )

    provenance["status"] = "completed"
    provenance["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["result"] = {
        "start_step": run_res.start_step,
        "final_step": run_res.final_step,
        "total_non_pad_tokens_seen": run_res.total_non_pad_tokens_seen,
        "stop_reason": run_res.stop_reason,
        "mean_tokens_per_sec": run_res.mean_tokens_per_sec,
        "initial_val_metrics": run_res.initial_val_metrics,
        "final_val_metrics": run_res.final_val_metrics,
        "latest_checkpoint": run_res.latest_checkpoint,
        "checkpoint_count": len(run_res.checkpoint_history),
        "health_report": run_res.health_report,
        "eval_history_count": len(run_res.eval_history),
    }
    _write_json_atomic(provenance_path, provenance)

    return {
        "provenance_path": str(provenance_path),
        "preflight": preflight.to_dict(),
        "run_result": run_res,
        "provenance": provenance,
    }
