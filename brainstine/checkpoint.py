"""Safe, atomic checkpoint persistence for Brainstine Model Lab.

Saves model weights, model configuration, optional optimizer state, optional
scheduler state, training progress, and RNG states in a ``weights_only=True``-
compatible PyTorch bundle plus a human-readable ``.config.json`` sidecar.

Phase 2.1 uses ``CHECKPOINT_FORMAT_VERSION = 2`` (adds ``scheduler_state_dict``
and Python ``random`` RNG state) while remaining backward compatible with
existing ``format_version = 1`` checkpoints via automatic in-memory migration.

This module has zero dependency on Google Drive so it works locally, on CPU,
in CI, and on any cloud filesystem (including mounted Drive folders in Colab).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from .config import BrainstineConfig
from .model import BrainstineLM

CHECKPOINT_FORMAT_VERSION = 2
SUPPORTED_CHECKPOINT_VERSIONS: Tuple[int, ...] = (1, 2)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_COMPATIBILITY_FIELDS: Tuple[str, ...] = (
    "vocab_size",
    "context_length",
    "d_model",
    "n_layers",
    "n_heads",
    "d_ff",
    "bias",
    "tie_weights",
    "pos_encoding",
    "norm_eps",
)


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint is incompatible with a target model or format."""


def sanitize_checkpoint_name(name: str) -> str:
    """Convert an arbitrary checkpoint name into a safe single filename stem."""
    raw = name.strip()
    if not raw or raw in (".", ".."):
        raise ValueError(f"Invalid checkpoint name: {name!r}.")
    base = Path(raw).name
    if base.endswith(".pt"):
        base = base[:-3]
    sanitized = _SAFE_NAME_RE.sub("_", base).strip("._-")
    if not sanitized:
        raise ValueError(f"Checkpoint name {name!r} contains no valid filename characters.")
    return sanitized


def _cpu_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Detach and move all tensors in a state dict to CPU for portability."""
    result: Dict[str, Any] = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu().clone()
        elif isinstance(value, dict):
            result[key] = _cpu_state_dict(value)
        elif isinstance(value, list):
            result[key] = [
                item.detach().cpu().clone() if isinstance(item, torch.Tensor) else item
                for item in value
            ]
        else:
            result[key] = value
    return result


def _to_json_safe(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not data:
        return {}
    return json.loads(json.dumps(data))


def _serialize_python_rng() -> str:
    version, internal_state, gauss_next = random.getstate()
    return json.dumps([version, list(internal_state), gauss_next])


def _restore_python_rng(raw: str) -> None:
    version, internal_state, gauss_next = json.loads(raw)
    random.setstate((int(version), tuple(internal_state), gauss_next))


def build_tokenizer_metadata(tokenizer: Any) -> Dict[str, Any]:
    """Extract JSON-safe tokenizer compatibility metadata (specials + vocab hash) for checkpoints."""
    meta: Dict[str, Any] = {
        "vocab_size": int(tokenizer.vocab_size),
        "max_vocab_size": int(getattr(tokenizer, "max_vocab_size", tokenizer.vocab_size)),
        "byte_fallback": bool(getattr(tokenizer, "byte_fallback", False)),
        "format_version": int(
            getattr(
                tokenizer,
                "format_version",
                2 if getattr(tokenizer, "byte_fallback", False) else 1,
            )
        ),
        "special_tokens": dict(getattr(tokenizer, "special_tokens", {})),
        "pad_token_id": int(tokenizer.pad_token_id),
        "unk_token_id": int(tokenizer.unk_token_id),
        "bos_token_id": int(tokenizer.bos_token_id),
        "eos_token_id": int(tokenizer.eos_token_id),
    }
    for attr in ("system_token_id", "user_token_id", "assistant_token_id", "end_turn_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            meta[attr] = int(val)
    vocab_sha = getattr(tokenizer, "vocab_sha256", None)
    if isinstance(vocab_sha, str) and vocab_sha:
        meta["vocab_sha256"] = vocab_sha
    return meta


def migrate_checkpoint_dict(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """Migrate a v1/v2 checkpoint dictionary to include all current v2 fields."""
    version = checkpoint.get("format_version")
    if version == CHECKPOINT_FORMAT_VERSION:
        migrated = dict(checkpoint)
        migrated.setdefault("scaler_state_dict", None)
        migrated.setdefault("tokenizer_metadata", {})
        migrated.setdefault("dataset_metadata", {})
        migrated.setdefault("extra_metadata", {})
        migrated.setdefault(
            "total_tokens_seen",
            int((migrated.get("extra_metadata") or {}).get("total_non_pad_tokens_seen", 0)),
        )
        return migrated
    if version == 1:
        migrated = dict(checkpoint)
        migrated["format_version"] = CHECKPOINT_FORMAT_VERSION
        migrated["migrated_from_version"] = 1
        migrated.setdefault("scheduler_state_dict", None)
        migrated.setdefault("scaler_state_dict", None)
        migrated.setdefault("tokenizer_metadata", {})
        migrated.setdefault("dataset_metadata", {})
        migrated.setdefault("micro_step", int(migrated.get("step", 0)))
        migrated.setdefault("extra_metadata", {})
        migrated.setdefault("total_tokens_seen", 0)
        return migrated
    raise CheckpointCompatibilityError(
        f"Unsupported checkpoint format_version {version!r}; "
        f"supported versions: {SUPPORTED_CHECKPOINT_VERSIONS}."
    )


def verify_checkpoint_dir_safe_to_write(
    checkpoint_dir: Union[str, Path],
    *,
    allow_overwrite: bool = False,
    resuming: bool = False,
) -> None:
    """Protect existing trained checkpoints/evidence directories from accidental overwriting."""
    if allow_overwrite or resuming:
        return
    target = Path(checkpoint_dir)
    if not target.exists():
        return
    existing_artifacts = sorted(
        p.name
        for p in target.iterdir()
        if p.is_file()
        and (
            p.suffix == ".pt"
            or p.name in ("first_lm_training_evidence.json", "train_metrics.jsonl", "run_summary.json")
        )
    )
    if existing_artifacts:
        raise FileExistsError(
            f"Refusing to overwrite existing training artifacts in {target}: "
            f"{existing_artifacts[:5]}. Choose a new checkpoint directory, pass --resume-from, "
            "or explicitly enable overwrite."
        )


def save_checkpoint(
    checkpoint_dir: Union[str, Path],
    model: BrainstineLM,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    step: int = 0,
    micro_step: Optional[int] = None,
    epoch: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    tokenizer_metadata: Optional[Dict[str, Any]] = None,
    dataset_metadata: Optional[Dict[str, Any]] = None,
    name: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    overwrite: bool = True,
) -> Path:
    """Atomically save a Brainstine v2 checkpoint to ``checkpoint_dir``."""
    target_dir = Path(checkpoint_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = sanitize_checkpoint_name(name) if name is not None else f"brainstine_step_{int(step):06d}"
    pt_path = target_dir / f"{stem}.pt"
    if not overwrite and pt_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists and overwrite=False: {pt_path}"
        )
    tmp_pt_path = target_dir / f".{stem}.pt.tmp"
    cfg_path = target_dir / f"{stem}.config.json"

    saved_at_utc = datetime.now(timezone.utc).isoformat()
    model_config_dict = model.config.to_dict()
    safe_metrics = _to_json_safe(metrics)
    safe_training_cfg = _to_json_safe(training_config)
    safe_tokenizer_meta = _to_json_safe(tokenizer_metadata)
    safe_dataset_meta = _to_json_safe(dataset_metadata)
    safe_extra = _to_json_safe(extra_metadata)
    safe_scheduler_state = (
        _to_json_safe(scheduler.state_dict()) if scheduler is not None else None
    )
    safe_scaler_state = (
        _to_json_safe(scaler.state_dict())
        if scaler is not None and hasattr(scaler, "state_dict") and (not hasattr(scaler, "is_enabled") or scaler.is_enabled())
        else None
    )

    rng_state: Dict[str, Any] = {
        "torch_cpu": torch.get_rng_state().cpu(),
        "python_random": _serialize_python_rng(),
    }
    if torch.cuda.is_available():
        rng_state["torch_cuda"] = [state.cpu() for state in torch.cuda.get_rng_state_all()]

    arch_spec = {
        "family": "decoder_only_causal_transformer",
        "normalization": "pre_norm_layernorm",
        "pos_encoding": model.config.pos_encoding,
        "attention": "multi_head_causal_self_attention",
        "ffn_activation": "gelu",
        "tie_weights": bool(model.config.tie_weights),
    }

    payload: Dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": "brainstine_decoder_lm",
        "architecture_spec": arch_spec,
        "saved_at_utc": saved_at_utc,
        "step": int(step),
        "micro_step": int(step if micro_step is None else micro_step),
        "epoch": int(epoch),
        "total_tokens_seen": int(safe_extra.get("total_non_pad_tokens_seen", 0)),
        "parameter_count": int(model.num_parameters),
        "model_config": model_config_dict,
        "model_state_dict": _cpu_state_dict(model.state_dict()),
        "optimizer_state_dict": (
            _cpu_state_dict(optimizer.state_dict()) if optimizer is not None else None
        ),
        "scheduler_state_dict": safe_scheduler_state,
        "scaler_state_dict": safe_scaler_state,
        "metrics": safe_metrics,
        "training_config": safe_training_cfg,
        "tokenizer_metadata": safe_tokenizer_meta,
        "dataset_metadata": safe_dataset_meta,
        "rng_state": rng_state,
        "extra_metadata": safe_extra,
    }

    torch.save(payload, tmp_pt_path)
    tmp_pt_path.replace(pt_path)

    sidecar = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": "brainstine_decoder_lm",
        "architecture_spec": arch_spec,
        "saved_at_utc": saved_at_utc,
        "step": int(step),
        "micro_step": int(step if micro_step is None else micro_step),
        "epoch": int(epoch),
        "total_tokens_seen": int(safe_extra.get("total_non_pad_tokens_seen", 0)),
        "parameter_count": int(model.num_parameters),
        "has_optimizer_state": optimizer is not None,
        "has_scheduler_state": scheduler is not None,
        "has_scaler_state": safe_scaler_state is not None,
        "model_config": model_config_dict,
        "metrics": safe_metrics,
        "training_config": safe_training_cfg,
        "tokenizer_metadata": safe_tokenizer_meta,
        "dataset_metadata": safe_dataset_meta,
        "extra_metadata": safe_extra,
    }
    tmp_cfg_path = target_dir / f".{stem}.config.json.tmp"
    tmp_cfg_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    tmp_cfg_path.replace(cfg_path)

    return pt_path


def validate_checkpoint_compatibility(
    checkpoint: Dict[str, Any],
    model: Optional[BrainstineLM] = None,
    expected_tokenizer_metadata: Optional[Dict[str, Any]] = None,
) -> BrainstineConfig:
    """Validate checkpoint schema (v1 or v2) and optional model/tokenizer compatibility."""
    required_keys = {"format_version", "model_config", "model_state_dict"}
    missing = sorted(required_keys - set(checkpoint.keys()))
    if missing:
        raise CheckpointCompatibilityError(f"Checkpoint is missing required keys: {missing}.")

    version = checkpoint.get("format_version")
    if version not in SUPPORTED_CHECKPOINT_VERSIONS:
        raise CheckpointCompatibilityError(
            f"Unsupported checkpoint format_version {version!r}; "
            f"supported versions: {SUPPORTED_CHECKPOINT_VERSIONS}."
        )

    arch = checkpoint.get("architecture", "brainstine_decoder_lm")
    if arch != "brainstine_decoder_lm":
        raise CheckpointCompatibilityError(f"Unsupported checkpoint architecture: {arch!r}.")

    arch_spec = checkpoint.get("architecture_spec")
    if isinstance(arch_spec, dict):
        if arch_spec.get("normalization") not in (None, "pre_norm_layernorm"):
            raise CheckpointCompatibilityError(
                f"Incompatible checkpoint normalization {arch_spec.get('normalization')!r}; expected 'pre_norm_layernorm'."
            )
        if arch_spec.get("ffn_activation") not in (None, "gelu"):
            raise CheckpointCompatibilityError(
                f"Incompatible checkpoint FFN activation {arch_spec.get('ffn_activation')!r}; expected 'gelu'."
            )
        if arch_spec.get("attention") not in (None, "multi_head_causal_self_attention"):
            raise CheckpointCompatibilityError(
                f"Incompatible checkpoint attention {arch_spec.get('attention')!r}; expected 'multi_head_causal_self_attention'."
            )

    try:
        ckpt_config = BrainstineConfig.from_dict(checkpoint["model_config"])
    except Exception as exc:
        raise CheckpointCompatibilityError(f"Invalid checkpoint model_config: {exc}") from exc

    if expected_tokenizer_metadata:
        saved_tok = checkpoint.get("tokenizer_metadata") or {}
        if saved_tok:
            tok_mismatches: List[str] = []
            for key in (
                "vocab_size",
                "byte_fallback",
                "pad_token_id",
                "unk_token_id",
                "bos_token_id",
                "eos_token_id",
                "special_tokens",
                "vocab_sha256",
            ):
                if key in expected_tokenizer_metadata and key in saved_tok:
                    if saved_tok[key] != expected_tokenizer_metadata[key]:
                        tok_mismatches.append(
                            f"{key}: checkpoint={saved_tok[key]!r}, expected={expected_tokenizer_metadata[key]!r}"
                        )
            # Legacy v1/v2 checkpoints did not reserve [SYSTEM]/[USER]/[ASSISTANT]/[END_TURN] at 4..7.
            if (
                "special_tokens" in expected_tokenizer_metadata
                and "special_tokens" not in saved_tok
                and saved_tok.get("format_version", 2) != expected_tokenizer_metadata.get("format_version")
            ):
                tok_mismatches.append(
                    "special_tokens: legacy checkpoint lacks atomic v3 conversation special tokens "
                    "([SYSTEM], [USER], [ASSISTANT], [END_TURN]); re-shard and pretrain from scratch "
                    "using the v3 tokenizer."
                )
            if tok_mismatches:
                raise CheckpointCompatibilityError(
                    "Checkpoint tokenizer metadata is incompatible (re-train/migrate required when "
                    "special-token IDs or vocabulary hash change): " + "; ".join(tok_mismatches)
                )

    if model is not None:
        mismatches: List[str] = []
        for field in _COMPATIBILITY_FIELDS:
            expected = getattr(model.config, field)
            actual = getattr(ckpt_config, field)
            if expected != actual:
                mismatches.append(f"{field}: checkpoint={actual!r}, model={expected!r}")
        if mismatches:
            raise CheckpointCompatibilityError(
                "Checkpoint model configuration is incompatible with target model: "
                + "; ".join(mismatches)
            )

        ckpt_state = checkpoint["model_state_dict"]
        model_state = model.state_dict()
        if set(ckpt_state.keys()) != set(model_state.keys()):
            missing_keys = sorted(set(model_state.keys()) - set(ckpt_state.keys()))
            extra_keys = sorted(set(ckpt_state.keys()) - set(model_state.keys()))
            raise CheckpointCompatibilityError(
                f"State dict key mismatch (missing={missing_keys}, extra={extra_keys})."
            )
        for key, target_tensor in model_state.items():
            saved_tensor = ckpt_state[key]
            if tuple(saved_tensor.shape) != tuple(target_tensor.shape):
                raise CheckpointCompatibilityError(
                    f"Tensor shape mismatch for {key!r}: "
                    f"checkpoint={tuple(saved_tensor.shape)}, model={tuple(target_tensor.shape)}."
                )

    return ckpt_config


def verify_checkpoint_integrity(checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
    """Verify a checkpoint loads cleanly under ``weights_only=True`` with finite tensors."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    try:
        raw_checkpoint: Dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointCompatibilityError(f"Failed to load checkpoint {path}: {exc}") from exc
    ckpt_config = validate_checkpoint_compatibility(raw_checkpoint)
    migrated = migrate_checkpoint_dict(raw_checkpoint)

    non_finite_keys: List[str] = []
    tensor_count = 0
    for key, value in migrated["model_state_dict"].items():
        if isinstance(value, torch.Tensor):
            tensor_count += 1
            if value.is_floating_point() and not bool(torch.isfinite(value).all().item()):
                non_finite_keys.append(key)

    if non_finite_keys:
        raise CheckpointCompatibilityError(
            f"Checkpoint {path} contains non-finite values in: {non_finite_keys}."
        )

    return {
        "path": str(path),
        "valid": True,
        "format_version": migrated["format_version"],
        "step": int(migrated.get("step", 0)),
        "micro_step": int(migrated.get("micro_step", migrated.get("step", 0))),
        "epoch": int(migrated.get("epoch", 0)),
        "total_tokens_seen": int(migrated.get("total_tokens_seen", 0)),
        "tensor_count": tensor_count,
        "vocab_size": ckpt_config.vocab_size,
        "has_optimizer_state": migrated.get("optimizer_state_dict") is not None,
        "has_scheduler_state": migrated.get("scheduler_state_dict") is not None,
        "has_scaler_state": migrated.get("scaler_state_dict") is not None,
        "has_rng_state": bool(migrated.get("rng_state")),
        "has_tokenizer_metadata": bool(migrated.get("tokenizer_metadata")),
        "has_dataset_metadata": bool(migrated.get("dataset_metadata")),
    }


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
    model: Optional[BrainstineLM] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    expected_tokenizer_metadata: Optional[Dict[str, Any]] = None,
    restore_rng: bool = False,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a v1 or v2 checkpoint safely using ``weights_only=True`` and restore state."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    raw_checkpoint: Dict[str, Any] = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
    )
    validate_checkpoint_compatibility(
        raw_checkpoint,
        model=model,
        expected_tokenizer_metadata=expected_tokenizer_metadata,
    )
    checkpoint = migrate_checkpoint_dict(raw_checkpoint)

    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
        if model.config.tie_weights:
            model.lm_head.weight = model.token_emb.weight

    if optimizer is not None:
        opt_state = checkpoint.get("optimizer_state_dict")
        if opt_state is None:
            raise CheckpointCompatibilityError(
                "Optimizer state restoration was requested, but this checkpoint "
                "was saved without optimizer_state_dict."
            )
        optimizer.load_state_dict(opt_state)

    if scheduler is not None:
        sched_state = checkpoint.get("scheduler_state_dict")
        if sched_state is None:
            raise CheckpointCompatibilityError(
                "Scheduler state restoration was requested, but this checkpoint "
                "was saved without scheduler_state_dict (e.g., legacy v1 checkpoint)."
            )
        scheduler.load_state_dict(sched_state)

    if scaler is not None and (not hasattr(scaler, "is_enabled") or scaler.is_enabled()):
        scaler_state = checkpoint.get("scaler_state_dict")
        if scaler_state:
            scaler.load_state_dict(scaler_state)

    if restore_rng and isinstance(checkpoint.get("rng_state"), dict):
        rng_state = checkpoint["rng_state"]
        cpu_rng = rng_state.get("torch_cpu")
        if cpu_rng is not None:
            torch.set_rng_state(cpu_rng.cpu())
        py_rng = rng_state.get("python_random")
        if isinstance(py_rng, str):
            _restore_python_rng(py_rng)
        cuda_rng = rng_state.get("torch_cuda")
        if cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_rng])

    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[BrainstineLM, Dict[str, Any]]:
    """Construct a ``BrainstineLM`` from a checkpoint config and restore weights."""
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config = BrainstineConfig.from_dict(checkpoint["model_config"])
    model = BrainstineLM(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if model.config.tie_weights:
        model.lm_head.weight = model.token_emb.weight
    return model, checkpoint


def list_checkpoints(checkpoint_dir: Union[str, Path]) -> List[Path]:
    """Return sorted ``.pt`` checkpoint files inside ``checkpoint_dir``."""
    target_dir = Path(checkpoint_dir)
    if not target_dir.is_dir():
        return []
    return sorted(p for p in target_dir.glob("*.pt") if not p.name.startswith("."))


def find_latest_checkpoint(checkpoint_dir: Union[str, Path]) -> Optional[Path]:
    """Return the most recently modified ``.pt`` checkpoint in ``checkpoint_dir``."""
    candidates = list_checkpoints(checkpoint_dir)
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p.stat().st_mtime, p.name))
