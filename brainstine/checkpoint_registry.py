"""Brainstine Checkpoint Versioning, Integrity Verification & Promotion Registry.

Pure-Python module (zero torch dependency) implementing Section 14 guarantees:
  - Full reproducible metadata per checkpoint (config, dataset manifest SHA-256,
    architecture version, tokenizer/encoder version, training step, validation metrics).
  - Strict separation of `experimental` vs `production` tracks.
  - SHA-256 file integrity verification rejecting missing, resized, or tampered weights.
  - Regression-gated promotion: completing a training run never suffices for promotion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union


VALID_TRACKS: Tuple[str, ...] = ("experimental", "production")


def sha256_file(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


@dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    model_id: str
    model_version: str
    architecture_version: str
    modality: str
    track: str  # experimental | production
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_bytes: int
    training_step: int
    unique_tokens_or_samples: int
    tokenizer_or_encoder_version: str
    dataset_manifest_path: str
    dataset_manifest_sha256: str
    training_config: Dict[str, Any]
    validation_metrics: Dict[str, float]
    cross_split_leakage: int
    loading_test_passed: bool
    created_at_utc: str
    promoted_from: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_checkpoint_record(
    *,
    checkpoint_id: str,
    model_id: str,
    model_version: str,
    architecture_version: str,
    modality: str,
    checkpoint_file: Union[str, Path],
    training_step: int,
    unique_tokens_or_samples: int,
    tokenizer_or_encoder_version: str,
    dataset_manifest_file: Union[str, Path],
    training_config: Mapping[str, Any],
    validation_metrics: Mapping[str, float],
    cross_split_leakage: int = 0,
    loading_test_passed: bool = False,
    track: str = "experimental",
    notes: str = "",
) -> CheckpointRecord:
    if track not in VALID_TRACKS:
        raise ValueError(f"track must be one of {VALID_TRACKS}, got {track!r}")
    if training_step <= 0:
        raise ValueError("training_step must be positive for a trained checkpoint.")
    if unique_tokens_or_samples <= 0:
        raise ValueError("unique_tokens_or_samples must be positive.")

    cp = Path(checkpoint_file)
    if not cp.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {cp}")
    dm = Path(dataset_manifest_file)
    if not dm.is_file():
        raise FileNotFoundError(f"Dataset manifest file does not exist: {dm}")

    return CheckpointRecord(
        checkpoint_id=checkpoint_id,
        model_id=model_id,
        model_version=model_version,
        architecture_version=architecture_version,
        modality=modality,
        track=track,
        checkpoint_path=str(cp),
        checkpoint_sha256=sha256_file(cp),
        checkpoint_bytes=int(cp.stat().st_size),
        training_step=int(training_step),
        unique_tokens_or_samples=int(unique_tokens_or_samples),
        tokenizer_or_encoder_version=tokenizer_or_encoder_version,
        dataset_manifest_path=str(dm),
        dataset_manifest_sha256=sha256_file(dm),
        training_config=dict(training_config),
        validation_metrics={k: float(v) for k, v in validation_metrics.items()},
        cross_split_leakage=int(cross_split_leakage),
        loading_test_passed=bool(loading_test_passed),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        notes=notes,
    )


def verify_checkpoint_integrity(
    record: CheckpointRecord,
    *,
    base_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Verify physical file existence, size, SHA-256 hash, and dataset manifest hash."""
    root = Path(base_dir) if base_dir is not None else Path(".")
    cp = Path(record.checkpoint_path)
    if not cp.is_absolute():
        cp = root / cp
    dm = Path(record.dataset_manifest_path)
    if not dm.is_absolute():
        dm = root / dm

    errors: List[str] = []
    if not cp.is_file():
        errors.append(f"missing_checkpoint_file:{cp}")
    else:
        actual_size = int(cp.stat().st_size)
        if actual_size != int(record.checkpoint_bytes):
            errors.append(f"size_mismatch:expected={record.checkpoint_bytes},actual={actual_size}")
        actual_sha = sha256_file(cp)
        if actual_sha != record.checkpoint_sha256:
            errors.append(f"checkpoint_sha256_mismatch:expected={record.checkpoint_sha256},actual={actual_sha}")

    if not dm.is_file():
        errors.append(f"missing_dataset_manifest:{dm}")
    else:
        dm_sha = sha256_file(dm)
        if dm_sha != record.dataset_manifest_sha256:
            errors.append(f"dataset_manifest_sha256_mismatch:expected={record.dataset_manifest_sha256},actual={dm_sha}")

    if record.cross_split_leakage != 0:
        errors.append(f"cross_split_leakage_nonzero:{record.cross_split_leakage}")
    if not record.loading_test_passed:
        errors.append("loading_test_not_passed")

    return {"valid": len(errors) == 0, "checkpoint_id": record.checkpoint_id, "errors": errors}


def evaluate_promotion_gate(
    candidate: CheckpointRecord,
    baseline: Optional[CheckpointRecord],
    *,
    metric_directions: Mapping[str, str],  # {"val_loss": "lower", "accuracy": "higher"}
    min_primary_improvement: Optional[Tuple[str, float]] = None,
    base_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Refuse promotion unless integrity passes, zero regressions occur, and improvement is measurable."""
    integrity = verify_checkpoint_integrity(candidate, base_dir=base_dir)
    reasons: List[str] = []
    if not integrity["valid"]:
        reasons.extend(integrity["errors"])

    if not candidate.validation_metrics:
        reasons.append("missing_validation_metrics")

    if baseline is not None:
        if candidate.model_id != baseline.model_id or candidate.modality != baseline.modality:
            reasons.append("model_or_modality_mismatch_with_baseline")
        for metric_name, direction in metric_directions.items():
            if metric_name not in candidate.validation_metrics:
                reasons.append(f"missing_candidate_metric:{metric_name}")
                continue
            if metric_name not in baseline.validation_metrics:
                continue
            c_val = float(candidate.validation_metrics[metric_name])
            b_val = float(baseline.validation_metrics[metric_name])
            if direction == "lower":
                if c_val > b_val:
                    reasons.append(f"regression:{metric_name}({c_val:.4f}>{b_val:.4f})")
            elif direction == "higher":
                if c_val < b_val:
                    reasons.append(f"regression:{metric_name}({c_val:.4f}<{b_val:.4f})")
            else:
                reasons.append(f"invalid_metric_direction:{metric_name}:{direction}")

        if min_primary_improvement is not None:
            p_metric, min_delta = min_primary_improvement
            if p_metric in candidate.validation_metrics and p_metric in baseline.validation_metrics:
                direction = metric_directions.get(p_metric, "higher")
                c_val = float(candidate.validation_metrics[p_metric])
                b_val = float(baseline.validation_metrics[p_metric])
                gain = (b_val - c_val) if direction == "lower" else (c_val - b_val)
                if gain < float(min_delta):
                    reasons.append(f"insufficient_improvement:{p_metric}(gain={gain:.4f}<{min_delta:.4f})")
            else:
                reasons.append(f"missing_primary_metric:{p_metric}")

    return {
        "promote": len(reasons) == 0,
        "candidate_id": candidate.checkpoint_id,
        "baseline_id": baseline.checkpoint_id if baseline is not None else None,
        "integrity_valid": bool(integrity["valid"]),
        "blocking_reasons": reasons,
    }


def save_registry(
    registry_path: Union[str, Path],
    records: Mapping[str, CheckpointRecord],
) -> Dict[str, Any]:
    """Persist experimental & production checkpoint tracks atomically."""
    p = Path(registry_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    experimental = {k: v.to_dict() for k, v in records.items() if v.track == "experimental"}
    production = {k: v.to_dict() for k, v in records.items() if v.track == "production"}
    payload = {
        "registry_version": "brainstine_checkpoint_registry_v1",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experimental_count": len(experimental),
        "production_count": len(production),
        "experimental": experimental,
        "production": production,
    }
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return payload
