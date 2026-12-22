"""Phase 4 reproducible training, evaluation, leakage-check, and recovery engine.

Coordinates validated memory-mapped binary shards, tokenizer/model compatibility
checks, device-aware mixed precision (BF16/FP16/FP32 fallback), exact
data-cursor resumption, atomic v2 checkpoints, JSONL metric logging, and
train/validation leakage detection without ever loading full corpora into RAM.

Contains zero external LLM APIs, zero pretrained weights, and zero automatic
large-scale pretraining.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch

from .checkpoint import (
    CheckpointCompatibilityError,
    build_tokenizer_metadata,
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from .config import BrainstineConfig, TrainingConfig
from .dataset import (
    DatasetError,
    MANIFEST_FORMAT_VERSION,
    ShardedTokenDataset,
    compute_file_sha256,
    validate_dataset_dir,
)
from .model import BrainstineLM
from .tokenizer import BrainstineTokenizer
from .training import (
    AmpSettings,
    CosineWarmupScheduler,
    EvalMetrics,
    PreparedBatch,
    TrainingStepMetrics,
    prepare_causal_lm_batch,
    create_optimizer,
    create_scheduler,
    evaluate_batches,
    get_device_info,
    get_memory_stats,
    resolve_amp_settings,
    select_device,
    train_accumulation_step,
)


class TrainingInstabilityError(RuntimeError):
    """Raised when non-finite loss or gradient norms occur during pretraining."""


def _normalize_doc_hash(text: str) -> bytes:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).digest()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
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


def _verify_manifest_file(manifest_path: Union[str, Path], expected_split: str) -> Dict[str, Any]:
    path = Path(manifest_path)
    if not path.is_file():
        raise DatasetError(f"Manifest file not found: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Corrupt manifest JSON {path}: {exc}") from exc

    if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise DatasetError(
            f"Unsupported manifest format_version={manifest.get('format_version')!r} in {path}."
        )
    if "split" in manifest and manifest["split"] != expected_split:
        raise DatasetError(
            f"Manifest {path} declares split={manifest['split']!r}, expected {expected_split!r}."
        )
    return manifest


def _build_dataset_checksum_metadata(ds_dir: Path, train_manifest: Optional[str], val_manifest: Optional[str]) -> Dict[str, Any]:
    """Extract manifest and per-shard SHA-256 digests for checkpoint provenance."""
    out: Dict[str, Any] = {}
    manifest_path = ds_dir / "manifest.json"
    if manifest_path.is_file():
        out["manifest_sha256"] = compute_file_sha256(manifest_path)
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest_data = {}
        splits = manifest_data.get("splits") or {}
        if isinstance(splits, dict):
            shard_hashes: Dict[str, List[Dict[str, Any]]] = {}
            for split_name, entries in splits.items():
                if not isinstance(entries, list):
                    continue
                shard_hashes[split_name] = [
                    {
                        "filename": entry.get("filename"),
                        "sha256": entry.get("sha256"),
                        "num_tokens": entry.get("num_tokens"),
                    }
                    for entry in entries
                    if isinstance(entry, dict)
                ]
            out["shard_sha256s"] = shard_hashes
    if train_manifest and Path(train_manifest).is_file():
        out["train_manifest_sha256"] = compute_file_sha256(train_manifest)
    if val_manifest and Path(val_manifest).is_file():
        out["val_manifest_sha256"] = compute_file_sha256(val_manifest)
    return out


def _trim_batch_to_token_budget(
    batch: PreparedBatch,
    remaining_tokens: int,
    ignore_index: int,
) -> Tuple[PreparedBatch, int]:
    """Mask excess non-ignored target tokens so accumulated step never overshoots max_tokens."""
    non_pad = int((batch.targets != ignore_index).sum().item())
    if remaining_tokens < 0:
        remaining_tokens = 0
    if non_pad <= remaining_tokens:
        return batch, non_pad

    trimmed_targets = batch.targets.clone()
    if remaining_tokens == 0:
        trimmed_targets.fill_(ignore_index)
        return (
            PreparedBatch(
                input_ids=batch.input_ids[:0],
                targets=trimmed_targets[:0],
                attention_mask=batch.attention_mask[:0] if batch.attention_mask is not None else None,
                document_ids=batch.document_ids[:0] if batch.document_ids is not None else None,
            ),
            0,
        )

    valid_positions = (trimmed_targets != ignore_index).nonzero(as_tuple=False)
    excess_positions = valid_positions[remaining_tokens:]
    if excess_positions.numel() > 0:
        trimmed_targets[excess_positions[:, 0], excess_positions[:, 1]] = ignore_index

    keep_rows = (trimmed_targets != ignore_index).any(dim=1)
    if bool(keep_rows.all()):
        return (
            PreparedBatch(
                input_ids=batch.input_ids,
                targets=trimmed_targets,
                attention_mask=batch.attention_mask,
                document_ids=batch.document_ids,
            ),
            remaining_tokens,
        )
    return (
        PreparedBatch(
            input_ids=batch.input_ids[keep_rows],
            targets=trimmed_targets[keep_rows],
            attention_mask=batch.attention_mask[keep_rows] if batch.attention_mask is not None else None,
            document_ids=batch.document_ids[keep_rows] if batch.document_ids is not None else None,
        ),
        remaining_tokens,
    )


def check_split_leakage(
    dataset_dir: Union[str, Path],
    ngram_size: int = 16,
    max_ngrams_per_split: int = 100_000,
    fail_on_doc_overlap: bool = True,
) -> Dict[str, Any]:
    """Check for exact document-hash overlap and token n-gram overlap between train and val.

    Doc-level hash comparison runs whenever ``splits/train_docs.jsonl`` and
    ``splits/val_docs.jsonl`` exist. Token n-gram overlap runs directly against
    memory-mapped binary shards using a bounded sample window cap.
    """
    if ngram_size < 2:
        raise ValueError(f"ngram_size must be >= 2, got {ngram_size}.")

    ds_dir = Path(dataset_dir)
    report: Dict[str, Any] = {
        "dataset_dir": str(ds_dir),
        "doc_hash_check_performed": False,
        "train_doc_count": 0,
        "val_doc_count": 0,
        "doc_overlap_count": 0,
        "token_ngram_size": ngram_size,
        "train_ngrams_sampled": 0,
        "val_ngrams_sampled": 0,
        "token_ngram_overlap_count": 0,
        "token_ngram_overlap_rate_of_val": 0.0,
        "leakage_detected": False,
    }

    train_docs_path = ds_dir / "splits" / "train_docs.jsonl"
    val_docs_path = ds_dir / "splits" / "val_docs.jsonl"
    if train_docs_path.is_file() and val_docs_path.is_file():
        report["doc_hash_check_performed"] = True
        train_hashes: Set[bytes] = set()
        val_hashes: Set[bytes] = set()
        with train_docs_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get("text", "")
                if isinstance(text, str) and text.strip():
                    train_hashes.add(_normalize_doc_hash(text))
                    report["train_doc_count"] += 1
        with val_docs_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get("text", "")
                if isinstance(text, str) and text.strip():
                    val_hashes.add(_normalize_doc_hash(text))
                    report["val_doc_count"] += 1

        overlap_docs = len(train_hashes & val_hashes)
        report["doc_overlap_count"] = overlap_docs
        if overlap_docs > 0:
            report["leakage_detected"] = True
            if fail_on_doc_overlap:
                raise DatasetError(
                    f"Data leakage detected: {overlap_docs} identical normalized documents appear in both train and val splits."
                )

    def _collect_shard_ngrams(split: str) -> Set[bytes]:
        seen: Set[bytes] = set()
        with ShardedTokenDataset(ds_dir, split=split, seq_len=max(16, ngram_size)) as ds:
            if ds.num_tokens < ngram_size:
                return seen
            total_windows = ds.num_tokens - ngram_size + 1
            stride = max(1, total_windows // max(1, max_ngrams_per_split))
            chunk_tokens = max(4096, ngram_size * 64)
            pos = 0
            while pos < total_windows and len(seen) < max_ngrams_per_split:
                read_end = min(ds.num_tokens, pos + chunk_tokens + ngram_size - 1)
                tokens = ds.read_tokens(pos, read_end)
                limit = len(tokens) - ngram_size + 1
                for offset in range(0, max(0, limit), stride):
                    if len(seen) >= max_ngrams_per_split:
                        break
                    gram_bytes = ",".join(str(t) for t in tokens[offset : offset + ngram_size]).encode("ascii")
                    seen.add(hashlib.blake2b(gram_bytes, digest_size=8).digest())
                pos += chunk_tokens
        return seen

    train_ngrams = _collect_shard_ngrams("train")
    val_ngrams = _collect_shard_ngrams("val")
    overlap_ngrams = len(train_ngrams & val_ngrams)
    val_rate = (overlap_ngrams / float(len(val_ngrams))) if val_ngrams else 0.0

    report["train_ngrams_sampled"] = len(train_ngrams)
    report["val_ngrams_sampled"] = len(val_ngrams)
    report["token_ngram_overlap_count"] = overlap_ngrams
    report["token_ngram_overlap_rate_of_val"] = round(val_rate, 6)
    return report


class EpochBatchCursor:
    """Deterministic, statelessly resumable micro-batch cursor over a sharded dataset.

    Given a global 1-indexed ``micro_step``, computes the exact epoch and
    shuffled batch position so resumed training sees identical batches without
    storing shuffled index arrays in checkpoints.
    """

    def __init__(
        self,
        dataset: ShardedTokenDataset,
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
        include_remainder: bool = True,
        mask_cross_document_targets: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.include_remainder = bool(include_remainder)
        self.mask_cross_document_targets = bool(mask_cross_document_targets)

        total_seqs = dataset.num_full_sequences + (
            1 if (include_remainder and dataset.remainder_tokens >= 2) else 0
        )
        if total_seqs == 0:
            raise DatasetError(
                f"Split {dataset.split!r} in {dataset.dataset_dir} produced 0 sequences for seq_len={dataset.seq_len}."
            )
        self.total_sequences = total_seqs
        self.batches_per_epoch = math.ceil(total_seqs / float(batch_size))
        self._cached_epoch: Optional[int] = None
        self._cached_order: List[int] = []

    def _epoch_order(self, epoch_idx: int) -> List[int]:
        if self._cached_epoch == epoch_idx:
            return self._cached_order
        order = list(range(self.dataset.num_full_sequences))
        if self.shuffle and len(order) > 1:
            rng = random.Random(self.seed + epoch_idx)
            rng.shuffle(order)
        if self.include_remainder and self.dataset.remainder_tokens >= 2:
            # Index -1 sentinel represents the trailing remainder slice.
            order.append(-1)
        self._cached_epoch = epoch_idx
        self._cached_order = order
        return order

    def epoch_for_micro_step(self, micro_step: int) -> int:
        if micro_step <= 0:
            return 0
        return (micro_step - 1) // self.batches_per_epoch

    def get_batch(self, micro_step: int) -> PreparedBatch:
        if micro_step <= 0:
            raise ValueError(f"micro_step must be 1-indexed positive, got {micro_step}.")
        epoch_idx = (micro_step - 1) // self.batches_per_epoch
        batch_idx = (micro_step - 1) % self.batches_per_epoch
        order = self._epoch_order(epoch_idx)
        start = batch_idx * self.batch_size
        selected = order[start : start + self.batch_size]

        sequences: List[List[int]] = []
        for idx in selected:
            if idx >= 0:
                sequences.append(self.dataset.get_sequence(idx))
            else:
                tail_start = self.dataset.num_full_sequences * self.dataset.stride
                sequences.append(self.dataset.read_tokens(tail_start, self.dataset.num_tokens))

        return prepare_causal_lm_batch(
            sequences,
            pad_token_id=self.dataset.pad_token_id,
            max_seq_len=self.dataset.seq_len,
            eos_token_id=getattr(self.dataset, "eos_token_id", None),
            mask_cross_document_targets=self.mask_cross_document_targets,
        )


@dataclass
class TrainingRunResult:
    """Structured summary emitted when a training run completes or pauses cleanly."""

    start_step: int
    final_step: int
    final_epoch: int
    total_micro_steps: int
    total_non_pad_tokens_seen: int
    elapsed_sec: float
    mean_tokens_per_sec: float
    resolved_device: str
    resolved_precision: str
    fallback_reason: Optional[str]
    peak_memory_mib: Optional[float]
    initial_val_metrics: Optional[Dict[str, Any]]
    final_val_metrics: Optional[Dict[str, Any]]
    latest_checkpoint: Optional[str]
    metrics_log_path: Optional[str]
    summary_path: Optional[str]
    dataset_validation: Dict[str, Any]
    leakage_report: Dict[str, Any]
    train_history: List[Dict[str, Any]]
    eval_history: List[Dict[str, Any]]
    checkpoint_history: List[Dict[str, Any]] = field(default_factory=list)
    health_report: Dict[str, Any] = field(default_factory=dict)
    stop_reason: str = "completed"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _step_metrics_to_dict(
    step: int,
    epoch: int,
    metrics: TrainingStepMetrics,
    tokens_processed: int = 0,
) -> Dict[str, Any]:
    return {
        "event": "train_step",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": int(step),
        "epoch": int(epoch),
        "loss": round(metrics.loss, 6),
        "perplexity": round(metrics.perplexity, 6),
        "grad_norm": round(metrics.grad_norm, 6),
        "learning_rate": metrics.learning_rate,
        "num_tokens": metrics.num_tokens,
        "num_non_pad_tokens": metrics.num_non_pad_tokens,
        "tokens_processed": int(tokens_processed),
        "num_micro_batches": metrics.num_micro_batches,
        "step_time_sec": round(metrics.step_time_sec, 6),
        "tokens_per_sec": round(metrics.tokens_per_sec, 2),
        "precision": metrics.precision,
        "peak_memory_mib": round(metrics.peak_memory_mib, 2) if metrics.peak_memory_mib is not None else None,
    }


def analyze_training_health(
    train_history: Sequence[Dict[str, Any]],
    eval_history: Sequence[Dict[str, Any]],
    leakage_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Inspect loss curves, gradient norms, overfitting signals, and split leakage."""
    non_finite_steps: List[int] = []
    spike_steps: List[int] = []
    losses: List[float] = []

    for rec in train_history:
        step = int(rec.get("step", 0))
        loss = rec.get("loss")
        grad = rec.get("grad_norm")
        if (
            loss is None
            or grad is None
            or not math.isfinite(float(loss))
            or not math.isfinite(float(grad))
        ):
            non_finite_steps.append(step)
            continue
        loss_f = float(loss)
        if len(losses) >= 3:
            recent = sorted(losses[-5:])
            median = recent[len(recent) // 2]
            if median > 0.0 and loss_f > max(median * 2.5, median + 2.0):
                spike_steps.append(step)
        losses.append(loss_f)

    val_losses = [
        float(ev["val_loss"])
        for ev in eval_history
        if ev.get("val_loss") is not None and math.isfinite(float(ev["val_loss"]))
    ]
    consecutive_val_rises = 0
    for i in range(1, len(val_losses)):
        if val_losses[i] > val_losses[i - 1] + 1e-4:
            consecutive_val_rises += 1
        else:
            consecutive_val_rises = 0

    train_loss_delta = round(losses[-1] - losses[0], 6) if len(losses) >= 2 else None
    val_loss_delta = round(val_losses[-1] - val_losses[0], 6) if len(val_losses) >= 2 else None
    overfitting_detected = bool(
        consecutive_val_rises >= 2
        and train_loss_delta is not None
        and train_loss_delta < -0.05
    )
    leakage_detected = bool((leakage_report or {}).get("leakage_detected", False))
    non_finite_detected = len(non_finite_steps) > 0

    return {
        "non_finite_detected": non_finite_detected,
        "non_finite_steps": non_finite_steps,
        "loss_spike_steps": spike_steps,
        "consecutive_val_rises": consecutive_val_rises,
        "overfitting_detected": overfitting_detected,
        "leakage_detected": leakage_detected,
        "train_loss_delta": train_loss_delta,
        "val_loss_delta": val_loss_delta,
        "stable": not non_finite_detected and not leakage_detected and not overfitting_detected,
    }


def _eval_metrics_to_dict(step: int, epoch: int, metrics: EvalMetrics) -> Dict[str, Any]:
    return {
        "event": "eval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": int(step),
        "epoch": int(epoch),
        "val_loss": round(metrics.loss, 6),
        "val_perplexity": round(metrics.perplexity, 6),
        "val_accuracy": round(metrics.accuracy, 6),
        "val_correct_tokens": int(metrics.correct_tokens),
        "val_num_non_pad_tokens": int(metrics.num_non_pad_tokens),
        "eval_time_sec": round(metrics.eval_time_sec, 6),
        "eval_tokens_per_sec": round(metrics.tokens_per_sec, 2),
    }


def _validate_vocab_and_specials(
    model_config: BrainstineConfig,
    tokenizer: Optional[BrainstineTokenizer],
    train_ds: ShardedTokenDataset,
    val_ds: ShardedTokenDataset,
) -> None:
    if train_ds.vocab_size != model_config.vocab_size:
        raise DatasetError(
            f"Train dataset vocab_size ({train_ds.vocab_size}) does not match "
            f"model vocab_size ({model_config.vocab_size})."
        )
    if val_ds.vocab_size != model_config.vocab_size:
        raise DatasetError(
            f"Val dataset vocab_size ({val_ds.vocab_size}) does not match "
            f"model vocab_size ({model_config.vocab_size})."
        )
    if tokenizer is not None:
        if tokenizer.vocab_size != model_config.vocab_size:
            raise DatasetError(
                f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
                f"model vocab_size ({model_config.vocab_size})."
            )
        if tokenizer.pad_token_id != model_config.pad_token_id:
            raise DatasetError(
                f"Tokenizer pad_token_id ({tokenizer.pad_token_id}) != model ({model_config.pad_token_id})."
            )
        if tokenizer.bos_token_id != model_config.bos_token_id:
            raise DatasetError(
                f"Tokenizer bos_token_id ({tokenizer.bos_token_id}) != model ({model_config.bos_token_id})."
            )
        if tokenizer.eos_token_id != model_config.eos_token_id:
            raise DatasetError(
                f"Tokenizer eos_token_id ({tokenizer.eos_token_id}) != model ({model_config.eos_token_id})."
            )
        manifest_path = Path(train_ds.dataset_dir) / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            if not manifest.get("synthetic", False):
                manifest_tok = manifest.get("tokenizer") or {}
                tok_ver = int(getattr(tokenizer, "format_version", 2 if tokenizer.byte_fallback else 1))
                tok_sha = getattr(tokenizer, "vocab_sha256", None)
                man_sha = manifest_tok.get("vocab_sha256")
                sha_exact_match = bool(tok_sha and man_sha and man_sha == tok_sha)
                if tok_sha and man_sha != tok_sha:
                    raise DatasetError(
                        f"Dataset manifest vocab_sha256 ({man_sha!r}) != tokenizer ({tok_sha!r})."
                    )
                man_ver = manifest_tok.get("format_version")
                man_type = manifest_tok.get("tokenizer_type")
                if man_ver is None:
                    # Reconciled corpus_v2_20m manifests record tokenizer_type='brainstine_bpe_v3'
                    # and exact vocab_sha256 instead of duplicating format_version/special_tokens.
                    inferred_v3 = (man_type == "brainstine_bpe_v3" and tok_ver == 3 and sha_exact_match)
                    if not inferred_v3:
                        raise DatasetError(
                            f"Stale or incompatible dataset tokenizer format_version={man_ver!r} "
                            f"(expected {tok_ver}); re-shard corpus with current tokenizer."
                        )
                elif int(man_ver) != tok_ver:
                    raise DatasetError(
                        f"Stale or incompatible dataset tokenizer format_version={man_ver!r} "
                        f"(expected {tok_ver}); re-shard corpus with current tokenizer."
                    )
                man_specials = manifest_tok.get("special_tokens")
                if man_specials is not None and man_specials != tokenizer.special_tokens:
                    raise DatasetError(
                        f"Dataset manifest special_tokens {man_specials!r} do not match active tokenizer."
                    )
                if tok_ver >= 3 and man_specials is None and not sha_exact_match:
                    raise DatasetError(
                        "Dataset manifest missing v3 conversation special_tokens; re-shard with v3 tokenizer."
                    )


def run_training_pipeline(
    model_config: BrainstineConfig,
    training_config: TrainingConfig,
    dataset_dir: Optional[Union[str, Path]] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    tokenizer: Optional[BrainstineTokenizer] = None,
    resume_from: Optional[Union[str, Path]] = None,
    verify_checksums: bool = True,
    check_leakage: bool = True,
    max_val_batches: Optional[int] = None,
    stop_after_step: Optional[int] = None,
    reset_scheduler_on_resume: bool = False,
    on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_eval: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_checkpoint: Optional[Callable[[int, Path], None]] = None,
) -> TrainingRunResult:
    """Execute a complete, reproducible, resumable Brainstine training run.

    Validates shards, checks train/val leakage, verifies model/tokenizer/dataset
    compatibility, supports CUDA AMP (BF16/FP16) with graceful CPU fallback,
    logs metrics to JSONL, evaluates validation loss/perplexity/accuracy, and
    saves atomic v2 checkpoints with full recovery state.
    """
    effective_ds_dir = Path(dataset_dir or training_config.dataset_dir or "")
    if not str(effective_ds_dir) or str(effective_ds_dir) == ".":
        if dataset_dir is None and not training_config.dataset_dir:
            raise ValueError("dataset_dir must be supplied via argument or TrainingConfig.dataset_dir.")
    if training_config.seq_len > model_config.context_length:
        raise ValueError(
            f"training_config.seq_len ({training_config.seq_len}) exceeds "
            f"model_config.context_length ({model_config.context_length})."
        )

    effective_ckpt_dir = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else Path(training_config.checkpoint_dir)
        if training_config.checkpoint_dir
        else None
    )

    if training_config.train_manifest:
        _verify_manifest_file(training_config.train_manifest, "train")
    if training_config.val_manifest:
        _verify_manifest_file(training_config.val_manifest, "val")

    effective_tokenizer = tokenizer
    if effective_tokenizer is None and training_config.tokenizer_path:
        effective_tokenizer = BrainstineTokenizer.load(training_config.tokenizer_path)

    validation_report = validate_dataset_dir(
        effective_ds_dir,
        expected_vocab_size=model_config.vocab_size,
        verify_checksums=verify_checksums,
        verify_token_bounds=True,
    )
    leakage_report = (
        check_split_leakage(effective_ds_dir, fail_on_doc_overlap=True)
        if check_leakage
        else {"skipped": True}
    )

    device = select_device(training_config.device)
    amp: AmpSettings = resolve_amp_settings(device, training_config.mixed_precision)
    device_info = get_device_info(device)

    _seed_everything(training_config.seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer_meta = (
        build_tokenizer_metadata(effective_tokenizer) if effective_tokenizer is not None else {}
    )
    checksum_meta = _build_dataset_checksum_metadata(
        effective_ds_dir,
        training_config.train_manifest,
        training_config.val_manifest,
    )
    dataset_meta: Dict[str, Any] = {
        "dataset_dir": str(effective_ds_dir),
        "train_manifest": training_config.train_manifest,
        "val_manifest": training_config.val_manifest,
        "validation_summary": validation_report.get("splits", {}),
        "leakage_doc_overlap": leakage_report.get("doc_overlap_count"),
        "leakage_token_ngram_overlap": leakage_report.get("token_ngram_overlap_count"),
        **checksum_meta,
    }

    metrics_log_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    if effective_ckpt_dir is not None:
        effective_ckpt_dir.mkdir(parents=True, exist_ok=True)
        metrics_log_path = effective_ckpt_dir / "train_metrics.jsonl"
        summary_path = effective_ckpt_dir / "run_summary.json"

    t_run_start = time.perf_counter()
    train_history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []
    checkpoint_history: List[Dict[str, Any]] = []
    latest_ckpt_path: Optional[Path] = None
    initial_val_dict: Optional[Dict[str, Any]] = None
    final_val_dict: Optional[Dict[str, Any]] = None
    stop_reason = "max_steps_reached"

    with (
        ShardedTokenDataset(
            effective_ds_dir,
            split="train",
            seq_len=training_config.seq_len,
            expected_vocab_size=model_config.vocab_size,
            pad_token_id=model_config.pad_token_id,
        ) as train_ds,
        ShardedTokenDataset(
            effective_ds_dir,
            split="val",
            seq_len=training_config.seq_len,
            expected_vocab_size=model_config.vocab_size,
            pad_token_id=model_config.pad_token_id,
        ) as val_ds,
    ):
        _validate_vocab_and_specials(model_config, effective_tokenizer, train_ds, val_ds)
        cursor = EpochBatchCursor(
            dataset=train_ds,
            batch_size=training_config.batch_size,
            seed=training_config.seed,
            shuffle=True,
            include_remainder=True,
            mask_cross_document_targets=bool(training_config.isolate_documents),
        )

        # Keep validation batches small/bounded for pilot runs while remaining mmap-backed.
        val_batches: List[PreparedBatch] = []
        for idx, batch in enumerate(
            val_ds.iter_batches(
                batch_size=training_config.batch_size,
                shuffle=False,
                mask_cross_document_targets=bool(training_config.isolate_documents),
            )
        ):
            val_batches.append(batch)
            if max_val_batches is not None and (idx + 1) >= max_val_batches:
                break

        model = BrainstineLM(model_config).to(device)
        optimizer = create_optimizer(
            model,
            learning_rate=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
            betas=training_config.betas,
            eps=training_config.adam_eps,
        )
        scheduler = create_scheduler(optimizer, training_config)
        scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if amp.use_scaler and device.type == "cuda"
            else None
        )

        start_step = 0
        micro_step = 0
        current_epoch = 0
        total_tokens_seen = 0

        if resume_from is not None:
            if str(resume_from).lower() == "latest":
                if effective_ckpt_dir is None:
                    raise ValueError("resume_from='latest' requires checkpoint_dir.")
                resolved_ckpt = find_latest_checkpoint(effective_ckpt_dir)
                if resolved_ckpt is None:
                    raise FileNotFoundError(f"No checkpoints found in {effective_ckpt_dir}.")
            else:
                resolved_ckpt = Path(resume_from)

            verify_checkpoint_integrity(resolved_ckpt)
            ckpt_data = load_checkpoint(
                resolved_ckpt,
                map_location=device,
                model=model,
                optimizer=optimizer,
                scheduler=None if reset_scheduler_on_resume else scheduler,
                scaler=scaler,
                expected_tokenizer_metadata=tokenizer_meta or None,
                restore_rng=True,
            )
            start_step = int(ckpt_data.get("step", 0))
            micro_step = int(ckpt_data.get("micro_step", start_step * training_config.grad_accum_steps))
            current_epoch = int(ckpt_data.get("epoch", cursor.epoch_for_micro_step(micro_step)))
            if reset_scheduler_on_resume:
                # Explicitly re-horizon LR schedule for a continuation phase instead of
                # locking all remaining steps at the prior run's min_learning_rate.
                continuation_steps = max(1, training_config.max_steps - start_step)
                for grp in optimizer.param_groups:
                    grp["lr"] = float(training_config.learning_rate)
                scheduler = CosineWarmupScheduler(
                    optimizer=optimizer,
                    max_steps=continuation_steps,
                    warmup_steps=min(training_config.warmup_steps, continuation_steps),
                    min_learning_rate=training_config.min_learning_rate,
                    schedule=training_config.lr_schedule,
                    last_step=0,
                )
            extra = ckpt_data.get("extra_metadata") or {}
            total_tokens_seen = int(
                ckpt_data.get("total_tokens_seen", extra.get("total_non_pad_tokens_seen", 0))
            )
            prior_ckpts = extra.get("checkpoint_history")
            if isinstance(prior_ckpts, list):
                checkpoint_history = list(prior_ckpts)
            latest_ckpt_path = resolved_ckpt

        # Initial baseline evaluation (step start_step) before stepping.
        if val_batches:
            init_eval = evaluate_batches(
                model,
                val_batches,
                ignore_index=model_config.pad_token_id,
                isolate_documents=training_config.isolate_documents,
                amp_dtype=amp.dtype,
                use_amp=amp.enabled,
            )
            initial_val_dict = _eval_metrics_to_dict(start_step, current_epoch, init_eval)
            final_val_dict = initial_val_dict

        final_step = start_step
        consecutive_skipped_amp = 0
        last_step_metrics: Optional[TrainingStepMetrics] = None
        last_eval_metrics: Optional[Dict[str, Any]] = initial_val_dict
        target_end_step = (
            min(training_config.max_steps, int(stop_after_step))
            if stop_after_step is not None
            else training_config.max_steps
        )
        if stop_after_step is not None and int(stop_after_step) < training_config.max_steps:
            stop_reason = "paused_at_stop_after_step"

        max_tokens_budget = training_config.max_tokens
        if max_tokens_budget is not None and total_tokens_seen >= max_tokens_budget:
            stop_reason = "token_budget_already_reached"

        for step in range(start_step + 1, target_end_step + 1):
            if max_tokens_budget is not None and total_tokens_seen >= max_tokens_budget:
                stop_reason = "token_budget_reached"
                break
            micro_batches: List[PreparedBatch] = []
            step_tokens_accumulated = 0
            for _ in range(training_config.grad_accum_steps):
                if max_tokens_budget is not None:
                    remaining_budget = max_tokens_budget - (total_tokens_seen + step_tokens_accumulated)
                    if remaining_budget <= 0:
                        break
                    micro_step += 1
                    raw_mb = cursor.get_batch(micro_step)
                    clipped_mb, mb_tokens = _trim_batch_to_token_budget(
                        raw_mb,
                        remaining_tokens=remaining_budget,
                        ignore_index=model_config.pad_token_id,
                    )
                    if mb_tokens <= 0:
                        break
                    micro_batches.append(clipped_mb)
                    step_tokens_accumulated += mb_tokens
                else:
                    micro_step += 1
                    micro_batches.append(cursor.get_batch(micro_step))

            if not micro_batches:
                stop_reason = "token_budget_reached"
                break

            current_epoch = cursor.epoch_for_micro_step(micro_step)
            step_metrics = train_accumulation_step(
                model=model,
                optimizer=optimizer,
                micro_batches=micro_batches,
                max_grad_norm=training_config.max_grad_norm,
                ignore_index=model_config.pad_token_id,
                isolate_documents=training_config.isolate_documents,
                scheduler=scheduler,
                scaler=scaler,
                amp_dtype=amp.dtype,
                use_amp=amp.enabled,
            )
            if not math.isfinite(step_metrics.loss):
                raise TrainingInstabilityError(
                    f"Non-finite training loss detected at step {step}: loss={step_metrics.loss!r}."
                )
            if not math.isfinite(step_metrics.grad_norm):
                if step_metrics.optimizer_stepped or scaler is None:
                    raise TrainingInstabilityError(
                        f"Non-finite training state detected at step {step}: "
                        f"loss={step_metrics.loss!r}, grad_norm={step_metrics.grad_norm!r}."
                    )
                consecutive_skipped_amp += 1
                if consecutive_skipped_amp >= 10:
                    raise TrainingInstabilityError(
                        f"GradScaler skipped {consecutive_skipped_amp} consecutive steps due to non-finite gradients at step {step}."
                    )
            else:
                consecutive_skipped_amp = 0

            if step_metrics.optimizer_stepped:
                total_tokens_seen += step_metrics.num_non_pad_tokens
            final_step = step
            last_step_metrics = step_metrics

            step_record = _step_metrics_to_dict(
                step, current_epoch, step_metrics, tokens_processed=total_tokens_seen
            )
            step_record["optimizer_stepped"] = bool(step_metrics.optimizer_stepped)
            train_history.append(step_record)

            hit_token_budget = max_tokens_budget is not None and total_tokens_seen >= max_tokens_budget
            if hit_token_budget:
                stop_reason = "token_budget_reached"
            is_end = (step == target_end_step) or hit_token_budget
            is_log = training_config.log_interval > 0 and step % training_config.log_interval == 0
            if is_log or is_end:
                if metrics_log_path is not None:
                    _append_jsonl(metrics_log_path, step_record)
                if on_log is not None:
                    on_log(step_record)

            is_eval = training_config.eval_interval > 0 and step % training_config.eval_interval == 0
            if val_batches and (is_eval or is_end):
                ev = evaluate_batches(
                    model,
                    val_batches,
                    ignore_index=model_config.pad_token_id,
                    isolate_documents=training_config.isolate_documents,
                    amp_dtype=amp.dtype,
                    use_amp=amp.enabled,
                )
                ev_record = _eval_metrics_to_dict(step, current_epoch, ev)
                eval_history.append(ev_record)
                last_eval_metrics = ev_record
                final_val_dict = ev_record
                if metrics_log_path is not None:
                    _append_jsonl(metrics_log_path, ev_record)
                if on_eval is not None:
                    on_eval(ev_record)

            is_ckpt = (
                training_config.checkpoint_interval > 0
                and step % training_config.checkpoint_interval == 0
            )
            if effective_ckpt_dir is not None and (is_ckpt or is_end):
                ckpt_metrics: Dict[str, Any] = {
                    "train_loss": step_metrics.loss,
                    "train_perplexity": step_metrics.perplexity,
                    "grad_norm": step_metrics.grad_norm,
                    "learning_rate": step_metrics.learning_rate,
                }
                if last_eval_metrics is not None:
                    ckpt_metrics["val_loss"] = last_eval_metrics["val_loss"]
                    ckpt_metrics["val_perplexity"] = last_eval_metrics["val_perplexity"]
                    ckpt_metrics["val_accuracy"] = last_eval_metrics["val_accuracy"]

                expected_ckpt_path = effective_ckpt_dir / f"brainstine_step_{int(step):06d}.pt"
                ckpt_entry = {
                    "step": int(step),
                    "micro_step": int(micro_step),
                    "epoch": int(current_epoch),
                    "tokens_seen": int(total_tokens_seen),
                    "train_loss": round(step_metrics.loss, 6),
                    "val_loss": ckpt_metrics.get("val_loss"),
                    "learning_rate": float(step_metrics.learning_rate),
                    "path": str(expected_ckpt_path),
                }
                next_history = [*checkpoint_history, ckpt_entry]
                latest_ckpt_path = save_checkpoint(
                    checkpoint_dir=effective_ckpt_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    step=step,
                    micro_step=micro_step,
                    epoch=current_epoch,
                    metrics=ckpt_metrics,
                    training_config=training_config.to_dict(),
                    tokenizer_metadata=tokenizer_meta,
                    dataset_metadata=dataset_meta,
                    extra_metadata={
                        "total_non_pad_tokens_seen": total_tokens_seen,
                        "resolved_precision": amp.resolved_mode,
                        "resolved_device": str(device),
                        "checkpoint_history": next_history,
                    },
                )
                ckpt_entry["path"] = str(latest_ckpt_path)
                checkpoint_history.append(ckpt_entry)
                if on_checkpoint is not None:
                    on_checkpoint(step, latest_ckpt_path)

            if hit_token_budget:
                break

    elapsed = max(time.perf_counter() - t_run_start, 1e-9)
    tokens_this_run = sum(r["num_non_pad_tokens"] for r in train_history)
    mem_stats = get_memory_stats(device)
    health_report = analyze_training_health(
        train_history=train_history,
        eval_history=eval_history,
        leakage_report=leakage_report,
    )
    result = TrainingRunResult(
        start_step=start_step,
        final_step=final_step,
        final_epoch=current_epoch,
        total_micro_steps=micro_step,
        total_non_pad_tokens_seen=total_tokens_seen,
        elapsed_sec=round(elapsed, 4),
        mean_tokens_per_sec=round(tokens_this_run / elapsed, 2),
        resolved_device=str(device),
        resolved_precision=amp.resolved_mode,
        fallback_reason=amp.fallback_reason,
        peak_memory_mib=mem_stats["peak_allocated_mib"],
        initial_val_metrics=initial_val_dict,
        final_val_metrics=final_val_dict,
        latest_checkpoint=str(latest_ckpt_path) if latest_ckpt_path is not None else None,
        metrics_log_path=str(metrics_log_path) if metrics_log_path is not None else None,
        summary_path=str(summary_path) if summary_path is not None else None,
        dataset_validation=validation_report,
        leakage_report=leakage_report,
        train_history=train_history,
        eval_history=eval_history,
        checkpoint_history=checkpoint_history,
        health_report=health_report,
        stop_reason=stop_reason,
    )
    if summary_path is not None:
        _write_json_atomic(
            summary_path,
            {
                "model_config": model_config.to_dict(),
                "training_config": training_config.to_dict(),
                "device_info": device_info,
                "result": result.to_dict(),
            },
        )
    return result
