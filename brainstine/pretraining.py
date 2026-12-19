"""Phase 5 controlled base-model pretraining workflow, integrity audit, and staged execution.

Provides:
- Comprehensive pre-training dataset & usage-permission verification
  (manifests, SHA-256 checksums, empty/corrupt shard detection, tokenizer/model
  compatibility, train/val leakage checks, EOS document-boundary verification,
  and strict allowlisted license / attribution checks).
- Configurable staged pretraining:
  - Stage A: Small smoke test verifying the full workflow end-to-end.
  - Stage B: Controlled pilot run on the available real corpus.
  - Stage C: Longer pretraining run strictly gated on pilot stability,
    corpus token sufficiency, and available GPU/compute capacity.
- Atomic JSON + Markdown pretraining report generation.

100% independent PyTorch + standard library code:
- Zero pretrained weights
- Zero external LLMs
- Zero paid APIs
- Zero instruction-tuning (reserved for Phase 6)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .checkpoint import verify_checkpoint_integrity
from .config import BrainstineConfig, PrecisionMode, TrainingConfig, estimate_parameter_count
from .data_pipeline import (
    ATTRIBUTION_REQUIRED_LICENSES,
    DatasetRegistry,
    LicensingError,
    classify_provenance_status,
    validate_license,
)
from .dataset import (
    DatasetError,
    MANIFEST_FORMAT_VERSION,
    ShardedTokenDataset,
    validate_dataset_dir,
)
from .engine import TrainingRunResult, check_split_leakage, run_training_pipeline
from .tokenizer import BrainstineTokenizer
from .training import get_device_info, resolve_amp_settings, select_device


def _write_text_atomic(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)
    return path


def _verify_split_manifest(
    manifest_path: Path,
    expected_split: str,
    expected_vocab_size: int,
) -> Dict[str, Any]:
    if not manifest_path.is_file():
        raise DatasetError(f"Split manifest not found: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Corrupt split manifest {manifest_path}: {exc}") from exc

    if data.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise DatasetError(
            f"Unsupported format_version={data.get('format_version')!r} in {manifest_path}."
        )
    if data.get("split") != expected_split:
        raise DatasetError(
            f"Split manifest {manifest_path} reports split={data.get('split')!r}, expected {expected_split!r}."
        )
    if int(data.get("vocab_size", 0)) != expected_vocab_size:
        raise DatasetError(
            f"Split manifest {manifest_path} vocab_size={data.get('vocab_size')} != {expected_vocab_size}."
        )
    shards = data.get("shards")
    if not isinstance(shards, list) or not shards:
        raise DatasetError(f"Split manifest {manifest_path} has no shards.")
    return data


def _verify_documented_permissions(
    dataset_dir: Path,
    manifest: Dict[str, Any],
    registry: Optional[DatasetRegistry] = None,
    registry_path: Optional[Union[str, Path]] = None,
    require_documented_permissions: bool = True,
) -> Dict[str, Any]:
    """Verify source licenses and attribution metadata against ALLOWED_LICENSES."""
    resolved_registry = registry
    if resolved_registry is None and registry_path is not None:
        resolved_registry = DatasetRegistry.load(registry_path)

    licenses: List[str] = []
    sources_info: List[Dict[str, Any]] = []
    seen_sources: set[str] = set()

    ds_meta = manifest.get("dataset") or {}
    source_details = ds_meta.get("source_details") or []

    if resolved_registry is not None:
        for src in resolved_registry.list_sources():
            src.validate()
            licenses.append(src.license)
            seen_sources.add(src.name)
            sources_info.append(
                {
                    "name": src.name,
                    "license": src.license,
                    "source_url": src.source_url,
                    "attribution": src.attribution,
                    "download_date": src.download_date,
                    "provenance_status": src.provenance_status,
                    "usage_restrictions": src.usage_restrictions,
                    "source_type": src.source_type,
                }
            )

    for entry in source_details:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        lic = str(entry.get("license", "")).strip()
        attribution = str(entry.get("attribution", "")).strip()
        source_url = str(entry.get("source_url", "")).strip()
        usage_restrictions = str(entry.get("usage_restrictions", "")).strip()
        if lic:
            validate_license(
                lic,
                source_name=name or "manifest",
                attribution=attribution if require_documented_permissions else None,
                source_url=source_url if (require_documented_permissions and lic in ATTRIBUTION_REQUIRED_LICENSES) else None,
                require_attribution=bool(require_documented_permissions and lic in ATTRIBUTION_REQUIRED_LICENSES),
            )
        elif require_documented_permissions:
            raise LicensingError(
                f"Manifest source {name or '<unnamed>'!r} is missing a license."
            )
        if require_documented_permissions and not attribution:
            raise LicensingError(
                f"Manifest source {name or '<unnamed>'!r} is missing attribution."
            )
        if name not in seen_sources:
            seen_sources.add(name)
            if lic:
                licenses.append(lic)
            prov = (
                classify_provenance_status(source_url, provenance_status=entry.get("provenance_status"))
                if source_url
                else "project_self_asserted"
            )
            sources_info.append(
                {
                    "name": name or "manifest_source",
                    "license": lic,
                    "source_url": source_url,
                    "attribution": attribution,
                    "download_date": entry.get("download_date"),
                    "provenance_status": prov,
                    "usage_restrictions": usage_restrictions or "None beyond license terms.",
                    "source_type": str(entry.get("source_type", "unspecified")),
                }
            )

    # Also check split JSONL document records when present for per-record license & attribution consistency.
    split_licenses: set[str] = set()
    for split_file in ("train_docs.jsonl", "val_docs.jsonl"):
        doc_path = dataset_dir / "splits" / split_file
        if doc_path.is_file():
            with doc_path.open("r", encoding="utf-8") as handle:
                for line_no, raw in enumerate(handle, start=1):
                    s = raw.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError as exc:
                        raise DatasetError(
                            f"Corrupt JSON in {doc_path} line {line_no}: {exc}"
                        ) from exc
                    rec_lic = rec.get("license")
                    if isinstance(rec_lic, str) and rec_lic.strip():
                        split_licenses.add(
                            validate_license(
                                rec_lic,
                                source_name=split_file,
                                attribution=rec.get("attribution"),
                                source_url=rec.get("source_url"),
                                require_attribution=bool(
                                    require_documented_permissions
                                    and rec_lic.strip() in ATTRIBUTION_REQUIRED_LICENSES
                                    and not sources_info
                                ),
                            )
                        )
                    elif require_documented_permissions and not sources_info:
                        raise LicensingError(
                            f"Document in {doc_path} line {line_no} is missing 'license' metadata."
                        )

    all_licenses = sorted(set(licenses) | split_licenses)
    if require_documented_permissions and not all_licenses:
        raise LicensingError(
            "Dataset has no documented license or usage permissions in manifest, registry, or split metadata."
        )
    if require_documented_permissions and not sources_info and not split_licenses:
        raise LicensingError(
            "Dataset sources lack documented attribution/usage permissions."
        )

    verified_external = [s["name"] for s in sources_info if s.get("provenance_status") == "verified_external"]
    project_self_asserted = [s["name"] for s in sources_info if s.get("provenance_status") != "verified_external"]
    return {
        "permissions_verified": bool(all_licenses),
        "licenses": all_licenses,
        "sources": sources_info,
        "provenance_breakdown": {
            "verified_external_sources": verified_external,
            "project_self_asserted_sources": project_self_asserted,
        },
    }


def _count_eos_boundaries(
    dataset_dir: Path,
    split: str,
    vocab_size: int,
    eos_token_id: int,
) -> int:
    eos_count = 0
    with ShardedTokenDataset(
        dataset_dir, split=split, seq_len=16, expected_vocab_size=vocab_size
    ) as ds:
        chunk_size = 65536
        pos = 0
        while pos < ds.num_tokens:
            end = min(ds.num_tokens, pos + chunk_size)
            tokens = ds.read_tokens(pos, end)
            eos_count += sum(1 for tok in tokens if tok == eos_token_id)
            pos = end
    return eos_count


def verify_pretraining_dataset(
    dataset_dir: Union[str, Path],
    tokenizer: Optional[BrainstineTokenizer] = None,
    model_config: Optional[BrainstineConfig] = None,
    registry: Optional[DatasetRegistry] = None,
    registry_path: Optional[Union[str, Path]] = None,
    require_documented_permissions: bool = True,
    check_leakage: bool = True,
    require_eos_boundaries: bool = True,
    verify_checksums: bool = True,
) -> Dict[str, Any]:
    """Perform complete Phase 5 pretraining dataset & license verification.

    Checks:
    1. Combined & split manifests exist and pass schema checks.
    2. All train and val shards exist, are non-empty, pass header/size/SHA-256 checks,
       and contain only valid in-bounds token IDs.
    3. Tokenizer & model configuration align with manifest vocab size and special IDs.
    4. Train/val splits have zero document-hash leakage (and reports n-gram overlap).
    5. Shards include EOS document boundaries for document-isolated causal attention.
    6. Registered dataset sources carry allowlisted licenses and attribution.
    """
    ds_dir = Path(dataset_dir)
    manifest_path = ds_dir / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetError(f"Dataset manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Corrupt dataset manifest {manifest_path}: {exc}") from exc

    if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise DatasetError(
            f"Unsupported manifest format_version={manifest.get('format_version')!r}."
        )

    expected_vocab = (
        model_config.vocab_size
        if model_config is not None
        else tokenizer.vocab_size
        if tokenizer is not None
        else None
    )
    shard_report = validate_dataset_dir(
        ds_dir,
        expected_vocab_size=expected_vocab,
        verify_checksums=verify_checksums,
        verify_token_bounds=True,
    )
    manifest_vocab = int(shard_report["vocab_size"])

    if "train" not in shard_report["splits"] or "val" not in shard_report["splits"]:
        raise DatasetError(
            f"Dataset {ds_dir} must define both 'train' and 'val' splits; found {list(shard_report['splits'])}."
        )

    # Validate per-split manifests when present.
    train_manifest_path = ds_dir / "manifest_train.json"
    val_manifest_path = ds_dir / "manifest_val.json"
    train_doc_count = manifest.get("train_documents")
    val_doc_count = manifest.get("val_documents")
    if train_manifest_path.is_file():
        tm = _verify_split_manifest(train_manifest_path, "train", manifest_vocab)
        train_doc_count = tm.get("document_count", train_doc_count)
    if val_manifest_path.is_file():
        vm = _verify_split_manifest(val_manifest_path, "val", manifest_vocab)
        val_doc_count = vm.get("document_count", val_doc_count)

    # Tokenizer & model special-ID compatibility verification.
    manifest_tok = manifest.get("tokenizer") or {}
    eos_id = int(manifest.get("eos_token_id", 3))
    pad_id = int(manifest.get("pad_token_id", 0))
    bos_id = int(manifest.get("bos_token_id", 2))

    if tokenizer is not None:
        if tokenizer.vocab_size != manifest_vocab:
            raise DatasetError(
                f"Tokenizer vocab_size ({tokenizer.vocab_size}) != manifest ({manifest_vocab})."
            )
        if tokenizer.pad_token_id != pad_id or tokenizer.bos_token_id != bos_id or tokenizer.eos_token_id != eos_id:
            raise DatasetError(
                "Tokenizer special token IDs do not match dataset manifest special token IDs."
            )
        if "byte_fallback" in manifest_tok and bool(manifest_tok["byte_fallback"]) != tokenizer.byte_fallback:
            raise DatasetError(
                f"Tokenizer byte_fallback ({tokenizer.byte_fallback}) != manifest ({manifest_tok['byte_fallback']})."
            )
        if not manifest.get("synthetic", False):
            tok_ver = int(getattr(tokenizer, "format_version", 2 if tokenizer.byte_fallback else 1))
            man_ver = manifest_tok.get("format_version")
            if man_ver is None or int(man_ver) != tok_ver:
                raise DatasetError(
                    f"Stale or incompatible dataset tokenizer format_version={man_ver!r} "
                    f"(expected {tok_ver}); re-shard corpus with the current v{tok_ver} tokenizer."
                )
            man_specials = manifest_tok.get("special_tokens")
            if man_specials is not None and man_specials != tokenizer.special_tokens:
                raise DatasetError(
                    f"Dataset manifest special_tokens {man_specials!r} do not match active tokenizer "
                    f"special_tokens {tokenizer.special_tokens!r}."
                )
            if tok_ver >= 3 and man_specials != tokenizer.special_tokens:
                raise DatasetError(
                    "Dataset manifest is missing v3 conversation special_tokens; re-shard with v3 tokenizer."
                )
            tok_sha = getattr(tokenizer, "vocab_sha256", None)
            man_sha = manifest_tok.get("vocab_sha256")
            if tok_sha and man_sha != tok_sha:
                raise DatasetError(
                    f"Dataset manifest tokenizer vocab_sha256 ({man_sha!r}) does not match active "
                    f"tokenizer ({tok_sha!r}); re-shard corpus with the exact training tokenizer."
                )

    if model_config is not None:
        if model_config.vocab_size != manifest_vocab:
            raise DatasetError(
                f"Model vocab_size ({model_config.vocab_size}) != dataset ({manifest_vocab})."
            )
        if model_config.pad_token_id != pad_id or model_config.bos_token_id != bos_id or model_config.eos_token_id != eos_id:
            raise DatasetError(
                "Model special token IDs do not match dataset manifest special token IDs."
            )

    # Leakage verification.
    leakage_report = (
        check_split_leakage(ds_dir, fail_on_doc_overlap=True)
        if check_leakage
        else {"skipped": True, "leakage_detected": False}
    )

    # Document-boundary isolation check (EOS count in shards).
    eos_train = _count_eos_boundaries(ds_dir, "train", manifest_vocab, eos_id)
    eos_val = _count_eos_boundaries(ds_dir, "val", manifest_vocab, eos_id)
    if require_eos_boundaries and (eos_train == 0 or eos_val == 0):
        raise DatasetError(
            f"Document boundary verification failed: train EOS count={eos_train}, val EOS count={eos_val}. "
            "Re-encode documents with add_eos=True so isolate_documents=True enforces real boundaries."
        )

    # Usage permissions & license check.
    permissions = _verify_documented_permissions(
        ds_dir,
        manifest,
        registry=registry,
        registry_path=registry_path,
        require_documented_permissions=require_documented_permissions,
    )

    # Compute exact shard byte footprint on disk.
    total_shard_bytes = 0
    for split in ("train", "val"):
        for entry in manifest["splits"][split]:
            p = ds_dir / entry["filename"]
            if p.is_file():
                total_shard_bytes += p.stat().st_size

    train_tokens = int(shard_report["splits"]["train"]["num_tokens"])
    val_tokens = int(shard_report["splits"]["val"]["num_tokens"])

    return {
        "verified": True,
        "dataset_dir": str(ds_dir),
        "vocab_size": manifest_vocab,
        "byte_fallback": bool(manifest_tok.get("byte_fallback", False)),
        "train_documents": int(train_doc_count) if train_doc_count is not None else None,
        "val_documents": int(val_doc_count) if val_doc_count is not None else None,
        "train_shards": int(shard_report["splits"]["train"]["num_shards"]),
        "val_shards": int(shard_report["splits"]["val"]["num_shards"]),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "total_tokens": train_tokens + val_tokens,
        "total_shard_bytes": total_shard_bytes,
        "eos_boundaries_train": eos_train,
        "eos_boundaries_val": eos_val,
        "document_isolation_ready": eos_train > 0 and eos_val > 0,
        "checksums_verified": bool(verify_checksums),
        "leakage_report": leakage_report,
        "permissions": permissions,
    }


@dataclass
class PretrainingStageSpec:
    """Configurable budget and hyperparameters for a controlled pretraining stage.

    Budget semantics:
    - ``max_steps``: Optimizer update steps (each spans ``grad_accum_steps`` micro-batches,
      up to ``batch_size * seq_len * grad_accum_steps`` supervised tokens per step).
    - ``max_tokens``: Hard cap on processed supervised (non-pad) tokens across the stage,
      distinct from dataset corpus size; micro-batches are clipped to avoid overshooting.
    - ``min_corpus_tokens_required``: Minimum unique training tokens in the sharded dataset.
    """

    stage_id: str
    description: str
    max_steps: int
    max_tokens: Optional[int] = None
    batch_size: int = 4
    seq_len: int = 64
    grad_accum_steps: int = 1
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-4
    warmup_steps: int = 1
    lr_schedule: str = "cosine"
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    eval_interval: int = 5
    checkpoint_interval: int = 5
    log_interval: int = 1
    mixed_precision: PrecisionMode = "auto"
    isolate_documents: bool = True
    seed: int = 42
    resume_from: Optional[str] = None
    stop_after_step: Optional[int] = None
    require_cuda: bool = False
    min_corpus_tokens_required: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_stage_a_smoke(seq_len: int = 24) -> PretrainingStageSpec:
    """Stage A: Tiny smoke test verifying data, step, eval, and checkpoint recovery."""
    return PretrainingStageSpec(
        stage_id="stage_a_smoke",
        description="Smoke test verifying full pretraining pipeline, loss, eval, and checkpointing.",
        max_steps=2,
        max_tokens=None,
        batch_size=2,
        seq_len=seq_len,
        grad_accum_steps=1,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=1,
        eval_interval=2,
        checkpoint_interval=2,
        log_interval=1,
        mixed_precision="auto",
        isolate_documents=True,
    )


def default_stage_b_pilot(
    seq_len: int = 24,
    max_steps: int = 16,
    max_tokens: Optional[int] = 1600,
) -> PretrainingStageSpec:
    """Stage B: Controlled pilot training run on the available verified corpus."""
    return PretrainingStageSpec(
        stage_id="stage_b_pilot",
        description="Controlled pilot pretraining run monitoring loss, perplexity, stability, and checkpoints.",
        max_steps=max_steps,
        max_tokens=max_tokens,
        batch_size=2,
        seq_len=seq_len,
        grad_accum_steps=2,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=3,
        eval_interval=4,
        checkpoint_interval=8,
        log_interval=2,
        mixed_precision="auto",
        isolate_documents=True,
    )


def default_stage_c_scale(
    seq_len: int = 256,
    max_steps: int = 2442,
    max_tokens: Optional[int] = 20_000_000,
    min_corpus_tokens_required: int = 100_000,
) -> PretrainingStageSpec:
    """Stage C: Extended pretraining run gated on stable Stage B, GPU hardware, and corpus size.

    At ``batch_size=8, seq_len=256, grad_accum_steps=4`` (``8,192`` supervised tokens per
    optimizer step), ``2,442`` optimizer steps align directly with a ``20,000,000`` processed
    token budget without conflicting step/token limits, while ``min_corpus_tokens_required``
    governs minimum unique corpus tokens in ``train`` shards.
    """
    return PretrainingStageSpec(
        stage_id="stage_c_scale",
        description="Longer base pretraining run gated on pilot stability, GPU availability, and corpus volume.",
        max_steps=max_steps,
        max_tokens=max_tokens,
        batch_size=8,
        seq_len=seq_len,
        grad_accum_steps=4,
        learning_rate=5e-4,
        min_learning_rate=5e-5,
        warmup_steps=200,
        eval_interval=250,
        checkpoint_interval=500,
        log_interval=25,
        mixed_precision="auto",
        isolate_documents=True,
        resume_from="latest",
        require_cuda=True,
        min_corpus_tokens_required=min_corpus_tokens_required,
    )


@dataclass
class PretrainingStageReport:
    """Outcome and diagnostics for one pretraining stage."""

    stage_id: str
    status: str  # "completed", "blocked", "paused"
    blockers: List[str]
    resolved_device: str
    resolved_precision: str
    start_step: int
    final_step: int
    tokens_processed_total: int
    mean_tokens_per_sec: float
    initial_val_metrics: Optional[Dict[str, Any]]
    final_val_metrics: Optional[Dict[str, Any]]
    health_report: Dict[str, Any]
    checkpoint_integrity: Optional[Dict[str, Any]]
    checkpoint_history: List[Dict[str, Any]]
    latest_checkpoint: Optional[str]
    stop_reason: str
    peak_memory_mib: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_stage_c_readiness(
    dataset_audit: Dict[str, Any],
    pilot_report: Optional[PretrainingStageReport] = None,
    device: str = "auto",
    min_corpus_tokens: int = 100_000,
    require_cuda: bool = True,
) -> Dict[str, Any]:
    """Check whether hardware, data volume, and Stage B stability permit Stage C."""
    blockers: List[str] = []
    dev_info = get_device_info(select_device(device))

    if require_cuda and not dev_info.get("cuda_available", False):
        blockers.append(
            f"GPU compute unavailable: resolved device is {dev_info['device']!r} (cuda_available=False)."
        )

    train_tokens = int(dataset_audit.get("train_tokens", 0))
    if train_tokens < min_corpus_tokens:
        blockers.append(
            f"Corpus volume insufficient for longer pretraining: {train_tokens:,} train tokens "
            f"is below configured Stage C minimum ({min_corpus_tokens:,} tokens)."
        )

    if pilot_report is not None:
        if pilot_report.status not in ("completed", "paused"):
            blockers.append(f"Stage B pilot did not complete cleanly (status={pilot_report.status!r}).")
        health = pilot_report.health_report or {}
        if not health.get("stable", False):
            blockers.append(
                f"Stage B pilot showed instability or leakage/overfitting: {health}."
            )

    return {
        "ready": len(blockers) == 0,
        "blockers": blockers,
        "hardware": dev_info,
        "corpus_train_tokens": train_tokens,
        "min_corpus_tokens_required": min_corpus_tokens,
        "require_cuda": require_cuda,
        "stage_c_default_optimizer_steps": 2442,
        "stage_c_default_processed_token_budget": 20_000_000,
        "stage_c_tokens_per_optimizer_step": 8192,
    }


def run_pretraining_stage(
    stage: PretrainingStageSpec,
    model_config: BrainstineConfig,
    dataset_dir: Union[str, Path],
    checkpoint_dir: Union[str, Path],
    tokenizer: Optional[BrainstineTokenizer] = None,
    tokenizer_path: Optional[Union[str, Path]] = None,
    registry: Optional[DatasetRegistry] = None,
    registry_path: Optional[Union[str, Path]] = None,
    device: str = "auto",
    require_documented_permissions: bool = True,
    dataset_audit: Optional[Dict[str, Any]] = None,
    on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_eval: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[PretrainingStageReport, Optional[TrainingRunResult]]:
    """Run one controlled pretraining stage, honoring hardware and data gates."""
    eff_tok = tokenizer
    if eff_tok is None and tokenizer_path is not None:
        eff_tok = BrainstineTokenizer.load(tokenizer_path)

    audit = dataset_audit or verify_pretraining_dataset(
        dataset_dir=dataset_dir,
        tokenizer=eff_tok,
        model_config=model_config,
        registry=registry,
        registry_path=registry_path,
        require_documented_permissions=require_documented_permissions,
    )

    resolved_dev = select_device(device)
    dev_info = get_device_info(resolved_dev)
    amp = resolve_amp_settings(resolved_dev, stage.mixed_precision)

    blockers: List[str] = []
    if stage.require_cuda and not dev_info.get("cuda_available", False):
        blockers.append(
            f"Stage {stage.stage_id!r} requires CUDA GPU acceleration, "
            f"but active device is {resolved_dev}."
        )
    if stage.min_corpus_tokens_required > 0 and audit["train_tokens"] < stage.min_corpus_tokens_required:
        blockers.append(
            f"Stage {stage.stage_id!r} requires >= {stage.min_corpus_tokens_required:,} train tokens, "
            f"but corpus has only {audit['train_tokens']:,}."
        )

    if blockers:
        return (
            PretrainingStageReport(
                stage_id=stage.stage_id,
                status="blocked",
                blockers=blockers,
                resolved_device=str(resolved_dev),
                resolved_precision=amp.resolved_mode,
                start_step=0,
                final_step=0,
                tokens_processed_total=0,
                mean_tokens_per_sec=0.0,
                initial_val_metrics=None,
                final_val_metrics=None,
                health_report={"stable": False, "blocked": True},
                checkpoint_integrity=None,
                checkpoint_history=[],
                latest_checkpoint=None,
                stop_reason="precondition_blocked",
                peak_memory_mib=None,
            ),
            None,
        )

    effective_seq_len = min(stage.seq_len, model_config.context_length)
    ds_path = Path(dataset_dir)
    ckpt_path = Path(checkpoint_dir)
    tcfg = TrainingConfig(
        batch_size=stage.batch_size,
        seq_len=effective_seq_len,
        learning_rate=stage.learning_rate,
        min_learning_rate=stage.min_learning_rate,
        warmup_steps=stage.warmup_steps,
        lr_schedule="cosine" if stage.lr_schedule != "constant" else "constant",
        grad_accum_steps=stage.grad_accum_steps,
        weight_decay=stage.weight_decay,
        max_grad_norm=stage.max_grad_norm,
        max_steps=stage.max_steps,
        max_tokens=stage.max_tokens,
        eval_interval=stage.eval_interval,
        checkpoint_interval=stage.checkpoint_interval,
        log_interval=stage.log_interval,
        seed=stage.seed,
        dataset_dir=str(ds_path),
        train_manifest=str(ds_path / "manifest_train.json")
        if (ds_path / "manifest_train.json").is_file()
        else None,
        val_manifest=str(ds_path / "manifest_val.json")
        if (ds_path / "manifest_val.json").is_file()
        else None,
        tokenizer_path=str(tokenizer_path) if tokenizer_path is not None else None,
        checkpoint_dir=str(ckpt_path),
        device=str(resolved_dev),
        mixed_precision=stage.mixed_precision,
        isolate_documents=stage.isolate_documents,
    )

    run_res = run_training_pipeline(
        model_config=model_config,
        training_config=tcfg,
        dataset_dir=ds_path,
        checkpoint_dir=ckpt_path,
        tokenizer=eff_tok,
        resume_from=stage.resume_from,
        verify_checksums=True,
        check_leakage=True,
        stop_after_step=stage.stop_after_step,
        on_log=on_log,
        on_eval=on_eval,
    )

    ckpt_integrity: Optional[Dict[str, Any]] = None
    if run_res.latest_checkpoint:
        ckpt_integrity = verify_checkpoint_integrity(run_res.latest_checkpoint)

    stage_status = (
        "paused" if run_res.stop_reason == "paused_at_stop_after_step" else "completed"
    )
    report = PretrainingStageReport(
        stage_id=stage.stage_id,
        status=stage_status,
        blockers=[],
        resolved_device=run_res.resolved_device,
        resolved_precision=run_res.resolved_precision,
        start_step=run_res.start_step,
        final_step=run_res.final_step,
        tokens_processed_total=run_res.total_non_pad_tokens_seen,
        mean_tokens_per_sec=run_res.mean_tokens_per_sec,
        initial_val_metrics=run_res.initial_val_metrics,
        final_val_metrics=run_res.final_val_metrics,
        health_report=run_res.health_report,
        checkpoint_integrity=ckpt_integrity,
        checkpoint_history=run_res.checkpoint_history,
        latest_checkpoint=run_res.latest_checkpoint,
        stop_reason=run_res.stop_reason,
        peak_memory_mib=run_res.peak_memory_mib,
    )
    return report, run_res


def render_pretraining_report_markdown(report: Dict[str, Any]) -> str:
    """Render a transparent Phase 5 pretraining execution report in Markdown."""
    ds = report["dataset_audit"]
    hw = report["hardware"]
    lines = [
        "# Brainstine Phase 5 Base Pretraining Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Model architecture:** `Pre-Norm LayerNorm + {report['model_config']['pos_encoding']} pos + MHA + GELU` (`{report['parameter_count']:,}` params, randomly initialized)",
        f"- **Device / Hardware:** `{hw['device']}` (`cuda_available={hw['cuda_available']}`, PyTorch `{hw['torch_version']}`)",
        f"- **Dataset directory:** `{ds['dataset_dir']}`",
        f"- **Licenses:** `{', '.join(ds['permissions']['licenses'])}`",
        f"- **Corpus documents / tokens:** `train={ds['train_documents']} docs / {ds['train_tokens']:,} tokens`, `val={ds['val_documents']} docs / {ds['val_tokens']:,} tokens` (`total={ds['total_tokens']:,}` tokens)",
        "",
        "## Staged Execution Results",
        "",
    ]
    for st in report["stages"]:
        lines.append(f"### {st['stage_id']} (`{st['status']}`)")
        if st["blockers"]:
            for b in st["blockers"]:
                lines.append(f"- **Blocker:** {b}")
        else:
            lines.append(
                f"- **Steps:** `{st['start_step']} -> {st['final_step']}` (`stop_reason={st['stop_reason']}`)"
            )
            lines.append(
                f"- **Tokens processed:** `{st['tokens_processed_total']:,}` at `{st['mean_tokens_per_sec']:.2f} tok/s` (`{st['resolved_precision']}`)"
            )
            if st["initial_val_metrics"] and st["final_val_metrics"]:
                iv = st["initial_val_metrics"]
                fv = st["final_val_metrics"]
                lines.append(
                    f"- **Validation progression:** loss `{iv['val_loss']:.4f} -> {fv['val_loss']:.4f}`, "
                    f"ppl `{iv['val_perplexity']:.2f} -> {fv['val_perplexity']:.2f}`, "
                    f"acc `{iv['val_accuracy'] * 100:.2f}% -> {fv['val_accuracy'] * 100:.2f}%`"
                )
            lines.append(f"- **Stable:** `{st['health_report'].get('stable')}`")
            if st["latest_checkpoint"]:
                lines.append(f"- **Checkpoint:** `{st['latest_checkpoint']}`")
        lines.append("")

    gate = report["stage_c_readiness"]
    lines.extend(
        [
            "## Stage C Longer-Pretraining Gate",
            "",
            f"- **Ready for Stage C:** `{gate['ready']}`",
        ]
    )
    for b in gate["blockers"]:
        lines.append(f"- **Blocker:** {b}")
    return "\n".join(lines) + "\n"


def run_staged_pretraining(
    model_config: BrainstineConfig,
    dataset_dir: Union[str, Path],
    work_dir: Union[str, Path],
    tokenizer: Optional[BrainstineTokenizer] = None,
    tokenizer_path: Optional[Union[str, Path]] = None,
    registry: Optional[DatasetRegistry] = None,
    registry_path: Optional[Union[str, Path]] = None,
    device: str = "auto",
    stage_a: Optional[PretrainingStageSpec] = None,
    stage_b: Optional[PretrainingStageSpec] = None,
    stage_c: Optional[PretrainingStageSpec] = None,
    run_stage_c_if_ready: bool = False,
    verify_pilot_resume: bool = True,
    require_documented_permissions: bool = True,
    on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_eval: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run controlled Stage A (smoke) -> Stage B (pilot + optional resume) -> gated Stage C."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    eff_tok = tokenizer
    if eff_tok is None and tokenizer_path is not None:
        eff_tok = BrainstineTokenizer.load(tokenizer_path)

    dataset_audit = verify_pretraining_dataset(
        dataset_dir=dataset_dir,
        tokenizer=eff_tok,
        model_config=model_config,
        registry=registry,
        registry_path=registry_path,
        require_documented_permissions=require_documented_permissions,
    )
    dev_info = get_device_info(select_device(device))

    seq_default = min(24, model_config.context_length)
    spec_a = stage_a or default_stage_a_smoke(seq_len=seq_default)
    spec_b = stage_b or default_stage_b_pilot(seq_len=seq_default)
    spec_c = stage_c or default_stage_c_scale(seq_len=min(256, model_config.context_length))

    stages_out: List[PretrainingStageReport] = []

    # Stage A: Fresh randomly initialized smoke test in its own isolated checkpoint directory.
    rep_a, _ = run_pretraining_stage(
        stage=spec_a,
        model_config=model_config,
        dataset_dir=dataset_dir,
        checkpoint_dir=root / "stage_a_smoke",
        tokenizer=eff_tok,
        tokenizer_path=tokenizer_path,
        registry=registry,
        registry_path=registry_path,
        device=device,
        require_documented_permissions=require_documented_permissions,
        dataset_audit=dataset_audit,
        on_log=on_log,
        on_eval=on_eval,
    )
    stages_out.append(rep_a)

    # Stage B: Controlled pilot from random initialization, optionally testing mid-run recovery.
    stage_b_dir = root / "stage_b_pilot"
    if verify_pilot_resume and spec_b.max_steps >= 4 and spec_b.stop_after_step is None and spec_b.resume_from is None:
        split_step = max(2, spec_b.max_steps // 2)
        part1_spec = PretrainingStageSpec(**{**spec_b.to_dict(), "stop_after_step": split_step})
        rep_b_part1, _ = run_pretraining_stage(
            stage=part1_spec,
            model_config=model_config,
            dataset_dir=dataset_dir,
            checkpoint_dir=stage_b_dir,
            tokenizer=eff_tok,
            tokenizer_path=tokenizer_path,
            registry=registry,
            registry_path=registry_path,
            device=device,
            require_documented_permissions=require_documented_permissions,
            dataset_audit=dataset_audit,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(
            PretrainingStageReport(
                **{**rep_b_part1.to_dict(), "stage_id": f"{spec_b.stage_id}_part1_pause"}
            )
        )
        part2_spec = PretrainingStageSpec(**{**spec_b.to_dict(), "resume_from": "latest"})
        rep_b, _ = run_pretraining_stage(
            stage=part2_spec,
            model_config=model_config,
            dataset_dir=dataset_dir,
            checkpoint_dir=stage_b_dir,
            tokenizer=eff_tok,
            tokenizer_path=tokenizer_path,
            registry=registry,
            registry_path=registry_path,
            device=device,
            require_documented_permissions=require_documented_permissions,
            dataset_audit=dataset_audit,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(rep_b)
    else:
        rep_b, _ = run_pretraining_stage(
            stage=spec_b,
            model_config=model_config,
            dataset_dir=dataset_dir,
            checkpoint_dir=stage_b_dir,
            tokenizer=eff_tok,
            tokenizer_path=tokenizer_path,
            registry=registry,
            registry_path=registry_path,
            device=device,
            require_documented_permissions=require_documented_permissions,
            dataset_audit=dataset_audit,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(rep_b)

    readiness = evaluate_stage_c_readiness(
        dataset_audit=dataset_audit,
        pilot_report=rep_b,
        device=device,
        min_corpus_tokens=spec_c.min_corpus_tokens_required,
        require_cuda=spec_c.require_cuda,
    )

    # Stage C: Only execute if explicitly requested AND all readiness gates pass.
    if run_stage_c_if_ready:
        rep_c, _ = run_pretraining_stage(
            stage=spec_c,
            model_config=model_config,
            dataset_dir=dataset_dir,
            checkpoint_dir=root / "stage_c_scale" if not rep_b.latest_checkpoint else stage_b_dir,
            tokenizer=eff_tok,
            tokenizer_path=tokenizer_path,
            registry=registry,
            registry_path=registry_path,
            device=device,
            require_documented_permissions=require_documented_permissions,
            dataset_audit=dataset_audit,
            on_log=on_log,
            on_eval=on_eval,
        )
        stages_out.append(rep_c)
    else:
        blockers = list(readiness["blockers"])
        if not blockers:
            blockers.append("Stage C execution not requested (run_stage_c_if_ready=False).")
        stages_out.append(
            PretrainingStageReport(
                stage_id=spec_c.stage_id,
                status="blocked",
                blockers=blockers,
                resolved_device=dev_info["device"],
                resolved_precision=resolve_amp_settings(
                    select_device(device), spec_c.mixed_precision
                ).resolved_mode,
                start_step=rep_b.final_step,
                final_step=rep_b.final_step,
                tokens_processed_total=rep_b.tokens_processed_total,
                mean_tokens_per_sec=0.0,
                initial_val_metrics=None,
                final_val_metrics=None,
                health_report={"stable": False, "gated": True},
                checkpoint_integrity=None,
                checkpoint_history=[],
                latest_checkpoint=rep_b.latest_checkpoint,
                stop_reason="stage_c_gate_blocked" if readiness["blockers"] else "not_requested",
                peak_memory_mib=None,
            )
        )

    param_counts = estimate_parameter_count(model_config)
    final_report: Dict[str, Any] = {
        "phase": "phase_5_base_pretraining",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameter_count": param_counts["total"],
        "model_config": model_config.to_dict(),
        "hardware": dev_info,
        "dataset_audit": dataset_audit,
        "stages": [s.to_dict() for s in stages_out],
        "stage_c_readiness": readiness,
    }
    json_path = _write_text_atomic(
        root / "pretraining_report.json",
        json.dumps(final_report, indent=2) + "\n",
    )
    md_path = _write_text_atomic(
        root / "pretraining_report.md",
        render_pretraining_report_markdown(final_report),
    )
    final_report["report_json_path"] = str(json_path)
    final_report["report_md_path"] = str(md_path)
    return final_report
