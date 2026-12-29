#!/usr/bin/env python3
"""LIGHTNING (formerly Brainstine) Resumable Drive-Backed Corpus Recovery Pipeline for V3-15K (120M) and V2-30K (100M).

Strict Guarantees:
- NEVER starts model training.
- NEVER modifies historical source datasets or existing checkpoints.
- NEVER silently expands from network unless --expand-corpus-now is explicitly passed.
- Verifies exact V3-15K & V2-30K tokenizer vocab sizes, file SHA-256, and vocab SHA-256.
- Persists recovered datasets, binary shards, manifests, SHA-256 sidecars, and
  independent audit reports atomically to:
      /content/drive/MyDrive/LIGHTNING/corpus_1b_v1/
  (and transparently checks legacy /content/drive/MyDrive/BrainstineLM/corpus_1b_v1/ on restore)
  and verifies post-copy SHA-256 checksums for every synced artifact.
- Resumable across interrupted Colab sessions: syncs fetched stream, SQLite dedup
  ledger, and atomic state after every single batch.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.acquire_1b_corpus import (  # noqa: E402
    DEFAULT_OUT_DIR,
    TARGET_V2_30K_TOKENS,
    TARGET_V3_15K_TOKENS,
    V2_30K_TOK_PATH,
    V3_15K_TOK_PATH,
    acquire_batch,
    compute_existing_local_corpus_accounting,
    load_and_verify_target_tokenizers,
)
from brainstine.phase8_2_corpus import (  # noqa: E402
    collect_and_deduplicate_local_corpus,
    materialize_binary_shards,
    write_dedup_split_jsonl,
)
from training.dataset_integrity_audit import run_dataset_integrity_audit  # noqa: E402

DEFAULT_DRIVE_CORPUS_DIR = Path("/content/drive/MyDrive/LIGHTNING/corpus_1b_v1")
LEGACY_DRIVE_CORPUS_DIR = Path("/content/drive/MyDrive/BrainstineLM/corpus_1b_v1")

CORE_STATE_REL_FILES = (
    "fetched/wikimedia_1b_stream.jsonl",
    ".dedup_ledger_1b.sqlite",
    "rejected_log.jsonl",
    "quarantined_records.jsonl",
    "acquisition_state.json",
    "manifest_1b_progress.json",
    "existing_base_accounting_cache.json",
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_verified_atomic(src: Path, dst: Path) -> str:
    """Atomically copy src -> dst and verify exact SHA-256 match after replace."""
    src_sha = _sha256_file(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    dst_sha = _sha256_file(dst)
    if dst_sha != src_sha:
        raise RuntimeError(f"BACKUP_SHA256_MISMATCH: {src} ({src_sha}) != {dst} ({dst_sha})")
    return dst_sha


def _copy_if_larger_or_missing(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > src.stat().st_size:
        return False
    if dst.is_file() and dst.stat().st_size == src.stat().st_size and _sha256_file(dst) == _sha256_file(src):
        return False
    _copy_verified_atomic(src, dst)
    return True


def _copy_tree_verified(src_dir: Path, dst_dir: Path, *, allow_smaller_overwrite: bool = False) -> int:
    if not src_dir.is_dir():
        return 0
    copied = 0
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file() or item.name.endswith(".tmp"):
            continue
        rel = item.relative_to(src_dir)
        dst = dst_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not allow_smaller_overwrite and dst.is_file() and dst.stat().st_size > item.stat().st_size:
            continue
        if dst.is_file() and dst.stat().st_size == item.stat().st_size and _sha256_file(dst) == _sha256_file(item):
            continue
        _copy_verified_atomic(item, dst)
        copied += 1
    return copied


def restore_from_drive(local_corpus_dir: Path, drive_corpus_dir: Path, repo_root: Path) -> Dict[str, Any]:
    """Restore larger/missing corpus artifacts from Drive into local workspace without downgrading."""
    src_drive = drive_corpus_dir
    used_legacy = False
    if not src_drive.is_dir() and drive_corpus_dir == DEFAULT_DRIVE_CORPUS_DIR and LEGACY_DRIVE_CORPUS_DIR.is_dir():
        src_drive = LEGACY_DRIVE_CORPUS_DIR
        used_legacy = True
    restored = {
        "drive_exists": src_drive.is_dir(),
        "effective_restore_dir": str(src_drive),
        "used_legacy_brainstine_dir": used_legacy,
        "files_restored": 0,
        "skipped_reason": "",
    }
    if not src_drive.is_dir():
        restored["skipped_reason"] = f"Drive directory not found: {drive_corpus_dir}"
        return restored

    count = 0
    for rel in CORE_STATE_REL_FILES:
        if _copy_if_larger_or_missing(src_drive / rel, local_corpus_dir / rel):
            count += 1

    # Restore dedup splits if present on Drive and larger/missing locally
    dedup_drive = src_drive / "dedup"
    dedup_local = repo_root / "data/phase8_2/dedup"
    if dedup_drive.is_dir():
        for name in ("train_docs.jsonl", "val_docs.jsonl", "test_docs.jsonl", "dedup_summary.json"):
            if _copy_if_larger_or_missing(dedup_drive / name, dedup_local / name):
                count += 1

    # Restore V3-15K & V2-30K binary shards if present on Drive and verify any .sha256 sidecars
    for sub in ("shards_v3_15k", "shards_v2_30k"):
        count += _copy_tree_verified(src_drive / sub, repo_root / "data/phase8_3" / sub)
        local_sub = repo_root / "data/phase8_3" / sub
        if local_sub.is_dir():
            for sc in local_sub.rglob("*.bin.sha256"):
                expected = sc.read_text(encoding="utf-8", errors="ignore").strip().split()[0]
                bin_f = sc.with_suffix("")
                if bin_f.is_file() and _sha256_file(bin_f) != expected:
                    raise RuntimeError(f"RESTORED_SHARD_SHA256_MISMATCH: {bin_f}")

    restored["files_restored"] = count
    return restored


def sync_corpus_state_to_drive(local_corpus_dir: Path, drive_corpus_dir: Path) -> int:
    """Persist fetched stream, SQLite dedup ledger, reject/quarantine logs, and state atomically to Drive with SHA-256 check."""
    drive_corpus_dir.mkdir(parents=True, exist_ok=True)
    synced = 0
    for rel in CORE_STATE_REL_FILES:
        src = local_corpus_dir / rel
        if src.is_file():
            dst = drive_corpus_dir / rel
            _copy_verified_atomic(src, dst)
            synced += 1
    return synced


def verify_drive_backup_checksums(
    *,
    local_corpus_dir: Path,
    drive_corpus_dir: Path,
    repo_root: Path,
) -> Dict[str, Any]:
    """Verify exact SHA-256 match between every local artifact and its Drive backup copy."""
    if not drive_corpus_dir.is_dir():
        return {
            "drive_backup_exists": False,
            "verified_files_count": 0,
            "mismatches": [],
            "all_sha256_verified": False,
            "core_checksums": {},
        }

    verified_count = 0
    mismatches: List[Dict[str, str]] = []
    core_checksums: Dict[str, str] = {}

    for rel in (*CORE_STATE_REL_FILES, "recovery_audit_report.json"):
        src = local_corpus_dir / rel
        dst = drive_corpus_dir / rel
        if src.is_file():
            if not dst.is_file():
                mismatches.append({"file": rel, "error": "missing_on_drive"})
                continue
            s_sha = _sha256_file(src)
            d_sha = _sha256_file(dst)
            if s_sha != d_sha:
                mismatches.append({"file": rel, "local_sha256": s_sha, "drive_sha256": d_sha})
            else:
                verified_count += 1
                core_checksums[rel] = d_sha

    for sub, src_tree in (
        ("dedup", repo_root / "data/phase8_2/dedup"),
        ("shards_v3_15k", repo_root / "data/phase8_3/shards_v3_15k"),
        ("shards_v2_30k", repo_root / "data/phase8_3/shards_v2_30k"),
        ("tokenizers", repo_root / "data/phase8_3/tokenizers"),
    ):
        if not src_tree.is_dir():
            continue
        for src in sorted(src_tree.rglob("*")):
            if not src.is_file() or src.name.endswith(".tmp"):
                continue
            rel = f"{sub}/{src.relative_to(src_tree)}"
            dst = drive_corpus_dir / rel
            if not dst.is_file():
                mismatches.append({"file": rel, "error": "missing_on_drive"})
                continue
            s_sha = _sha256_file(src)
            d_sha = _sha256_file(dst)
            if s_sha != d_sha:
                mismatches.append({"file": rel, "local_sha256": s_sha, "drive_sha256": d_sha})
            else:
                verified_count += 1

    return {
        "drive_backup_exists": True,
        "verified_files_count": verified_count,
        "mismatches": mismatches,
        "all_sha256_verified": bool(verified_count > 0 and len(mismatches) == 0),
        "core_checksums": core_checksums,
    }


def sync_full_recovery_to_drive(
    *,
    local_corpus_dir: Path,
    drive_corpus_dir: Path,
    repo_root: Path,
    audit_report: Dict[str, Any],
    recovery_state: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist verified datasets, shards, manifests, tokenizer copies, and audit reports to Drive with SHA-256 verification."""
    drive_corpus_dir.mkdir(parents=True, exist_ok=True)
    copied = sync_corpus_state_to_drive(local_corpus_dir, drive_corpus_dir)
    copied += _copy_tree_verified(repo_root / "data/phase8_2/dedup", drive_corpus_dir / "dedup", allow_smaller_overwrite=False)
    copied += _copy_tree_verified(repo_root / "data/phase8_3/shards_v3_15k", drive_corpus_dir / "shards_v3_15k", allow_smaller_overwrite=True)
    copied += _copy_tree_verified(repo_root / "data/phase8_3/shards_v2_30k", drive_corpus_dir / "shards_v2_30k", allow_smaller_overwrite=True)
    copied += _copy_tree_verified(repo_root / "data/phase8_3/tokenizers", drive_corpus_dir / "tokenizers", allow_smaller_overwrite=False)

    _atomic_write_json(local_corpus_dir / "recovery_audit_report.json", audit_report)
    _copy_verified_atomic(local_corpus_dir / "recovery_audit_report.json", drive_corpus_dir / "recovery_audit_report.json")

    verification = verify_drive_backup_checksums(
        local_corpus_dir=local_corpus_dir,
        drive_corpus_dir=drive_corpus_dir,
        repo_root=repo_root,
    )
    if not verification["all_sha256_verified"]:
        raise RuntimeError(f"DRIVE_BACKUP_VERIFICATION_FAILED: {verification['mismatches'][:5]}")

    recovery_state["drive_backup_verification"] = verification
    _atomic_write_json(local_corpus_dir / "recovery_state.json", recovery_state)
    _copy_verified_atomic(local_corpus_dir / "recovery_state.json", drive_corpus_dir / "recovery_state.json")

    return {
        "drive_corpus_dir": str(drive_corpus_dir),
        "files_synced": copied + 2,
        "backup_verification": verification,
    }


def rebuild_dedup_and_target_shards(
    *,
    repo_root: Path,
    tok_bundle: Dict[str, Any],
    allow_smaller_corpus: bool = False,
    force_rebuild_dedup: bool = True,
    force_rebuild_shards: bool = True,
    shard_size_tokens: int = 2_000_000,
) -> Dict[str, Any]:
    """Rebuild dedup splits and deterministic V3-15K & V2-30K binary shards (never touches checkpoints)."""
    dedup_dir = repo_root / "data/phase8_2/dedup"
    train_jsonl = dedup_dir / "train_docs.jsonl"
    dedup_summary_path = dedup_dir / "dedup_summary.json"

    prior_max_train = 0
    for rel in ("data/phase8_2/dedup/dedup_summary.json", "docs/FINAL_DATASET_INTEGRITY_AUDIT.json"):
        p = repo_root / rel
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if "split_doc_counts" in obj:
                    prior_max_train = max(prior_max_train, int(obj["split_doc_counts"].get("train", 0)))
                if "text_corpus_splits" in obj:
                    prior_max_train = max(prior_max_train, int(obj["text_corpus_splits"].get("train", {}).get("docs", 0)))
            except Exception:
                pass

    if force_rebuild_dedup or not train_jsonl.is_file():
        corpus = collect_and_deduplicate_local_corpus(repo_root)
        new_train_count = len(corpus["docs_by_split"]["train"])
        if prior_max_train > 0 and new_train_count < prior_max_train and not allow_smaller_corpus:
            raise RuntimeError(
                f"CORPUS_DOWNGRADE_BLOCKED: Refusing to silently replace prior {prior_max_train:,}-doc corpus "
                f"with smaller {new_train_count:,}-doc reconstruction. Restore Wikimedia corpus or pass --allow-smaller-corpus."
            )
        write_dedup_split_jsonl(corpus["docs_by_split"], dedup_dir)
        existing_summary: Dict[str, Any] = {}
        if dedup_summary_path.is_file():
            try:
                existing_summary = json.loads(dedup_summary_path.read_text(encoding="utf-8"))
            except Exception:
                existing_summary = {}
        existing_summary.update({
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "rebuilt_by": "scripts/recover_corpus_drive.py",
            "prior_recorded_max_train_docs": prior_max_train,
            "allow_smaller_corpus_used": bool(allow_smaller_corpus),
            "split_doc_counts": {k: len(v) for k, v in corpus["docs_by_split"].items()},
            "split_char_counts": {
                k: sum(len(str(d.get("text") or "")) for d in v)
                for k, v in corpus["docs_by_split"].items()
            },
            "dedup_stats": corpus.get("dedup_stats", {}),
            "license_counts": corpus.get("license_counts", {}),
            "contamination": corpus.get("contamination", {}),
        })
        _atomic_write_json(dedup_summary_path, existing_summary)
        docs_by_split = corpus["docs_by_split"]
    else:
        docs_by_split = {"train": [], "val": [], "test": []}
        for split in ("train", "val", "test"):
            sp = dedup_dir / f"{split}_docs.jsonl"
            if sp.is_file():
                with sp.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.strip():
                            docs_by_split[split].append(json.loads(line))

    shard_results: Dict[str, Any] = {}
    for label, rel_out in (
        ("v3_15k", "data/phase8_3/shards_v3_15k"),
        ("v2_30k", "data/phase8_3/shards_v2_30k"),
    ):
        out_dir = repo_root / rel_out
        if force_rebuild_shards or not (out_dir / "train/shard_0000.bin").is_file():
            tok = tok_bundle[label]["tokenizer"]
            shard_results[label] = materialize_binary_shards(
                docs_by_split,
                tok,
                out_dir,
                tokenizer_label=label,
                shard_size_tokens=shard_size_tokens,
                deterministic_sort=True,
            )
    return {
        "split_doc_counts": {k: len(v) for k, v in docs_by_split.items()},
        "shards_rebuilt": sorted(shard_results.keys()),
    }


def run_corpus_recovery(
    *,
    repo_root: Path = REPO_ROOT,
    local_corpus_dir: Path = DEFAULT_OUT_DIR,
    drive_corpus_dir: Path = DEFAULT_DRIVE_CORPUS_DIR,
    expand_corpus_now: bool = False,
    allow_smaller_corpus: bool = False,
    max_batches: int = 12,
    docs_per_batch: int = 1500,
    titles_per_category: int = 250,
    workers: int = 4,
    rebuild_shards: bool = False,
    shard_size_tokens: int = 2_000_000,
    sync_to_drive_when_available: bool = True,
) -> Dict[str, Any]:
    """Execute safe, resumable corpus recovery & independent verification (never trains models)."""
    started = datetime.now(timezone.utc).isoformat()
    tok_bundle = load_and_verify_target_tokenizers(
        v3_15k_path=repo_root / "data/phase8_3/tokenizers/tokenizer_v3_15k.json",
        v2_30k_path=repo_root / "data/phase8_3/tokenizers/tokenizer_v2_30k.json",
        v3_15k_meta_path=repo_root / "data/phase8_3/tokenizers/tokenizer_v3_15k.meta.json",
        v2_30k_meta_path=repo_root / "data/phase8_3/tokenizers/tokenizer_v2_30k.meta.json",
    )

    restore_info = restore_from_drive(local_corpus_dir, drive_corpus_dir, repo_root)
    batch_manifests: List[Dict[str, Any]] = []
    last_progress_manifest: Optional[Dict[str, Any]] = None

    if expand_corpus_now:
        for batch_idx in range(1, max_batches + 1):
            print(f"=== Recovery expansion batch {batch_idx}/{max_batches} ===", flush=True)
            manifest = acquire_batch(
                out_dir=local_corpus_dir,
                v3_15k_tok_path=repo_root / "data/phase8_3/tokenizers/tokenizer_v3_15k.json",
                v2_30k_tok_path=repo_root / "data/phase8_3/tokenizers/tokenizer_v2_30k.json",
                max_new_docs=docs_per_batch,
                titles_per_category=titles_per_category,
                workers=workers,
                preload_local_splits=True,
                repo_root=repo_root,
            )
            last_progress_manifest = manifest
            last_run = manifest.get("last_run", {})
            batch_manifests.append(last_run)
            if sync_to_drive_when_available and drive_corpus_dir.parent.is_dir():
                sync_corpus_state_to_drive(local_corpus_dir, drive_corpus_dir)

            t15_b = manifest["target_tokenizers"]["v3_15k"]
            t30_b = manifest["target_tokenizers"]["v2_30k"]
            t15_new = int(t15_b["newly_acquired_train_tokens"])
            t30_new = int(t30_b["newly_acquired_train_tokens"])
            t15_tot = int(t15_b["total_unique_approved_train_tokens"])
            t30_tot = int(t30_b["total_unique_approved_train_tokens"])
            print(
                f"  V3-15K: existing+new = {t15_tot:,} / {TARGET_V3_15K_TOKENS:,} (new stream={t15_new:,}) | "
                f"V2-30K: existing+new = {t30_tot:,} / {TARGET_V2_30K_TOKENS:,} (new stream={t30_new:,})",
                flush=True,
            )
            if t15_tot >= TARGET_V3_15K_TOKENS and t30_tot >= TARGET_V2_30K_TOKENS:
                print("Both V3-15K (120M) and V2-30K (100M) combined unique train targets reached!", flush=True)
                break
            if int(last_run.get("docs_attempted", 0)) == 0:
                print("No remaining queued titles available in CATEGORY_PLAN; stopping expansion loop.", flush=True)
                break

    rebuild_info: Optional[Dict[str, Any]] = None
    if expand_corpus_now or rebuild_shards:
        rebuild_info = rebuild_dedup_and_target_shards(
            repo_root=repo_root,
            tok_bundle=tok_bundle,
            allow_smaller_corpus=allow_smaller_corpus,
            force_rebuild_dedup=bool(expand_corpus_now),
            force_rebuild_shards=bool(expand_corpus_now or rebuild_shards),
            shard_size_tokens=shard_size_tokens,
        )

    audit_report = run_dataset_integrity_audit(write_mm_manifest=False)
    gate = audit_report.get("corpus_recovery_gate", {})
    base_acct = (
        last_progress_manifest.get("existing_base_corpus")
        if last_progress_manifest is not None
        else compute_existing_local_corpus_accounting(repo_root=repo_root, out_dir=local_corpus_dir, tok_bundle=tok_bundle).get("splits", {})
    )
    drive_mounted = bool(drive_corpus_dir.parent.is_dir())
    recovery_state: Dict[str, Any] = {
        "schema_version": "brainstine_corpus_recovery_state_v2",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets": {
            "v3_15k_immediate_train_tokens": TARGET_V3_15K_TOKENS,
            "v2_30k_immediate_train_tokens": TARGET_V2_30K_TOKENS,
            "long_term_v3_15k": 1_000_000_000,
            "long_term_v2_150m": 50_000_000_000,
        },
        "expand_corpus_now": expand_corpus_now,
        "allow_smaller_corpus": allow_smaller_corpus,
        "training_started": False,
        "external_ai_apis_used": False,
        "pretrained_weights_used": False,
        "drive_mounted": drive_mounted,
        "drive_corpus_dir": str(drive_corpus_dir),
        "tokenizers_verified": {
            "v3_15k": {"vocab_size": tok_bundle["v3_15k"]["vocab_size"], "vocab_sha256": tok_bundle["v3_15k"]["vocab_sha256"]},
            "v2_30k": {"vocab_size": tok_bundle["v2_30k"]["vocab_size"], "vocab_sha256": tok_bundle["v2_30k"]["vocab_sha256"]},
        },
        "drive_restore": restore_info,
        "batches_executed": len(batch_manifests),
        "batch_summaries": batch_manifests,
        "existing_base_corpus": base_acct,
        "latest_progress_manifest": last_progress_manifest,
        "rebuild_info": rebuild_info,
        "corpus_recovery_gate": gate,
        "drive_backup_verification": {
            "drive_backup_exists": False,
            "verified_files_count": 0,
            "mismatches": [],
            "all_sha256_verified": False,
            "note": "Drive not mounted; no Drive backup performed." if not drive_mounted else "Pending verification.",
        },
    }

    drive_sync_info: Optional[Dict[str, Any]] = None
    if sync_to_drive_when_available and drive_mounted:
        drive_sync_info = sync_full_recovery_to_drive(
            local_corpus_dir=local_corpus_dir,
            drive_corpus_dir=drive_corpus_dir,
            repo_root=repo_root,
            audit_report=audit_report,
            recovery_state=recovery_state,
        )
    else:
        _atomic_write_json(local_corpus_dir / "recovery_audit_report.json", audit_report)
        _atomic_write_json(local_corpus_dir / "recovery_state.json", recovery_state)

    return {
        "recovery_state": recovery_state,
        "drive_sync": drive_sync_info,
        "corpus_recovery_gate": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Drive-backed V3-15K (120M) & V2-30K (100M) corpus recovery.")
    parser.add_argument("--drive-corpus-dir", type=Path, default=DEFAULT_DRIVE_CORPUS_DIR)
    parser.add_argument("--local-corpus-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--expand-corpus-now", action="store_true", help="Explicitly authorize fetching fresh rightsinfo-verified Wikimedia docs (default False).")
    parser.add_argument("--rebuild-shards", action="store_true", help="Explicitly rebuild V3-15K & V2-30K shards deterministically.")
    parser.add_argument("--allow-smaller-corpus", action="store_true", help="Explicitly allow rebuilding fewer train docs than prior baseline.")
    parser.add_argument("--max-batches", type=int, default=12)
    parser.add_argument("--docs-per-batch", type=int, default=1500)
    parser.add_argument("--titles-per-category", type=int, default=250)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-size-tokens", type=int, default=2_000_000)
    parser.add_argument("--no-drive-sync", action="store_true")
    args = parser.parse_args()

    res = run_corpus_recovery(
        local_corpus_dir=args.local_corpus_dir,
        drive_corpus_dir=args.drive_corpus_dir,
        expand_corpus_now=args.expand_corpus_now,
        allow_smaller_corpus=args.allow_smaller_corpus,
        max_batches=args.max_batches,
        docs_per_batch=args.docs_per_batch,
        titles_per_category=args.titles_per_category,
        workers=args.workers,
        rebuild_shards=args.rebuild_shards,
        shard_size_tokens=args.shard_size_tokens,
        sync_to_drive_when_available=not args.no_drive_sync,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

