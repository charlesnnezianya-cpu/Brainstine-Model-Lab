#!/usr/bin/env python3
"""Reconcile corpus accounting and rebuild verified BSTNSHD1 V3 shards from on-disk splits.

Uses Brainstine's own `write_token_shard` and `validate_dataset_dir` (exact BSTNSHD1
little-endian `<8sIIQI` layout, uint16, atomic `.tmp` rename, SHA-256 verification).
Preserves historical manifest claims separately under `historical_manifest_claims_unverifiable`
so top-level counts NEVER overstate what physically exists and verifies on disk.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brainstine.dataset import (
    compute_file_sha256,
    validate_dataset_dir,
    write_token_shard,
)
from brainstine.tokenizer import BrainstineTokenizer

CORPUS_DIR = ROOT / "data" / "corpus_v2_20m"
SPLITS_DIR = CORPUS_DIR / "splits"
SHARDS_DIR = CORPUS_DIR / "shards"
TOK_V3_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
C1B_PROGRESS_PATH = ROOT / "data" / "corpus_1b_v1" / "manifest_1b_progress.json"

ALLOWED_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
    "Public Domain",
    "Public-Domain",
    "MIT",
    "Apache-2.0",
    "ODC-By-1.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
}

SHARD_TOKENS = 524_288


def _norm_ws_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _load_existing_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main() -> None:
    now_utc = datetime.now(timezone.utc).isoformat()
    tok = BrainstineTokenizer.load(TOK_V3_PATH)

    prev_corpus_manifest = _load_existing_json(CORPUS_DIR / "corpus_manifest.json")
    prev_split_manifest = _load_existing_json(CORPUS_DIR / "split_manifest.json")
    prev_c1b_progress = _load_existing_json(C1B_PROGRESS_PATH)

    removed_tmps: List[str] = []
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    for tmp in sorted(SHARDS_DIR.glob("*.bin.tmp")):
        size = tmp.stat().st_size
        tmp.unlink()
        removed_tmps.append(f"{tmp.name} ({size} B)")
    for old_bin in sorted(SHARDS_DIR.glob("*.bin")):
        old_bin.unlink()

    split_seen_shas: Dict[str, set[str]] = {}
    split_stats: Dict[str, Dict[str, Any]] = {}
    subject_tokens: Dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    subject_docs: Dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    license_counts: Dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    source_counts: Dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}

    all_splits_meta: Dict[str, List[Dict[str, Any]]] = {}

    for split in ("train", "val", "test"):
        jsonl_path = SPLITS_DIR / f"{split}_docs.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Missing split file: {jsonl_path}")

        seen_sha: set[str] = set()
        seen_ids: set[str] = set()
        dup_in_split = 0
        sha_mismatches = 0
        bad_licenses = 0
        docs_count = 0
        doc_token_sum = 0
        shard_token_sum = 0
        space_tokens = 0
        utf8_bytes = 0

        buf: List[int] = []
        shard_idx = 0
        split_shards_meta: List[Dict[str, Any]] = []

        def _flush(final: bool = False) -> None:
            nonlocal shard_idx
            while len(buf) >= SHARD_TOKENS or (final and buf):
                take = SHARD_TOKENS if len(buf) >= SHARD_TOKENS else len(buf)
                chunk = buf[:take]
                del buf[:take]
                fname = f"{split}_{shard_idx:04d}.bin"
                meta = write_token_shard(SHARDS_DIR / fname, chunk, tok.vocab_size, dtype="uint16")
                split_shards_meta.append({
                    "filename": fname,
                    "num_tokens": meta.num_tokens,
                    "dtype_code": meta.dtype_code,
                    "sha256": meta.sha256,
                })
                shard_idx += 1

        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                text = (rec.get("text") or "").strip()
                if not text:
                    continue
                c_sha = _norm_ws_sha256(text)
                stored_sha = str(rec.get("content_sha256") or "")
                if stored_sha and stored_sha != c_sha:
                    sha_mismatches += 1
                if c_sha in seen_sha:
                    dup_in_split += 1
                    continue
                seen_sha.add(c_sha)
                doc_id = str(rec.get("doc_id") or "")
                if doc_id:
                    seen_ids.add(doc_id)

                lic = str(rec.get("license") or "UNKNOWN")
                if lic not in ALLOWED_LICENSES:
                    bad_licenses += 1
                subj = str(rec.get("canonical_subject") or rec.get("subject") or "unknown")
                src = str(rec.get("source") or "unknown")

                ids = tok.encode(text, add_bos=True, add_eos=True)
                buf.extend(ids)
                if len(buf) >= SHARD_TOKENS:
                    _flush(final=False)

                space_tokens += sum(1 for tid in ids if tid == 264)
                utf8_bytes += len(text.encode("utf-8"))
                docs_count += 1
                doc_token_sum += len(ids) - 1
                shard_token_sum += len(ids)

                subject_tokens[split][subj] += len(ids)
                subject_docs[split][subj] += 1
                license_counts[split][lic] += 1
                source_counts[split][src] += 1

        _flush(final=True)
        all_splits_meta[split] = split_shards_meta
        split_seen_shas[split] = seen_sha

        # Write per-split manifest
        (SHARDS_DIR / f"manifest_{split}.json").write_text(
            json.dumps({
                "format_version": 1,
                "created_at_utc": now_utc,
                "split": split,
                "vocab_size": tok.vocab_size,
                "pad_token_id": tok.pad_token_id,
                "bos_token_id": tok.bos_token_id,
                "eos_token_id": tok.eos_token_id,
                "tokenizer_vocab_sha256": tok.vocab_sha256,
                "documents": docs_count,
                "total_tokens": shard_token_sum,
                "shards": split_shards_meta,
            }, indent=2) + "\n",
            encoding="utf-8",
        )

        split_stats[split] = {
            "docs": docs_count,
            "unique_doc_ids": len(seen_ids),
            "in_split_duplicates_skipped": dup_in_split,
            "content_sha256_mismatches": sha_mismatches,
            "disallowed_licenses": bad_licenses,
            "tokens_v3_doc_sum": doc_token_sum,
            "tokens_v3_shard_sum": shard_token_sum,
            "space_token_id_264_fraction": round(space_tokens / float(max(1, shard_token_sum)), 4),
            "bytes_per_token_v3": round(utf8_bytes / float(max(1, shard_token_sum)), 4),
            "subjects_covered": len(subject_docs[split]),
            "jsonl_path": str(jsonl_path.relative_to(ROOT)),
            "jsonl_size_bytes": jsonl_path.stat().st_size,
            "jsonl_sha256": compute_file_sha256(jsonl_path),
            "num_shards": len(split_shards_meta),
            "licenses": dict(license_counts[split]),
            "sources": dict(source_counts[split]),
        }

    cross_overlap_detail = {
        "train_vs_val": len(split_seen_shas["train"] & split_seen_shas["val"]),
        "train_vs_test": len(split_seen_shas["train"] & split_seen_shas["test"]),
        "val_vs_test": len(split_seen_shas["val"] & split_seen_shas["test"]),
    }
    total_cross_overlap = sum(cross_overlap_detail.values())

    combined_manifest = {
        "format_version": 1,
        "created_at_utc": now_utc,
        "vocab_size": tok.vocab_size,
        "pad_token_id": tok.pad_token_id,
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "tokenizer": {
            "tokenizer_type": "brainstine_bpe_v3",
            "path": "data/corpus_phase10/tokenizer_v3.json",
            "vocab_sha256": tok.vocab_sha256,
            "file_sha256": compute_file_sha256(TOK_V3_PATH),
        },
        "dataset": "corpus_v2_20m_verified_on_disk",
        "repaired_by": "scripts/reconcile_and_rebuild_corpus.py",
        "total_train_tokens": split_stats["train"]["tokens_v3_shard_sum"],
        "total_val_tokens": split_stats["val"]["tokens_v3_shard_sum"],
        "total_test_tokens": split_stats["test"]["tokens_v3_shard_sum"],
        "train_documents": split_stats["train"]["docs"],
        "val_documents": split_stats["val"]["docs"],
        "test_documents": split_stats["test"]["docs"],
        "splits": all_splits_meta,
    }
    (SHARDS_DIR / "manifest.json").write_text(
        json.dumps(combined_manifest, indent=2) + "\n", encoding="utf-8"
    )

    validation = validate_dataset_dir(SHARDS_DIR, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)

    (SHARDS_DIR / ".streaming_state.json").write_text(
        json.dumps({
            "updated_at_utc": now_utc,
            "rebuilt_from_on_disk_splits": True,
            "splits": {
                sp: {
                    "committed_docs": split_stats[sp]["docs"],
                    "committed_tokens": split_stats[sp]["tokens_v3_shard_sum"],
                    "partial_doc": None,
                }
                for sp in ("train", "val", "test")
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    historical_claims = prev_corpus_manifest.get("historical_manifest_claims_unverifiable") or {
        "previous_corpus_v2_20m_manifest": {
            "claimed_train_docs": prev_split_manifest.get("splits", {}).get("train", {}).get("docs"),
            "claimed_train_tokens_v3_doc_sum": prev_split_manifest.get("splits", {}).get("train", {}).get("tokens_v3_doc_sum"),
            "claimed_train_tokens_v3_shard_sum": prev_split_manifest.get("splits", {}).get("train", {}).get("tokens_v3_shard_sum"),
            "claimed_train_jsonl_sha256": prev_split_manifest.get("splits", {}).get("train", {}).get("jsonl_sha256"),
            "claimed_cumulative_v3_train_tokens": prev_corpus_manifest.get("cumulative_verified_unique_train_tokens_v3"),
        },
        "phase19_missing_shards_claim_tokens": prev_c1b_progress.get("previous_verified_train_tokens"),
        "c1b_775_doc_missing_stream_claim_tokens": prev_c1b_progress.get("c1b_stream_verified_train_tokens"),
        "c1b_1038_doc_major_report_claim_tokens": 4_700_458,
        "status": "UNVERIFIABLE_MISSING_FROM_DISK_DO_NOT_ADD_TO_VERIFIED_TOTAL",
    }

    verified_train_shard_tokens = split_stats["train"]["tokens_v3_shard_sum"]
    one_billion = 1_000_000_000
    long_term_50b = 50_000_000_000

    reconciled_corpus_manifest = {
        "manifest_version": "brainstine_corpus_v2_20m_reconciled_v2",
        "generated_at_utc": now_utc,
        "snapshot_dir": "data/corpus_v2_20m",
        "tokenizer_v3_path": "data/corpus_phase10/tokenizer_v3.json",
        "tokenizer_v3_vocab_sha256": tok.vocab_sha256,
        "tokenizer_v3_file_sha256": compute_file_sha256(TOK_V3_PATH),
        "verified_on_disk_train_docs": split_stats["train"]["docs"],
        "verified_on_disk_train_tokens_v3_shards": verified_train_shard_tokens,
        "verified_on_disk_train_tokens_v3_docs": split_stats["train"]["tokens_v3_doc_sum"],
        "verified_on_disk_val_tokens_v3": split_stats["val"]["tokens_v3_shard_sum"],
        "verified_on_disk_test_tokens_v3": split_stats["test"]["tokens_v3_shard_sum"],
        "verified_unique_train_tokens_v3": verified_train_shard_tokens,
        "target_20m_net_new_achieved": verified_train_shard_tokens >= 20_000_000,
        "one_billion_target": one_billion,
        "remaining_to_1b_tokens": max(0, one_billion - verified_train_shard_tokens),
        "percent_of_1b_completed": round((verified_train_shard_tokens / one_billion) * 100.0, 4),
        "long_term_50b_target": long_term_50b,
        "subjects_covered": split_stats["train"]["subjects_covered"],
        "cross_split_overlap": total_cross_overlap,
        "cross_split_overlap_detail": cross_overlap_detail,
        "shard_validation_valid": bool(validation.get("valid")),
        "removed_corrupt_tmp_files": removed_tmps,
        "historical_manifest_claims_unverifiable": historical_claims,
        "reconciliation_note": (
            "Top-level counts reflect ONLY physically present, SHA-256-verified documents and "
            "rebuilt BSTNSHD1 binary shards on disk today. Earlier Phase 19, C1B stream, and "
            "missing 2,917 corpus_v2_20m train docs are preserved strictly under "
            "`historical_manifest_claims_unverifiable` and are NOT summed into verified totals."
        ),
    }
    (CORPUS_DIR / "corpus_manifest.json").write_text(
        json.dumps(reconciled_corpus_manifest, indent=2) + "\n", encoding="utf-8"
    )

    (CORPUS_DIR / "split_manifest.json").write_text(
        json.dumps({
            "generated_at_utc": now_utc,
            "repaired_by": "scripts/reconcile_and_rebuild_corpus.py",
            "splits": split_stats,
            "cross_split_overlap": total_cross_overlap,
            "cross_split_overlap_detail": cross_overlap_detail,
            "shard_validation": validation,
            "historical_manifest_claims_unverifiable": historical_claims,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    (CORPUS_DIR / "subject_distribution.json").write_text(
        json.dumps({
            "generated_at_utc": now_utc,
            "basis": "verified_on_disk_corpus_v2_20m_v3_shards",
            "train_subjects_covered": len(subject_docs["train"]),
            "val_subjects_covered": len(subject_docs["val"]),
            "test_subjects_covered": len(subject_docs["test"]),
            "train": {
                s: {"docs": subject_docs["train"][s], "tokens_v3": subject_tokens["train"][s]}
                for s in sorted(subject_docs["train"])
            },
            "val": {
                s: {"docs": subject_docs["val"][s], "tokens_v3": subject_tokens["val"][s]}
                for s in sorted(subject_docs["val"])
            },
            "test": {
                s: {"docs": subject_docs["test"][s], "tokens_v3": subject_tokens["test"][s]}
                for s in sorted(subject_docs["test"])
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    C1B_PROGRESS_PATH.write_text(
        json.dumps({
            "manifest_version": "brainstine_corpus_1b_progress_reconciled_v4",
            "generated_at_utc": now_utc,
            "target_unique_train_tokens": one_billion,
            "long_term_ambition_tokens": long_term_50b,
            "verified_on_disk_unique_train_tokens": verified_train_shard_tokens,
            "verified_on_disk_val_tokens": split_stats["val"]["tokens_v3_shard_sum"],
            "verified_on_disk_test_tokens": split_stats["test"]["tokens_v3_shard_sum"],
            "remaining_tokens_to_1b": max(0, one_billion - verified_train_shard_tokens),
            "percent_completed": round((verified_train_shard_tokens / one_billion) * 100.0, 4),
            "one_billion_achieved": False,
            "subjects_covered_49": split_stats["train"]["subjects_covered"],
            "license_audit_verified_on_disk": {
                **dict(license_counts["train"]),
                "disallowed_accepted": split_stats["train"]["disallowed_licenses"],
            },
            "corpus_v2_20m_manifest_path": "data/corpus_v2_20m/corpus_manifest.json",
            "tokenizer_path": "data/corpus_phase10/tokenizer_v3.json",
            "tokenizer_vocab_sha256": tok.vocab_sha256,
            "historical_unverifiable_claims": historical_claims,
            "reconciliation_note": (
                "Reconciled strictly against physically present files on disk. Prior claimed totals "
                "(46,615,516 / 26,375,057 / 25,007,978 / 21,607,538) depended on shards/streams not "
                "present in this workspace and are segregated under `historical_unverifiable_claims`."
            ),
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "removed_tmp": removed_tmps,
        "train_docs": split_stats["train"]["docs"],
        "train_tokens_v3_shards": verified_train_shard_tokens,
        "train_shards": split_stats["train"]["num_shards"],
        "train_space_frac": split_stats["train"]["space_token_id_264_fraction"],
        "val_tokens_v3_shards": split_stats["val"]["tokens_v3_shard_sum"],
        "test_tokens_v3_shards": split_stats["test"]["tokens_v3_shard_sum"],
        "cross_split_overlap": total_cross_overlap,
        "shard_validation_valid": validation.get("valid"),
        "sha_mismatches": sum(split_stats[s]["content_sha256_mismatches"] for s in ("train", "val", "test")),
        "disallowed_licenses": sum(split_stats[s]["disallowed_licenses"] for s in ("train", "val", "test")),
    }, indent=2))


if __name__ == "__main__":
    main()
