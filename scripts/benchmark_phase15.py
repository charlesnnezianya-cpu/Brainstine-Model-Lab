#!/usr/bin/env python3
"""Reproducible CPU benchmark suite for Brainstine Model Lab Phase 15.

Measures real synthetic performance on the current host (no fabricated GPU metrics):
- Tokenization throughput (BrainstineTokenizer v3)
- Streaming shard writing throughput (BSTNSHD1 uint16 shards)
- Disk-backed SQLite SHA-256 ledger insert & lookup throughput + DB footprint
- Deduplication RAM usage (tracemalloc): SQLiteHashLedger vs legacy in-memory Set[bytes]
- Manifest read/update overhead
- Streaming shard writer resume latency
- Full shard validation latency
- Clearly labeled mathematical extrapolations for 1M / 10M / 20M documents
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.corpus_engineering import compute_corpus_progress_report
from brainstine.dataset import StreamingShardWriter, validate_dataset_dir
from brainstine.dedup_store import SQLiteHashLedger
from brainstine.tokenizer import BrainstineTokenizer


def _make_synthetic_docs(count: int, seed_prefix: str = "bench") -> List[Dict[str, str]]:
    base_sentence = (
        "Linear algebra, calculus, thermodynamics, probability theory, and software engineering "
        "form the foundations of quantitative reasoning and scientific inquiry across disciplines. "
    )
    docs: List[Dict[str, str]] = []
    for i in range(count):
        text = (
            f"Document {seed_prefix}-{i}: "
            f"{base_sentence * 6}"
            f"Unique marker hash input {seed_prefix}:{i * 7919}."
        )
        docs.append(
            {
                "doc_id": f"{seed_prefix}:{i}",
                "source": "synthetic_benchmark",
                "source_url": "https://example.invalid/synthetic",
                "license": "CC0-1.0",
                "language": "en",
                "text": text,
            }
        )
    return docs


def run_benchmarks(num_docs: int = 1000, ledger_hashes: int = 20_000) -> Dict[str, Any]:
    tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    tokenizer = BrainstineTokenizer.load(tok_path)
    docs = _make_synthetic_docs(num_docs, seed_prefix="p15")

    # 1. Tokenization throughput
    t0 = time.perf_counter()
    total_tokens = 0
    for d in docs:
        total_tokens += len(tokenizer.encode(d["text"], add_bos=True, add_eos=True))
    tok_elapsed = max(1e-9, time.perf_counter() - t0)
    tok_per_sec = total_tokens / tok_elapsed

    # 2. Streaming shard writing + manifest + resume + validation
    with tempfile.TemporaryDirectory(prefix="bstn_p15_bench_") as tmpdir:
        tmp = Path(tmpdir)
        shard_dir = tmp / "shards"

        t0 = time.perf_counter()
        writer = StreamingShardWriter(
            output_dir=shard_dir,
            tokenizer=tokenizer,
            tokens_per_shard=65_536,
            max_buffer_tokens=32_768,
            resume=False,
            deduplicate=True,
        )
        for idx, d in enumerate(docs):
            split = "train" if (idx % 10) < 9 else "val"
            writer.add_document(d, split=split)
        manifest = writer.finalize()
        write_elapsed = max(1e-9, time.perf_counter() - t0)

        # Resume latency (open existing shard dir & append 10 new docs)
        extra_docs = _make_synthetic_docs(10, seed_prefix="resume")
        t0 = time.perf_counter()
        resumed = StreamingShardWriter(
            output_dir=shard_dir,
            tokenizer=tokenizer,
            tokens_per_shard=65_536,
            max_buffer_tokens=32_768,
            resume=True,
            deduplicate=True,
        )
        for d in extra_docs:
            resumed.add_document(d, split="train")
        resumed_manifest_path = resumed.finalize()
        resume_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resumed_manifest = json.loads(Path(resumed_manifest_path).read_text(encoding="utf-8"))

        # Full validation time
        t0 = time.perf_counter()
        val_report = validate_dataset_dir(shard_dir, verify_checksums=True)
        validation_elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Manifest serialization/load overhead
        manifest_path = shard_dir / "manifest.json"
        t0 = time.perf_counter()
        for _ in range(50):
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_read_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0
        manifest_bytes = manifest_path.stat().st_size

        shard_bytes = sum(
            p.stat().st_size for p in shard_dir.glob("*.bin") if p.is_file()
        )
        ledger_bytes_small = (shard_dir / ".dedup_ledger.sqlite").stat().st_size
        progress = compute_corpus_progress_report(shard_dir, verify_shards=True)

        # 3. Dedicated SQLite hash ledger benchmark vs legacy Python Set[bytes] RAM
        hashes = [hashlib.sha256(f"doc-{i}".encode("utf-8")).digest() for i in range(ledger_hashes)]
        bench_db = tmp / "ledger_bench.sqlite"

        tracemalloc.start()
        t0 = time.perf_counter()
        with SQLiteHashLedger(bench_db) as ledger:
            batch_size = 2000
            for start in range(0, len(hashes), batch_size):
                chunk = hashes[start : start + batch_size]
                ledger.add_hashes(chunk, split="train")
        sqlite_insert_elapsed = max(1e-9, time.perf_counter() - t0)
        sqlite_cur_ram, sqlite_peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Lookup benchmark (10k existing + 10k unseen or first 5k)
        lookup_sample = hashes[:5000] + [
            hashlib.sha256(f"miss-{i}".encode("utf-8")).digest() for i in range(5000)
        ]
        with SQLiteHashLedger(bench_db) as ledger:
            t0 = time.perf_counter()
            hits = sum(1 for h in lookup_sample if ledger.contains(h))
            lookup_elapsed = max(1e-9, time.perf_counter() - t0)
            sqlite_disk_bytes = ledger.disk_size_bytes()

        # Legacy Python Set[bytes] RAM baseline
        tracemalloc.start()
        legacy_set = set()
        for h in hashes:
            legacy_set.add(h)
        set_cur_ram, set_peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del legacy_set

    bytes_per_hash_sqlite_disk = sqlite_disk_bytes / ledger_hashes
    bytes_per_hash_set_ram = set_cur_ram / ledger_hashes
    sqlite_bytes_ram_per_hash = sqlite_peak_ram / ledger_hashes
    bytes_per_token_shards = shard_bytes / max(1, resumed_manifest["total_train_tokens"] + resumed_manifest["total_val_tokens"])

    extrapolations: Dict[str, Any] = {}
    for label, n_docs in (("1M_docs", 1_000_000), ("10M_docs", 10_000_000), ("20M_docs", 20_000_000)):
        extrapolations[label] = {
            "basis": "linear_extrapolation_from_measured_20k_sqlite_and_set",
            "estimated_sqlite_disk_bytes": int(round(n_docs * bytes_per_hash_sqlite_disk)),
            "estimated_sqlite_disk_mib": round((n_docs * bytes_per_hash_sqlite_disk) / (1024 ** 2), 2),
            "estimated_legacy_set_ram_bytes": int(round(n_docs * bytes_per_hash_set_ram)),
            "estimated_legacy_set_ram_mib": round((n_docs * bytes_per_hash_set_ram) / (1024 ** 2), 2),
            "estimated_sqlite_insert_sec": round(n_docs / (ledger_hashes / sqlite_insert_elapsed), 1),
        }

    return {
        "benchmark_environment": "CPU (synthetic corpus, no GPU)",
        "measured": {
            "synthetic_docs": num_docs,
            "synthetic_tokens": total_tokens,
            "avg_tokens_per_doc": round(total_tokens / max(1, num_docs), 2),
            "tokenization_elapsed_sec": round(tok_elapsed, 4),
            "tokenization_tokens_per_sec": round(tok_per_sec, 1),
            "streaming_write_elapsed_sec": round(write_elapsed, 4),
            "streaming_write_tokens_per_sec": round(total_tokens / write_elapsed, 1),
            "resume_plus_10_docs_elapsed_ms": round(resume_elapsed_ms, 2),
            "full_shard_validation_elapsed_ms": round(validation_elapsed_ms, 2),
            "manifest_size_bytes": manifest_bytes,
            "manifest_avg_read_ms": round(manifest_read_ms, 4),
            "shard_storage_bytes": shard_bytes,
            "shard_bytes_per_token": round(bytes_per_token_shards, 4),
            "small_dedup_ledger_bytes": ledger_bytes_small,
            "sqlite_bench_hashes": ledger_hashes,
            "sqlite_insert_elapsed_sec": round(sqlite_insert_elapsed, 4),
            "sqlite_insert_hashes_per_sec": round(ledger_hashes / sqlite_insert_elapsed, 1),
            "sqlite_lookup_count": len(lookup_sample),
            "sqlite_lookup_hits": hits,
            "sqlite_lookup_elapsed_sec": round(lookup_elapsed, 4),
            "sqlite_lookup_ops_per_sec": round(len(lookup_sample) / lookup_elapsed, 1),
            "sqlite_disk_bytes_for_20k": sqlite_disk_bytes,
            "sqlite_disk_bytes_per_hash": round(bytes_per_hash_sqlite_disk, 2),
            "sqlite_python_peak_ram_bytes": sqlite_peak_ram,
            "sqlite_python_cur_ram_bytes": sqlite_cur_ram,
            "sqlite_python_peak_ram_bytes_per_hash": round(sqlite_bytes_ram_per_hash, 2),
            "legacy_set_ram_bytes_for_20k": set_cur_ram,
            "legacy_set_peak_ram_bytes_for_20k": set_peak_ram,
            "legacy_set_ram_bytes_per_hash": round(bytes_per_hash_set_ram, 2),
            "progress_verified_train_tokens": progress["verified_train_tokens"],
            "progress_manifest_valid": progress["manifest_valid"],
            "validation_ok": bool(val_report.get("valid", True)),
        },
        "extrapolations": extrapolations,
        "notes": [
            "All values under 'measured' were executed directly on CPU using synthetic documents.",
            "All values under 'extrapolations' are linear projections and do not replace multi-million-doc benchmarks.",
            "No GPU training throughput was measured in this CPU environment.",
            "Python tracemalloc measures Python heap allocations, not SQLite C-heap page cache (configured to 16 MiB cap).",
        ],
    }


def main() -> int:
    results = run_benchmarks()
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
