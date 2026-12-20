# Brainstine Model Lab — Phase 15 Corpus Engineering Architecture

**Authoritative Target:** `10,000,000,000` verified unique **training** tokens  
**Official Milestones:** `1M`, `10M`, `100M`, `1B`, `5B`, `10B`  
**Current Verified Training Tokens (`data/corpus_phase14/shards`):** `304,032` (0.003040% of 10B; Milestone 1 not yet reached)  
**Protected Unchanged Components:** `brainstine/model.py`, `brainstine/config.py`, `BrainstineTokenizer` v3 behavior, checkpoint format, existing `.pt` checkpoints, and existing datasets (`data/corpus_phase10..14`).

---

## 1. Architecture Overview

Phase 15 turns Brainstine's data pipeline into a resumable, bounded-memory, disk-backed corpus engineering system:

1. **Authoritative Target & Counting (`brainstine/corpus_engineering.py`):**
   - Single authoritative constant: `AUTHORITATIVE_CORPUS_TARGET_TOKENS = 10_000_000_000`.
   - Six milestones: `OFFICIAL_CORPUS_MILESTONES = (1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 5_000_000_000, 10_000_000_000)`.
   - Validation, test, padding, duplicates, rejected records, unapproved sources, and corrupted/unverified shards **never** count toward `verified_train_tokens`.

2. **Streaming Binary Shard Writer (`brainstine/dataset.py`):**
   - `StreamingShardWriter` preserves the `BSTNSHD1` 28-byte header, `uint16`/`uint32` little-endian encoding, `ShardedTokenDataset`, and `validate_dataset_dir()`.
   - Writes through temporary `.bin.tmp` files with `fsync`, header/SHA-256 verification, and atomic rename.
   - Tracks mid-document boundary offsets in `.streaming_state.json` and guards writes with `check_disk_space_for_write()`.
   - Supports optional `test` split while omitting `"test"` from `manifest["splits"]` when no test shards exist (preserving backward compatibility with train/val-only datasets).

3. **Disk-Backed Exact SHA-256 Deduplication (`brainstine/dedup_store.py`):**
   - Replaces unbounded in-memory Python `Set[bytes]` in `StreamingShardWriter` with `SQLiteHashLedger` (SQLite WAL mode, `synchronous=FULL`, `WITHOUT ROWID`, 32-byte `BLOB PRIMARY KEY(hash)`, 16 MiB page-cache cap).
   - Two intentionally separate SQLite ledgers prevent crash-induced skipping:
     - `splits/.split_ledger.sqlite`: locks deterministic `train`/`val`/`test` assignments permanently.
     - `<shards_dir>/.dedup_ledger.sqlite`: records documents **actually committed** into finalized binary shards, along with optional provenance (`doc_id`, `source`, `source_url`, `license`, `acquisition_date`, `language`, `token_count`, `processing_status`).
   - Explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` transactions enforce strict cross-split isolation (`SplitLeakageError` / `ShardConflictError`).
   - Idempotent backward-compatible migration (`migrate_hex_ledger`) imports legacy `.committed_hashes_{split}.hex` files without deleting or modifying them.
   - Normalization note: `dataset.py::_normalize_doc_hash` uses case-sensitive whitespace-normalized SHA-256 (`" ".join(text.split())`), whereas `data_pipeline.py::_normalize_for_exact_hash` uses lowercase whitespace-normalized SHA-256 (`" ".join(text.lower().split())`).

4. **Resilient Incremental Acquisition (`brainstine/corpus_engineering.py::WikimediaAPIAdapter`):**
   - Configurable timeout (`timeout_sec`), bounded retries (`max_retries`), and exponential backoff (`backoff_base_sec`) on transient errors (HTTP 429/5xx, `URLError`, `TimeoutError`, `JSONDecodeError`, `OSError`). Non-retryable 4xx errors fail immediately.
   - Streaming append directly to `output_jsonl` without holding existing records in RAM.
   - Atomic per-batch checkpoint file (`.checkpoint.json`) recording cursor index, completed/failed titles, downloaded bytes, read/accepted/rejected/duplicate counters, errors, and UTC timestamp.
   - Supports optional dedicated SQLite fetch ledger for duplicate checking (keep separate from the shard ledger so train/val/test splitting occurs downstream).
   - Source-register licensing enforcement (`APPROVED` only; `REJECTED` and `NEEDS_MANUAL_REVIEW` blocked).

5. **Deterministic 3-Way Split Isolation & Quality Reports:**
   - `split_documents_jsonl(..., test_fraction=...)` supports non-overlapping `train` / `val` / `test` splits with permanent lock-in across incremental runs.
   - `compute_corpus_quality_report()` stream-computes split proportions, language/source/license/category/domain distributions, character-length percentiles, duplicate/rejection counts, and transparent data-quality warnings.

6. **Trustworthy Progress Reporting:**
   - `compute_corpus_progress_report()` verifies shard headers and SHA-256 checksums on disk, excludes corrupted/missing shards from verified token counts, reads unique committed doc counts from `.dedup_ledger.sqlite` (falling back to split JSONLs), and surfaces real disk usage and acquisition checkpoint counters.

---

## 2. Storage Engineering Breakdown (Decimal GB vs Binary GiB)

Computed by `estimate_all_milestones_storage()` using empirical Phase 14 ratios (`2.5404` raw text bytes/token, `6.0394` JSONL bytes/token, `4.91:1` gzip ratio, `74,569,315` bytes per `colab_starter` checkpoint, `10` retained checkpoints, `160` SQLite bytes/doc vs `157.29` measured, `5%` val / `5%` test, `5%` temp working, `15%` recovery headroom):

| Milestone (Train Tokens) | Train Shards (GB) | Train Shards (GiB) | Val Shards (GiB) | Test Shards (GiB) | SQLite Dedup (GiB) | Streaming Total (GiB) | Full Retention (GiB) | Fits Free 15 GB Drive? |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1,000,000` | 0.0020 | 0.0019 | 0.0001 | 0.0001 | 0.0004 | 0.8069 | 0.8171 | YES |
| `10,000,000` | 0.0200 | 0.0186 | 0.0010 | 0.0010 | 0.0037 | 0.8332 | 0.9348 | YES |
| `100,000,000` | 0.2000 | 0.1863 | 0.0103 | 0.0103 | 0.0368 | 1.0963 | 2.1114 | YES |
| `1,000,000,000` | 2.0000 | 1.8627 | 0.1035 | 0.1035 | 0.3679 | 3.7269 | 13.8781 | YES (streaming only) |
| `5,000,000,000` | 10.0001 | 9.3134 | 0.5174 | 0.5174 | 1.8396 | 15.4185 | 66.1747 | **NO** |
| `10,000,000,000` | 20.0003 | 18.6267 | 1.0348 | 1.0348 | 3.6793 | 30.0330 | 131.5453 | **NO** |

Google Drive free tier (15 GB shared) **cannot** hold the 5B or 10B corpora. Full 10B streaming requires ~30.03 GiB (~32.25 GB) including val/test shards, SQLite dedup index, checkpoints, manifests, logs, temp files, and 15% recovery headroom.

---

## 3. Reproducible CPU Benchmark Results (`scripts/benchmark_phase15.py`)

**Measured directly on CPU using synthetic documents (no GPU benchmark available):**
- Tokenization (`BrainstineTokenizer` v3, 1,000 docs / 321,137 tokens): **115,563.7 tokens/sec** (`2.7789 s`).
- Streaming shard writing (1,000 docs / 321,137 tokens): **103,158.8 tokens/sec** (`3.113 s`, `2.0006 bytes/token`).
- Resume + append 10 docs: **52.19 ms**.
- Full shard SHA-256 validation: **23.96 ms**.
- Manifest size / avg read: **2,386 bytes** / **0.0585 ms**.
- SQLite hash ledger insert (20,000 hashes, batched): **9,364.8 hashes/sec** (`2.1357 s`).
- SQLite hash ledger lookup (10,000 lookups, 5,000 hits): **93,455.3 ops/sec** (`0.107 s`).
- SQLite disk footprint (20,000 hashes): **3,145,728 bytes** (**157.29 bytes/hash**).
- Python heap RAM (`tracemalloc`, excludes SQLite C-heap 16 MiB page cache):
  - `SQLiteHashLedger`: **19,877 bytes** current / **51,421 bytes** peak (**2.57 bytes/hash** peak).
  - Legacy `Set[bytes]`: **2,097,368 bytes** current / **2,621,704 bytes** peak (**104.87 bytes/hash**).

**Linear extrapolations (estimates only, not measured at multi-million scale):**
- `1M` docs: SQLite disk ~150.0 MiB vs legacy `Set[bytes]` RAM ~100.01 MiB; insert ~106.8 s.
- `10M` docs: SQLite disk ~1,500.0 MiB vs legacy `Set[bytes]` RAM ~1,000.1 MiB; insert ~1,067.8 s.
- `20M` docs: SQLite disk ~3,000.0 MiB vs legacy `Set[bytes]` RAM ~2,000.21 MiB; insert ~2,135.7 s.

---

## 4. Colab & Google Drive Workflow (`notebooks/brainstine_phase14_colab.ipynb`)

- Optional Google Drive mount (`MOUNT_GOOGLE_DRIVE = True` in Colab) with configurable `STORAGE_ROOT`, `CORPUS_DIR`, `SHARDS_DIR`, and `CHECKPOINT_DIR`.
- Preflight disk, RAM, optional GPU, and 6-milestone storage checks.
- **Section A (CPU)** runs acquisition/sharding in safe resume mode (`--no-fetch` default).
- **Post-remount validation** verifies shard SHA-256 checksums and SQLite integrity before training.
- **Section B (GPU)** runs pretraining separately from acquisition, guarded by `manifest_valid` and `corrupted_or_unverified_shards == []`.
- Notebook has **not** been executed on Colab against 10B tokens.

---

## 5. Safe vs Destructive Commands

Safe (read-only / resumable):
```bash
# Verified progress report (read-only)
PYTHONPATH=. python scripts/build_billion_token_pipeline.py --progress --dataset-dir data/corpus_phase14/shards

# 12-component storage report across all 6 milestones (read-only)
PYTHONPATH=. python scripts/build_billion_token_pipeline.py --storage-report

# Reproducible CPU benchmark (uses temp dirs only)
PYTHONPATH=. python scripts/benchmark_phase15.py

# Resumable offline sharding into a separate directory (no network, preserves shards)
PYTHONPATH=. python scripts/build_phase14_acquisition.py --no-fetch --out-dir artifacts/corpus_test --test-fraction 0.05
```

Destructive (explicit opt-in only):
```bash
# Erases existing shards under --out-dir/shards and rebuilds from scratch
PYTHONPATH=. python scripts/build_phase14_acquisition.py --rebuild --out-dir artifacts/corpus_test
```

---

## 6. Known Limitations

- Actual verified corpus size remains `304,032` training tokens (`data/corpus_phase14/shards`); no bulk download or pretraining was executed in Phase 15.
- 1M/10M/20M document SQLite metrics are linear extrapolations from 20k hashes; B-tree page depth and SSD/Drive I/O latency will differ at multi-million scale.
- No live CUDA GPU benchmark exists in this CPU container; GPU training tests remain skipped.
- `data/registry/brainstine_source_register.json` currently has 5 `APPROVED`, 2 `REJECTED`, and 4 `NEEDS_MANUAL_REVIEW` sources. Reaching 10B tokens requires expanding legally approved bulk sources beyond Wikipedia intros.
- `SQLiteHashLedger` inside `WikimediaAPIAdapter` should be kept separate from `<shards_dir>/.dedup_ledger.sqlite` so fetch deduplication does not pre-assign every document to `train`.
