# LIGHTNING — Final Corpus Expansion & Binary Shard Materialization Report

**Generated:** `2026-12-29`  
**Overall Expansion Status:** **BLOCKED** (external runtime blocker: Google Colab / Google Drive at `/content/drive/MyDrive/LIGHTNING` is not mounted in this environment; ephemeral container snapshot contains zero `.bin` shards and is missing `train_docs.jsonl` and `wikimedia_1b_stream.jsonl`)  
**Pipeline Repair & Verification Status:** **PASS** (all Drive-path mismatches, staging/atomic promotion, cross-shard double-EOS verification, orphaned/missing sidecar checks, and automated shortfall loop fixed and tested `18/18 OK`)

---

## 1. Required Final Targets vs. Verified On-Disk Binary Shards

These targets apply strictly to **actual verified binary training shards** after cross-corpus deduplication (NOT manifest estimates or acquired streams).

| Dataset | Required Min Train Tokens | Verified On-Disk `.bin` Train Tokens | Shortfall | Shards On Disk (`train` / `val` / `test`) | Orphaned Sidecars (`train` / `val` / `test`) | Status |
|---|---:|---:|---:|---|---|---|
| **V3-15K** (`vocab=15,000`) | `120,000,000` | `0` | `120,000,000` | `0` / `0` / `0` (manifest expects `6` / `1` / `1`) | `36` / `1` / `1` | **BLOCKED** |
| **V2-30K** (`vocab=30,000`) | `100,000,000` | `0` | `100,000,000` | `0` / `0` / `0` (manifest expects `4` / `1` / `1`) | `21` / `1` / `1` | **BLOCKED** |

Authoritative audit file generated directly from disk: `docs/FINAL_DATASET_INTEGRITY_AUDIT.json` (`recovery_complete = false`).

---

## 2. Exact On-Disk Inventory & Manifest Discrepancies Reconciled

### Tokenizer Integrity (Verified Exact Matches)
| Tokenizer | Vocab Size | Expected & Actual `vocab_sha256` | Roundtrip | Status |
|---|---:|---|---|---|
| `v3_15k` | `15,000` | `ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553` | `true` | **PASS** |
| `v2_30k` | `30,000` | `ba8c9425647e3e464ea0be1e23741444cb28963749793bc327e1b1842209ccf5` | `true` | **PASS** |

### Dedup Splits (`data/phase8_2/dedup/`)
| Split | Exists On Disk | Docs | Size (bytes) |
|---|---|---:|---:|
| `train_docs.jsonl` | `false` | `0` | `0` |
| `val_docs.jsonl` | `true` | `199` | `1,494,708` |
| `test_docs.jsonl` | `true` | `263` | `2,048,075` |

### Stale / Historical Manifests vs. Actual Disk
1. `data/corpus_1b_v1/manifest_1b_progress.json` records a prior ephemeral run (`enwiki-latest-pages-articles1.xml-p1p41242.bz2` + `enwiki-latest-pages-articles2.xml-p41243p151573.bz2`) totaling `178,399,100` V3-15K and `105,016,916` V2-30K stream+base train tokens. **However, `data/corpus_1b_v1/fetched/wikimedia_1b_stream.jsonl`, `raw_dumps/`, and `.dedup_ledger_1b.sqlite` are absent from the current snapshot**, so those counts are NOT counted as verified binary shards.
2. `data/phase8_3/shards_v3_15k/train/manifest.json` records the baseline `5,833`-doc / `23,607,047`-token build (`shard_0000..0005.bin`). On disk, **zero `.bin` files exist**, and `36` orphaned `.bin.sha256` sidecars exist (`shard_0000..0005` and `shard_0012..0041`, gap `0006..0011`).
3. `data/phase8_3/shards_v2_30k/train/manifest.json` records the baseline `5,833`-doc / `14,063,029`-token build (`shard_0000..0003.bin`). On disk, **zero `.bin` files exist**, and `21` orphaned `.bin.sha256` sidecars exist (`shard_0000..0003` and `shard_0008..0024`, gap `0004..0007`).
4. `data/brainstine_knowledge.db` is intact (`8,093,696` bytes, `523` docs, `1,569` chunks, `1,569` FTS rows, `fts_in_sync = true`, strictly excluded from neural training token counts).
5. `checkpoints/`: `0` `.pt` files on disk in this snapshot.

---

## 3. Code Fixes Implemented for Persistent Google Drive Execution

1. **`brainstine/phase8_2_corpus.py`**: Added optional `stream_jsonl_override` and `locked_split_dir` arguments to `collect_and_deduplicate_local_corpus` so Drive-hosted `wikimedia_1b_stream.jsonl` is deduplicated strictly against locked Drive `val`/`test` splits first (preserving anti-leakage and license allowlists).
2. **`scripts/bootstrap_local_runtime.py`**: Added `--stream-jsonl`, `--dedup-dir`, `--shards-root`, `--kb-path`, and `--audit-out` flags, preserving locked held-out splits when present in `--dedup-dir` and checking Drive manifests in `_expected_min_train_docs`.
3. **`scripts/expand_corpus_from_wikimedia_dump.py`**: Added `--dedup-dir` to preload existing locked Drive `test`/`val`/`train` hashes and SimHash-64 buckets before accepting new dump pages.
4. **`scripts/build_shards_streaming.py`**:
   - Added `--out-dir`, `--staging-dir`, `--promote`, `--verify-existing`, `--min-train-tokens`, `--tokenizer-path`, and `--allow-direct-overwrite`.
   - Tightened resume signature (`input_sig`) to cover `train`/`val`/`test` sizes+mtimes, `vocab_sha256`, and `shard_size_tokens`.
   - Cleans stale `.tmp` files on resume without touching committed `.bin` shards.
   - Refuses direct `--reset` inside a non-empty live shard dir unless `--staging-dir` or `--allow-direct-overwrite` is explicitly passed.
   - Independently verifies staged shards (existence, non-empty, even byte size, SHA-256 vs sidecar & manifest, zero orphaned sidecars, zero out-of-range token IDs, zero within- OR cross-shard double-EOS, exact `EOS == num_documents`, exact `vocab_sha256`, optional `--min-train-tokens`), rewrites manifest paths to the live target, backs up existing live dir to `.prev_<timestamp>`, and atomically promotes (with automatic rollback on failure).
5. **`training/dataset_integrity_audit.py`**:
   - Added optional CLI path overrides (`--dedup-dir`, `--shards-v3-15k`, `--shards-v2-30k`, `--shards-v3-4k`, `--shards-v2-16k`, `--kb-db`).
   - Strengthened shard checks to detect `missing_sidecars`, `orphaned_sidecars`, `odd_byte_files`, and **cross-shard** `double_eos_count`.
   - Enforced `not double_eos_detected` inside `corpus_recovery_gate.recovery_complete`.
6. **`scripts/build_corpus_expansion_notebook.py` & `notebooks/lightning_corpus_expansion.ipynb`**:
   - Unified all persistent paths explicitly under `/content/drive/MyDrive/LIGHTNING`.
   - Default safety gates remain `False` (`EXPAND_CORPUS_NOW = False`, `ALLOW_LOCAL_NON_DRIVE = False`).
   - Added Stage 0 read-only recovery inspection (detects orphaned sidecars; refuses to trust stale manifests).
   - Added automated shortfall continuation loop over official CC-BY-SA-4.0 Wikimedia dumps (`enwiki-1..4` + `simplewiki`) using staging + atomic promotion until **both** actual binary shard counts pass `120M` / `100M` and every integrity gate passes.
   - Added read-only final persistence/restart verification cell using `--verify-existing --min-train-tokens`.

---

## 4. Verification Matrix (`PASS / FAIL / BLOCKED / NOT TESTED`)

| Check | Status | Evidence |
|---|---|---|
| V3-15K & V2-30K tokenizer files and exact `vocab_sha256` | **PASS** | Exact hashes verified; roundtrip `true` |
| Pure-Python unit tests (`test_corpus_recovery` + `test_drive_expansion_pipeline`) | **PASS** | `18/18 OK` in `6.219s` |
| Custom Drive path override + locked `val`/`test` anti-leakage | **PASS** | Verified in unit test |
| Streaming byte-offset resume bit-for-bit identical to single-pass | **PASS** | SHA-256 matched across `train`/`val`/`test` |
| Staging -> verify -> atomic promote & rollback/block on failure | **PASS** | Verified; live dir preserved when `--min-train-tokens` unmet |
| Cross-shard double-EOS, missing/orphaned sidecar, and odd-byte audit detection | **PASS** | Verified in unit test & caught real orphaned sidecars on disk |
| `notebooks/lightning_corpus_expansion.ipynb` generation & Python AST parse | **PASS** | `6` cells written cleanly |
| Real read-only integrity audit written to `docs/FINAL_DATASET_INTEGRITY_AUDIT.json` | **PASS** | Accurately reports `0` `.bin` tokens & orphaned sidecars |
| Persistent Google Drive mount (`/content/drive/MyDrive/LIGHTNING`) | **BLOCKED** | `/content/drive` does not exist in this sandbox |
| Live Colab Wikimedia dump download & full `120M` / `100M` Drive expansion | **BLOCKED** | Requires Google Colab CPU runtime + mounted Drive |
| Final `V3-15K >= 120M` & `V2-30K >= 100M` binary shard materialization on Drive | **BLOCKED** | `0` verified `.bin` tokens on disk |
| Post-restart Colab Drive persistence verification | **NOT TESTED** | Pending authorized Colab execution |
| Neural pretraining launch | **NOT TESTED** | Intentionally not launched per mission rules |

---

## 5. Required Next Step to Clear the Blocker

Open `notebooks/lightning_corpus_expansion.ipynb` on a **CPU-only Google Colab runtime**, verify Drive mounts at `/content/drive/MyDrive/LIGHTNING`, run Cells 1–3 for Stage 0 inspection, then set `EXPAND_CORPUS_NOW = True` and run Cell 4 and Cell 5. Follow `docs/COLAB_CORPUS_EXPANSION_RECOVERY_GUIDE.md` for full execution and recovery instructions.
