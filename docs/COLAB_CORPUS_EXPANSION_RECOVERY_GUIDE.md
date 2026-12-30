# LIGHTNING — Colab Corpus Expansion & Recovery Guide

Use this runbook to execute and verify the full **V3-15K `>= 120,000,000`** and **V2-30K `>= 100,000,000`** binary shard materialization on a **CPU-only Google Colab runtime** with persistent Google Drive storage.

---

## 1. Persistent Google Drive Layout

All artifacts resolve explicitly to `/content/drive/MyDrive/LIGHTNING`:

```text
/content/drive/MyDrive/LIGHTNING/
├── corpus_1b_v1/
│   ├── raw_dumps/                      # Official CC-BY-SA-4.0 Wikimedia XML .bz2 dumps
│   ├── fetched/
│   │   └── wikimedia_1b_stream.jsonl   # Resumable accepted stream (single-EOS accounted)
│   ├── .dedup_ledger_1b.sqlite         # Exact/normalized dedup ledger
│   ├── acquisition_state.json          # Checkpoint state
│   ├── dump_expansion_state.json       # Dump provenance & SHA-256s
│   └── manifest_1b_progress.json       # Stream-stage accounting
├── data/
│   ├── phase8_2/dedup/                 # Locked val/test splits + deduped train_docs.jsonl
│   │   ├── train_docs.jsonl
│   │   ├── val_docs.jsonl
│   │   ├── test_docs.jsonl
│   │   └── dedup_summary.json
│   └── phase8_3/
│       ├── shards_v3_15k/              # Live verified V3-15K uint16 shards + .sha256 + manifests
│       ├── shards_v2_30k/              # Live verified V2-30K uint16 shards + .sha256 + manifests
│       ├── _staging_shards_v3_15k/     # Temporary build dir (deleted/renamed on promotion)
│       └── _staging_shards_v2_30k/     # Temporary build dir (deleted/renamed on promotion)
└── docs/
    └── FINAL_DATASET_INTEGRITY_AUDIT.json
```

---

## 2. Step-by-Step Colab Execution

1. **Select CPU-only runtime** in Google Colab (`Runtime → Change runtime type → CPU`). Do not waste GPU quota on corpus expansion.
2. **Clone/open the LIGHTNING repository** and open `notebooks/lightning_corpus_expansion.ipynb`.
3. **Run Cell 1 (Safety Gates):** Confirm defaults:
   - `TARGET_V3_15K = 120_000_000`
   - `TARGET_V2_30K = 100_000_000`
   - `DRIVE_ROOT_STR = '/content/drive/MyDrive/LIGHTNING'`
   - `ALLOW_LOCAL_NON_DRIVE = False` (ensures nothing writes to ephemeral `/content` disk)
4. **Run Cell 2 (Drive Mount & Write Probe):** Authorizes Google Drive, creates the explicit directory tree, and confirms write/read roundtrip via `.write_probe`.
5. **Run Cell 3 (Stage 0 Read-Only Recovery Inspection):**
   - Verifies exact tokenizer vocab hashes:
     - `v3_15k`: `ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553`
     - `v2_30k`: `ba8c9425647e3e464ea0be1e23741444cb28963749793bc327e1b1842209ccf5`
   - Lists actual on-disk bytes for `wikimedia_1b_stream.jsonl`, `.dedup_ledger_1b.sqlite`, dedup splits, and live `.bin` shards.
   - Flags any orphaned `.bin.sha256` sidecars (never trusts stale manifest totals).
6. **Authorize Expansion:** In Cell 1, set `EXPAND_CORPUS_NOW = True`, then run **Cell 4**.
   - Seeds locked `val_docs.jsonl` and `test_docs.jsonl` onto Drive on the first run only (never overwrites existing locked held-out splits).
   - Iterates official Wikimedia CC-BY-SA-4.0 dumps (`enwiki-1`, `enwiki-2`, `enwiki-3`, `enwiki-4`, `simplewiki`).
   - Runs `expand_corpus_from_wikimedia_dump.py` with `--out-dir` and `--dedup-dir` on Drive (resumable via SQLite ledger + `skip_pageids`, checkpoints every `1,000` docs).
   - Runs `bootstrap_local_runtime.py` with `--stream-jsonl` and `--dedup-dir` on Drive (strict exact/normalized/SimHash-64 cross-corpus dedup + locked `val`/`test` anti-leakage).
   - Builds shards into `_staging_shards_v3_15k` / `_staging_shards_v2_30k` via `build_shards_streaming.py --staging-dir ... --promote`.
   - Independently verifies every shard before atomically promoting into `shards_v3_15k` / `shards_v2_30k` (keeping prior live shards at `.prev_<timestamp>`).
   - Audits Drive paths with `training/dataset_integrity_audit.py` and writes `DRIVE_ROOT/docs/FINAL_DATASET_INTEGRITY_AUDIT.json`.
   - **Automatically continues** to the next approved dump chunk (expanding `margin` by `+15M`) until `corpus_recovery_gate.recovery_complete == True`.
7. **Run Cell 5 (Final Read-Only Gate):** Verifies both promoted Drive shard directories with `--verify-existing --min-train-tokens` and prints the final `corpus_recovery_gate` JSON.

---

## 3. Recovery After Runtime Disconnect or Interruption

- **During dump download:** `curl -C -` resumes partial `.bz2` downloads automatically from Drive.
- **During Wikimedia parsing:** `expand_corpus_from_wikimedia_dump.py` heals any truncated trailing JSONL line into `quarantined_records.jsonl`, reconciles with `.dedup_ledger_1b.sqlite`, skips already-ingested `pageid`s and exact/norm/SimHash duplicates, and continues without double-counting.
- **During streaming shard build:** `build_shards_streaming.py` saves byte offset, `shard_idx`, `num_docs`, `total_tokens`, `eos_boundary_tokens`, and `prev_was_eos` in `.stream_build_state.json`. Re-running without `--reset` cleans any orphaned `.tmp` file and resumes seamlessly.
- **During promotion:** Live `shards_v3_15k` / `shards_v2_30k` directories are never overwritten in place. If verification or promotion fails, the existing live dir is untouched (or automatically rolled back from `.prev_<timestamp>`).

---

## 4. Post-Restart Persistence Verification

After a fresh Colab runtime restart:
1. Run Cells 1–3 to remount Drive and inspect actual files.
2. Run **Cell 5** directly (with `EXPAND_CORPUS_NOW = False`).
3. Confirm:
   - Both `--verify-existing` calls exit `0` with `ok: true` and `errors: []`.
   - `v3_15k_verified_train_tokens >= 120,000,000`.
   - `v2_30k_verified_train_tokens >= 100,000,000`.
   - `leakage_free == true`, `double_eos_detected == false`, `both_shard_sets_verified == true`, `recovery_complete == true`.
   - Once satisfied, you may optionally delete old `*.prev_*` backup directories on Drive to reclaim disk space.

---

## 5. Exact Manual CLI Reference (Drive Root)

```bash
DRIVE=/content/drive/MyDrive/LIGHTNING

python3 scripts/build_shards_streaming.py \
  --shard-set v3_15k \
  --dedup-dir "$DRIVE/data/phase8_2/dedup" \
  --out-dir "$DRIVE/data/phase8_3/shards_v3_15k" \
  --verify-existing --min-train-tokens 120000000

python3 scripts/build_shards_streaming.py \
  --shard-set v2_30k \
  --dedup-dir "$DRIVE/data/phase8_2/dedup" \
  --out-dir "$DRIVE/data/phase8_3/shards_v2_30k" \
  --verify-existing --min-train-tokens 100000000

python3 training/dataset_integrity_audit.py \
  --dedup-dir "$DRIVE/data/phase8_2/dedup" \
  --shards-v3-15k "$DRIVE/data/phase8_3/shards_v3_15k" \
  --shards-v2-30k "$DRIVE/data/phase8_3/shards_v2_30k" \
  --out "$DRIVE/docs/FINAL_DATASET_INTEGRITY_AUDIT.json"
```
