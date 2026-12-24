# Brainstine Model Lab — Checkpoint Recovery Report & Verified Inventory

**Audit Timestamp (UTC):** `2026-12-24`  
**Audit Scope:** Local AI Studio workspace filesystem, `.gitignore`, Git metadata, `docs/PHASE_3_TRAINING_RUN.json`, `checkpoints/phase3_lm/phase2_provenance.json`, and all `.pt` checkpoint payloads.

## 1. Root Cause: Why Step 2,050 Was Missing in Colab & Google Drive

1. **Step 2,050 actually exists on disk inside THIS AI Studio workspace.**  
   Path: `checkpoints/phase3_lm/brainstine_step_002050.pt` (`74,571,875` bytes, SHA-256 `82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4`).  
   It was written cleanly at `2026-12-24T19:49:53Z` by `scripts/run_phase3_pilot_training.py` (`exact_continuation`, `Step 2,000 -> 2,050`, `101/101` tensors changed, `L2 delta = 2.788993`).
2. **`.gitignore` intentionally blocks ALL checkpoints and shards from Git commits:**  
   Active rules confirmed in `.gitignore`: `checkpoints/`, `artifacts/`, `*.pt`, `*.pth`, and `*.bin`.  
   Even a normal Git push to GitHub will **never** upload any `.pt` checkpoint or `.bin` shard file.
3. **No `.git` metadata or mounted Google Drive in this container:**  
   `git status`, `git branch -a`, `git remote -v`, `git log`, and `git tag -l` all returned `fatal: not a git repository (or any of the parent directories): .git`, and `/content/drive` is not mounted. Consequently, Step `2,050` (and every Phase 1 checkpoint) exists **only** on the AI Studio container filesystem and was **never committed, released, or uploaded to Google Drive**.
4. **Action Taken:** Added a read-only SHA-256 sidecar `checkpoints/phase3_lm/brainstine_step_002050.pt.sha256` and generated `checkpoints/recovery_transfer_manifest.json` without modifying a single byte of any historical `.pt` checkpoint or report.

## 2. Verified Checkpoint Inventory (`10 / 10` Readable & Compatible)

Full machine-readable record: `docs/CHECKPOINT_INVENTORY_VERIFIED.json`.

- **Tokenizer V3:** `data/corpus_phase10/tokenizer_v3.json` (`vocab_size=4096`, `file_sha256=bc1b6d05...78d4`, `vocab_sha256=4db0749d...b2a7`).
- **Model Architecture (`colab_starter`):** `d_model=256, n_layers=6, n_heads=8, d_ff=1024, context_length=256, vocab_size=4096, tie_weights=true, pos_encoding=learned` (`5,853,184` params). Identical across all 10 checkpoints.
- **Dataset Manifest Hashes Verified:**
  - `data/corpus_v3_curated/shards/manifest.json`: `848354fab4e46acb652cf567175387716ca3001e37fd9dd24edcdad4955bff8c`
  - `data/corpus_phase3/shards/manifest.json`: `83256a319e55eeb695cbe3eb1b64df6fe7625a1813bdd89c8da2d12e3808cba9`
  - `data/corpus_phase3_secondary/shards/manifest.json`: `d2dacd93a2fa9ceb4c18d95a67577cf41e21d6483cc960236a52e353e42a4e79`

| Checkpoint Path | Step | Bytes | SHA-256 (Prefix) | Sidecar | Weights / Opt Finite | Opt Entries | Scheduler (`cur / max`) | Compat |
| :--- | ---: | ---: | :--- | :---: | :---: | ---: | :--- | :---: |
| `checkpoints/phase3_lm/brainstine_step_002050.pt` | `2050` | `74,571,875` | `82d2948a8dbc...` | Match (added) | `True / True` | `100` | `50 / 50` (reset needed) | **Exact** |
| `checkpoints/phase1_lm/best_val.pt` | `2000` | `74,574,243` | `7c861acbfdc8...` | Match | `True / True` | `100` | `1600 / 1600` (reset needed) | **Exact** |
| `checkpoints/phase1_lm/brainstine_step_002000.pt` | `2000` | `74,574,243` | `7c861acbfdc8...` | Match | `True / True` | `100` | `1600 / 1600` (reset needed) | **Exact** |
| `checkpoints/phase1_lm/final_latest.pt` | `2000` | `74,574,243` | `7c861acbfdc8...` | Match | `True / True` | `100` | `1600 / 1600` (reset needed) | **Exact** |
| `checkpoints/phase1_lm/final_phase1.pt` | `2000` | `74,574,243` | `7c861acbfdc8...` | Match | `True / True` | `100` | `1600 / 1600` (reset needed) | **Exact** |
| `checkpoints/phase1_lm/brainstine_step_001600.pt` | `1600` | `74,573,923` | `00a1947ed427...` | Match | `True / True` | `100` | Completed | **Exact** |
| `checkpoints/phase1_lm/brainstine_step_001200.pt` | `1200` | `74,573,603` | `a04849c9ccef...` | Match | `True / True` | `100` | Completed | **Exact** |
| `checkpoints/phase1_lm/brainstine_step_000800.pt` | `800` | `74,573,283` | `e255400b75bd...` | Match | `True / True` | `100` | Completed | **Exact** |
| `checkpoints/phase1_lm/step_000400_baseline.pt` | `400` | `74,573,027` | `505e5e01c039...` | Match | `True / True` | `100` | `400 / 400` (reset needed) | **Exact** |
| `checkpoints/phase1_lm/step_000000_baseline.pt` | `0` | `27,656,415` | `981bdcb0f1d3...` | Match | `True / True` | `0` | `0 / 400` | **Exact** |

## 3. Exact Training Recovery Decision

Full JSON decision: `docs/CHECKPOINT_RECOVERY_DECISION.json`.

| Environment | Recommended Mode | Selected Anchor | Optimizer / Scheduler Handling |
| :--- | :--- | :--- | :--- |
| **Inside this AI Studio workspace** | **`exact_continuation`** | `checkpoints/phase3_lm/brainstine_step_002050.pt` (newest, Step `2,050`) — *or* `checkpoints/phase1_lm/best_val.pt` (Step `2,000`, cleanest pre-drift V3 anchor) | Preserve weights + AdamW `100` state entries (`use_fresh_optimizer=False`); **reset LR scheduler** (`reset_scheduler_on_resume=True`) because both completed prior cosine schedules. |
| **Google Colab / Drive (currently empty)** | **Transfer first -> `exact_continuation`** | Upload `brainstine_step_002050.pt` (+ `.sha256`) and/or `best_val.pt` (+ `.sha256`) into `MyDrive/brainstine_phase3_lm/checkpoints/` and verify against `checkpoints/recovery_transfer_manifest.json`. | Run `notebooks/brainstine_phase_3_recovery_and_training.ipynb`. If still empty, notebook **hard-stops** rather than silently initializing random weights. |
| **Only if zero checkpoints can be transferred** | **`explicit_fresh_init`** | Explicit opt-in only (`ALLOW_FRESH_INIT = True` in Cell 2) | Fresh AdamW optimizer, Step `0`, clearly labeled `explicit_fresh_init`, written to a new directory so historical records stay intact. |

> **Pre-drift note:** Because Step `2,050` stepped 50 times solely on the Gutenberg-heavy `corpus_phase3` delta (`+0.0780` nats drift on V3 probes, `-0.1136` nats gain on Phase 3 delta val), **`best_val.pt` (`Step 2,000`)** is also preserved as an exact-continuation pre-drift anchor. Set `PREFER_CHECKPOINT_NAME = 'best_val.pt'` in Cell 2 of the recovery notebook if desired.

## 4. Continued Phase 3 Corpus Expansion (Incremental, Non-Destructive)

Added **`data/corpus_phase3_secondary_ext/`** via `scripts/expand_phase3_secondary_batch.py` without modifying any prior dataset or report:
- **Live Source:** Simple English Wikipedia API (`CC-BY-SA-4.0`, deduplicated against `corpus_v3_curated`, `corpus_phase3`, AND `corpus_phase3_secondary`; `13` duplicates skipped).
- **Acquired:** `10` fresh STEM docs (`mathematics`: `3`, `physics`: `4`, `chemistry`: `1`, `biology`: `2`).
- **Verified New Shards (`valid=true`, `manifest_sha256=c20dc1df...e90`):** **`+36,016` train + `+5,170` val = `+41,186` new secondary tokens**.
- **Combined Isolated Secondary Corpus:** **`63,071` verified unique tokens** (`shortfall_to_20m = 19,936,929`).
- **Main Corpus Unchanged & Verified:** **`12,557,352`** unique materialized train tokens (`shortfall_to_100m = 87,442,648`).
