# Brainstine Model Lab — Phase 4 Final Report

**Date (UTC):** `2026-12-24`  
**Starting Checkpoint (Verified & Preserved Unchanged):** `checkpoints/phase3_lm/brainstine_step_002050.pt` (`74,571,875` B, SHA-256 `82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4`)  
**Phase 1/2 Anchor (Preserved Unchanged):** `checkpoints/phase1_lm/best_val.pt` (`74,574,243` B, SHA-256 `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d`)

## 1. Checkpoint Transfer Package (Gitignored — Zero GitHub Binaries)

- **Archive Path:** `artifacts/phase4_transfer/brainstine_phase4_transfer_bundle.tar.gz` (`137,584,804` B, SHA-256 `2bd78d84d91b0676f64b606081e677ccb865e9aae7b5be0a351defcab2eb7f59`)
- **Contains:** `brainstine_step_002050.pt` + `.sha256`, `best_val.pt` + `.sha256`, `recovery_transfer_manifest.json`, `tokenizer_v3.json`, all corpus/reasoning/curriculum manifests, `BUNDLE_CONTENTS_SHA256.json`, and `RESTORE_INSTRUCTIONS.md`.
- **Target Google Drive Directory:** `MyDrive/brainstine_phase3_lm/checkpoints/`
- **Browser Download Routes Added (`server.ts`, allowlisted & read-only):**
  - `GET /api/phase4/transfer-manifest`
  - `GET /api/phase4/transfer-package` (streams `.tar.gz` with `X-Content-SHA256` header)
  - `GET /api/phase4/transfer-file/<filename>` (allowlisted single-file downloads)

## 2. Updated Colab GPU Notebook (`notebooks/brainstine_phase_4_gpu_training.ipynb`)

- AST-validated (`6` cells, `5` code cells, `syntax_errors=[]`, `forbidden_llm_imports=[]`, `gemini_independent_runtime=true`).
- Mounts Google Drive, verifies Step `2,050` exact SHA-256, sidecar, transfer manifest, Tokenizer V3 hash, dataset manifest, and architecture compatibility — **hard-stops** on any failure and **never silently initializes random weights**.
- Preserves model weights + AdamW optimizer state, applies safe cosine LR scheduler reset, trains with mixed-corpus V3 replay, writes interval checkpoints + separate `best_val_phase4.pt` + `.sha256` sidecars, supports exact interruption/resumption, and evaluates held-out `test` + 10-domain intelligence suite.

## 3. Actual Executed Training Summary (Honest Hardware Labeling)

- **Actual Hardware:** **CPU only** (`device="cpu"`, `cuda_available=false`, `2` CPU threads, `mixed_precision="none"`). **No GPU is present in this AI Studio container — GPU training is NOT claimed.**
- **Mixed-Corpus V3 Replay Dataset:** `data/corpus_phase4_mixed/shards/` (`valid=true`, `leakage_detected=false`, `manifest_sha256=dbb1cd827b0b588047ee144d969ad6b15eb0d93f936ec5a512c9012dfe0925f9`):
  - `total_train_tokens`: `2,997,371` (`50.04%` V3 replay `1,500,000` + `48.04%` Phase 3 delta `1,440,000` + `1.91%` STEM tutoring `57,309`).
  - Exact isolated copies of `corpus_v3_curated` `val` (`578,965` tokens) and `test` (`845,279` tokens).
- **Two-Leg Exact Resumption Run (`scripts/run_phase4_training.py`, `docs/PHASE_4_TRAINING_RUN.json`):**
  - **Leg 1:** `Step 2,050 -> 2,125` (`exact_continuation`, `use_fresh_optimizer=False`, `reset_scheduler_on_resume=True`, `~76,782` non-pad tokens, `1,151–1,328` tok/s).
  - **Leg 2:** `Step 2,125 -> 2,200` (exact resumption from `brainstine_step_002125.pt`, proving interruption/resumption works end-to-end).
  - **Total Optimizer Steps Completed This Run:** **`150`** (`Step 2,050 -> 2,200`)
  - **Non-Pad Tokens Processed This Run:** **`153,563`** (`2,252,213` cumulative since Step `0`)
  - **Real Weight Mutation vs Step 2,050:** **`101 / 101` tensors changed**, `L2 delta = 3.721807`, wall time `154.67s`.
- **Saved Phase 4 Checkpoints & Hashes:**
  - `checkpoints/phase4_lm/brainstine_step_002200.pt` (`74,572,771` B, SHA-256 `364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666`, `.sha256` sidecar verified)
  - `checkpoints/phase4_lm/best_val_phase4.pt` (`74,572,771` B, `best_val_step=2200`, `best_val_loss=3.494797`, SHA-256 `364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666`, `.sha256` sidecar verified)

## 4. Comparative Evaluation Results (`Step 2,000` vs `Step 2,050` vs `Step 2,200`)

Full record: `docs/PHASE_4_EVAL_RESULTS.json`. All 3 LM splits evaluated over `24` deterministic batches (`12,285–12,286` non-pad tokens) with strict document isolation.

| Metric | `Step 2,000` (`best_val.pt`) | `Step 2,050` (`phase3_lm`) | **`Step 2,200` (`phase4_lm`)** | Change (`2,200` vs `2,000`) |
| :--- | ---: | ---: | ---: | ---: |
| Isolated `V3 val` loss / PPL / acc | `3.5291` / `34.09` / `40.65%` | `3.5110` / `33.48` / `40.60%` | **`3.4948` / `32.94` / `40.96%`** | **`-0.0343` / `-1.15` / `+0.31 pp`** |
| **Isolated `V3 test` loss / PPL / acc** | `4.2105` / `67.39` / `32.35%` | `4.1557` / `63.79` / `32.41%` | **`4.1226` / `61.72` / `32.66%`** | **`-0.0879` / `-5.67` / `+0.31 pp`** |
| `Phase 3 delta val` loss / PPL / acc | `3.9670` / `52.83` / `35.09%` | `3.8546` / `47.21` / `35.65%` | **`3.7779` / `43.72` / `35.93%`** | **`-0.1891` / `-9.10` / `+0.84 pp`** |
| 10-domain `generalization` loss / PPL | `4.3241` / `75.50` | `4.3917` / `80.78` (drift) | **`4.3207` / `75.25`** | **`-0.0034` / `-0.25`** |
| 10-domain `generalization` MCQ acc (`25%` chance) | `10.0%` | `20.0%` | `10.0%` | `0.0 pp` (still sub-chance) |
| 10-domain `memorization` probe loss / PPL | `3.7479` / `42.43` | `3.8259` / `45.88` (drift) | `3.7641` / `43.13` | `+0.0162` (recovered `-0.0618` vs `2,050`) |
| `reasoning_suite_phase3/test_ood` (`39` items, `13` domains) | `4.1249` / `61.86` | `4.2327` / `68.90` (drift) | `4.1661` / `64.46` | `+0.0412` (recovered `-0.0666` vs `2,050`) |

## 5. Remaining Blockers

1. **No GPU in AI Studio container:** Multi-epoch training over the full `12.56M+` tokens and stages `2–6` of the curriculum (instruction SFT, math/science, logic, programming, tutoring) require uploading `brainstine_phase4_transfer_bundle.tar.gz` to Google Drive and executing `notebooks/brainstine_phase_4_gpu_training.ipynb` on a free Google Colab T4 GPU.
2. **Reasoning accuracy & repetition loops:** A `5.85M`-parameter LM trained for `2,200` total steps (`2.25M` cumulative tokens seen) lowers perplexity cleanly on all held-out splits, but remains below chance on 4-way MCQ (`10%`) with `13/20` greedy repetition loops — solving this requires GPU-scale pretraining plus Stage 2–6 SFT/reasoning fine-tuning.
3. **Unrelated template lint issue:** `vite.config.ts(10,29)` has a pre-existing TypeScript error (`apply: string`); all Python ML code and runtime builds succeed cleanly.
