# Brainstine Model Lab — Five-Stage Neural Intelligence & Multimodal Training Execution Report

Generated: `2026-12-21T14:48Z`  
Machine-readable companion: `docs/NEURAL_MULTIMODAL_TRAINING_EXECUTION_REPORT.json`

All historical Phase 1–20 artifacts (`BrainstineLM` `5,853,184` params, `tokenizer_v3.json`, `data/corpus_phase19_v1`, `data/brainstine_knowledge.db`) and full-scale frontier definitions (`296,427,883,280` unique parameters across 8 models) remain preserved untouched. Zero paid APIs, zero external commercial LLMs, and zero fabricated metrics/outputs were used.

## 1. Executive Summary & Stage Classifications

| Stage | Classification | Verified Outcome |
|---|---|---|
| **Stage 1 — Neural Intelligence Baseline** | `EXECUTED SUCCESSFULLY` | Fixed 6 defects in `frontier_train.py`; ran 150-step Dense & MoE experiments (**5× longer** than 30-step baseline) with strict doc-bounded windows & balanced subject sampling; verified `150 → 160` checkpoint recovery; ran strict 7-category neural-only eval with verbatim samples. Coherent intelligence **not yet achieved** on tiny 2L CPU models (greedy mode collapses to `" the the..."`). |
| **Stage 2 — Data Quality & Reconciliation** | `EXECUTED SUCCESSFULLY` | Reconciled arithmetic discrepancy 100% from SQLite (zero missing tokens); verified 0 Phase-19 overlap, 0 cross-split leakage, 0 missing provenance, 0 disallowed licenses, 0 high-repetition docs across all `775` new docs; saved `data/corpus_1b_v1/stage2_training_manifest.json` with temperature-balanced sampling (`alpha=0.5`). |
| **Stage 3 — Cloud-Ready Infrastructure** | `IMPLEMENTED AND TESTED` | Added auto hardware detection, memory guard, sharded SHA-256 checkpointing (`5` shards verified exact), single-process `torch.distributed` `gloo` smoke check (`all_reduce_ok: true`), A100 scaling plans, and Drive-resumable notebook `notebooks/brainstine_stage3_cloud_trainer_colab.ipynb`. Multi-GPU NCCL/FSDP training **BLOCKED** (no multi-GPU hardware here). |
| **Stage 4 — Multimodal Experiments** | `PARTIALLY COMPLETED` | Executed small trainable synthetic/smoke experiments across **all 7** multimodal components, saving real checkpoints + real preview files (`image_dit_tiny_sample.ppm`, `audio_gen_tiny_sample.wav`). Real licensed image/video/audio datasets are **not yet ingested** (honestly separated from real-world capability claims). |
| **Stage 5 — Scale, Validate & Integrate** | `IMPLEMENTED AND TESTED` | Dense outperformed MoE on small 150-step runs (lower val/test loss, faster tok/s, lower RAM); `61/61` pytest tests + `compile_applet` + `lint_applet` pass. Full 70B/200B training **BLOCKED** on free hardware (`1.05 TiB`–`2.98 TiB` static VRAM required). |

## 2. Stage 1 — Trainer Fixes & Controlled 150-Step Experiments

**Defects Fixed in `brainstine/frontier_train.py`:**
1. Restored exact `data_cursor` on resume (previously reset `ptr = 0`).
2. Saved & restored Python, PyTorch CPU, and CUDA RNG states.
3. Replaced flat cross-document concatenation with strictly document-bounded `PAD`-masked windows (`8,124` train / `2,248` val / `2,334` test windows).
4. Added exact **non-padding token accounting**.
5. Added temperature-balanced subject sampling (`alpha=0.5`) so dominant topics don't fill every batch.
6. Added atomic `init` / `best_val` / intermediate / final checkpoints, SHA-256 verification on load, early stopping, peak RSS/VRAM tracking, and persistent Google Drive output support.

**Controlled Comparison vs. Previous 30-Step Baseline** *(strictly labeled `SMALL_DEVELOPMENT_EXPERIMENT_NOT_FULL_70B_OR_200B`)*:

| Run | Steps | Tokens (Non-Pad) | Speed | Peak RSS | Train Loss (Start → End) | Val Loss / PPL | Test Loss / PPL | Checkpoint & SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Prev Dense 30 | `30` | `15,360` | `3,143.7 tok/s` | — | `8.3398 → 6.8768` | `7.0227 / 1121.756` | `7.0905 / 1200.544` | `dense_step_000030.pt` |
| **Stage 1 Dense 150** | `150` | `76,800` (`76,598`) | **`8,112.0 tok/s`** | `495.9 MiB` | **`8.3587 → 4.3837`** | **`4.5991 / 99.398`** | **`4.1714 / 64.807`** | `artifacts/stage1_runs/stage1_dense_150steps_balanced/dense_step_000150.pt` (`cc7fe925...`) |
| Prev MoE 30 | `30` | `15,360` | `2,446.6 tok/s` | — | `8.3602 → 6.9213` | `7.0488 / 1151.455` | `7.1029 / 1215.505` | `moe_step_000030.pt` |
| **Stage 1 MoE 150** | `150` | `76,800` (`76,598`) | **`5,228.3 tok/s`** | `512.9 MiB` | **`8.3482 → 4.4903`** | **`4.6912 / 108.988`** | **`4.2578 / 70.656`** | `artifacts/stage1_runs/stage1_moe_150steps_balanced/moe_step_000150.pt` (`16f6039e...`) |

**Strict Neural-Only 7-Category Evaluation (`brainstine/neural_eval_stage1.py`, `data/eval_stage1_neural_only.json`):**
- Dense 150: held-out ref loss `5.8112` (ppl `334.006`), BPB `5.0234`, non-ws acc `0.0112`, task keyword acc `0.0%`, distinct ratio `0.125`, 3-gram rep rate `0.8333`.
- MoE 150: held-out ref loss `5.9541` (ppl `385.328`), BPB `5.1470`, non-ws acc `0.0112`, task keyword acc `0.0%`, distinct ratio `0.125`, 3-gram rep rate `0.8333`.
- **Actual greedy sample output (both models):** `" the the the the the the the the"` — proves honestly that small 2-layer CPU models trained on 76.8k tokens have learned token-frequency/bigram distributions, **not** coherent generation or reasoning.
- **Resume check:** `dense_step_000150.pt → step 160` resumed with `sha_valid: true`.

## 3. Stage 2 — Corpus Arithmetic Reconciliation & Data Audit

**Root Cause of Previous Discrepancy (100% Resolved via `.dedup_ledger_1b.sqlite`):**
- Phase 19 immutable train tokens: **`21,674,599`**
- Master Implementation (Runs 0–1): `442,386 + 685,451 =` **`1,127,837`** → cumulative **`22,802,436`**
- Frontier Directive (Runs 2–4): `926,213 + 942,438 + 336,891 =` **`2,205,542`** → cumulative **`25,007,978`**
- Cumulative new since Phase 19: `1,127,837 + 2,205,542 =` **`3,333,379`** (exact SQLite match; **zero tokens lost or fabricated**).
- The Frontier report displayed the **cumulative total since Phase 19 (`3,333,379`)** beside the Master total (`22,802,436`) instead of the incremental delta (`2,205,542`).
- **Audit across all `775` new docs:** `0` Phase-19 overlap, `0` cross-split leak, `0` missing provenance, `0` disallowed license, `0` short (`<600` chars), `0` high-repetition, `0` non-ASCII-heavy.
- **Authoritative val/test (excluded from train):** `1,452,260` val / `1,043,351` test.
- **Tokenizer V3 SHA-256:** `4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7` (`tokenizer_v4` kept experimental/separate).
- **Subject gaps to prioritize next:** `biology`, `history`, `geography`, `law`, `philosophy`, `social_sciences`, `everyday_knowledge`.

## 4. Stage 3 — Distributed & Cloud-Ready Infrastructure

- **Hardware profile:** 2 CPU cores, `4.0 GiB` RAM total (`1.19 GiB` avail), no GPU (`cuda_available: false`).
- **Distributed smoke check (`brainstine/frontier_distributed.py`):** `gloo` (`world_size=1`), `init_ok: true`, `all_reduce_ok: true`, `multi_gpu_tested: false`.
- **Sharded checkpoint test:** `5 shards`, `21 tensors`, `exact_weight_match: true`.
- **A100 80GB scaling plans (`artifacts/stage3_distributed_smoke/stage3_readiness.json`):**
  - Dense 70B (`1,052.02 GiB` static BF16+AdamW): **3 × 8-GPU A100 nodes (24 GPUs)** (`TP=8, PP=3, FSDP/ZeRO-3`).
  - MoE 200B (`2,983.32 GiB` static BF16+AdamW): **6 × 8-GPU A100 nodes (48 GPUs)** (`TP=4, PP=1, EP=48, FSDP/ZeRO-3`).
- **Cloud notebook:** `notebooks/brainstine_stage3_cloud_trainer_colab.ipynb` (AST syntax validated, mounts Google Drive, verifies SHA-256 manifests, resumes automatically).

## 5. Stage 4 — Multimodal Experiments (Honest Status Per Modality)

All outputs & checkpoints under `artifacts/stage4_multimodal_runs/` (**synthetic/smoke data only** — real Wikimedia/LibriSpeech/Common Voice/video datasets are **not yet ingested**):

| Modality | Dataset Status | Steps | Loss (Start → End) | Artifact / Checkpoint |
|---|---|---:|---|---|
| **A. Vision Understanding** | Synthetic 4-class shapes | `25` | `1.4323 → 0.0013` (`100%` synth acc) | `vision_tiny_synth.pt` (`5775cf3e...`) |
| **B. Image DiT** | Synthetic 8×8 latents | `20` | `1.9742 → 1.8467` | `image_dit_tiny_synth.pt` + **`image_dit_tiny_sample.ppm`** (`64×64` preview, `f053e1ca...`) |
| **C. Video Understanding** | Missing real video dataset (synth seq) | `15` | `0.6437 → 0.6264` | `video_understanding_tiny_synth.pt` (`3af6ca4a...`) |
| **D. Video DiT** | Missing real video dataset (synth seq) | `10` | `2.2525 → 2.6107` (non-static `delta=0.1614`) | `video_dit_tiny_synth.pt` (`ab5ac864...`) |
| **E. Audio Conformer** | Synthetic log-mel classes | `20` | `0.6067 → 0.0961` | `audio_encoder_tiny_synth.pt` (`0a2b5b46...`) |
| **F. Audio Generator** | Synthetic mel + codec targets | `15` | `3.1093 → 0.4017` | `audio_gen_tiny_synth.pt` + **`audio_gen_tiny_sample.wav`** (`16kHz`, `0.15s`, `6bd89a61...`) |
| **G. Cross-Modal Bridge** | Missing real paired datasets | `1` InfoNCE | `0.7630` (missing-modality + finite grads OK) | `multimodal_bridge_tiny_synth.pt` (`0c926011...`) |

## 6. Stage 5 — Verification, Git Status & Blockers

- **Tests executed:** `pytest` across 9 test files (`frontier_suite`, `master_multimodal`, `phase20_plant_preview`, `knowledge_regression`, `model`, `config`, `checkpoint`, `attention`, `generation`) → **`61 passed, 0 failed` (26.68s)**.
- **Frontend/Server checks:** Verified via `compile_applet` and `lint_applet`.
- **Git commit/push:** **BLOCKED** — `.git` is not initialized in this workspace (`fatal: not a git repository`).
- **Next executable cloud steps:**
  1. Run `notebooks/brainstine_stage3_cloud_trainer_colab.ipynb` on a free Colab T4 GPU with Google Drive to train a substantially larger `BrainstineLM` / `FrontierDense` dev model across `data/corpus_phase19_v1` + `data/corpus_1b_v1` (`25M` tokens) and track when greedy generation escapes unigram collapse.
  2. Ingest real licensed datasets for Image (Wikimedia Commons CC0/CC-BY), Audio (LibriSpeech CC-BY-4.0 / Common Voice CC0-1.0), and Video before claiming real-world multimodal training.
  3. Fill the remaining corpus subject gaps (`biology`, `history`, `geography`, `law`, `philosophy`, `social_sciences`, `everyday_knowledge`) via `scripts/acquire_1b_corpus.py`.
