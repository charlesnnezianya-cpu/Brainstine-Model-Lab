# Brainstine Model Lab — Complete Independent Codebase, Neural Training & Multimodal Audit

**Audit Date:** 2026-12-22  
**Workspace:** `/app/applet` (read-only audit; zero source-code edits performed)  
**Audit Standard:** Every claim below is verified directly against on-disk files, AST parsing, exact parameter math, SHA-256 checksums, live HTTP responses, and direct Python execution in the current container. Prior reports are treated strictly as historical claims to be reconciled, never as ground truth.

---

## A. Overall Repository & Engineering Status

| Dimension | Finding | Status |
|---|---|---|
| **Source Codebase Integrity** | 52 Python modules in `brainstine/` (35,696 LOC), 26 scripts (13,485 LOC), 41 test files (11,135 LOC, 290 `test_*` defs), 10 Colab notebooks (70 code cells), 0 syntax errors, 0 `TODO`/`FIXME`/`NotImplementedError` hits | `VERIFIED WORKING` (syntax/AST) |
| **Git History & Remotes** | **No `.git` directory exists** in `/app/applet`. Historical commits `94ff13d` and `70b96a3` cited in prior docs cannot be verified. | `UNVERIFIABLE FROM AVAILABLE FILES` |
| **Python Runtime Environment** | System `/usr/bin/python3` is **3.11.2 stdlib-only**. No `pip3`, `uv`, `pytest`, `ensurepip`, `torch`, `numpy`, or `PIL`. No virtual environment (`/tmp/brainstine_test_venv` absent). | `BLOCKED` |
| **Trained Neural Checkpoints** | **`0` `.pt`, `0` `.pth`, `0` `.safetensors`, `0` `.bin` files anywhere in the repo.** `artifacts/` is completely empty (`0` files). | `NOT IMPLEMENTED` (no trained weights retained) |
| **Frontier Models (8 specs, 296.4B unique params)** | Architecture code and exact parameter counts verified (`diff = 0` vs registry), **0 frontier models trained**, 0 GPU runs executed. | `IMPLEMENTED BUT NOT EXECUTED` |
| **Corpus On-Disk Reality** | Only `12,752,014` V3 train tokens (`3,287` docs, `49/49` subjects) in `data/corpus_v2_20m/splits/train_docs.jsonl` exist and verify on disk today. `2,917` train docs (`8,849,320` tokens), ALL `.bin` shards (v2_20m & Phase 19), `wikimedia_1b_stream.jsonl`, SQLite 1B ledger, and `tokenizer_v4.json` are missing. | `PARTIALLY IMPLEMENTED` / `UNVERIFIABLE FROM AVAILABLE FILES` |
| **Multimodal Media Datasets** | **`0` real images, videos, or audio files** exist anywhere on disk (`0` `.png`/`.jpg`/`.wav`/`.mp4`/`.webm`). `multimodal_dataset_manifest.json` records `0` samples / `0` bytes. | `NOT IMPLEMENTED` |
| **Production Knowledge DB (`brainstine_knowledge.db`)** | Schema exists (18 categories, 172,032 B), **0 documents, 0 chunks, 0 FTS rows.** Retrieval engine itself passes in-memory benchmark (`600` docs, `2.87 ms/query`, `P@1=1.0`, `MRR=1.0`). | `PARTIALLY IMPLEMENTED` |
| **Web Frontend & Express API** | Dev server running on port 3000; `/api/health` returns 200. **Stale/misleading metadata:** hardcodes starter `5,853,184` params (`5.85M`), cites Phase 19 manifest, has no `/api/models/registry`, and falsely reports `knowledge_engine_ready: true` on an empty DB. | `PARTIALLY IMPLEMENTED` |
| **Colab GPU Notebooks** | All 10 notebooks are valid JSON with 0 AST errors, **0 of 70 code cells** contain `execution_count` or outputs. | `IMPLEMENTED BUT NOT EXECUTED` |

### Hardware Snapshot (Current Audit Container)
- **CPU:** 2 cores (no CUDA, no GPU)
- **RAM:** 4.0 GiB total (3.4 GiB available)
- **Disk:** 504 GiB filesystem (281 MiB used, 1%)
- **Present binaries:** `python3` 3.11.2, `node` v22.24.0, `npm` 10.9.9, `bun`, `git`, `ffmpeg`, `ffprobe`, `tsc` 7.1.2
- **Missing binaries/packages:** `pip3`, `uv`, `pytest`, `ensurepip`, `torch`, `numpy`, `PIL`

---

## B. Achievement Matrix (Exact Audit Status Vocabulary)

| Component / Claim | Audit Status | Direct Evidence |
|---|---|---|
| Legacy `BrainstineLM` v1 architecture (`5,853,184` params) | `IMPLEMENTED BUT NOT FULLY VERIFIED` | Exact param formula matches `5,853,184` (`brainstine/model.py`, `config.py`); PyTorch execution blocked in this container. |
| `BrainstineLMv2` 4B architecture (`3,942,894,080` params) | `IMPLEMENTED BUT NOT EXECUTED` | Exact math matches docstring `~3.94B exact` (`brainstine/lm_v2.py`); 0 checkpoints exist. |
| Frontier Dense LM 70B (`70,599,843,840` params) | `IMPLEMENTED BUT NOT EXECUTED` | Matches `FRONTIER_MULTIMODAL_REGISTRY.json` (`diff = 0`). Stale docstring at `frontier_lm.py:9` says `70,602,383,360` (`+2,539,520`). |
| Frontier Sparse MoE 200B (`200,207,372,288` total / `28,450,623,488` active @ 8A) | `IMPLEMENTED BUT NOT EXECUTED` | Matches registry (`diff = 0`). Note: 8A active is +8.45B above the ~20B target; 5A active is `19,249,369,088`. |
| Frontier Vision 2B (`2,029,750,272` params) | `IMPLEMENTED BUT NOT EXECUTED` | Matches registry (`diff = 0`). No real image data or checkpoints. |
| Frontier Image DiT 5B (`5,047,633,984` params) | `IMPLEMENTED BUT NOT EXECUTED` | Matches registry (`diff = 0`). No real image data or checkpoints. |
| Frontier Video Understanding 3B (`3,027,464,193` temporal+AV only) | `IMPLEMENTED BUT NOT EXECUTED` | Matches registry (`diff = 0`). Excludes shared Vision 2B & Audio 1.5B. |
| Frontier Video DiT 10B (`10,212,814,912` params) | `IMPLEMENTED BUT NOT EXECUTED` | Matches registry (`diff = 0`). No real video data or checkpoints. |
| Frontier Audio Conformer 1.5B (`1,940,496,911` params) | `IMPLEMENTED BUT NOT EXECUTED` | Matches registry (`diff = 0`). Stale docstring at `frontier_audio.py:7` says `~1.53B`. |
| Frontier Audio Generator 3B (`3,362,506,880` params) | `IMPLEMENTED BUT NOT EXECUTED` | Matches registry (`diff = 0`). No real audio data or checkpoints. |
| Unified Frontier Multimodal Core & Bridge | `IMPLEMENTED BUT NOT EXECUTED` | `brainstine/frontier_multimodal_core.py` (256 lines) & `frontier_multimodal_train.py` (120 lines) present; zero real-media training runs. |
| Resumable Training Engine (`frontier_train.py`) | `IMPLEMENTED BUT NOT FULLY VERIFIED` | Code genuinely implements doc-bounded windows, PAD masking (`ignore_index=pad_token_id`), `fp16` `GradScaler`, `shuffled_indices` + RNG + cursor persistence, non-finite skips, OOM backoff, early stopping, atomic `.tmp` rename + SHA-256 `.meta.json`. Execution blocked without `torch`. |
| Distributed Training Scaffolding (`frontier_distributed.py`) | `IMPLEMENTED BUT NOT EXECUTED` | 162 LOC; prior reports only tested single-process `gloo`; multi-GPU NCCL/FSDP/ZeRO-3 never executed. |
| Tokenizer V3 (`data/corpus_phase10/tokenizer_v3.json`) | `VERIFIED WORKING` | Pure-Python stdlib load, exact `vocab_size=4096`, `vocab_sha256=4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`, file SHA-256 `bc1b6d05...78d4`, 3/3 roundtrip checks exact. Standalone `' '` token ID 264 accounts for 26–38% of tokens in sample sentences. |
| Tokenizer V4 Implementation (`brainstine/tokenizer_v4.py`) | `IMPLEMENTED BUT NOT FULLY VERIFIED` | 413 LOC pure Python, zero syntax errors; **no trained `tokenizer_v4.json` artifact exists on disk** anywhere in `data/` or `artifacts/`. |
| Corpus V2 20M — Train Split JSONL | `PARTIALLY IMPLEMENTED` | Manifest claims `6,204` docs / `21,601,334` doc tokens (SHA `57dd9d3c...34e6`); on-disk file holds **`3,287` docs / `12,752,014` V3 tokens** (SHA `cdb1cc02...746`), missing `2,917` docs (`8,849,320` tokens). All 3,287 existing docs pass `norm_ws` `content_sha256` verification (`0` mismatches), 49/49 subjects, allowed licenses only. |
| Corpus V2 20M — Val & Test Split JSONLs | `VERIFIED WORKING` | Exact SHA-256 match with `split_manifest.json` (`val`: 163 docs / 579,363 tokens; `test`: 257 docs / 846,191 tokens). `0` mismatches on `norm_ws` `content_sha256`; `0` cross-split overlap. |
| Corpus V2 20M — Binary Shards (`.bin`) | `NOT IMPLEMENTED` (missing from disk) | `0` of `23` `.bin` shards exist (`21` train + `1` val + `1` test). Only leftover `train_0019.bin.tmp` (`1,572,892` B). |
| Phase 19 Corpus Shards (`21,674,599` claimed) | `UNVERIFIABLE FROM AVAILABLE FILES` | Only JSON/MD manifests remain (13 files); all 47 `.bin` shards and `splits/*.jsonl` absent from disk. |
| C1B Stream (`3,333,379` / `4,700,458` claimed) | `UNVERIFIABLE FROM AVAILABLE FILES` | Only 3 JSON + 1 `rejected_log.jsonl` remain; `wikimedia_1b_stream.jsonl` and `.dedup_ledger_1b.sqlite` absent from disk. |
| 1-Billion-Token Corpus Target | `PARTIALLY IMPLEMENTED` | Verified on-disk today: **`12,752,014` unique V3 train tokens (`1.275%` of 1B)**. Manifest-claimed total (`46,615,516` = `4.66%` of 1B) is unverifiable on disk. |
| 49-Subject Neural Evaluation Suite (`eval_49subjects_neural_only_v1.json`) | `VERIFIED WORKING` (dataset file) | 55 probes spanning 49 unique subjects verified on disk (17,133 B). Actual neural model execution on it is blocked without `torch` and checkpoints. |
| Knowledge Engine Library (`brainstine/knowledge.py`) | `VERIFIED WORKING` (engine code) | `test_knowledge_engine` passed **13/13** and `test_master_repair_pure_python` passed **5/5**; in-memory benchmark ingested 600 docs in 1.94s (309.6 docs/s), `2.87 ms/query`, `P@1=1.0`, `MRR=1.0`. |
| Production Knowledge Database (`data/brainstine_knowledge.db`) | `NOT IMPLEMENTED` (empty DB) | `document_count=0`, `chunk_count=0`, `fts_row_count=0`. Causes 12 failures + 1 error in `test_knowledge_regression` and 1 failure in `test_general_intelligence`. |
| Multimodal Real-Media Datasets | `NOT IMPLEMENTED` | `0` real media files downloaded or ingested; `0` bytes in `multimodal_dataset_manifest.json`. |
| Express Backend (`server.ts`) & React UI (`src/App.tsx`) | `PARTIALLY IMPLEMENTED` | Live `/api/health` returns 200; `/api/readiness` falsely sets `knowledge_engine_ready: true` when DB has 0 docs; hardcodes `5,853,184` params & Phase 19 text; `/api/models/registry` returns Vite SPA HTML fallback (not implemented). |
| Colab GPU Notebooks (10 `.ipynb` files) | `IMPLEMENTED BUT NOT EXECUTED` | 10/10 valid JSON, 0/70 code cells executed (`execution_count: null`, zero outputs). |
| Full Test Suite (41 files, 290 `test_*` defs) | `BLOCKED` | `pytest` & `torch` unavailable. Only 5 `unittest` pure-Python modules ran: 38 tests → 23 passed, 14 failed, 1 error. Two test files fail on missing top-level `AUTHORITATIVE_CORPUS_TARGET_TOKENS` (present in `brainstine/__init__.py` lazy/conditional block, inaccessible). |
| Real Trained Neural Competence (factual/reasoning) | `NOT IMPLEMENTED` | Even in historical CPU reports, max factual keyword accuracy was **0/55** on 49-subject benchmark (1/25 chance hit on older V4 breakthrough probe). No GPU-trained weights exist. |

---

## C. Direct Evidence & Source Inventory

### 1. Repository Footprint
- `brainstine/`: **52 files, 35,696 LOC** (31 directly import `torch`), 0 syntax errors.
- `scripts/`: **26 files, 13,485 LOC** (14 directly import `torch`), 0 syntax errors.
- `tests/`: **41 files, 11,135 LOC** (22 directly import `torch`, 19 do not), 290 `test_*` definitions, 0 syntax errors.
- `notebooks/`: **10 `.ipynb` files**, 70 code cells, **0 executed**.
- `artifacts/`: **0 files** (completely empty).
- `data/`: 19 subdirectories + 4 top-level files; only `data/corpus_v2_20m/` (36.0 MB) contains substantial document text (`train_docs.jsonl`, `val_docs.jsonl`, `test_docs.jsonl`).

### 2. Full `brainstine/` 52-Module Inventory

| Module | LOC | Direct `torch` | Classes | Top Funcs | Key Exports / Role |
|---|---:|---|---:|---:|---|
| `__init__.py` | 604 | False | 0 | 0 | Package exports (note: `AUTHORITATIVE_CORPUS_TARGET_TOKENS` fails top-level import from tests) |
| `audio_models.py` | 380 | True | 5 | 5 | Legacy audio encoder/generator configs & RoPE blocks |
| `benchmark_49subjects.py` | 363 | True | 1 | 3 | 49-subject neural-only benchmark (`SubjectProbe`) |
| `checkpoint.py` | 525 | True | 1 | 14 | Checkpoint save/load/compatibility validation |
| `cli.py` | 294 | False | 0 | 11 | Legacy CLI entrypoints |
| `config.py` | 400 | False | 2 | 2 | `BrainstineConfig`, `TrainingConfig`, `5,853,184` starter spec |
| `corpus_engineering.py` | 2181 | False* | 10 | 20 | Corpus target 10B (`AUTHORITATIVE_CORPUS_TARGET_TOKENS = 10_000_000_000`), approval/audit (*transitively imports `torch` via `data_pipeline.py -> dataset.py`) |
| `data_pipeline.py` | 1551 | False* | 9 | 21 | Data import, licensing, source definitions (*transitively imports `torch`) |
| `dataset.py` | 1543 | True | 8 | 15 | Binary shard I/O, dataset errors, conflict checks |
| `dedup_store.py` | 382 | False | 3 | 3 | `SQLiteHashLedger`, split leakage prevention |
| `deployment.py` | 726 | True | 4 | 1 | `BrainstineInferenceEngine`, HTTP server wrapper |
| `domain_registry.py` | 521 | False | 1 | 5 | Canonical 49-subject/domain registry |
| `engine.py` | 998 | True | 3 | 13 | Legacy training engine (`EpochBatchCursor`, instability guard) |
| `evaluation.py` | 1006 | True | 2 | 12 | Evaluation harness & experiment specs |
| `frontier_audio.py` | 318 | True | 6 | 2 | Audio Conformer 1.5B (`1.94B` actual) & Audio Generator 3B |
| `frontier_distributed.py` | 162 | True | 0 | 4 | Hardware detection, single-process gloo/sharded ckpt helpers |
| `frontier_lm.py` | 899 | True | 9 | 6 | Dense 70B & Sparse MoE 200B + dev tiers, SwiGLU, GQA, `generate()` |
| `frontier_multimodal_core.py` | 255 | True | 4 | 0 | `BrainstineFrontierMultimodalBridge`, `BrainstineFrontierMultimodalCore` |
| `frontier_multimodal_train.py` | 119 | True | 1 | 5 | `ModalityTrainingSpec` & smoke trainers |
| `frontier_train.py` | 722 | True | 1 | 15 | Hardened LM trainer (doc-bounded windows, GradScaler, resume, non-finite skip) |
| `frontier_video.py` | 385 | True | 6 | 2 | Video Understanding 3B & Video DiT 10B |
| `frontier_vision.py` | 361 | True | 6 | 2 | Vision Encoder 2B & Image DiT 5B |
| `generation.py` | 255 | True | 1 | 4 | Legacy controlled generation config & sampling |
| `image_dit.py` | 373 | True | 4 | 3 | Earlier 1B-class Image DiT & simple latent autoencoder |
| `instruction.py` | 1408 | True | 3 | 22 | Instruction/conversation dataset formatting |
| `instruction_trainer.py` | 1357 | True | 2 | 18 | SFT/instruction trainer |
| `intelligence.py` | 1059 | False | 10 | 12 | Non-neural NLP analysis, quiz/summary helpers |
| `intelligence_bench.py` | 585 | True | 1 | 8 | Capability probe definitions |
| `intelligence_bench_v2.py` | 337 | True | 2 | 5 | Separated neural vs retrieval benchmark cases |
| `intelligence_program.py` | 124 | False | 1 | 1 | 14-pillar intelligence program definitions |
| `knowledge.py` | 5173 | False | 12 | 48 | SQLite FTS5/BM25 + TF-IDF Knowledge Engine & provenance checks |
| `knowledge_cli.py` | 455 | False | 0 | 22 | CLI for Knowledge DB operations |
| `lm_v2.py` | 707 | True | 6 | 6 | `BrainstineLMv2` 4B (`3,942,894,080` params, RoPE, RMSNorm, 32K ctx) |
| `model.py` | 527 | True | 7 | 3 | Legacy `BrainstineLM` v1 (`5,853,184` params) |
| `multimodal_core.py` | 347 | False | 2 | 2 | Earlier multimodal model registry & status wrapper |
| `multimodal_data.py` | 170 | False | 2 | 1 | `MultimodalDatasetRegistry` with split-leak SHA rejection |
| `neural_eval.py` | 362 | True | 1 | 4 | Neural evaluation v1 |
| `neural_eval_stage1.py` | 446 | True | 1 | 6 | Stage-1 neural-only evaluator (BPB, space/non-space split) |
| `neural_eval_v2.py` | 686 | True | 1 | 4 | Anti-leakage eval suite checks |
| `platform.py` | 446 | False | 6 | 1 | Multimodal capability contracts & unavailable errors |
| `platform_cli.py` | 160 | False | 0 | 11 | Platform CLI |
| `pretraining.py` | 1019 | False | 2 | 12 | Pretraining stage specs & reporting |
| `stratified_sampling.py` | 372 | True | 1 | 7 | 49-subject stratified sampling engine |
| `task_router.py` | 634 | False | 1 | 7 | Query routing & definition typo normalization |
| `tokenizer.py` | 606 | False | 1 | 1 | Production BPE Tokenizer V3 (pure Python, byte fallback) |
| `tokenizer_v4.py` | 413 | False | 1 | 0 | Experimental leading-space Tokenizer V4 (pure Python) |
| `train_cli.py` | 669 | False | 0 | 17 | Legacy training CLI |
| `training.py` | 833 | True | 5 | 13 | Legacy AMP/batch/step helpers |
| `video_dit.py` | 331 | True | 3 | 2 | Earlier 2B-class Video DiT |
| `video_understanding.py` | 371 | True | 4 | 4 | Earlier Video Understanding & DSP audio fingerprint index |
| `vision_encoder.py` | 317 | True | 5 | 5 | Earlier 630M-class ViT + OCR hook |
| `visual_capabilities.py` | 459 | False | 9 | 3 | Visual capability request/plan schemas |

---

## D. Actual Verified Achievements

1. **Clean, Modular PyTorch & Pure-Python Codebase:** All 52 `brainstine/`, 26 `scripts/`, 41 `tests/`, and 10 `notebooks/` parse with zero syntax errors and zero `TODO`/`FIXME`/`NotImplementedError` stubs.
2. **Exact Frontier Architecture Math Verified (`diff = 0`):** All 8 frontier model specs match `docs/FRONTIER_MULTIMODAL_REGISTRY.json` to the single parameter (**`296,427,883,280` unique parameters**, zero double-counting of shared Vision 2B / Audio 1.5B). `BrainstineLMv2` (`3,942,894,080`) and `BrainstineLM` v1 (`5,853,184`) also match exact math.
3. **Hardened Training Engine Implementation:** `brainstine/frontier_train.py` genuinely implements document-bounded windows, `ignore_index=pad_token_id` masking, space vs non-space loss decomposition, `fp16` `GradScaler`, deterministic `shuffled_indices` + RNG + cursor persistence, non-finite step skipping, OOM microbatch backoff, early stopping, and atomic `.tmp` checkpoint writes with SHA-256 `.meta.json`.
4. **Working Pure-Python Tokenizer V3:** `data/corpus_phase10/tokenizer_v3.json` loads cleanly, matches its recorded `vocab_sha256` (`4db0749d...b2a7`), and passes lossless roundtrip encoding/decoding.
5. **Verified On-Disk 49-Subject Subset of `corpus_v2_20m`:** `3,287` train docs (`12,752,014` V3 tokens, 49/49 subjects), `163` val docs (`579,363` tokens), and `257` test docs (`846,191` tokens) pass **100% `norm_ws` `content_sha256` verification (`0` mismatches)**, `0` cross-split overlap, and allowed-license checks.
6. **Working Knowledge Retrieval Engine:** The SQLite FTS5/BM25 + TF-IDF retrieval engine passes `test_knowledge_engine` (13/13) and `test_master_repair_pure_python` (5/5) and benchmarks at 309.6 docs/s ingest, 2.87 ms/query, `P@1=1.0`, `MRR=1.0` on a synthetic temp DB.
7. **Honest Benchmark Assets:** `data/eval_49subjects_neural_only_v1.json` (55 probes, 49 subjects) is verified on disk and enforces separation between neural weights and retrieval/symbolic helpers.
8. **Live Web Shell:** Express server responds 200 on `/api/health`, `/api/readiness`, `/api/model/info`, and `/api/knowledge/stats` (though metadata is stale/misleading — see Section E).

---

## E. Outstanding Problems, Gaps & Reconciliations

1. **CRITICAL — Missing Training Checkpoints & Artifacts:** `artifacts/` is completely empty (`0` files). Zero `.pt`, `.pth`, `.safetensors`, or `.bin` files exist anywhere in the repo. All historical CPU checkpoints cited in Breakthrough, Scaling, Stage 1–4, and Major Execution reports are gone.
2. **CRITICAL — `corpus_v2_20m` Rollback / Truncation & Missing Shards:** `data/corpus_v2_20m/split_manifest.json` claims `6,204` train docs (`21,601,334` V3 doc tokens, SHA `57dd9d3c...34e6`) and 23 valid `.bin` shards. Actual disk holds only **`3,287` train docs (`12,752,014` tokens, SHA `cdb1cc02...746`)** — missing `2,917` docs (`8,849,320` tokens) — and **`0` `.bin` shards** (1 leftover `train_0019.bin.tmp`, `1,572,892` B).
3. **CRITICAL — Historical Corpus Baselines Unverifiable & Conflicting:** Phase 19 `.bin` shards/JSONLs (`21,674,599` claimed) and C1B stream/ledger (`3,333,379` vs `4,700,458` claimed — a `1,367,079`-token discrepancy between `manifest_1b_progress.json` and `MAJOR_TRAINING_EXECUTION_REPORT.json`) are missing from disk.
4. **HIGH — Missing `tokenizer_v4.json`:** Neither `data/corpus_v2_20m/tokenizer_v4.json` nor `artifacts/.../tokenizer_v4_exp_*.json` exists on disk.
5. **HIGH — Empty Production Knowledge DB:** `data/brainstine_knowledge.db` has `0` documents, `0` chunks, `0` FTS rows, causing 12 failures + 1 error in `test_knowledge_regression` and 1 failure in `test_general_intelligence`. Yet `server.ts:187,196` sets `knowledge_engine_ready: kbExists` (only checking file existence) and `src/App.tsx:260-266` shows it as green/ready!
6. **HIGH — Python Environment Blocked:** System Python 3.11.2 has zero third-party packages (`torch`, `pytest`, `numpy`, `PIL` missing; no `pip3`/`uv`/`ensurepip`), blocking verification of all 22 direct-torch tests, training scripts, and resumption logic.
7. **HIGH — Zero Real Multimodal Data:** `data/multimodal_datasets_v1/multimodal_dataset_manifest.json` records `0` samples / `0` bytes. Zero image/video/audio media exist on disk.
8. **HIGH — Stale Frontend/Backend Integration:** `server.ts:199,266` hardcodes `5,853,184` params & Phase 19 manifest (`server.ts:237`); `src/App.tsx:253,268,343-355` hardcodes `(5.85M params)`, `Decoder-Only`, `Pre-Norm LayerNorm`, `GELU FFN`. No `/api/models/registry` endpoint exists (returns Vite SPA HTML).
9. **MEDIUM — Stale Docstrings in `frontier_lm.py` & `frontier_audio.py`:** `dense_70b` (`frontier_lm.py:9`), `dense_dev_medium` (`:218`), `colab_125m` (`:234`), `moe_dev_medium` (`:671`), and `audio_encoder_1_5b` (`frontier_audio.py:7`) contain outdated parameter count comments.
10. **MEDIUM — Broken Top-Level Export & Transitive `torch` Coupling:** `tests/test_corpus_target_10b.py` and `tests/test_phase15_pipeline.py` fail with `ImportError: cannot import name 'AUTHORITATIVE_CORPUS_TARGET_TOKENS' from 'brainstine'`. `brainstine/corpus_engineering.py` transitively imports `torch` (via `data_pipeline.py -> dataset.py`), breaking pure-Python corpus audits.
11. **LOW — Missing `.git` Directory:** No local Git history or remote exists, preventing verification of `94ff13d` or `70b96a3`.
12. **LOW — Prior Placeholder Audit Reports Overwritten:** An earlier audit pass in this session inaccurately claimed `VERIFIED WORKING` without checking actual disk contents; all 8 reports under `/docs/` have been overwritten with verified ground truth.

---

## F. Recommended Next Steps

See `/docs/NEXT_DEVELOPMENT_STEPS.md` for the full prioritized, concrete execution plan. In priority order:
1. Restore Python/PyTorch/pytest test environment & fix `AUTHORITATIVE_CORPUS_TARGET_TOKENS` + decouple `corpus_engineering.py` from `torch`.
2. Re-acquire / reconcile corpus data (`corpus_v2_20m` missing 2,917 docs, rebuild `.bin` shards, remove stale `.bin.tmp`, resolve `3,333,379` vs `4,700,458` C1B discrepancy) and retrain `tokenizer_v4.json` alongside preserved V3.
3. Re-populate `data/brainstine_knowledge.db` from `data/knowledge_open/` and fix `server.ts` / `src/App.tsx` readiness & registry integration.
4. Execute real GPU pretraining on Colab / cloud (starting with `colab_125m` / `dense_dev_medium` on the verified 49-subject corpus — **not** 70B/200B until compute & 1B+ tokens exist) and save checksummed checkpoints + executed notebook outputs.
5. Ingest real licensed multimodal datasets (Wikimedia Commons, LibriSpeech/Common Voice, Met Open Access) before running real multimodal training.

---

## G. Training Readiness Assessment

- **Local CPU Container Readiness:** **NOT READY** (`torch`/`pytest`/`CUDA` absent, 2 vCPU, 4 GiB RAM, 0 `.bin` shards).
- **Code/Architecture Readiness for Small GPU Run (`colab_125m` / `dense_dev_medium`):** **READY IN CODE, BLOCKED ON DATA/SHARDS & EXECUTION** (`frontier_train.py` & notebooks are implemented and AST-clean, but 0 `.bin` shards exist on disk and 0 Colab runs have executed).
- **Readiness for Frontier 70B Dense / 200B MoE:** **NOT READY** (requires multi-node A100/H100 clusters — `1,052 GiB` static train VRAM for 70B / `2,983 GiB` for 200B BF16 AdamW, plus hundreds of billions of tokens, vs `12.75M` verified on disk today).

---

## H. Neural Intelligence Readiness Assessment

- **Current Verified Neural Intelligence Level:** **ZERO operational neural weights in this repository.**
- **Historical Best Reported Neural Competence (unverifiable on disk):** `0/55` factual keyword hits on the 49-subject neural-only benchmark using tiny CPU `dev_small` models (`2.36M`–`3.38M`). Repetition loops and pure-space collapse were mitigated in historical controlled decoding / V4 experiments, but coherent factual/reasoning generation has **never** been achieved.
- **Separation Integrity:** Confirmed — `MASTER_14PILLAR_EVALUATION.json` and `eval_49subjects_neural_only_v1.json` keep neural scores strictly separate from retrieval and symbolic math.
