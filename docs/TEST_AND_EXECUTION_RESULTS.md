# Brainstine Model Lab — Test & Execution Results Audit

**Audit Date:** 2026-12-22  
**Test Environment:** System `python3` **3.11.2 stdlib-only** (no `pip3`, `uv`, `pytest`, `ensurepip`, `torch`, `numpy`, `PIL`).  
**Prior Claims Disclaimer:** Prior reports claimed `66/66`, `71/71`, or `75/75` `pytest` tests passed under a temporary virtualenv (`/tmp/brainstine_test_venv` with `torch 2.16.0+cpu`). That virtualenv does **not** exist in the current container and those runs cannot be reproduced here.

---

## 1. Static / AST Syntax Scan (Executed Now)

| Directory | Files | Total LOC | Direct `torch` Imports | Syntax Errors |
|---|---:|---:|---:|---:|
| `brainstine/` | 52 | 35,696 | 31 | **0** |
| `scripts/` | 26 | 13,485 | 14 | **0** |
| `tests/` | 41 | 11,135 | 22 | **0** |
| `notebooks/` | 10 | 70 code cells | — | **0** (0 cells executed) |

Keyword scan for `TODO|FIXME|NotImplementedError|placeholder|mock|stub|synthetic` across `brainstine/` returned 16 hits: **0 `TODO`/`FIXME`/`NotImplementedError`**; all hits are provenance validators, header comments, or explicit `synthetic` dataset guards.

---

## 2. Actual Python Execution Results (Executed Now)

### A. Pure-Python `unittest` Suite (6 runnable modules — Post-Repair)

Command executed: `python3 -m unittest` (stdlib-only Python 3.11.2):

| Test Module | Run | Passed | Failures | Errors | Exact Root Cause of Any Failure/Error |
|---|---:|---:|---:|---:|---|
| `tests.test_knowledge_engine` | 13 | **13** | 0 | 0 | — (benchmark: 600 docs in 1.91s, 313.8 docs/s, 2.17 ms/query, `P@1=1.0`, `MRR=1.0`) |
| `tests.test_knowledge_regression` | 9 | **9** | 0 | 0 | — (all 10 required questions, typo tolerance, PDF fallback, law disambiguation, coverage >= 490 PASS) |
| `tests.test_general_intelligence` | 9 | **9** | 0 | 0 | — (`data/brainstine_knowledge.db` populated with 615 docs) |
| `tests.test_master_repair_pure_python` | 5 | **5** | 0 | 0 | — |
| `tests.test_phase15_pipeline` | 13 | **12** | 0 | 1 | `test_preserved_phase10_to_14_datasets_and_checkpoints`: missing historical `data/corpus_phase10/shards/train_0000.bin` |
| `tests.test_phase13_expansion` | 2 | **1** | 1 | 0 | `test_pretraining_progress_report_exists_and_completed`: missing historical `latest_checkpoint` |
| **Total Executed** | **51** | **49** | **1** | **1** | *Both remaining issues are missing historical artifacts (never fabricated)* |

### B. Remaining 35 Test Files (Blocked by Missing `torch` / `pytest`)

| Category | Count | Status |
|---|---:|---|
| Direct `torch` import | 22 | `BLOCKED` (no `torch`) |
| Missing `pytest` import | 9 | `BLOCKED` (no `pytest`) |
| Transitive `torch` import (`test_corpus_target_10b`, `test_phase10_corpus`, `test_phase12_billion_token`, `test_phase14_acquisition`) | 4 | `BLOCKED` (no `torch` — note `AUTHORITATIVE_CORPUS_TARGET_TOKENS` top-level export is now fixed) |

### C. Static AST & Notebook Validation (Executed Post-Repair)
- `brainstine/`, `scripts/`, `tests/`: **`122 / 122` Python files, `0` syntax errors**.
- `notebooks/`: **`10 / 10` `.ipynb` files, `0` JSON/AST errors** (0 cells executed — requires GPU/Colab `torch`).

### D. Tokenizer V3 vs V4 Pure-Python Benchmark (Executed Post-Repair)
- Saved to `data/corpus_v2_20m/tokenizer_v3_vs_v4_report.json` (`40/40` exact roundtrips for both V3 and V4).
- `test_full_257`: V3 `846,448` tok (`2.192` B/tok, `34.35%` space) vs V4 `566,884` tok (`3.273` B/tok, `0.21%` space, **`1.4932×`**, `-33.03%`). V3 preserved untouched; V4 NOT promoted pending GPU perplexity/BPB proof.

---

## 3. Live Web Server & API Verification (Post-Repair)

| Endpoint | HTTP | Observed Post-Repair Response | Status |
|---|---:|---|---|
| `GET /api/health` | `200` | `{"status":"healthy","service":"brainstine-model-lab-backend","version":"0.6.0",...}` | `VERIFIED WORKING` |
| `GET /api/readiness` | `200` | `model_loaded:false`, `knowledge_engine_ready:true`, `knowledge_document_count:615`, `knowledge_fts_in_sync:true`, `corpus_verified_train_tokens:12755301`, `frontier_models_registered:8`, `frontier_models_trained:0` | `VERIFIED WORKING` |
| `GET /api/model/info` | `200` | Live `corpus_v2_20m` verified counts (29 shards, 49/49 subjects), honest `0/8 frontier models trained`, `best_val_loss: "N/A (no checkpoint present on disk)"` | `VERIFIED WORKING` |
| `GET /api/models/registry` | `200` | `total_frontier_models:8`, `total_unique_parameters_across_8_models:296427883280`, `any_frontier_model_trained:false`, `trained_count:0` | `VERIFIED WORKING` |
| `GET /api/knowledge/stats` | `200` | `document_count:615`, `chunk_count:2698`, `fts_in_sync:true`, `registered_category_count:50`, `total_words:209953`, `entity_count:3238`, `relation_count:9068` | `VERIFIED WORKING` |
| `POST /api/knowledge/ask` | `200` | `"What is photosynthesis?"` → `answer_mode:"extractive_only"`, `evidence_status:"sufficient"`, `model_used:false`, `source_titles:["Photosynthesis"]` | `VERIFIED WORKING` |

Frontend & TypeScript verification: **`compile_applet` succeeded** and **`lint_applet` (`tsc --noEmit`) passed with 0 errors**.
