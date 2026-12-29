# LIGHTNING — Final Pretraining Readiness Report

Generated: `2026-12-29T16:05:49.615051+00:00` | Zero External/Commercial LLM APIs | Zero Fabricated Results

**Readiness Classification:** **`REPAIRS COMPLETE, GPU VALIDATION PENDING`**
- `REPAIRS COMPLETE`
- `CORPUS TARGETS INCOMPLETE`
- `GPU VALIDATION PENDING (NO CUDA GPU ON HOST)`
- `SUSTAINED PRETRAINING NOT ELIGIBLE`

## 1. Repository Audit & Component Status Matrix

| Component | Status | Evidence / Notes |
| :--- | :--- | :--- |
| Expanded Architecture Configs (`v1_20m`, `v2_comparable_20m`, `v2_150m`) | **COMPLETE** | `docs/FINAL_MODEL_PARAMETER_AUDIT.json` (`all_analytical_match_meta: True`) |
| Tokenizers `V3-15K` & `V2-30K` + Shards | **COMPLETE** | `v3_15k` (`23,607,047` tok) & `v2_30k` (`14,063,029` tok), roundtrip & uint16 bounds verified |
| Original Historical Checkpoints (`Phase 1..7`) | **BLOCKED** | Absent from container host disk; never fabricated |
| Stage A Exact Continuation & Parity (`20M` CPU) | **COMPLETE** | `continuation_type=exact_continuation`, `max_weight_abs_diff=0.0` |
| Stage B Continued Pretraining & Resume (`20M` CPU) | **COMPLETE** | `v1_20m` `stage_a_preserved_intact=True`, `continuation_type=exact_continuation` |
| Immediate Corpus Targets (`120M` V3-15K / `100M` V2-30K) | **INCOMPLETE** | `5,833` unique train docs -> V3-15K `23,607,047` (`-96,392,953` / `-80.33%`), V2-30K `14,063,029` (`-85,936,971` / `-85.94%`) |
| Multimodal Dataset (`50/50/50` initial target) | **INCOMPLETE** | `0` img / `0` aud / `0` vid (`0` decode errors, `leakage_free=None`, separate from text tokens) |
| Knowledge Base (`FTS5/BM25`) | **COMPLETE** | `523` docs, `1569` chunks, `1569` FTS rows (`fts_in_sync=True`, `counted_as_neural_training_tokens=False`) |
| 3-Condition Capability Eval (v3 Separated Metrics) | **COMPLETE** | Cond B KB=`11/11` (`100.0%`), Cond C Hybrid=`11/11` (`100.0%`), safe refusals=`2/7` (never counted as correct!) |
| Colab Training Notebook (`notebooks/brainstine_final_pretraining.ipynb`) | **COMPLETE** | AST-verified; `RUN_LONG_TRAINING=False`, `ALLOW_REDUCED_CORPUS=False`, `AUTO_BOOTSTRAP_INCOMPLETE_CORPUS=False`, `EXPAND_CORPUS_NOW=False`, 120M/100M Drive recovery, Cell 7 `run_gpu_validation()` |
| Sustained GPU Training (`20M` & `150M`) | **NOT TESTED** | No CUDA GPU on container host (CPU-only; requires Colab GPU runtime). |

## 2. Corpus, Tokenizers, Splits & Provenance

- **Unique Text Splits:** `5,833` train / `199` val / `263` test (`6,295` total unique docs, `leakage_free=True`).
- **V3-15K:** `23,607,047` train / `509,554` val / `738,473` test tokens (shortfall vs 120M: `96,392,953`).
- **V2-30K:** `14,063,029` train / `293,954` val / `431,554` test tokens (shortfall vs 100M: `85,936,971`).

## 3. 3-Condition Capability Evaluation Summary (v3 — Refusals Separated from Correct Answers)

| Condition / Model | Answer Correctness | Safe Refusal Rate | Unnecessary Refusals | Unsupported Answers | Retrieval/Fallback Failures |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Condition A (Neural only) — `v1_step80` | `0/18` (0.00%) | N/A | N/A | N/A | N/A |
| Condition A (Neural only) — `v2_comp_step80` | `0/18` (0.00%) | N/A | N/A | N/A | N/A |
| Condition B (KB Retrieval only) | `11/11` (100.00%) | `1/7` (14.29%) | 0 | 6 | 0 |
| Condition C (Hybrid + Answer-Quality Gate) | `11/11` (100.00%) | `2/7` (28.57%) | 0 | 4 | 0 |

## 4. Validation Summary (`brainstine_pretraining_validation_v3`)

- `all_cpu_validations_passed`: `True`
- `document_isolation_check.max_cross_doc_logit_diff`: `0.0`
- `mismatch_guards.all_guards_passed`: `True`
- `stage_a_parity_check.passed`: `True` (`max_weight_abs_diff=0.0`, `val_loss_abs_diff=0.0`)
- `v1_20m_stage_b_resume.passed`: `True` (`stage_a_preserved_intact=True`)
- `v2_comparable_20m_stage_a_b.passed`: `True`
- `v2_150m_validation.cpu_fp32_adamw_min_ram_gib`: `2.237`
- `v2_150m_validation.gpu_training_test_status`: `NOT TESTED (no CUDA GPU on host; CPU-only container)`

## 5. Live On-Disk Snapshot vs. Prior Audit Baseline

Sections 1–4 reflect the latest persisted audit JSONs (`docs/FINAL_*_AUDIT.json`, `docs/FINAL_PRETRAINING_VALIDATION.json`, `docs/FINAL_CAPABILITY_EVAL.json`). On the current container host right now:
- **`.git` directory present:** `False`
- **Python ML packages installed:** `torch=False`, `numpy=False`, `PIL=False`, `pytest=False`, `requests=False`
- **Dedup split JSONLs present:** `train=True`, `val=True`, `test=True`
- **Train `.bin` shard binaries present:** `v3_4k=8`, `v2_16k=4`, `v3_15k=6`, `v2_30k=4` (sidecar `.sha256` & `manifest.json` preserved)
- **Wikimedia fetched cache (`data/corpus_1b_v1/fetched`):** `False`
- **Live Multimodal files (`data/multimodal_datasets_v1/`):** `57` images / `50` audio / `0` videos
- **Live Knowledge Base (`data/brainstine_knowledge.db`):** `523` docs / `1569` chunks / `1569` FTS rows (`8,093,696` bytes)
- **Live `.pt` checkpoints on disk:** `0`
