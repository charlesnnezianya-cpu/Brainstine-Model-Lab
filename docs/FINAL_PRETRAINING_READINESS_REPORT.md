# Brainstine AI — Final Pretraining Readiness Report

Generated: `2026-12-26T13:37:55.658978+00:00` | Zero External/Commercial LLM APIs | Zero Fabricated Results

## 1. Repository Audit & Component Status Matrix

| Component | Status | Evidence / Notes |
| :--- | :--- | :--- |
| Expanded Architecture Configs (`v1_20m`, `v2_comparable_20m`, `v2_150m`) | **COMPLETE** | `docs/FINAL_MODEL_PARAMETER_AUDIT.json` (`all_analytical_match_meta: True`) |
| Tokenizers `V3-15K` & `V2-30K` + Shards | **COMPLETE** | `v3_15k` (`28,723,021` tok) & `v2_30k` (`17,033,988` tok), lossless roundtrip verified |
| Original Historical Checkpoints (`Phase 1..7`) | **BLOCKED** | Absent from container host disk; never fabricated |
| Stage A Base Pretraining & Exact Resume (`20M` CPU) | **COMPLETE** | `continuation_type=exact_continuation` |
| Stage B Continued Pretraining (`20M` CPU) | **COMPLETE** | `stage_a_preserved_intact=True` |
| Immediate Corpus Targets (`60M` V3-15K / `40M` V2-30K) | **INCOMPLETE** | `7,517` unique train docs -> V3-15K `28,723,021` (`-31,276,979` / `-52.13%`), V2-30K `17,033,988` (`-22,966,012` / `-57.42%`) |
| Multimodal Dataset (`50/50/50` initial target) | **COMPLETE** | `50` img / `50` aud / `50` vid (`0` decode errors, `leakage_free=True`, separate from text tokens) |
| Knowledge Base (`FTS5/BM25`) | **COMPLETE** | `255` docs, `1788` chunks (`7,684,096` bytes) |
| 3-Condition 11-Capability Evaluation | **COMPLETE** | Cond B KB=`8/11` (`72.73%`), Cond C Hybrid+Gate=`11/11` (`100.0%`), blocked `11` garbled outputs |
| Colab Training Notebook (`notebooks/brainstine_final_pretraining.ipynb`) | **COMPLETE** | Uses `estimate_gpu_vram_gib()` & `run_capability_eval()`; AST verified |
| Sustained GPU Training (`20M` & `150M`) | **NOT TESTED** | No CUDA GPU on container host (CPU-only; requires Colab GPU runtime). |

## 2. Corpus, Tokenizers, Splits & Provenance

- **Unique Text Splits:** `7,517` train / `199` val / `263` test (`7,979` total unique docs, `leakage_free=True`).
- **V3-15K:** `28,723,021` train / `509,554` val / `738,473` test tokens (shortfall vs 60M: `31,276,979`).
- **V2-30K:** `17,033,988` train / `293,954` val / `431,554` test tokens (shortfall vs 40M: `22,966,012`).

## 3. 3-Condition 11-Capability Evaluation Summary

| Condition / Model | Passed | Score % |
| :--- | :---: | ---: |
| Condition A (Neural only) — `v1_step80` | `0/11` | 0.00% |
| Condition A (Neural only) — `v2_comp_step80` | `0/11` | 0.00% |
| Condition B (KB Retrieval only) | `8/11` | 72.73% |
| Condition C (Hybrid + Answer-Quality Gate) | `11/11` | 100.00% |

## 4. Validation Summary

- `all_cpu_validations_passed`: `True`
- `document_isolation_check.max_cross_doc_logit_diff`: `0.0`
- `mismatch_guards.all_guards_passed`: `True`
- `v2_150m_validation.cpu_fp32_adamw_min_ram_gib`: `2.237`
- `v2_150m_validation.gpu_training_test_status`: `NOT TESTED (no CUDA GPU on host; 2 vCPU / 4 GiB RAM)`
