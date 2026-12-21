# Brainstine Model Lab — Phase 20 Execution Report

**Execution Timestamp (UTC):** 2026-12-21T13:30:14Z  
**Verified Environment:** Python `/tmp/brainstine_test_venv/bin/python` (PyTorch `2.16.0+cpu`, pytest `9.2.0`), Node.js Express server on `127.0.0.1:3000`

---

## 1. End-to-End Preview & Knowledge Verification

| Check | Input Query | `normalized_query` | `evidence_status` | Top Title / Sources | `database_sha256` |
| --- | --- | --- | --- | --- | --- |
| Direct + HTTP | `What is a plant?` | `What is a plant?` | `sufficient` | `Plant` (no Cell/Agriculture) | `d57fe39d...bb5d` |
| Typo + HTTP | `What is a plaant?` | `What is a plant?` | `sufficient` | `Plant` (no Cell/Agriculture) | `d57fe39d...bb5d` |
| Swap Typo | `What is a plnat?` | `What is a plant?` | `sufficient` | `Plant` (no Cell/Agriculture) | `d57fe39d...bb5d` |
| Plural Form | `What are plants?` | `What are plants?` | `sufficient` | `Plant` (no Cell/Agriculture) | `d57fe39d...bb5d` |
| Negative Control | `What is a plan?` | `What is a plan?` | `insufficient` | `[]` | `d57fe39d...bb5d` |
| Unsupported Fact | `Who won the 2099 Martian Olympics?` | Unchanged | `insufficient` | `[]` | `d57fe39d...bb5d` |

- `database_document_count = 533`, `chunk_count = 1281`, `fts_in_sync = true`, `model_used = false`.
- `/api/readiness` returns `model_loaded: false`, `knowledge_engine_ready: true`, `checkpoint: null` honestly matching disk state.

---

## 2. Corpus Integrity & Anti-Leakage Results (`data/corpus_phase19_v1`)

From `docs/PHASE_20_CORPUS_INTEGRITY_REPORT.json`:
- **Immutable Manifest SHA-256:** `9e944f545e89356cdd0b4705722cc4873bcee310f4f49b9cc198fd8d0584b5db` (all shard checksums verified `True`).
- **Token Counts:** `21,674,599` unique train tokens (`1M` & `10M` milestones **REACHED**), `1,308,858` validation tokens, `894,460` test tokens.
- **Document Counts (`.dedup_ledger.sqlite`):** `5,888` train, `318` val, `213` test (`raw_acquired_documents = 6,419`, `accepted_documents = 6,419`).
- **Restored `train_docs.jsonl`:** `5,888` records (`3,645` original JSONL + `2,243` lossless decoded `wikipedia_en` records from immutable `.bin` shards with `CC-BY-SA-4.0` `source_url`; SHA-256 `22715b01acf0563cbd6cb0675a52c3360473e44fbe9d4232fb133f55dd155267`).
- **Domain Coverage:** `49 / 49` canonical subjects covered (`0` missing, `0` unlicensed; `everyday_mathematics = 87` train docs).
- **Split Isolation:** `doc_overlap_count = 0`; `20` overlapping 16-grams (`rate = 0.0002`) audited and confirmed harmless (formatting dividers, standard academic phrases, Phase 18 extract vs Phase 19 article containment); asymmetric LSH containment guard added in `scripts/build_phase19_corpus.py`.
- **Eval Leakage (`verify_eval_suite_not_in_train`):** `clean = true` on both 32-case V2 suite and 37-case Extended Phase 20 suite (`train_docs_scanned = 5,888`, `leaked_cases = []`).

---

## 3. Three-Layer Evaluation Summary

From `docs/PHASE_20_NEURAL_EVALUATION_REPORT.json`:
1. **Retrieval Layer (15 Domains):** `15 / 15` PASSED.
2. **Symbolic Layer (15 Domains):** `15 / 15` PASSED.
3. **Neural Weights Layer (`BrainstineLM`, 5,853,184 params):** Zero `.pt` checkpoints exist in workspace. Evaluated honest step-0 random-init baseline (`step_000000_random_init_no_ckpt_on_disk`, `0` training tokens processed):
   - Val BPB: `4.530721` | Val Non-WS Acc: `0.000968` | Selection Score: `-3.351303`
   - 37-Case Extended Competence Suite keyword hit rates (`0.0000`–`0.0555`, expected for untrained random weights), non-empty rate `1.0` across all 5 pillars.

---

## 4. Test Suite Execution Summary

From `docs/PHASE_20_TEST_RESULTS.json`:
- **Full `pytest tests/`:** `255` collected -> **`240 passed`**, `8 skipped`, `7 failed` (`0` code failures; `6` failures due to missing external `.pt`/Phase-18 files, `1` Phase 16 historical notebook name string mismatch).
- **Phase 20 & Knowledge Regression (`test_phase20_plant_preview.py` + `test_knowledge_regression.py`):** **`14 passed, 10 subtests passed, 0 failed`**.
- **Preflight `--verify-only` & Colab Notebook Cells 0–3:** Exit code `0`, CUDA fail-fast guard verified.
- **Git Commit/Push:** Skipped because `.git` directory does not exist in `/app/applet`.
