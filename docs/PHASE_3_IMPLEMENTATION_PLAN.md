# Brainstine Model Lab — Phase 3 Implementation Plan

**Phase:** 3 — Corpus Expansion, Neural Training, and Intelligence Development  
**Baseline Preserved:** Phase 1 (`Step 0 -> 400 -> 2,000`) & Phase 2 (`65/65` tests passing, 10-domain eval, hardware benchmark, modality validator)  
**Authoritative Starting Checkpoint:** `checkpoints/phase1_lm/best_val.pt` (`Step 2,000`, `74,574,243` B, SHA-256 `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d`)  
**Phase 3 Output Checkpoint Dir:** `checkpoints/phase3_lm/` (strictly isolated from `checkpoints/phase1_lm/`)

## 1. Objectives & Execution Scope

1. **Preserve Phase 1 & 2 Foundations:** Zero edits to `checkpoints/phase1_lm/`, `data/corpus_v3_curated/`, `data/corpus_phase10/tokenizer_v3.json`, or Phase 1/2 reports.
2. **Honest Corpus Audit & Expansion:** Reconcile previously reported corpus sizes against actual materialized `.bin` shards on disk; expand Main Corpus toward `100M` unique verified tokens, Secondary Corpus toward `20M`/`50M` tokens (isolated, zero double-counting), and Smaller Collection (`<2,000` items) past `3,000` verified items (clearly separated from token counts).
3. **Curriculum & Reliable Training:** Build a 6-stage progressive curriculum covering capabilities `A–K`, run exact-continuation preflight via `brainstine.phase2_training`, execute a bounded CPU continuation run (`Step 2,000 -> 2,050`) on newly acquired unseen shards, and provide an executable Google Colab notebook (`notebooks/brainstine_phase_3_training.ipynb`) targeting `brainstine_phase3_lm` on Drive.
4. **Reproducible Evaluation:** Re-evaluate `Step 2,000` vs `Step 2,050` on the clean 10-domain suite (`generalization_test` vs `memorization_probe`).
5. **Multimodal Foundations:** Replace zero-media status with live license-verified CC0/CC-BY/PD Wikimedia Commons downloads validated via `brainstine.modality_validator`, plus a pure-Python real-media PyTorch smoke check.
6. **Strict Honesty:** Clearly separate Designed, Implemented, Tested, Data acquired, Model trained, Evaluated, and Verified. Zero paid APIs, zero external LLMs, zero third-party pretrained weights.

## 2. Deliverable Map (14/14 Accounted For)

| # | Deliverable | Artifact Path |
| ---: | :--- | :--- |
| 1 | Implementation plan | `docs/PHASE_3_IMPLEMENTATION_PLAN.md` |
| 2 | Main corpus expansion pipeline | `scripts/expand_phase3_corpus.py` |
| 3 | Verified 100M-token milestone report (honest status) | `docs/PHASE_3_CORPUS_AUDIT_AND_EXPANSION.md` |
| 4 | Secondary corpus expansion report | `docs/PHASE_3_CORPUS_AUDIT_AND_EXPANSION.md` |
| 5 | Smaller collection expansion report | `docs/PHASE_3_CORPUS_AUDIT_AND_EXPANSION.md` & `data/reasoning_suite_phase3/` |
| 6 | Colab neural training notebook | `notebooks/brainstine_phase_3_training.ipynb` |
| 7 | Training config & checkpoint recovery | `brainstine/phase2_training.py`, `scripts/run_phase3_pilot_training.py`, `checkpoints/phase3_lm/` |
| 8 | Intelligence curriculum (`A–K`, 6 stages) | `brainstine/phase3_curriculum.py`, `data/corpus_phase3/curriculum_manifest.json` |
| 9 | Intelligence evaluation results | `docs/PHASE_3_INTELLIGENCE_EVAL_RESULTS.json`, `docs/PHASE_3_INTELLIGENCE_CURRICULUM_AND_EVAL.md` |
| 10 | Multimodal acquisition & smoke training | `scripts/acquire_phase3_multimodal.py`, `data/multimodal_datasets_v1/phase3_starter/`, `docs/PHASE_3_MULTIMODAL_REPORT.md` |
| 11 | Hardware feasibility report | `docs/PHASE_3_HARDWARE_AND_STATUS.md` |
| 12 | Updated documentation | All `docs/PHASE_3_*.md` |
| 13 | Complete test results | `tests/test_phase3.py` (+ Phase 1/2/core LM suites) |
| 14 | Unresolved issues & Phase 4 recommendations | `docs/PHASE_3_HARDWARE_AND_STATUS.md` |
