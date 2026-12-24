# Brainstine Model Lab — Phase 2 Implementation Plan

**Programme:** Phase 2 — Neural Intelligence and Multimodal Foundations  
**Base Checkpoint Preserved:** `checkpoints/phase1_lm/best_val.pt` (`final_phase1.pt`, Step `2,000`, SHA-256 `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d`)  
**Preserved Baseline:** `checkpoints/phase1_lm/step_000400_baseline.pt` (SHA-256 `505e5e01c039d7e29fc940f06a9ba2505089c6d21f9a9bc24b2393464f58fd59`)  
**Preserved Tokenizer:** `data/corpus_phase10/tokenizer_v3.json` (`vocab_size=4096`, `vocab_sha256=4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`)  
**Preserved Corpus:** `data/corpus_v3_curated/shards/` (`manifest_sha256=848354fab4e46acb652cf567175387716ca3001e37fd9dd24edcdad4955bff8c`)

---

## 1. Objectives & Guardrails

1. **Preserve Phase 1 untouched:** No changes to `BrainstineConfig.colab_starter` dimensions, Tokenizer V3 IDs, checkpoint v2 format, corpus splits, or Phase 1 reports/checkpoints.
2. **Fail-closed Phase 2 training workflow:** Validate dataset manifest SHA-256, shard checksums, tokenizer `vocab_sha256`, special-token IDs, and 3-way split isolation before every run. Never bypass failed checks.
3. **Explicit continuation vs transfer handling:** Automatically resume optimizer/weights when exact compatibility holds (`exact_continuation`), and require explicit `allow_transfer=True` with a **fresh optimizer** labeled `transfer_or_reinit` whenever incompatible.
4. **Honest 10-domain intelligence evaluation:** Measure Memorization (`train_docs.jsonl` spans) separately from Generalization (`generalization_test` verified zero-overlap against `train_docs.jsonl`).
5. **Independent multimodal foundations & data validation:** Document all 7 modality models (A–G) reusing existing `brainstine/` modules, build pure-Python media validation tools, and keep media accounting isolated (`counted_as_text_tokens=False`).
6. **Free-tier budget discipline:** Measure real CPU/RAM/tmpfs limits first; do not launch production-scale (`1.5B–200B`) runs on hardware that cannot support them.

---

## 2. Workstreams & Deliverable Mapping

| # | Deliverable | Artifact Path |
| :--- | :--- | :--- |
| 1 | Phase 2 implementation plan | `docs/PHASE_2_IMPLEMENTATION_PLAN.md` |
| 2 | Neural training implementation | `brainstine/phase2_training.py`, `scripts/run_phase2_pipeline.py` |
| 3 | Checkpoint validation & recovery tests | `tests/test_phase2_foundations.py` |
| 4 | 10-domain intelligence evaluation suite | `brainstine/phase2_intelligence_eval.py`, `docs/PHASE_2_INTELLIGENCE_EVAL_RESULTS.json`, `docs/PHASE_2_INTELLIGENCE_EVALUATION.md` |
| 5 | Multimodal architecture specifications (A–G + bridge) | `docs/PHASE_2_MULTIMODAL_SPECIFICATIONS.md` |
| 6 | Modality dataset validation tools | `brainstine/modality_validator.py`, `docs/PHASE_2_MODALITY_VALIDATION_REPORT.json` |
| 7 | Hardware feasibility report | `docs/PHASE_2_HARDWARE_FEASIBILITY.md`, `docs/PHASE_2_HARDWARE_BENCHMARK.json` |
| 8 | Updated status documentation | `docs/PHASE_2_STATUS_AND_NEXT_STEPS.md` |
| 9 | Tests with actual results | Recorded in `docs/PHASE_2_STATUS_AND_NEXT_STEPS.md` |
| 10 | Unresolved issues & exact next steps | Section 3–4 of `docs/PHASE_2_STATUS_AND_NEXT_STEPS.md` |

---

## 3. Staged Execution Roadmap

- **Stage A (Completed on Local Container):** Build fail-closed Phase 2 training workflow, 10-domain Memorization vs Generalization evaluator, pure-Python modality validator, hardware benchmark, multimodal specifications, and full automated test suite. Run read-only evaluation comparing Phase 1 Step `400` vs Step `2,000`.
- **Stage B (Next — Free Google Colab T4/L4 GPU):** Continue `BrainstineLM` (`colab_starter`, `5.85M` params) from `best_val.pt` (Step `2,000`) via `run_phase2_training()` to `1–8+` epochs over Curated V3 (`~9.5M–80M` tokens) while monitoring `val_strided` loss/BPB and the 10-domain Generalization suite (tracking when MCQ accuracy crosses above `25%` chance).
- **Stage C (Free-Tier Data Ingestion & Small-Scale Multimodal):** Ingest verified CC0/CC-BY/CC-BY-SA starter subsets (Wikimedia Commons images/captions, FSDD/LibriSpeech-dev audio, small Wikimedia video clips) through `modality_validator.py` into `data/multimodal_datasets_v1/`, and train small dev-tier (`<50M` param) encoders (`Stage82VisionClassifier`, `Stage82AudioClassifier`, `BrainstineVisionEncoder` tiny/small) on Colab GPU before attempting any cross-modal fusion training.
- **Stage D (Conditional Multi-GPU Scale-Up):** Only once distributed multi-GPU compute and verified `1B+` token / multi-million media corpora are available, train `frontier_*` models (`vision_2b`, `audio_encoder_1_5b`, `image_dit_5b`, `video_understanding_3b`, `audio_generator_3b`, `video_dit_10b`, `dense_70b`, `moe_200b`).
