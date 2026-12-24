# Brainstine Model Lab — Phase 2 Status, Test Results & Next Steps

**Date (UTC):** `2026-12-24`  
**Phase 1 Preservation:** Confirmed read-only. All Phase 1 checkpoints (`step_000000_baseline.pt`, `step_000400_baseline.pt`, `best_val.pt`, `final_phase1.pt`, etc.), Tokenizer V3, and Curated V3 shard hashes remain unchanged.

---

## 1. Honest Component Status Matrix

| Component | Implemented | Tested | Trained | Evaluated | Not Yet Implemented / Pending |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 1 `BrainstineLM` (`5.85M`)** | Yes | Yes | **Yes** (Step `2,000`, `2.05M` tok) | **Yes** (Prefix + Strided + 10-Domain) | Multi-epoch GPU scaling (`~117M` tok Chinchilla target) |
| **Phase 2 Training Workflow** (`phase2_training.py`) | Yes | Yes | Preflight verified (`exact_continuation`) | N/A | Full multi-epoch GPU Phase 2 run |
| **Phase 2 10-Domain Intelligence Eval** (`phase2_intelligence_eval.py`) | Yes | Yes | N/A | **Yes** (Step `400` vs `2,000`) | Larger benchmark item counts (`100+`/domain) & semantic grading |
| **Modality Dataset Validator** (`modality_validator.py`) | Yes | Yes | N/A | Scanned (`0` real media files) | Downloading/ingesting real CC0/CC-BY media & perceptual dHash |
| **A. Vision Model (`vit_630m` / `vision_2b` / Stage 8.2)** | Yes | Smoke tested | **No** (frontier/ViT) | **No** (new datasets) | Real image-text dataset ingestion & GPU training |
| **B. Image Generator (`dit_1b` / `image_dit_5b`)** | Yes | Smoke tested | **No** | **No** | Real captioned image dataset + latent VAE training |
| **C. Audio Understanding (`audio_300m` / `1.5b` / Stage 8.2)** | Yes | Smoke tested | **No** (frontier/300m) | **No** (new datasets) | Real LibriSpeech/Common Voice ingestion & GPU training |
| **D. Audio Generator (`audio_1b` / `3b`)** | Yes | Smoke tested | **No** | **No** | Audio codec/vocoder training + licensed audio data |
| **E. Video Understanding (`video_full` / `3b`)** | Yes | Smoke tested | **No** | **No** | Real video clips + frame/audio extraction pipeline |
| **F. Video Generator (`vdit_2b` / `10b`)** | Yes | Smoke tested | **No** | **No** | 3D latent VAE + multi-GPU compute |
| **G. Multimodal Core & Bridge** | Yes | Architecture ready | **No** | **No** | Trained modality encoders + soft-prefix adapter fine-tuning |
| **Production LM Targets (`70B` Dense / `200B` MoE)** | Formulas/specs | Estimator verified | **No** | **No** | Multi-node GPU cluster & `1B+`/`50B+` token corpus |

---

## 2. Measured Phase 2 Highlights

- **Phase 2 Preflight Compatibility Check (`best_val.pt`):** `run_mode=exact_continuation`, `resume_step=2000`, `reset_scheduler_on_resume=True`, `leakage_detected=False`, `manifest_sha256` & `vocab_sha256` exact match.
- **10-Domain Intelligence Evaluation (`generalization_test` = `20` unseen cases, `0` leaked vs `2,534` train docs; `memorization_probe` = `10` train-doc spans):**
  - `generalization_test` mean loss: `4.6714` (Step `400`) → **`4.3241`** (Step `2,000`, `-0.3473` nats, PPL `106.85 → 75.50`).
  - `memorization_probe` mean loss: `4.0580` (Step `400`) → **`3.7479`** (Step `2,000`, `-0.3101` nats, PPL `57.86 → 42.43`).
  - `generalization_test` MCQ accuracy (`4` choices, chance `25.0%`): `20.0%` (Step `400`) → **`10.0%`** (Step `2,000`) — honestly **below chance**, confirming the `5.85M` model at `2.05M` tokens is NOT yet reasoning or answering factual MCQs reliably.
  - `generalization_test` greedy keyword hit: `0.00%` → `5.00%` (Step `2,000`).
- **Workspace Media Audit:** `0` image/audio/video files found on disk (`TOOLS_READY_ZERO_REAL_MEDIA_INGESTED`).
- **Automated Tests (verified live):** `PYTHONPATH=. /tmp/ml_venv/bin/pytest -q` across `test_phase2_foundations.py`, `test_phase1_language_training.py`, `test_checkpoint.py`, `test_dataset.py`, `test_tokenizer.py`, `test_training.py`, `test_generation.py`, `test_model.py`, and `test_config.py` → **`65 passed, 0 failed, 0 skipped in 14.84s`** (`6/6` in `test_phase2_foundations.py`, `11/11` in `test_phase1_language_training.py`).

---

## 3. Unresolved Issues

1. **Zero real multimodal training media:** All 8 modality buckets in `data/multimodal_datasets_v1/multimodal_dataset_manifest.json` hold `0` samples (`0` bytes).
2. **Severe undertraining & sub-chance MCQ performance:** `colab_starter` has seen only `2.05M` tokens (`~0.21` epochs, `~57×` below Chinchilla for `5.85M` params); MCQ accuracy (`10%`) is below `25%` random chance.
3. **Space-token dominance in Tokenizer V3:** Standalone `' '` (`id=264`) accounts for `~33.6%` of tokens (`0.9814` probability after `"The Earth orbits the Sun once every"`), slowing semantic learning.
4. **No GPU on local container:** `2` vCPUs, `CUDA: False`, `4.0 GiB` tmpfs-shared RAM (`0 B` swap) caps local runs to `~1,140` tok/s.
5. **Pre-existing repo discrepancies:**
   - `data/corpus_v2_20m/shards/` is absent on disk (only `corpus_v3_curated/shards/` is materialized).
   - `moe_200b` at `8/64` active experts totals `28.45B` active params (vs `~20B` target noted in audit).
   - Pre-existing TypeScript lint issue in `vite.config.ts(10,29)` (`apply: string`), unrelated to Python ML code.

---

## 4. Exact Next Steps

1. **Run Colab T4/L4 GPU continuation** using `notebooks/brainstine_phase_1_language_training.ipynb` (or `brainstine.phase2_training.run_phase2_training()` with `best_val.pt`, `expected_manifest_sha256`, and `expected_tokenizer_vocab_sha256`) to reach `1–8+` epochs over Curated V3 (`~9.5M–80M` tokens).
2. **Re-run `scripts/run_phase2_pipeline.py`** after GPU training to verify whether `generalization_test` MCQ accuracy rises cleanly above `25%` chance and keyword hit improves across all 10 domains without widening the `gen - mem` loss gap.
3. **Ingest small, verified CC0/CC-BY media starter sets** (Wikimedia Commons images/captions, LibriSpeech dev-clean or FSDD, short CC0 Wikimedia videos) and validate every batch with `brainstine.modality_validator.validate_media_manifest_records()`.
4. **Train small dev-tier modality encoders first** (`Stage82VisionClassifier`, `Stage82AudioClassifier`, `<50M` param ViT/Conformer) on Colab GPU before implementing adapter-based soft-prefix fine-tuning into `BrainstineMultimodalCore`.
5. **Keep `1.5B–200B` models parked** until multi-GPU distributed compute and `1B+`-token / multi-million-sample licensed corpora are provisioned.
