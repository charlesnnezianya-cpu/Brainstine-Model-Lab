# Brainstine Model Lab — Phase 3 Hardware Feasibility, Verification Matrix & Phase 4 Roadmap

## 1. Local Hardware Profile (`docs/PHASE_2_HARDWARE_BENCHMARK.json` & live `free -h`)

- **Compute:** `2` vCPUs, **no CUDA GPU** (`torch 2.16.0+cpu`, Python `3.11.2`).
- **Memory & Storage:** `4.0 GiB` total RAM shared with tmpfs (`~1.4 GiB` available after Phase 3 checkpoint, `0 B` swap).
- **Measured CPU Throughput:**
  - `colab_starter` (`5.85M` params) synthetic benchmark: `1,139.5` tok/s.
  - `colab_starter` live Phase 3 continuation (`Step 2,000 -> 2,050`): **`988.57` tok/s** (`56.96s` for `50` steps).
  - `tiny_debug` (`331K` params): `8,134.3` tok/s.
- **Feasibility Verdict:**
  - **Local 4 GiB CPU:** Feasible for `5.85M` bounded continuation pilots, evaluations, corpus/reasoning validation, and `<1M` media smoke checks. **Infeasible** for materializing `100M` shards (`~700–800 MiB`), multi-epoch `12.5M+` token training, or `>100M` param models.
  - **Free Google Colab T4 (`15 GiB` VRAM):** Feasible for `colab_starter` (`5.85M`), `colab_medium` (`16.0M`), and small ViT/Audio dev encoders (`<300M` params with bf16/fp16 + grad checkpointing).
  - **Production Multimodal & Frontier Targets (`1.5B–200B`):** Requires multi-GPU distributed training (`FSDP`/`ZeRO-3`/tensor+expert parallelism).

## 2. Strict Verification Status Matrix

| Component | Status | Evidence |
| :--- | :--- | :--- |
| Phase 1/2 checkpoints (`best_val.pt`, `step_000400`) | **Verified (preserved unchanged)** | SHA-256 `7c861acb...fa7d` unchanged pre/post Phase 3 |
| Main corpus expansion pipeline (`expand_phase3_corpus.py`) | **Implemented & Executed** | `+3,022,471` verified unique train tokens (`754` docs) |
| Main corpus `100M`-token milestone | **NOT reached** | `12,557,352` materialized on disk (`shortfall = 87,442,648`) |
| Secondary corpus (`corpus_phase3_secondary/`) | **Data acquired (NOT at `20M`/`50M`)** | `9` live SimpleWiki docs, `21,885` tokens (`shortfall = 19,978,115`) |
| Smaller collection (`reasoning_suite_phase3/`) | **Data acquired & Verified (`3,000` reached)** | `3,200` unique items (`0` overlap, `0` leakage; `800` short of `4,000`) |
| Phase 3 curriculum (`brainstine/phase3_curriculum.py`) | **Implemented & Data-mapped** | `11` capabilities (`A–K`), `6` stages, `0` eval leakage |
| Phase 3 Colab notebook (`brainstine_phase_3_training.ipynb`) | **Implemented & AST-verified** | `6` cells (`5` code cells AST-valid), targets `brainstine_phase3_lm` |
| Phase 3 LM continuation (`checkpoints/phase3_lm/`) | **Model trained & Evaluated** | `Step 2,000 -> 2,050`, `101/101` tensors changed, `L2=2.7890` |
| 10-domain intelligence eval (`Step 2,000` vs `2,050`) | **Evaluated (mixed/honest)** | Delta val `-0.1136` nats; gen MCQ `10%->20%`, gen loss `+0.0676` |
| Real multimodal media (`phase3_starter/`) | **Data acquired & Verified** | `6` real CC0/CC-BY/PD files (`90,290` B, `valid=True`) |
| Vision smoke training (`Stage82VisionClassifier`) | **Smoke-trained (CPU only)** | `153,314` params, 2 real PNGs, loss `0.6930 -> 0.4448` |
| 7 production multimodal models (`300M–10.2B`) | **Designed / NOT trained** | Exceed local CPU & RAM budget |
| Automated test suite (`test_phase3` + P1/P2 + core LM) | **Verified (`72 passed, 0 failed`)** | `pytest` completed in `15.05s` |

## 3. Unresolved Issues & Phase 4 Recommendations

1. **Main Corpus `87.4M` Shortfall:** Execute `scripts/expand_phase3_corpus.py` in Google Colab (Drive storage) to materialize `corpus_phase19_v1` / approved Gutenberg + Wikipedia + SimpleWiki sources up to `100M` verified unique tokens.
2. **Secondary Corpus `19.98M` Shortfall:** Scale live SimpleWiki / textbook / OpenStax-compatible CC-BY acquisition into Drive-backed shards while maintaining strict separation from Main Corpus.
3. **Domain-Shift Forgetting Mitigation:** Phase 3's 50-step Gutenberg-heavy continuation lowered `corpus_phase3` val loss (`-0.1136` nats) but nudged V3 memorization loss (`+0.0780` nats). **Always mix `corpus_v3_curated` replay (`>=40%`)** with new delta shards during GPU training (`notebooks/brainstine_phase_3_training.ipynb`).
4. **Pure-Python Audio Decoding:** Add lightweight Vorbis/WAV resampling or `torchaudio`/`soundfile` in Colab to run real-audio smoke checks on `File:En-us-hello.ogg` and `File:En-us-earth.ogg`.
5. **Reasoning Suite Stretch Goal:** Add `800` verified unique items (prioritizing `planning` and `explanation_generation`, currently smallest domains at `76` and `125` items) to hit `4,000`.
6. **Pre-existing Web App Notice:** `vite.config.ts(10,29)` has an unrelated TypeScript lint/config issue from the original template; Python ML training and tests are unaffected.
