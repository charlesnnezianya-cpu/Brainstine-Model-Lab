# Brainstine Model Lab — Phase 8.1 Limitations & Unresolved Blockers

1. **BLOCKED — Authentic Historical Checkpoint Recovery (`Phase 1–7`):**
   - Zero `.pt`/`.pth`/`.bin` checkpoints exist in the container (`.gitignore` strips `checkpoints/`, `*.pt`, `*.bin`).
   - Exact Step 2,650 continuation is **BLOCKED** until the user restores an authentic 6-layer, 8-head, 101-tensor checkpoint (74.5 MB historical format) from Google Drive or external backup.
   - Phase 8.1 explicitly did **NOT** fabricate a Step 2,650 or Step 2,800 checkpoint. All newly saved checkpoints are labeled `step=0 -> 120`, `run_mode=fresh_from_scratch_remediation_experiment_NOT_step2650_continuation`.
2. **GPU Compute Unavailable (`CUDA = False`):**
   - Container provides 2 CPU threads, 4 GiB RAM, and no GPU. Large-scale pretraining and multi-million-token V1 vs V2 comparisons remain hardware-blocked until run on Colab GPU / cloud GPU.
3. **Corpus Binary Shards Excluded by `.gitignore`:**
   - Source `.jsonl` files and historical `manifest.json` files are preserved on disk; `.bin` shards were rematerialized strictly under `data/phase8_1/shards/v3_p8_1_real/` for real execution.
   - Actual Phase 6 preserved manifest counts are lower than the hardcoded numbers previously claimed in Phase 8 (`27,288,047` main train tokens vs claimed `37,840,200`; `2,260,952` STEM train tokens vs claimed `3,420,800`; `6,300` reasoning items vs claimed `8,400`).
4. **Multimodal Tracks 2, 4, 5, 6, 7 Blocked:**
   - Only 8 real images and 4 real audio clips exist on disk (`0` real video files).
   - Tracks 1 & 3 ran tiny prototype autoencoders on real decoded media to verify decoding + gradients; they are NOT production classifiers or speech models.
   - Tracks 2, 4, 5, 6, 7 remain **BLOCKED** pending real video/audio/image datasets and GPU compute.
5. **Phase 8.1 Model Quality Is Expectedly Near Chance:**
   - Because our real training run is a 120-step from-scratch CPU experiment on a 5.85M-param model, held-out MCQ scores sit near the 0.25 random-guess baseline. Honest NLL reduction is measured and reported without inflation.
