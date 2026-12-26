# Brainstine Phase 8.3 — Explicit Unresolved Blockers

1. **No GPU on host (2 vCPU, 4.0 GiB RAM)**: Sustained `V2-100M` and `2B–10B` multimodal training require Colab/cloud GPUs.
2. **Authentic Phase 7 Step 2650 checkpoint missing**: Not present in this repository or mounted storage; never fabricated. `/api/phase7/generate` returns HTTP `503` (`HISTORICAL_CHECKPOINT_MISSING`).
3. **Corpus gap vs 80M target**: Verified materialized shards hold `28,512,667` V3-4K tokens (`15,579,171` V2-16K tokens). Shortfall: `51,487,333` V3-4K / `64,420,829` V2-16K tokens. Wikimedia rate-limits full-article extraction after 10 articles.
4. **Media dataset gap**: `11/10,000` images, `6/1,000` audio clips, `1/100` videos on disk.
5. **No `.git` directory mounted**: Use the inline AI Studio GitHub action button to push committed changes to the repository.
