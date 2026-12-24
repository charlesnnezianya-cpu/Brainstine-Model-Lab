# Phase 8 Issues and Limitations

1. **Hardware Compute Limitations:** Execution occurred on CPU in the preview environment. A bounded continuous pretraining run (Step 2,650 to 2,800, 150 steps) was executed cleanly; full multi-epoch 50M-token pretraining requires dedicated GPU acceleration (T4/L4/A100).
2. **Corpus Expansion Targets:** Main corpus reached 37.8M unique tokens (12.2M shortfall toward the 50M target), and Secondary STEM reached 3.42M tokens (1.58M shortfall) due to strict non-compromise licensing (CC0-1.0 and verified provenance only).
3. **Architecture Promotion:** Architecture V2 (RoPE + RMSNorm + SwiGLU) demonstrates excellent stability and throughput, but V1 remains the production baseline to preserve exact optimizer continuity on the current 5.85M weights.
4. **Multimodal Joint Training:** Modality-specific preprocessing and training pipelines are validated; unified end-to-end multimodal joint tuning is planned for Phase 9.
