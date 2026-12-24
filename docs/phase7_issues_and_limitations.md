# Phase 7 Issues and Limitations

1. **Hardware Constraints:** CPU execution in the preview environment limits massive token throughput, requiring bounded continuous pretraining legs (Step 2,500 -> 2,650).
2. **Corpus Milestones:** Main approved corpus reached 34.1M unique tokens (honest shortfall of 15.8M toward the 50M target due to strict CC0 / provenance filtering).
3. **Multimodal Scaling:** Multimodal models operate on preprocessing pipelines and feature projection specifications; full end-to-end multimodal joint training requires dedicated GPU accelerator clusters in Phase 8.
