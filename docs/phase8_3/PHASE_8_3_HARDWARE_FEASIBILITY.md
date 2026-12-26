# Brainstine Phase 8.3 — Hardware & Feasibility Report

- Compute: 2 vCPU, 4.0 GiB RAM, **no GPU (CUDA unavailable)**.
- Primary neural target **Brainstine V2 (`99,306,240` params)**: 1-step real-shard CPU forward/backward verified (`~2.6s–4.1s/step`, `~1.27 GiB` peak RSS). Sustained training must run on Google Colab / cloud GPU via `notebooks/brainstine_phase_8_3_training.ipynb` (strict GPU preflight, no silent CPU fallback, Google Drive persistence).
- Note on workspace storage: writing the 397 MiB V2-100M `.pt` binary inside the container overlay workspace stalls snapshot sync; store large V2-100M checkpoints on Google Drive during Colab execution.
- Production multimodal tracks (`2B–10B`): require A100/H100 class GPUs (`28.92–152.18 GiB` training VRAM) and full `10,000` image / `1,000` audio / `100` video datasets.
