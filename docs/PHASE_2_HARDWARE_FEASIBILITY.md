# Brainstine Model Lab — Phase 2 Hardware Feasibility Report

**Measured (UTC):** `2026-12-24T19:30:40Z`  
**Raw Data:** `docs/PHASE_2_HARDWARE_BENCHMARK.json`  
**Platform:** `Linux-4.19.0-gvisor-x86_64-with-glibc2.36` | Python `3.11.2` | PyTorch `2.16.0+cpu`

---

## 1. Local Container Hardware Measurement

| Resource | Measured Value | Practical Constraint |
| :--- | :--- | :--- |
| CPU Cores | `2` vCPUs (`unknown` virtualized) | No SIMD-heavy multi-core scaling |
| CUDA / GPU | **`False`** (`cpu` / `fp32` only) | Zero GPU acceleration |
| Total RAM (`MemTotal`) | `4,096.0 MiB` (`4.0 GiB`) | Hard cgroup ceiling |
| Available RAM (`MemAvailable`) | `1,366.9 MiB` (`~1.33 GiB`) | Shared with `tmpfs` (`Shmem: 2,018.2 MiB`) |
| Swap (`SwapTotal`) | `0.0 MiB` | OOM kills / stalls immediately if exhausted |

> **Important Container Finding:** Both `/` and `/tmp` are `tmpfs`-backed inside the `4.0 GiB` RAM budget. `/tmp/ml_venv` consumes `~1.1 GiB`, checkpoints consume `~610 MiB`, leaving `~1.3 GiB` headroom for execution.

---

## 2. Live Measured Micro-Benchmarks (CPU `fp32`)

| Benchmark | Params | Input Shape | Measured Throughput / Latency |
| :--- | ---: | :--- | :--- |
| `BrainstineLM.tiny_debug` | `331,264` | `batch=4, seq=32` | `8,134.3` tok/s (`0.0472 s` / 3 steps) |
| `BrainstineLM.colab_starter` | `5,853,184` | `batch=4, seq=128` | `1,139.5` tok/s (`1.3480 s` / 3 steps) |
| `Stage82VisionClassifier` (smoke) | `166,853` | `batch=2, 3×64×64` | `0.0362 s` (1 fwd+bwd) |
| `Stage82AudioClassifier` (smoke) | `259,659` | `batch=2, T=48, F=192` | `0.0271 s` (1 fwd+bwd) |

At `~1,140` tokens/s, training `colab_starter` to Chinchilla optimality (`~117M` tokens) on this CPU container would take **`~28.5 hours`** continuously — reinforcing why multi-epoch scaling belongs on a free Colab T4/L4 GPU.

---

## 3. Exact Static Memory Matrix & Feasibility (Activations Excluded)

Static parameter + optimizer memory (`16 B/param` fp32 AdamW, `12 B/param` bf16 mixed AdamW, `2 B/param` fp16/bf16 inference). Real training needs **`+20–60%` additional headroom** for activations, gradients, and dataloader buffers.

| Model | Exact Params | Inf fp16 (GiB) | Train AdamW bf16 (GiB) | Train AdamW fp32 (GiB) | Local CPU (`4 GiB`) | Free Colab T4 (`15 GiB`) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `lm_colab_starter` | `5,853,184` | `0.011` | `0.065` | `0.087` | **Feasible** (slow) | **Feasible** (fast) |
| `lm_colab_medium` | `15,965,952` | `0.030` | `0.178` | `0.238` | Marginal / slow | **Feasible** |
| `audio_enc_300m` | `310,944,000` | `0.579` | `3.475` | `4.633` | Infeasible | **Feasible** (grad ckpt) |
| `vision_vit_630m` | `633,304,320` | `1.180` | `7.078` | `9.437` | Infeasible | Tight (fp16/ckpt, small BS) |
| `audio_gen_1b` | `908,683,856` | `1.693` | `10.155` | `13.540` | Infeasible | **Infeasible** full AdamW |
| `video_und_full_combined` | `941,966,656` | `1.755` | `10.527` | `14.036` | Infeasible | **Infeasible** full AdamW |
| `image_dit_1b` | `1,227,588,160` | `2.287` | `13.719` | `18.292` | Infeasible | **Infeasible** |
| `audio_enc_frontier_1_5b` | `1,940,496,911` | `3.614` | `21.687` | `28.916` | Infeasible | **Infeasible** |
| `vision_frontier_2b` | `2,029,750,272` | `3.781` | `22.684` | `30.246` | Infeasible | **Infeasible** |
| `video_dit_2b` | `2,693,818,432` | `5.018` | `30.106` | `40.141` | Infeasible | **Infeasible** |
| `video_und_frontier_3b` (temporal) | `3,027,464,193` | `5.639` | `33.835` | `45.113` | Infeasible | **Infeasible** |
| `audio_gen_frontier_3b` | `3,362,506,880` | `6.263` | `37.579` | `50.105` | Infeasible | **Infeasible** |
| `image_dit_frontier_5b` | `5,047,633,984` | `9.402` | `56.412` | `75.216` | Infeasible | **Infeasible** |
| `video_dit_frontier_10b` | `10,212,814,912` | `19.023` | `114.137` | `152.183` | Infeasible | **Infeasible** |
| `lm_dense_70b` | `70,599,843,840` | `131.502` | `789.015` | `1,052.020` | Infeasible | **Infeasible** (multi-node) |
| `lm_moe_200b_total` | `200,207,372,288` | `372.915` | `2,237.492` | `2,983.322` | Infeasible | **Infeasible** (multi-node) |

---

## 4. Verdict & Discipline

- **Safe on current CPU container:** `colab_starter` (`5.85M`), `tiny_debug` smoke tests, data validation, and evaluation.
- **Safe on free Google Colab T4 (`15 GiB`):** `colab_starter` (`5.85M`), `colab_medium` (`15.97M`), `Stage82VisionClassifier`/`Stage82AudioClassifier`, and `audio_enc_300m` / small ViT/DiT dev models (`<300M` params) with `fp16`/`bf16` + gradient checkpointing.
- **Do NOT attempt on free tier:** Any `1B+`–`200B` full AdamW training run. Those require multi-GPU FSDP/ZeRO-3/expert-parallel infrastructure.
