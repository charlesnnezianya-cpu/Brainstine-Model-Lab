# Brainstine Model Lab — Phase 8.2 Training Readiness

## Readiness Summary

| Target | Readiness | Notes |
| --- | --- | --- |
| **Brainstine V1 (5.85M, Tokenizer V3-4K)** | **READY (Fresh)** / **BLOCKED (Authentic Phase 7 Step 2650 Resume)** | Pipeline verified end-to-end with real interrupted-resume (`0→40→80`, `exact_continuation`, `1,017.7` tok/s CPU). Historical Step 2650 `.pt` is missing from this repo. |
| **Brainstine V2 (~100M: 99,306,240 params, Tokenizer V2-16K)** | **READY for Colab GPU Pretraining** | Real-corpus forward/backward/step verified on CPU (`0.88s`, `loss=9.7412`, `token_emb_delta_l2=0.000093`, `397.3 MB` checkpoint). Switch to Colab T4/L4/A100 (`bf16`/`fp16` + gradient checkpointing) for sustained multi-thousand-step training. |
| **V2 Comparable CPU Benchmark (5.77M, V3-4K)** | **VERIFIED** | Outperformed V1 at matched 80-step budget (`20,480` tokens): val loss `4.9084` vs `5.0487` (`-0.1403`), test loss `5.1848` vs `5.2973` (`-0.1125`), speed `1,136.97` vs `1,017.7` tok/s (`+11.7%`). |
| **7 Multimodal Tracks** | **DEV PROTOTYPES READY / PRODUCTION 2B–10B BLOCKED** | All 7 tracks decoded genuine media (11 images, 6 audio, 1 NASA ISS video), trained, reduced loss, and wrote SHA-256 reload-verified checkpoints. Production 2B–10B training requires multi-GPU clusters (28.9–152.2 GiB estimated full-train VRAM) and full-scale open datasets. |

## Hardware Requirements Matrix

| Model | Exact Params | Estimated Full-Train VRAM (BF16/Mixed, no offload) | Free Colab T4 (16 GiB) Train? | Recommended Compute |
| --- | --- | --- | --- | --- |
| V1 `BrainstineLM` | `5,853,184` | < 2 GiB | **Yes** | T4 / CPU dev |
| V2 `BrainstineLMv2` ~100M | `99,306,240` | ~2–4 GiB (with grad ckpt + bs 1–2) | **Yes** (L4/A100 recommended for ctx 2048) | T4 / L4 / A100 |
| Track 1 Vision Encoder 2B | `2,029,750,272` | `30.25 GiB` | No (BF16 infer fits) | A100 40/80 GiB |
| Track 2 Image DiT 5B | `5,047,633,984` | `75.22 GiB` | No (BF16 infer fits) | Multi-GPU A100/H100 |
| Track 3 Audio Encoder ~1.94B | `1,940,496,911` | `28.92 GiB` | No (BF16 infer fits) | A100 40/80 GiB |
| Track 4 Audio Gen 3B | `3,362,506,880` | `50.11 GiB` | No (BF16 infer fits) | A100 80 GiB / Multi-GPU |
| Track 5 Video Understanding 3B | `3,027,464,193` | `45.11 GiB` | No (BF16 infer fits) | A100 80 GiB / Multi-GPU |
| Track 6 Video DiT 10B | `10,212,814,912` | `152.18 GiB` | No (infer also exceeds 16 GiB BF16) | Multi-GPU H100/A100 |

## How to Launch Sustained V2-100M Training on Google Colab

1. Push/sync this repository to GitHub (exclude `checkpoints/*.pt` and large `*.bin` shards if not using LFS).
2. Open `notebooks/brainstine_phase_8_2_scaling_training.ipynb` in Google Colab with a **T4, L4, or A100 GPU** runtime.
3. Set `REPO_URL`, `MODEL_FAMILY = "v2"`, `RUN_MODE = "fresh"` (or `"resume"` with an exact Drive checkpoint path), and `MAX_STEPS` (default `5000`).
4. Cell 5 automatically verifies Tokenizer V2 (`16,384` vocab) and rebuilds `data/phase8_2/shards_v2_16k/` if absent.
5. Cell 6 runs a 2-step safety smoke check, then launches sustained training with periodic evaluation, best-checkpoint saving, divergence warnings, rotation (`KEEP_LAST_CHECKPOINTS = 3`), and atomic SHA-256 sidecars to Google Drive.

## Storage & Git Safety Notes

- Do **not** commit `checkpoints/phase8_2_v2_100m/brainstine_v2_100m_step_000001.pt` (`397 MB`) or raw `.bin` shards directly to GitHub; keep them on Google Drive or regenerate shards from deduped JSONLs.
- Keep `data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json` and `docs/phase8_2/*` under version control for exact reproducibility.
