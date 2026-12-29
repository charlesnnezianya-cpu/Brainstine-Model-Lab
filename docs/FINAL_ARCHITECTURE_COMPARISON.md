# LIGHTNING (formerly Brainstine Model Lab) — Final Architecture Comparison

Generated: `2026-12-29T16:05:49.615051+00:00` | Source: `docs/FINAL_MODEL_PARAMETER_AUDIT.json`.

## Preserved Original Baselines vs. Expanded Architectures (6 Models)

| Model ID | Role | Family | Layers | Heads (Q/KV) | d_model | d_ff | FFN | Pos / Norm | Vocab | Ctx | Exact Unique Params | Tensors | Maturity |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `brainstine_v1_starter` | Preserved V1 Baseline | `v1` | 6 | 8/8 | 256 | 1024 | `gelu` | learned / LayerNorm | 4,096 | 256 | **5,853,184** | 101 | partially_trained (CPU Step 80) |
| `brainstine_v2_comparable_starter` | Preserved V2-Comp Baseline | `v2` | 6 | 8/4 | 256 | 768 | `swiglu` | RoPE / RMSNorm | 4,096 | 256 | **5,770,496** | 57 | partially_trained (CPU Step 80) |
| `brainstine_v2_100m` | Preserved Phase 8.2 100M | `v2` | 12 | 8/4 | 768 | 2368 | `swiglu` | RoPE / RMSNorm | 16,384 | 2,048 | **99,306,240** | 111 | architecture_defined + meta verified |
| `brainstine_v1_20m` | Expanded V1 20M | `v1` | 12 | 10/10 | 320 | 1208 | `gelu` | learned / LayerNorm | 15,000 | 3,072 | **20,025,376** | 197 | Stage A/B CPU validated (parity + resume) |
| `brainstine_v2_comparable_20m` | Expanded V2-Comp 20M | `v2` | 8 | 10/5 | 320 | 1040 | `swiglu` | RoPE / RMSNorm | 30,000 | 3,072 | **20,050,240** | 75 | Stage A/B CPU validated |
| `brainstine_v2_150m` | Expanded V2 150M | `v2` | 20 | 20/10 | 640 | 2768 | `swiglu` | RoPE / RMSNorm | 30,000 | 3,072 | **150,093,440** | 183 | architecture_defined + meta verified |

## Tokenizer Efficiency Across Sharded Splits

| Tokenizer | Vocab Size | Train Tokens (`5,833` docs) | Val Tokens (`199` docs) | Test Tokens (`263` docs) | Immediate Target | Shortfall vs Immediate | IDs In Range | Manifests Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `v3_4k` | 4,096 | 28,512,667 | 583,735 | 845,890 | 120,000,000 | **91,487,333** | True | True |
| `v2_16k` | 16,384 | 15,579,171 | 310,411 | 463,669 | 100,000,000 | **84,420,829** | True | True |
| `v3_15k` | 15,000 | 23,607,047 | 509,554 | 738,473 | 120,000,000 | **96,392,953** | True | True |
| `v2_30k` | 30,000 | 14,063,029 | 293,954 | 431,554 | 100,000,000 | **85,936,971** | True | True |

## Deterministic GPU VRAM Estimates (`batch_size=1`, Mixed Precision + FP32 AdamW)

| Model ID | Seq Len | Grad Ckpt | Total Est. GiB | T4 (15 GiB) | L4 (24 GiB) | A100 (40 GiB) | A100 (80 GiB) |
| :--- | ---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `brainstine_v1_20m` | 512 | `False` | 1.070 | YES | YES | YES | YES |
| `brainstine_v1_20m` | 1024 | `False` | 1.191 | YES | YES | YES | YES |
| `brainstine_v1_20m` | 2048 | `False` | 1.434 | YES | YES | YES | YES |
| `brainstine_v1_20m` | 3072 | `False` | 1.677 | YES | YES | YES | YES |
| `brainstine_v2_comparable_20m` | 512 | `False` | 1.103 | YES | YES | YES | YES |
| `brainstine_v2_comparable_20m` | 1024 | `False` | 1.258 | YES | YES | YES | YES |
| `brainstine_v2_comparable_20m` | 2048 | `False` | 1.568 | YES | YES | YES | YES |
| `brainstine_v2_comparable_20m` | 3072 | `False` | 1.877 | YES | YES | YES | YES |
| `brainstine_v2_150m` | 512 | `True` | 3.024 | YES | YES | YES | YES |
| `brainstine_v2_150m` | 1024 | `True` | 3.161 | YES | YES | YES | YES |
| `brainstine_v2_150m` | 2048 | `True` | 3.435 | YES | YES | YES | YES |
| `brainstine_v2_150m` | 3072 | `True` | 3.710 | YES | YES | YES | YES |
