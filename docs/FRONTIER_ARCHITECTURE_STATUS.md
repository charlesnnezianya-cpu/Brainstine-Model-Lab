# Brainstine Model Lab — Frontier Architecture Status Audit

**Audit Date:** 2026-12-22  
**Registry Verified:** `docs/FRONTIER_MULTIMODAL_REGISTRY.json` — **Exact match (`diff = 0`) across all 8 models (`296,427,883,280` unique parameters)**  
**Trained Frontier Models:** **0 / 8**

---

## 1. Independent Exact Parameter Verification (All 8 Frontier Models)

All counts below were independently computed from source-code formulas and layer dimensions — not copied from docs:

| Model ID | Source Module | Registry Total | Independently Calculated | Active Params | Diff | Training Status |
|---|---|---:|---:|---:|---:|---|
| `dense_70b` | `brainstine/frontier_lm.py` | 70,599,843,840 | **70,599,843,840** | 70,599,843,840 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| `moe_200b` (64E / 8A) | `brainstine/frontier_lm.py` | 200,207,372,288 | **200,207,372,288** | 28,450,623,488 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| `vision_2b` | `brainstine/frontier_vision.py` | 2,029,750,272 | **2,029,750,272** | 2,029,750,272 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| `image_dit_5b` | `brainstine/frontier_vision.py` | 5,047,633,984 | **5,047,633,984** | 5,047,633,984 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| `video_understanding_3b` | `brainstine/frontier_video.py` | 3,027,464,193 | **3,027,464,193** | 3,027,464,193 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| `video_dit_10b` | `brainstine/frontier_video.py` | 10,212,814,912 | **10,212,814,912** | 10,212,814,912 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| `audio_encoder_1_5b` | `brainstine/frontier_audio.py` | 1,940,496,911 | **1,940,496,911** | 1,940,496,911 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| `audio_generator_3b` | `brainstine/frontier_audio.py` | 3,362,506,880 | **3,362,506,880** | 3,362,506,880 | `0` | `IMPLEMENTED BUT NOT EXECUTED` |
| **Sum (Unique, no double-count)** | — | **296,427,883,280** | **296,427,883,280** | — | **`0`** | **0 / 8 trained** |

### Key Architecture Notes & Docstring Discrepancies Found
1. **`moe_200b` active parameter overshoot:** At 8/64 active experts, active parameters are **`28,450,623,488`** (+8.45B above a ~20B active target). A 5/64 active config yields **`19,249,369,088`**.
2. **`video_understanding_3b` accounting:** `3,027,464,193` covers temporal + AV fusion blocks only; shared Vision 2B (`2,029,750,272`) and Audio 1.5B (`1,940,496,911`) are correctly counted separately.
3. **Stale docstring comments (math is correct, comments are outdated):**
   - `brainstine/frontier_lm.py:9`: says `70,602,383,360` (off by `+2,539,520`).
   - `brainstine/frontier_lm.py:218`: `dense_dev_medium` says `~12.4M` (actual `V=4096`: **`13,965,696`**).
   - `brainstine/frontier_lm.py:234`: `colab_125m` says `~109M` (actual `V=4096`: **`78,662,400`**).
   - `brainstine/frontier_lm.py:671`: `moe_dev_medium` says `~14.3M / ~5.2M` (actual `16E/5A`, `V=4096`: **`17,100,032 / 7,367,936 active`**).
   - `brainstine/frontier_audio.py:7`: says `~1.53B` (actual: **`1,940,496,911`** ≈ 1.94B).

---

## 2. Legacy & Development Language Model Architectures

| Architecture | Source File | Independently Verified Params | Status |
|---|---|---:|---|
| `BrainstineLM` v1 (`V=4096, 6L, d=256, ctx=256, LN, GELU, tied`) | `brainstine/model.py` + `config.py` | **5,853,184** | `IMPLEMENTED BUT NOT FULLY VERIFIED` (no `.pt` weights) |
| `BrainstineLMv2` 4B (`V=65536, 48L, d=2560, 40H, RoPE, RMSNorm, 32K ctx, tied`) | `brainstine/lm_v2.py` | **3,942,894,080** | `IMPLEMENTED BUT NOT EXECUTED` |
| `dense_dev_small` (`V=4096`) | `brainstine/frontier_lm.py` | **2,361,024** | `IMPLEMENTED BUT NOT FULLY VERIFIED` |
| `dense_dev_medium` (`V=4096`) | `brainstine/frontier_lm.py` | **13,965,696** | `IMPLEMENTED BUT NOT FULLY VERIFIED` |
| `colab_125m` (`V=4096`) | `brainstine/frontier_lm.py` | **78,662,400** | `IMPLEMENTED BUT NOT EXECUTED` |
| `moe_dev_small` (`V=4096`) | `brainstine/frontier_lm.py` | **3,380,352** / `1,610,880` active | `IMPLEMENTED BUT NOT FULLY VERIFIED` |
| `moe_dev_medium` 16E/5A (`V=4096`) | `brainstine/frontier_lm.py` | **17,100,032** / `7,367,936` active | `IMPLEMENTED BUT NOT FULLY VERIFIED` |
| `moe_dev_medium` 16E/8A (`V=4096`) | `brainstine/frontier_lm.py` | **17,100,032** / `10,022,144` active | `IMPLEMENTED BUT NOT FULLY VERIFIED` |

---

## 3. Compute & Memory Feasibility (From Registry)

| Model | Static BF16 AdamW Train VRAM | BF16 Infer VRAM | Fits Free Colab T4 (16 GiB)? | Fits Single A100 (80 GiB)? |
|---|---:|---:|---|---|
| `dense_70b` | `1,052.02 GiB` | `132.75 GiB` | **No** | **No** (needs ≥17–24× A100-80GB) |
| `moe_200b` | `2,983.32 GiB` | `374.17 GiB` | **No** | **No** (needs ≥48× A100-80GB) |

---

## 4. API / Frontend Exposure Gap

- `server.ts` has **no `/api/models/registry` endpoint** (requests fall through to Vite HTML).
- `server.ts:199,266` and `src/App.tsx:268,343-355` hardcode only the starter `5,853,184`-parameter `BrainstineLM` v1 specification (`Decoder-Only / Pre-Norm LayerNorm / GELU FFN`).
