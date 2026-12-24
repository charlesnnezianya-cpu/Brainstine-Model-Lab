# Brainstine Model Lab — Phase 3 Multimodal Acquisition & Smoke Verification Report

## 1. Real Open-License Media Acquisition (`data/multimodal_datasets_v1/phase3_starter/`)

Pipeline: `scripts/acquire_phase3_multimodal.py` (Wikimedia Commons `categorymembers` and direct `titles=` queries — bypasses busy CirrusSearch without paid APIs or third-party weights).  
Validation: `brainstine.modality_validator.validate_media_manifest_records` (`valid=true`, `error_count=0`, `files_verified_on_disk=6`, **`text_token_accounting_isolated=true`**).

| Modality | Unique Samples | Splits (`train` / `val` / `test`) | Storage (Bytes) | Licenses | Counted as Text Tokens? |
| :--- | ---: | :--- | ---: | :--- | :--- |
| `image_text_pairs` | `4` | `2` / `2` / `0` | `67,379` | `CC-BY-3.0` (`1`), `CC-BY-SA-4.0` (`3`) | **`false`** |
| `speech_transcripts` | `2` | `1` / `1` / `0` | `22,911` | `CC-BY-SA-3.0` (`1`), `Public Domain` (`1`) | **`false`** |
| **Total** | **`6`** | `3` / `3` / `0` | **`90,290`** | Verified open licenses only | **`false`** |

### Verified Files Acquired on Disk
1. `File:12 Sunsistemo.svg` (rendered PNG thumb, `CC-BY-3.0`, `5,820` B, `image_text_pairs`)
2. `File:19521 Chaos, Occultation.png` (PNG thumb, `CC-BY-SA-4.0`, `39,861` B, `image_text_pairs`)
3. `File:AnimationSonnensystem.webm` (JPEG poster thumb, `CC-BY-SA-4.0`, `1,559` B, `image_text_pairs`)
4. `File:Automatic Soiling Sensor.jpg` (JPEG thumb, `CC-BY-SA-4.0`, `20,139` B, `image_text_pairs`)
5. `File:En-us-earth.ogg` (`CC-BY-SA-3.0`, `13,875` B, `speech_transcripts`)
6. `File:En-us-hello.ogg` (`Public Domain`, `9,036` B, `speech_transcripts`)

## 2. Real-Media Vision Encoder Smoke Training (`Stage82VisionClassifier`)

Report: `data/multimodal_datasets_v1/phase3_starter/real_media_smoke_report.json`

- **Decoding:** Pure-Python stdlib PNG decoder (`struct` + `zlib`, zero `PIL`/external vision libs) decoded the 2 real CC-licensed PNGs (`330x330` grayscale & `330x238` RGBA) into tensor shape `[2, 3, 96, 96]`.
- **Model:** `Stage82VisionClassifier` (`Stage82VisionConfig`, `153,314` parameters, randomly initialized — zero pretrained weights).
- **Training Check:** `6` AdamW steps (`lr=3e-3`):
  - Loss history: `0.692971 -> 0.677504 -> 0.62975 -> 0.564521 -> 0.509251 -> 0.444766`
  - `loss_decreased=true`, `weight_l2_delta=3.224856`
- **Scope Note:** Pipeline smoke verification only — NOT a production vision benchmark.

## 3. Honest Status of the 7 Multimodal Target Models (`A–G`)

| Group | Model Architecture | Scale | Status in Phase 3 |
| :--- | :--- | :--- | :--- |
| A | Vision Understanding (ViT) | `630M–2B` | **Specified; tiny `153K` CPU smoke trained on 2 real PNGs** |
| B | Image Generation (DiT) | `1B–5B` | **Specified / NOT trained** |
| C | Audio Understanding Encoder | `300M–1.5B` | **Specified; 2 real `.ogg` files validated on disk, decoder pending** |
| D | Audio / Speech Generation | `1B–3B` | **Specified / NOT trained** |
| E | Video Understanding | `940M–3B` | **Specified / NOT trained** |
| F | Video Generation (DiT) | `2B–10.2B` | **Specified / NOT trained** |
| G | Unified Multimodal Fusion | Cross-modal | **Specified / NOT trained** |

None of the `300M–10.2B` multimodal targets are feasible on the local 2-vCPU / 4 GiB CPU container; see `docs/PHASE_3_HARDWARE_AND_STATUS.md`.
