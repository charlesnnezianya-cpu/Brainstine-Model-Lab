# Brainstine Model Lab — Phase 2 Multimodal Architecture Specifications (Models A–G)

**Status Notice:** All 7 multimodal architectures already have independent PyTorch implementations in `brainstine/`. **None** of the large/frontier multimodal models (`300M–10.2B` params) have been trained yet, and **`0` real media files** are currently ingested in `data/multimodal_datasets_v1/`. Parameter counts below are **exact values computed directly from source-code formulas and constructors**.

**Strict Policy:** Zero external pretrained weights, zero paid APIs, zero third-party commercial models. All media datasets remain strictly isolated from text-token accounting (`counted_as_text_tokens: false`).

---

## A. Brainstine Vision Model (`vision_encoder.py`, `frontier_vision.py`, `stage8_2_models.py`)

- **Role:** Independent image understanding, visual feature extraction, OCR tiling hook, and contrastive image-text alignment.
- **Existing Code:**
  - `BrainstineVisionEncoder` (`vit_630m`): **`633,304,320` params** (`tiny_debug`: `142,784`).
  - `FrontierVisionEncoder` (`vision_2b`): **`2,029,750,272` params** (`tiny_debug`: `141,568`).
  - `Stage82VisionClassifier` (classification dev net): measured smoke config `166,853` params (`64×64`).
- **Representation / Tokenization:** RGB image normalized `[0,1]` mean/std, patchified (`14×14` or `16×16` patches) + learned/2D positional embeddings + optional high-res tiling (`tile_high_resolution_image`) + `OCRHook`.
- **Training Objectives:** Contrastive image-text loss (`contrastive_image_text_loss`, InfoNCE) for open-vocabulary alignment; cross-entropy + label smoothing for supervised classification (`Stage82VisionClassifier`).
- **Required Data & Licensing:** Wikimedia Commons images (`CC0/CC-BY/CC-BY-SA`), Open Images V7 licensed subset (`CC-BY-4.0`), Oxford-IIIT Pet (existing Stage 8.1/8.2 experiments). Dedup via SHA-256 + perceptual dHash.
- **Evaluation Methodology:** Top-1 / Top-5 accuracy, macro-F1, confusion matrix, zero-shot image-text Recall@1/@5, generalization gap (val vs train), strict checkpoint reload parity.
- **Memory & Compute:**
  - `vit_630m`: `1.18 GiB` fp16 inference | `7.08 GiB` static bf16 AdamW (activations extra).
  - `vision_2b`: `3.78 GiB` fp16 inference | `22.68 GiB` static bf16 AdamW.
- **Free-Tier Feasibility:** `Stage82VisionClassifier` / `tiny_debug` / small ViT (`<100M` params) feasible on Colab T4 (`15 GiB`). `vision_2b` infeasible for training on single free T4.

---

## B. Brainstine Image Generator (`image_dit.py`, `frontier_vision.py`)

- **Role:** Independent text-conditioned latent diffusion image synthesis (Diffusion Transformer / DiT).
- **Existing Code:**
  - `BrainstineImageDiT` (`dit_1b`): **`1,227,588,160` params** (`tiny_debug`: `183,376`) + `SimpleLatentAutoencoder`.
  - `FrontierImageDiT` (`image_dit_5b` / `image_dit_adaln_v2`): **`5,047,633,984` params** (`tiny_debug`: `158,352`).
- **Representation / Tokenization:** Latent-space spatial patches from VAE/autoencoder (`512×512 → 1024×1024` progressive) + sinusoidal timestep embedding + AdaLN conditioning from Brainstine text encoder.
- **Training Objectives:** Noise-prediction MSE / flow-matching velocity loss with classifier-free guidance (CFG) dropout; autoencoder reconstruction + KL/perceptual loss.
- **Required Data & Licensing:** Wikimedia Commons captioned media (`CC0/CC-BY/CC-BY-SA`), Metropolitan Museum Open Access (`CC0-1.0`). Minimum caption length `20` chars, watermark filtering, SHA-256 + normalized-caption dedup.
- **Evaluation Methodology:** Validation denoising MSE across noise levels, FID / CLIP-style internal alignment score (using Brainstine's own Vision Encoder once trained), prompt-adherence human rubric, pixel-diversity check.
- **Memory & Compute:**
  - `dit_1b`: `2.29 GiB` fp16 inference | `13.72 GiB` static bf16 AdamW.
  - `image_dit_5b`: `9.40 GiB` fp16 inference | `56.41 GiB` static bf16 AdamW.
- **Free-Tier Feasibility:** Only `tiny_debug` / small latent DiT (`<100M` params at `64×64`–`128×128`) feasible on Colab T4. `1B` and `5B` infeasible on free T4 for full training.

---

## C. Brainstine Audio Understanding (`audio_models.py`, `frontier_audio.py`, `stage8_2_models.py`)

- **Role:** Speech recognition (ASR), acoustic event tagging, music/audio representation, and speaker-independent digit/command classification.
- **Existing Code:**
  - `BrainstineAudioEncoder` (`audio_300m`): **`310,944,000` params** (`tiny_debug`: `130,704`).
  - `FrontierAudioEncoder` (`audio_understanding_1_5b`, Conformer blocks): **`1,940,496,911` params** (`tiny_debug`: `209,360`).
  - `Stage82AudioClassifier` (dev classifier): measured smoke config `259,659` params (`64` mels + delta + delta-delta).
- **Representation / Tokenization:** Mono `16 kHz` waveform → log-Mel spectrogram (`80` mel bins, `10 ms` hop; `64` bins + Δ + ΔΔ in Stage 8.2) + convolutional subsampling stem.
- **Training Objectives:** CTC / cross-entropy ASR loss (with transcripts), multi-label acoustic tagging BCE, contrastive audio-text alignment, SpecAugment regularization.
- **Required Data & Licensing:** LibriSpeech (`CC-BY-4.0`), Mozilla Common Voice (`CC0-1.0`), Free Spoken Digit Dataset (FSDD, existing Stage 8.1/8.2). Verify sample rate, duration, mono conversion via `inspect_audio_file()`.
- **Evaluation Methodology:** WER/CER for ASR, Top-1 accuracy & macro-F1 for classification, unseen-speaker split generalization, strict checkpoint reload parity.
- **Memory & Compute:**
  - `audio_300m`: `0.58 GiB` fp16 inference | `3.48 GiB` static bf16 AdamW.
  - `audio_understanding_1_5b`: `3.61 GiB` fp16 inference | `21.69 GiB` static bf16 AdamW.
- **Free-Tier Feasibility:** `Stage82AudioClassifier` and `tiny_debug` feasible on CPU/T4; `audio_300m` feasible with `bf16` + gradient checkpointing on T4/L4; `1.5B` requires multi-GPU or `>=40 GiB` VRAM.

---

## D. Brainstine Audio Generator (`audio_models.py`, `frontier_audio.py`)

- **Role:** Independent text-conditioned speech/SFX/music spectrogram or audio-token synthesis.
- **Existing Code:**
  - `BrainstineAudioGenerator` (`audio_1b`): **`908,683,856` params** (`tiny_debug`: `107,232`) + `vocode_mel_to_waveform` / `export_waveform_wav`.
  - `FrontierAudioGenerator` (`audio_generator_3b`): **`3,362,506,880` params** (`tiny_debug`: `176,608`).
- **Representation / Tokenization:** `48 kHz` audio → `128`-bin log-Mel spectrogram (normalized `-16.0 LUFS`, silence trim `-45 dB`) or future residual vector-quantized audio codec tokens + RoPE Transformer conditioning.
- **Training Objectives:** Autoregressive / diffusion spectrogram prediction loss + multi-resolution STFT loss (for neural vocoder stage).
- **Required Data & Licensing:** Free Music Archive CC0/CC-BY subsets, Musopen Public Domain, LibriSpeech (`CC-BY-4.0`) for speech synthesis.
- **Evaluation Methodology:** Mel-cepstral distortion (MCD), multi-resolution STFT loss, speaker/duration control error, MOS listening rubric (human evaluation).
- **Memory & Compute:**
  - `audio_1b`: `1.69 GiB` fp16 inference | `10.16 GiB` static bf16 AdamW.
  - `audio_generator_3b`: `6.26 GiB` fp16 inference | `37.58 GiB` static bf16 AdamW.
- **Free-Tier Feasibility:** Only `tiny_debug` / small mel generators (`<100M` params) feasible on Colab T4. `1B` and `3B` require `L4`/`A100` or multi-GPU.

---

## E. Brainstine Video Understanding (`video_understanding.py`, `frontier_video.py`)

- **Role:** Temporal scene comprehension, motion/scene-change detection, audio-visual alignment, and video captioning/QA.
- **Existing Code:**
  - `BrainstineVideoUnderstanding` (`video_full`): **`941,966,656` combined params** (`633,304,320` shared ViT + `308,662,336` temporal/fusion; `tiny_debug`: `270,336`).
  - `FrontierVideoUnderstanding` (`video_understanding_3b`, temporal + AV fusion **excluding** shared Vision 2B & Audio 1.5B): **`3,027,464,193` params** (`tiny_debug`: `172,545`).
- **Representation / Tokenization:** Sampled keyframes (`2 fps`, `10 s` clips = `20` frames at `336×336`) encoded by shared Vision Encoder + synchronized `16 kHz` audio stream via `AudioFingerprintIndex` + `detect_scenes_and_motion()`.
- **Training Objectives:** Video-text contrastive loss, masked temporal modeling, audio-visual sync contrastive loss, captioning cross-entropy.
- **Required Data & Licensing:** Wikimedia Commons Video (`CC0/CC-BY/CC-BY-SA`). Container/magic-byte checked by `inspect_video_file()`. Keyframe-hash deduplication.
- **Evaluation Methodology:** Video-text Recall@1/@5, temporal action/event accuracy, scene-boundary F1, AV sync accuracy.
- **Memory & Compute:**
  - `video_full` combined: `1.76 GiB` fp16 inference | `10.53 GiB` static bf16 AdamW.
  - `video_understanding_3b` temporal-only: `5.64 GiB` fp16 inference | `33.84 GiB` static bf16 AdamW (plus Vision/Audio encoders).
- **Free-Tier Feasibility:** Frozen-frame feature extraction + small temporal head (`<50M` params) feasible on Colab T4. Full joint end-to-end training requires multi-GPU.

---

## F. Brainstine Video Generator (`video_dit.py`, `frontier_video.py`)

- **Role:** Independent text-conditioned spatio-temporal latent video diffusion synthesis.
- **Existing Code:**
  - `BrainstineVideoDiT` (`vdit_2b`): **`2,693,818,432` params** (`tiny_debug`: `159,440`) + `verify_non_static_video()`.
  - `FrontierVideoDiT` (`video_dit_10b`): **`10,212,814,912` params** (`tiny_debug`: `215,824`).
- **Representation / Tokenization:** 3D latent VAE cubes (`8×8×4` spatial-temporal downsampling, target `24 fps`, `10 s`) → factorized/joint spatio-temporal DiT blocks with text conditioning.
- **Training Objectives:** Spatio-temporal flow-matching / diffusion MSE loss with CFG dropout + motion-score filtering (`motion_score_min=0.1` to prevent static-frame collapse).
- **Required Data & Licensing:** Wikimedia Commons Video (`CC0-1.0` / `CC-BY-4.0`) with verified captions and motion filtering.
- **Evaluation Methodology:** Non-static frame-delta check (`verify_non_static_video`), temporal consistency score, FVD (once corpus scale supports it), text-video alignment score.
- **Memory & Compute:**
  - `vdit_2b`: `5.02 GiB` fp16 inference | `30.11 GiB` static bf16 AdamW.
  - `video_dit_10b`: `19.02 GiB` fp16 inference | `114.14 GiB` static bf16 AdamW.
- **Free-Tier Feasibility:** **Only** `tiny_debug` shape/gradient smoke tests are feasible on free hardware. Real video generation training is **infeasible** without multi-GPU clusters.

---

## G. Brainstine Multimodal Core & Future Integration Layer (`multimodal_core.py`, `frontier_multimodal_core.py`)

- **Role:** Unified routing, modality-projection bridge, and cross-modal fusion connecting `BrainstineLM` with independent modality encoders/decoders **without** collapsing separate modality training pipelines.
- **Existing Code:**
  - `BrainstineMultimodalCore` (model registry + `detect_modalities()` routing).
  - `BrainstineFrontierMultimodalBridge` & `BrainstineFrontierMultimodalCore` (`_FusionBlock` cross-modal adapters).
- **Design Principles for the Integration Layer:**
  1. **Modality Isolation:** Each encoder/decoder (A–F) owns its own preprocessing, dataset manifest, loss objective, checkpoint schema, and independent training schedule.
  2. **Typed Projection Adapters:** Lightweight linear/MLP/Perceiver resampler bridges map Vision (`d_v`), Audio (`d_a`), and Video (`d_vid`) embeddings into `BrainstineLM`'s `d_model` space (`256` for `colab_starter`, scaling to `frontier_lm`) as soft prefix tokens delimited by modality markers.
  3. **Task Router Contract:** Pure text requests route directly to `BrainstineLM`. Understanding requests (`image+text`, `audio+text`, `video+text`) invoke frozen/adapter-tuned encoders → projection bridge → `BrainstineLM`. Generation requests invoke `BrainstineLM` for prompt expansion/planning → standalone DiT/Audio generator decoder.
  4. **Failure Isolation & Graceful Degradation:** If a modality checkpoint is untrained or absent (true for all 6 media modalities today), the core reports `NOT_TRAINED` honestly instead of emitting fabricated media or falling back to external APIs.
  5. **Independent Accounting:** Never merge image/audio/video sample counts into text-token pretraining counts (`counted_as_text_tokens: false`).
