# Brainstine Model Lab — Phase 4: Training Infrastructure, Verification & Licensed Pilot

Phase 4 audits and reconciles Phases 1–3, builds the reproducible training/evaluation/recovery engine (`brainstine/engine.py`, `brainstine/train_cli.py`), hardens mixed-precision and checkpoint recovery, and verifies the entire pipeline on a small licensed `CC0-1.0` pilot corpus.

> **Integrity statement:** Brainstine remains a 100% independent decoder-only Transformer with randomly initialized weights. No pretrained weights, external LLMs, copyrighted datasets, or paid APIs are used. **No large-scale pretraining has been executed**, and the pilot model is **not** intelligent.

---

## 1. Selected Pretraining Architecture (Phase 1 Reconciliation)

The Phase 1 research plan discussed `RMSNorm + RoPE + GQA + SwiGLU` with `vocab_size = 16,384`. The implemented, tested Phase 2–4 codebase uses:

| Component | Phase 1 Proposal | Implemented & Selected Architecture (Initial Pretraining) |
| :--- | :--- | :--- |
| Normalization | RMSNorm | **Pre-Norm `LayerNorm`** (`eps=1e-5`) |
| Position encoding | RoPE | **Learned absolute positional embeddings** (`sinusoidal` also supported) |
| Attention | Grouped-Query Attention (GQA) | **Multi-Head Causal Self-Attention (MHA)** with optional document-boundary isolation |
| Feed-forward | SwiGLU | **Two-layer GELU MLP** (`d_ff = 4 × d_model`) |
| Output head | Untied/tied | **Weight-tied** `lm_head.weight = token_emb.weight` (configurable) |
| Default vocab size | `16,384` | **`4,096`** (`colab_starter`) with lossless UTF-8 **byte-fallback v2** (`min = 260`) |

### Why We Keep the Implemented Baseline for Initial Pretraining
1. **Verified correctness:** All 70 automated tests verify causal masking, document-boundary isolation, gradient flow, loss alignment, weight tying, and exact resume equivalence.
2. **Avoids incompatible mixing:** Combining RoPE/GQA/SwiGLU/RMSNorm partially would break checkpoints and add unverified complexity before real GPU throughput data exists.
3. **Fits free cloud GPUs:** Exact analytical & PyTorch-verified preset counts:

| Preset | Parameters | Config | Est. FP32 (B=8, full ctx) | Est. FP16 (B=8, full ctx) |
| :--- | ---: | :--- | ---: | ---: |
| `tiny_debug` | `85,504` | `ctx=32, d=64, L=2, H=4, V=256` | `3.3 MiB` | `2.4 MiB` |
| `colab_starter` | `5,853,184` | `ctx=256, d=256, L=6, H=8, V=4096` | `481.3 MiB` | `375.0 MiB` |
| `colab_medium` | `17,538,816` | `ctx=512, d=384, L=8, H=6, V=8192` | `1,835.6 MiB` | `1,432.7 MiB` |

`RMSNorm / RoPE / GQA / SwiGLU` and larger vocabularies (`8,192–16,384`) remain clean future Phase 5+ upgrade options once `colab_starter` baseline throughput and loss curves are measured on a real GPU.

---

## 2. Phase 1–3 Defects Found & Fixed in Phase 4

1. **Document-boundary isolation dropped during validation (`brainstine/training.py`):** `train_accumulation_step` supported `isolate_documents=True`, while `evaluate_step`, `evaluate_batches`, and `run_training_loop`'s internal evaluation call did not. Fixed across all four APIs (and exposed on `train_step`).
2. **Evaluation lacked token prediction accuracy & throughput (`brainstine/training.py`):** Added `correct_tokens`, `accuracy`, `eval_time_sec`, and `tokens_per_sec` to `EvalMetrics`, plus `step_time_sec`, `tokens_per_sec`, `precision`, and `peak_memory_mib` to `TrainingStepMetrics`.
3. **Mixed-precision & `GradScaler` persistence gaps (`brainstine/training.py`, `brainstine/checkpoint.py`):** Added `resolve_amp_settings` (CUDA `bf16` without scaler / `fp16` with `GradScaler` / graceful CPU `fp32` fallback with `fallback_reason`), `get_memory_stats`, and `scaler_state_dict` save/restore in v2 checkpoints.
4. **Missing tokenizer/dataset metadata & integrity validation (`brainstine/checkpoint.py`):** Added `build_tokenizer_metadata`, optional `expected_tokenizer_metadata` compatibility checking, `dataset_metadata`, and `verify_checkpoint_integrity` (validating `weights_only=True` loadability + finite tensors with zero `NaN`/`Inf`).
5. **Missing reproducible resume cursor & mid-run pause (`brainstine/engine.py`):** Added `EpochBatchCursor` (deterministic epoch-seeded shuffling indexed directly by `micro_step`) and `stop_after_step` so interrupted or multi-session Colab runs preserve the exact `max_steps` cosine LR schedule.
6. **Package metadata & CLI consistency (`pyproject.toml`, `brainstine/__init__.py`):** Bumped version consistently to **`0.4.0`**, exported all **96** public APIs in `__all__`, and registered both `brainstine-data` and `brainstine-train` console entry points.

---

## 3. Training Configuration & Engine

- **`TrainingConfig`** (`brainstine/config.py`) configures `batch_size`, `seq_len`, `learning_rate`, `min_learning_rate`, `warmup_steps`, `lr_schedule`, `grad_accum_steps`, `weight_decay`, `betas`, `adam_eps`, `max_grad_norm`, `max_steps`, `eval_interval`, `checkpoint_interval`, `log_interval`, `seed`, `dataset_dir`, `train_manifest`, `val_manifest`, `tokenizer_path`, `checkpoint_dir`, `device`, `mixed_precision`, and `isolate_documents`, with full JSON `save()`/`load()`/`from_dict()` support.
- **`run_training_pipeline()`** (`brainstine/engine.py`):
  1. Validates manifest files, shard headers, SHA-256 checksums, and token ID bounds.
  2. Checks train/val leakage (`check_split_leakage`: exact document hash + token n-gram overlap).
  3. Verifies `model ↔ tokenizer ↔ dataset` vocabulary and special-token alignment.
  4. Streams micro-batches from memory-mapped binary shards via `EpochBatchCursor`.
  5. Resolves device & AMP precision safely (`auto`, `bf16`, `fp16`, `none` → safe `fp32` fallback on CPU).
  6. Runs token-weighted gradient accumulation, gradient clipping, AdamW update, cosine warmup schedule, JSONL metric logging (`train_metrics.jsonl`), periodic `eval()` evaluation, and atomic v2 checkpoint saving.
  7. Writes `run_summary.json` atomically at completion.
- **CLI (`brainstine-train`)**: `train`, `check-device`, `check-leakage`, `verify-checkpoint`.

---

## 4. Checkpoint & Recovery Format

Checkpoints (`CHECKPOINT_FORMAT_VERSION = 2`, backward compatible with v1) are written atomically (`.tmp` → `replace`) and loaded strictly with `weights_only=True`:
- `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`
- `step`, `micro_step`, `epoch`, `parameter_count`
- `rng_state` (PyTorch CPU, Python `random`, CUDA when available)
- `model_config`, `training_config`, `tokenizer_metadata`, `dataset_metadata`, `metrics`, `extra_metadata`
- Readable `<stem>.config.json` sidecar file
- `verify_checkpoint_integrity()` rejects corrupt files, incompatible schemas, and non-finite weights.

---

## 5. Evaluation & Leakage Detection

- **Training metrics:** `loss`, `perplexity`, `grad_norm`, `learning_rate`, `num_tokens`, `num_non_pad_tokens`, `step_time_sec`, `tokens_per_sec`, `precision`, `peak_memory_mib` (CUDA only; `None` on CPU).
- **Validation metrics:** `val_loss`, `val_perplexity`, `val_accuracy` (exact next-token match rate over non-padding tokens), `val_correct_tokens`, `val_num_non_pad_tokens`, `eval_time_sec`, `eval_tokens_per_sec`.
- **Leakage detection (`check_split_leakage`):** Fails on exact normalized document hash overlap between `splits/train_docs.jsonl` and `splits/val_docs.jsonl`, and reports sampled token n-gram overlap directly across binary shards.

---

## 6. Verified CC0-1.0 Pilot Results (CPU)

Source: `data/pilot/brainstine_edu_pilot_cc0.jsonl` (48 original `CC0-1.0` educational records, including 1 blank record, 1 exact duplicate, 2 HTML-wrapped math/NN records, Python indentation, and multilingual UTF-8).

Executed via all **13 code cells** of `notebooks/brainstine_colab.ipynb` on **CPU** (`Python 3.11.2`, `PyTorch 2.16.0+cpu`, `CUDA available: False`):
- **Ingested / Cleaned / Deduplicated:** `48` raw → `47` imported (`1` empty dropped) → `46` unique (`1` exact dup dropped).
- **Tokenizer:** `vocab_size = 512`, `byte_fallback = True` (v2).
- **Shards:** `train: 21 shards / 5,219 tokens (37 docs)`, `val: 5 shards / 1,216 tokens (9 docs)`, **`valid: True`**.
- **Leakage report:** `doc_overlap_count = 0`, `token_ngram_overlap_count (16-gram) = 0`, `leakage_detected = False`.
- **Model & Device:** `tiny_debug` (`101,888` params at `vocab=512`), `device = cpu`, `requested_mode = auto` → resolved **`fp32`** fallback.
- **Stage 1 (steps 1–3 of 6-step cosine schedule, `isolate_documents=True`, `grad_accum_steps=2`):**
  - Initial val (step 0): `loss = 6.2624`, `ppl = 524.47`, `acc = 0.51%`
  - Step 3 val: `loss = 5.7880`, `ppl = 326.35`, `acc = 21.68%`
  - Checkpoint integrity: `valid = True`, `format_version = 2`, `tensor_count = 37`, optimizer/scheduler/tokenizer/dataset metadata present.
- **Stage 2 (resumed from step 3 → step 6):**
  - Final val (step 6): `loss = 5.6705`, `ppl = 290.17`, `acc = 21.68%` (`576` non-pad tokens seen, mean throughput `1,237.28 tok/s` across both short stages including eval/checkpoint I/O).
- **Resumed vs. uninterrupted equivalence:** Verified in `test_resumed_pipeline_matches_uninterrupted_run` (`torch.allclose(..., atol=1e-5)` passed across all model parameters).

*(Note: A 21.68% token accuracy on a tiny 101K-param model over a 46-document corpus reflects high-frequency structural tokens like spaces/BOS/EOS and basic next-token statistics—it does **not** indicate language understanding.)*

---

## 7. Google Colab Workflow

Open `notebooks/brainstine_colab.ipynb` in Google Colab and run sections 1–13 in order:
1. Environment setup → 2. Repository setup → 3. Google Drive connection (`USE_GOOGLE_DRIVE=True` in Colab; auto-skips locally) → 4. Dataset config → 5. Validation & leakage check → 6. Model config (`tiny_debug` default; switch `MODEL_PRESET = "colab_starter"` on T4 GPU) → 7. Device/GPU/AMP detection → 8. Training init → 9. Stage 1 training (`stop_after_step=3`) → 10. Evaluation → 11. Checkpoint verification → 12. Checkpoint resumption (`resume_from="latest"`) → 13. Result inspection & sample generation.

---

## 8. Known Limitations & Phase 5 Readiness

- **No real GPU execution yet:** CUDA AMP (`bf16`/`fp16` `GradScaler`) and peak CUDA VRAM tracking are implemented and CPU-fallback verified, **but have not been executed on a real GPU**.
- **No Google Drive execution yet:** `drive.mount("/content/drive")` is wired in Colab section 3, **but has not been executed inside Google Colab**.
- **No large-scale corpus yet:** Only the small 46-document `CC0-1.0` pilot corpus has been run.
- **No `.git` repo in this container:** Remote GitHub `main` (`charlesnnezianya-cpu/Brainstine-Model-Lab`) must be synced from outside this shell via AI Studio's GitHub panel.
- **Pure-Python BPE / MinHash limits:** Suitable for KB–tens-of-MB corpora; multi-GB Phase 5 corpora should use compiled/native tokenization and deduplication backends.

### Readiness Decision for Phase 5
- **Software infrastructure (CPU):** **Ready.** Training engine, evaluation, leakage checks, atomic recovery, CLI, metadata, tests (`70/70`), and 13-section notebook are verified.
- **Live GPU pilot & Drive persistence:** **Pending one live Colab T4 session** executing `notebooks/brainstine_colab.ipynb` with `MODEL_PRESET="colab_starter"` before launching any multi-hour Phase 5 pretraining run.
