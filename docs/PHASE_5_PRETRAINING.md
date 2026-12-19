# Brainstine Model Lab — Phase 5: Base Model Pretraining

Phase 5 implements Brainstine's complete, reproducible base-model pretraining workflow (`brainstine/pretraining.py`, token-budget & health extensions in `brainstine/config.py`, `brainstine/checkpoint.py`, `brainstine/engine.py`, `brainstine/train_cli.py`, and the 11-section Colab workflow in `notebooks/brainstine_colab.ipynb`).

> **Strict independence & honest status notice:** Phase 5 is **infrastructure-verified**, with Stage C scaled pretraining **still outstanding**. All runs initialize `BrainstineLM` weights randomly from scratch with zero pretrained weights, zero external LLMs, zero paid APIs, and zero instruction-tuning data. Stage C longer pretraining did **not** execute in this CPU-only container because no CUDA GPU and no multi-million-token corpus are attached.

---

## 1. Pretraining Architecture

Brainstine preserves the verified Phase 2–4 decoder-only Transformer (`AUTHORITATIVE_ARCHITECTURE_SPEC`, validated via `validate_architecture_consistency`) without silent architectural swaps:

- **Normalization:** Pre-Norm `LayerNorm` (`eps=1e-5`)
- **Positional representation:** Learned absolute embeddings (or sinusoidal)
- **Attention:** Multi-Head Causal Self-Attention (`CausalSelfAttention`) with lower-triangular causal masking and `build_document_ids` EOS boundary isolation (`isolate_documents=True`)
- **Feed-forward network:** Two-layer `GELU` MLP (`d_ff = 4 × d_model`)
- **Embeddings & head:** Weight-tied `lm_head.weight = token_emb.weight`
- **Tokenizer:** Pure-Python BPE with lossless UTF-8 byte fallback (`format_version=3`, `PAD=0, UNK=1, BOS=2, EOS=3, [SYSTEM]=4, [USER]=5, [ASSISTANT]=6, [END_TURN]=7`, 256 byte tokens `8..263`, `MIN_BYTE_FALLBACK_VOCAB_SIZE=264`)
- **Presets:**
  - `tiny_debug` (`101,888` params at `vocab_size=512`, `ctx=32, d=64, L=2, H=4`) — fast CPU smoke configuration
  - `colab_starter` (`5,853,184` params at `vocab_size=4096`, `ctx=256, d=256, L=6, H=8`) — verified on CPU micro-check and target initial Colab T4 GPU configuration
  - `colab_medium` (`17,538,816` params at `vocab_size=8192`, `ctx=512, d=384, L=8, H=6`) — extended GPU configuration

---

## 2. Dataset Requirements & Integrity Audit

Before any pretraining step executes, `verify_pretraining_dataset()` (`brainstine-train pretrain-audit`) verifies:

1. **Manifests:** `manifest.json`, `manifest_train.json`, and `manifest_val.json` exist, parse cleanly, and match `format_version=1`.
2. **Shards & Checksums:** Every `.bin` shard passes `BSTNSHD1` header validation, exact byte-length matching, non-empty token counts (`>= 2`), SHA-256 verification, and `[0, vocab_size)` bounds checks.
3. **Tokenizer & Model Compatibility:** Manifest `vocab_size`, special IDs (`pad_token_id`, `bos_token_id`, `eos_token_id`), and `byte_fallback` match the loaded `BrainstineTokenizer` and `BrainstineConfig`.
4. **Train/Validation Separation:** `check_split_leakage()` checks exact normalized document hashes across `splits/train_docs.jsonl` and `splits/val_docs.jsonl` and samples 16-token n-grams across shards.
5. **Document-Boundary Isolation:** Scans `train` and `val` shards for `eos_token_id` markers so `isolate_documents=True` prevents cross-document attention leakage.
6. **Documented Usage Permissions:** Verifies allowlisted licenses (`ALLOWED_LICENSES`), attribution, and usage restrictions in the registry, manifest `source_details`, and split records. Undocumented or restricted datasets raise `LicensingError`.

---

## 3. Training Configuration & Controlled Stages

### Configurable Controls (`TrainingConfig` & `PretrainingStageSpec`)
- **Step and token budgets:** `max_steps` (optimizer steps) and optional `max_tokens` (`TrainingConfig.max_tokens`, hard cap on processed non-pad supervised tokens) stop training cleanly without overshooting across `grad_accum_steps` by trimming the final micro-batch to exact remaining tokens.
- **Stage C budget reconciliation:** `default_stage_c_scale()` uses `batch_size=8, seq_len=256, grad_accum_steps=4` (`8,192` tokens per optimizer step), so `max_steps=2,442` reconciles directly with `max_tokens=20,000,000` processed tokens (`2,441 × 8,192 = 19,996,672`, finishing at exact `20,000,000` on step `2,442`), distinct from `min_corpus_tokens_required=100,000` unique dataset tokens.
- **Batch & accumulation:** `batch_size`, `seq_len`, and `grad_accum_steps` with token-weighted micro-batch gradient normalization.
- **Optimizer & schedule:** `AdamW` (weight decay excluded from 1D biases/LayerNorms), linear `warmup_steps` + `cosine` (or `constant`) decay to `min_learning_rate`, plus `max_grad_norm` gradient clipping.
- **Hardware & AMP fallback:** `device="auto"` and `mixed_precision="auto"` resolve `bf16` (no scaler) or `fp16` (`GradScaler`) on CUDA, and fall back safely to `fp32` on CPU with explicit `fallback_reason`.
- **Health monitoring (`analyze_training_health`):** Checks for `NaN`/`Inf` loss or gradients (`TrainingInstabilityError`), finite loss spikes, consecutive validation-loss rises (overfitting), and train/val leakage.

### Three-Stage Pretraining Protocol
- **Stage A (`stage_a_smoke`):** Minimal smoke test verifying data loading, loss decrease, evaluation, and checkpoint writing.
- **Stage B (`stage_b_pilot`):** Controlled pilot run on the verified real corpus with mid-run interruption recovery check (`stop_after_step` → `resume_from="latest"`).
- **Stage C (`stage_c_scale`):** Longer pretraining run strictly **gated** by `evaluate_stage_c_readiness()`: requires `pilot_report.health_report["stable"] == True`, sufficient unique corpus token volume (`train_tokens >= min_corpus_tokens_required`), and CUDA GPU availability when `require_cuda=True`.

---

## 4. Launching Training in Colab & CLI

### Google Colab (`notebooks/brainstine_colab.ipynb`)
Run sections 1–11 (Part I) in order:
1. **Connect Google Drive** (`USE_GOOGLE_DRIVE=True` mounts `/content/drive`; falls back to local workspace outside Colab).
2. **Detect available hardware** (`torch.cuda.is_available()`, GPU name/VRAM, CPU fallback check).
3. **Install project dependencies** (`INSTALL_DEPENDENCIES=True` on fresh runtimes).
4. **Load and validate the prepared dataset** (`verify_pretraining_dataset` — uses `data/pretraining/brainstine_general_cc0.jsonl` at `vocab_size=4096` when present).
5. **Configure the Brainstine model** (`colab_starter` `5.85M` for `vocab_size >= 4096` or CUDA GPU, `tiny_debug` fallback).
6. **Initialize training** (device info, AMP resolution, stage budgets).
7. **Run the controlled pretraining stages** (Stage A + Stage B part 1).
8. **Evaluate progress** (validation loss, perplexity, accuracy, health diagnostics).
9. **Save checkpoints to Google Drive** (`verify_checkpoint_integrity`).
10. **Resume from a saved checkpoint** (`resume_from="latest"`, plus Stage C readiness gate check).
11. **Export a final training report** (`pretraining_report.json` and `pretraining_report.md`).

### CLI Usage
```bash
brainstine-train pretrain-audit --dataset-dir <SHARDS_DIR> --registry <REGISTRY_JSON>
brainstine-train pretrain-stages --dataset-dir <SHARDS_DIR> --tokenizer <TOKENIZER_JSON> --registry <REGISTRY_JSON> --work-dir <OUT_DIR>
```

---

## 5. Resuming Training & Interpreting Metrics

- **Checkpoints (`CHECKPOINT_FORMAT_VERSION = 2`):** Saved atomically (`.tmp` → `replace`) under `weights_only=True`-compatible PyTorch bundles + `<stem>.config.json` sidecar. Stores `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict` (when enabled), `rng_state` (CPU/Python/CUDA), `model_config`, `training_config`, `tokenizer_metadata` (including `format_version=3`, `special_tokens`, conversation IDs `4..7`, and `vocab_sha256`), `dataset_metadata` (including `manifest_sha256`, `train_manifest_sha256`, `val_manifest_sha256`, and `shard_sha256s`), `step`, `micro_step`, `epoch`, `total_tokens_seen`, and `checkpoint_history`.
- **Tokenizer v3 Migration Note:** Checkpoints built with legacy `v1`/`v2` tokenizers (where `[SYSTEM]`/`[USER]`/`[ASSISTANT]`/`[END_TURN]` were unreserved multi-token text and byte fallback began at ID `4`) are **explicitly incompatible** with `v3` (`CheckpointCompatibilityError`). Re-shard datasets with a `v3` tokenizer and start pretraining cleanly from scratch rather than resuming old `v1`/`v2` checkpoints under a `v3` tokenizer.
- **Resuming:** Pass `--resume-from latest` (or an explicit `.pt` path). `EpochBatchCursor` jumps deterministically to the exact next `micro_step` batch, restoring LR schedule progress and token totals without restarting from step 0.
- **Interpreting metrics:** Decreasing loss confirms gradient updates fit frequent tokens and subwords cleanly on starter corpora, **not** full Stage C world knowledge or reasoning.

---

## 6. Actual Verified Execution Results (CPU Environment)

### 6A. Expanded `CC0-1.0` Starter Corpus + `colab_starter` (`5.85M` params) CPU Verification
Executed via `notebooks/brainstine_colab.ipynb` Part I on `data/pretraining/brainstine_general_cc0.jsonl`:
- **Corpus:** `132` clean `CC0-1.0` educational documents (`47,283` chars, `0` dropped, `0` duplicates, `0.000164` 4-gram repetition).
- **Tokenizer & shards (`vocab_size=4096`, `byte_fallback=True`):** `train = 112 docs / 13,293 tokens` (`112` EOS boundaries), `val = 20 docs / 2,484 tokens` (`20` EOS boundaries), `total = 15,777 tokens`, `0` leakage.
- **Model (`colab_starter`, `5,853,184` params, `seq_len=64`):**
  - `stage_b_pilot` (`0 → 6` steps via mid-run pause at step `3` → resume to step `6`, `1,536` tokens seen): `val_loss` improved `8.3187 → 5.3687` (`val_perplexity = 214.59`, `val_accuracy = 39.75%`, `stable = True`), producing verified base checkpoint `brainstine_step_000006.pt` (`101` tensors, `vocab_size = 4096`) consumed directly by Phase 6 SFT.
  - `stage_c_scale`: **blocked by Stage C gate** (`CUDA unavailable`; `13,293` train tokens `< 100,000` minimum).

### 6B. Original `tiny_debug` (`101,888` params) Pilot Run (`data/pilot/brainstine_edu_pilot_cc0.jsonl`)
- `37` train / `9` val docs (`5,219` / `1,216` tokens, `vocab_size = 512`).

| Stage | Steps | Tokens Seen | Throughput (`fp32`) | Initial Val Loss / PPL | Final Val Loss / PPL / Acc | Stable |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| `stage_a_smoke` | `0 → 2` | `96` | `57.98 tok/s` | `6.2624` / `524.47` (`0.51%`) | `6.0204` / `411.74` (`21.17%`) | `True` |
| `stage_b_pilot` (Part 1, paused) | `0 → 8` | `768` | `2,568.61 tok/s` | `6.2624` / `524.47` (`0.51%`) | `5.2940` / `199.15` (`21.68%`) | `True` |
| `stage_b_pilot` (Part 2, resumed) | `8 → 16` | `1,536` | `2,223.44 tok/s` | `5.2940` / `199.15` (`21.68%`) | `5.0539` / `156.64` (`21.68%`) | `True` |
| `stage_c_scale` | `blocked` | `—` | `—` | `—` | **Blocked by Stage C gate** | `—` |

---

## 7. Known Limitations & Outstanding Stage C Work

1. **Scaled GPU pretraining still outstanding:** CUDA AMP (`bf16`/`fp16` `GradScaler`) and multi-hour GPU training runs require an external CUDA runtime (e.g., Google Colab T4).
2. **Corpus volume still starter-scale:** Current `data/pretraining/brainstine_general_cc0.jsonl` holds `224` documents (`59,128` chars, `19,885` tokens under `v3` `vocab_size=4096`), verifying `colab_starter` end-to-end mechanics cleanly, while serious general-purpose pretraining for a `5.85M` model still requires ingesting curated public-domain/permissive corpora totaling **millions to tens of millions of tokens** via `brainstine-data` before unlocking `stage_c_scale`.
3. **Pure-Python BPE & deduplicator:** `BrainstineTokenizer.train()` uses an incremental `pair_to_words` + lazy max-heap (`~0.32s` vs `~26.6s` prior full rescan on `brainstine_general_cc0.jsonl` at `vocab_size=4096`); multi-GB corpora can scale further with a native BPE trainer preserving the `v3` tokenizer JSON format.
4. **Google Drive & GitHub remotes external to shell:** Drive mounting (`/content/drive`) runs inside Colab, and this container has no initialized `.git` repository or remote.

