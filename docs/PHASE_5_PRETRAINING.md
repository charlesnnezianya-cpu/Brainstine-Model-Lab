# Brainstine Model Lab — Phase 5: Base Model Pretraining

Phase 5 implements Brainstine's complete, reproducible base-model pretraining workflow (`brainstine/pretraining.py`, token-budget & health extensions in `brainstine/config.py`, `brainstine/checkpoint.py`, `brainstine/engine.py`, `brainstine/train_cli.py`, and the 11-section Colab workflow in `notebooks/brainstine_colab.ipynb`).

> **Strict independence & honesty notice:** All runs initialize weights randomly from scratch (`BrainstineLM`). Zero pretrained weights, zero external LLMs, zero paid APIs, and zero instruction-tuning data (reserved for Phase 6) are used. Stage C longer pretraining did **not** execute in this CPU-only container because no CUDA GPU and no large-scale corpus are attached.

---

## 1. Pretraining Architecture

Brainstine preserves the verified Phase 2–4 decoder-only Transformer without silent architectural swaps:

- **Normalization:** Pre-Norm `LayerNorm` (`eps=1e-5`)
- **Positional representation:** Learned absolute embeddings (or sinusoidal)
- **Attention:** Multi-Head Causal Self-Attention (`CausalSelfAttention`) with lower-triangular causal masking and `build_document_ids` EOS boundary isolation (`isolate_documents=True`)
- **Feed-forward network:** Two-layer `GELU` MLP (`d_ff = 4 × d_model`)
- **Embeddings & head:** Weight-tied `lm_head.weight = token_emb.weight`
- **Tokenizer:** Pure-Python BPE with lossless UTF-8 byte fallback (`format_version=2`, `PAD=0, UNK=1, BOS=2, EOS=3`, 256 byte tokens `4..259`)
- **Presets:**
  - `tiny_debug` (`101,888` params at `vocab_size=512`, `ctx=32, d=64, L=2, H=4`) — used on CPU verification runs
  - `colab_starter` (`5,853,184` params at `vocab_size=4096`, `ctx=256, d=256, L=6, H=8`) — target initial Colab T4 GPU configuration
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
- **Step and token budgets:** `max_steps` and optional `max_tokens` (`TrainingConfig.max_tokens`) stop training cleanly once either budget is met.
- **Batch & accumulation:** `batch_size`, `seq_len`, and `grad_accum_steps` with token-weighted micro-batch gradient normalization.
- **Optimizer & schedule:** `AdamW` (weight decay excluded from 1D biases/LayerNorms), linear `warmup_steps` + `cosine` (or `constant`) decay to `min_learning_rate`, plus `max_grad_norm` gradient clipping.
- **Hardware & AMP fallback:** `device="auto"` and `mixed_precision="auto"` resolve `bf16` (no scaler) or `fp16` (`GradScaler`) on CUDA, and fall back safely to `fp32` on CPU with explicit `fallback_reason`.
- **Health monitoring (`analyze_training_health`):** Checks for `NaN`/`Inf` loss or gradients (`TrainingInstabilityError`), finite loss spikes, consecutive validation-loss rises (overfitting), and train/val leakage.

### Three-Stage Pretraining Protocol
- **Stage A (`stage_a_smoke`):** Minimal smoke test verifying data loading, loss decrease, evaluation, and checkpoint writing.
- **Stage B (`stage_b_pilot`):** Controlled pilot run on the verified real corpus with mid-run interruption recovery check (`stop_after_step` → `resume_from="latest"`).
- **Stage C (`stage_c_scale`):** Longer pretraining run strictly **gated** by `evaluate_stage_c_readiness()`: requires `pilot_report.health_report["stable"] == True`, sufficient corpus token volume (`train_tokens >= min_corpus_tokens_required`), and CUDA GPU availability when `require_cuda=True`.

---

## 4. Launching Training in Colab & CLI

### Google Colab (`notebooks/brainstine_colab.ipynb`)
Run sections 1–11 in order:
1. **Connect Google Drive** (`USE_GOOGLE_DRIVE=True` mounts `/content/drive`; falls back to local workspace outside Colab).
2. **Detect available hardware** (`torch.cuda.is_available()`, GPU name/VRAM, CPU fallback check).
3. **Install project dependencies** (`INSTALL_DEPENDENCIES=True` on fresh runtimes).
4. **Load and validate the prepared dataset** (`verify_pretraining_dataset`).
5. **Configure the Brainstine model** (`tiny_debug` on CPU, `colab_starter` on CUDA GPU).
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

- **Checkpoints (`CHECKPOINT_FORMAT_VERSION = 2`):** Saved atomically (`.tmp` → `replace`) under `weights_only=True`-compatible PyTorch bundles + `<stem>.config.json` sidecar. Stores `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict` (when enabled), `rng_state` (CPU/Python/CUDA), `model_config`, `training_config`, `tokenizer_metadata`, `dataset_metadata`, `step`, `micro_step`, `epoch`, `total_tokens_seen`, and `checkpoint_history`.
- **Resuming:** Pass `--resume-from latest` (or an explicit `.pt` path). `EpochBatchCursor` jumps deterministically to the exact next `micro_step` batch, restoring LR schedule progress and token totals without restarting from step 0.
- **Interpreting metrics:**
  - **Loss & Perplexity:** Decreasing `train_loss` and `val_loss` confirm gradient updates fit the token distribution of the split.
  - **Token Accuracy:** Fraction of exact next-token matches on non-padding tokens. On small pilot corpora, rising accuracy (~21%) primarily reflects structural/frequent token prediction (`BOS`/`EOS`/spaces/common subwords)—it does **not** demonstrate general world knowledge or reasoning.
  - **Stability & Overfitting:** Healthy runs show `non_finite_detected=False`, `leakage_detected=False`, and falling or flat `val_loss`. Rising `val_loss` across consecutive evaluations while `train_loss` drops flags overfitting.

---

## 6. Actual Verified Execution Results (CPU Environment)

Executed directly by running all 11 sections of `notebooks/brainstine_colab.ipynb` on the repository's real licensed corpus (`data/pilot/brainstine_edu_pilot_cc0.jsonl`):

- **Hardware used:** CPU only (`torch 2.16.0+cpu`, `CUDA available: False`, resolved precision `fp32` with `fallback_reason="Requested 'auto' mixed precision on cpu; falling back to fp32."`).
- **Dataset & token counts (verified via `verify_pretraining_dataset`):**
  - Source license: `CC0-1.0` (`brainstine_edu_pilot_cc0`, 48 raw JSONL rows → 46 unique clean documents after dropping 1 blank row and 1 exact duplicate).
  - Tokenizer: `vocab_size = 512`, `byte_fallback = True` (`v2`).
  - Splits & shards: `train = 37 docs / 21 shards / 5,219 tokens` (`37` EOS boundaries), `val = 9 docs / 5 shards / 1,216 tokens` (`9` EOS boundaries), `total = 6,435 tokens`, `13,598` bytes on disk.
  - Leakage check: `doc_overlap_count = 0`, `token_ngram_overlap_count (16-gram) = 0`, `leakage_detected = False`.
- **Model configuration:** `tiny_debug` (`101,888` parameters, `vocab=512`, randomly initialized).

| Stage | Steps | Tokens Seen | Throughput (`fp32`) | Initial Val Loss / PPL | Final Val Loss / PPL / Acc | Stable |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| `stage_a_smoke` | `0 → 2` | `96` | `57.98 tok/s` | `6.2624` / `524.47` (`0.51%`) | `6.0204` / `411.74` (`21.17%`) | `True` |
| `stage_b_pilot` (Part 1, paused) | `0 → 8` | `768` | `2,568.61 tok/s` | `6.2624` / `524.47` (`0.51%`) | `5.2940` / `199.15` (`21.68%`) | `True` |
| `stage_b_pilot` (Part 2, resumed) | `8 → 16` | `1,536` | `2,223.44 tok/s` | `5.2940` / `199.15` (`21.68%`) | `5.0539` / `156.64` (`21.68%`) | `True` |
| `stage_c_scale` | `blocked` | `—` | `—` | `—` | **Blocked by Stage C gate** | `—` |

- **Checkpoint & recovery verification:**
  - Mid-run checkpoint `brainstine_step_000008.pt` verified (`valid=True`, `format_version=2`, `step=8`, `micro_step=16`, `total_tokens_seen=768`, `tensor_count=37`, optimizer/scheduler/RNG/tokenizer/dataset state present).
  - Resumed checkpoint `brainstine_step_000016.pt` verified (`valid=True`, `step=16`, `micro_step=32`, `total_tokens_seen=1536`, `checkpoint_history` tracked at steps `8` and `16`).
- **Stage C readiness gate output (exact blockers):**
  1. `GPU compute unavailable: resolved device is 'cpu' (cuda_available=False).`
  2. `Corpus volume insufficient for longer pretraining: 5,219 train tokens is below configured Stage C minimum (100,000 tokens).`

---

## 7. Known Limitations

1. **No real GPU run executed in this environment:** CUDA AMP (`bf16`/`fp16` `GradScaler`) and peak CUDA VRAM tracking are implemented and covered by `test_cuda_gpu_mixed_precision_pretraining_step_and_memory`, which stays skipped until run on a CUDA GPU runtime (e.g., Google Colab T4).
2. **Small pilot corpus only:** `6,435` total tokens are sufficient to verify Stage A/B pretraining correctness and recovery, **not** to pretrain general language understanding (`colab_starter` `5.85M` params requires multi-million-token public-domain/permissive corpora for Stage C).
3. **Pure-Python BPE tokenizer & deduplicator:** Suitable for KB–tens-of-MB corpora; multi-GB Stage C datasets will benefit from a compiled tokenization backend.
4. **Google Drive & GitHub remotes external to shell:** Colab Drive mounting (`/content/drive`) and GitHub remote pushes run outside this container.
