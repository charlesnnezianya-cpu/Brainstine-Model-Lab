# Brainstine AI — Training Track 01 & Continuous Corpus Expansion

## Overview

Brainstine AI operates two decoupled, parallel workstreams toward the authoritative long-term target of **10,000,000,000 verified unique training tokens** (defined once in `brainstine/corpus_engineering.py::AUTHORITATIVE_CORPUS_TARGET_TOKENS`; **not yet reached**):

1. **Track 01 (Model Pretraining)** — Trains `BrainstineConfig.colab_starter(vocab_size=4096)` (5,853,184 unique trainable parameters, tied embeddings) from fresh random initialization on an **immutable** verified snapshot (`data/corpus_phase14/shards`: `304,032` train / `32,775` val / `0` test tokens).
2. **Phase 16 (Continuous Corpus Expansion)** — Acquires, cleans, deduplicates, splits, and shards new legally reusable text into **separate versioned snapshots** (e.g. `corpus_phase16_v1/shards`) without touching `data/corpus_phase14/shards`.

## Authoritative Entry Points (No Duplicate Training Infrastructure)

- `scripts/run_track01_pretraining.py` — Track 01 wrapper providing provenance, immutable snapshot verification, resume compatibility enforcement, and step-0 vs post-run evaluation.
- `brainstine.pretraining.verify_pretraining_dataset` — Dataset, permission, leakage, EOS boundary, and SHA-256 verification.
- `brainstine.engine.run_training_pipeline` — Training loop, causal LM shifting, document-isolated attention, AdamW + cosine warmup schedule, AMP/CPU fallback, validation (no grad), NaN/Inf detection, atomic v2 checkpointing.
- `brainstine.checkpoint.{verify_checkpoint_integrity, load_model_from_checkpoint}` — Checkpoint verification and safe `weights_only=True` loading.
- `brainstine.generation.generate_text` — Post-run sample evaluation.

## Hardware Guidance

- **Local 8 GB RAM laptop**: Do **not** run heavy pretraining locally. Use local CPU only for tests, dataset verification, or short bounded debugging runs (`--profile cpu_controlled`).
- **Google Colab GPU runtime**: Open `notebooks/brainstine_track01_pretraining_colab.ipynb`, optionally mount Google Drive, run preflight, and launch `--profile colab_gpu --require-cuda`.

## Profiles

| Profile | Batch | Seq Len | Grad Accum | Tok/Step | Max Steps | Total Tokens | Approx Epochs (304K) | Purpose |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `colab_gpu` | 8 | 256 | 4 | 8,192 | 160 | 1,310,720 | 4.31 | Primary Colab GPU initial run (early-overfit guarded) |
| `cpu_controlled` | 4 | 128 | 2 | 1,024 | 32 | 32,768 | 0.11 | Bounded CPU-only end-to-end baseline & verification |

Both profiles enforce:
- `isolate_documents = True` (mandatory; prevents cross-document attention leakage across `<EOS>`)
- `seed = 42`
- `learning_rate = 3e-4`, `min_learning_rate = 3e-5`, `lr_schedule = "cosine"`, `weight_decay = 0.1`, `betas = (0.9, 0.95)`, `max_grad_norm = 1.0`

## Immutable Snapshot Versioning Protocol

Never overwrite or append to an existing snapshot directory referenced by an active run:

1. Keep `data/corpus_phase14/shards` (`snapshot_id=corpus_phase14_v1`) read-only for Track 01.
2. Acquire and shard Phase 16 data into a new directory (e.g. `data/snapshots/corpus_phase16_v1/shards`).
3. Every Track 01 `run_manifest.json` pins:
   - `snapshot_id`
   - `manifest_sha256` + `shard_sha256s`
   - `tokenizer_vocab_sha256`
   - `model_config`
   - `compatibility_fingerprint`
4. Passing `--resume` to `scripts/run_track01_pretraining.py` aborts immediately if any pinned field changed.

## Protected Artifacts

The runner refuses to write inside or resume Track 01 from:
- `data/corpus_phase10` .. `data/corpus_phase14`
- `data/corpus_phase11/pilot_test_ckpt` (`brainstine_step_000005.pt`)
- `data/corpus_phase13/progress_pilot_ckpt` (`brainstine_step_000010.pt`)

## Commands

```bash
# Preflight only (Colab GPU preset)
PYTHONPATH=. python scripts/run_track01_pretraining.py \
  --profile colab_gpu --output-dir artifacts/runs/track01_p14_colab_gpu_v1 --verify-only

# Launch on Google Colab GPU
PYTHONPATH=. python scripts/run_track01_pretraining.py \
  --profile colab_gpu --output-dir /content/drive/MyDrive/brainstine_model_lab/runs/track01_p14_colab_gpu_v1 \
  --require-cuda

# Resume after disconnect
PYTHONPATH=. python scripts/run_track01_pretraining.py \
  --profile colab_gpu --output-dir /content/drive/MyDrive/brainstine_model_lab/runs/track01_p14_colab_gpu_v1 \
  --resume latest --require-cuda
```

## Interpreting Results Honestly

- A clean run with decreasing loss, valid v2 checkpoints, and working resume proves **training execution correctness** and **initial parameter learning**.
- It does **not** prove broad factual knowledge, strong reasoning, or general-purpose assistant capability. At ~304K training tokens and 5.85M parameters, generated samples are expected to show improved surface statistics relative to step-0 random init while remaining limited and prone to repetition.
