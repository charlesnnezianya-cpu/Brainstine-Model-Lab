# Brainstine Model Lab — Phase 2.1 Hardening Report

Phase 2.1 hardens the existing independent Brainstine Transformer pipeline without replacing the architecture or adding external models/APIs.

> **Status:** This model is still **unpretrained** (initialized randomly; short demos run only a handful of sanity steps). Generating tokens confirms plumbing, not language understanding.

---

## 1. What Changed

1. **Lossless Byte-Level Fallback Tokenizer (`brainstine/tokenizer.py`, format v2)**
   - Keeps special tokens fixed at `<PAD>=0`, `<UNK>=1`, `<BOS>=2`, `<EOS>=3`.
   - Reserves 256 UTF-8 byte tokens (`<0x00>`..`<0xFF>`) at IDs `4..259` when `byte_fallback=True` (automatic default for `vocab_size >= 260`).
   - Encodes unseen characters (emoji, CJK, Arabic, Cyrillic, math symbols, rare punctuation) as their exact UTF-8 byte tokens instead of collapsing them to `<UNK>`.
   - Reconstructs consecutive byte-fallback runs seamlessly during `decode()`.
   - Keeps literal text like `"<0xC3>"` safe from collision because `<0xXX>` tokens are not split as special control tokens during `encode()`.
   - **Backward compatibility:** Existing `format_version=1` tokenizer JSON files still load cleanly with `byte_fallback=False`.

2. **Linear-Warmup + Cosine-Decay LR Scheduler (`brainstine/training.py`, `brainstine/config.py`)**
   - Added `CosineWarmupScheduler` and `create_scheduler(optimizer, config)`.
   - Supports configurable `warmup_steps`, `max_steps`, `min_learning_rate`, and `lr_schedule` (`"cosine"` or `"constant"`).
   - Boundary guarantees: linear warmup reaches `max_lr` at the end of warmup; cosine decay smoothly reaches `min_learning_rate` on the final training step and clamps at `min_learning_rate` afterward.
   - Serializes to plain JSON-safe `state_dict()` so resuming checkpoints preserves the exact schedule position.

3. **Token-Weighted Gradient Accumulation (`brainstine/training.py`)**
   - Added `train_accumulation_step(model, optimizer, micro_batches, ...)`.
   - Frees each micro-batch's autograd graph immediately on `.backward()` to keep peak memory bounded.
   - Normalizes loss gradients by each micro-batch's non-padding token count over the full group total so full groups and incomplete final groups produce the exact same gradient as a combined batch.
   - Clips gradients and steps the optimizer + scheduler **only once per accumulation group**.
   - Integrated `grad_accum_steps` and optional `scheduler` into `run_training_loop(...)`.

4. **Memory-Mapped Binary Shard Dataset Loader (`brainstine/dataset.py`)**
   - Self-describing binary shard format (`b"BSTNSHD1"` 28-byte little-endian header: magic, version, dtype code `uint16`/`uint32`, `num_tokens`, `vocab_size`) + `manifest.json`.
   - Streams slices directly from disk via `mmap.mmap` — never loads an entire large dataset into RAM.
   - Supports deterministic `train`/`val` splits (`prepare_sharded_dataset`), transparent cross-shard reads, and `include_remainder=True` so trailing token pairs are padded instead of silently dropped.
   - Validates magic bytes, header version, file truncation/corruption, manifest token counts, vocab size mismatches, and token ID bounds — raising clear `DatasetError` exceptions.
   - Includes `generate_synthetic_dataset(...)` strictly for unit tests and quick smoke checks.

5. **v2 Checkpoint Persistence & Migration (`brainstine/checkpoint.py`)**
   - Upgraded `CHECKPOINT_FORMAT_VERSION = 2` to preserve `scheduler_state_dict`, `micro_step`, and serialized Python `random` RNG state (alongside model weights, model config, optimizer state, PyTorch CPU/CUDA RNG state, step, epoch, and metrics).
   - Remains `weights_only=True` safe on `torch.load`.
   - **Backward compatibility:** Existing `format_version=1` checkpoints load cleanly via `migrate_checkpoint_dict(...)` (setting `scheduler_state_dict=None`, `migrated_from_version=1`, and warning explicitly if a caller demands `scheduler=...` from a legacy v1 file).

6. **Updated Google Colab Notebook (`notebooks/brainstine_colab.ipynb`)**
   - Demonstrates dependency installation, CPU/GPU detection, optional Colab-only Drive mount, lossless tokenizer training + Unicode check, sharded binary dataset creation + mmap inspection, short demo run with warmup/cosine LR + gradient accumulation, v2 checkpoint save/resume, and generation verification.

---

## 2. Files Modified & Created

- **Created:** `brainstine/dataset.py`, `docs/PHASE_2_1_HARDENING.md`, `tests/test_dataset.py`
- **Modified:** `brainstine/tokenizer.py`, `brainstine/config.py`, `brainstine/training.py`, `brainstine/checkpoint.py`, `brainstine/__init__.py`, `pyproject.toml`, `notebooks/brainstine_colab.ipynb`, `tests/test_tokenizer.py`, `tests/test_training.py`, `tests/test_checkpoint.py`, `tests/test_integration.py`

---

## 3. How to Run Tests

```bash
# In your virtual environment with torch and pytest installed:
pytest -v
```

---

## 4. How to Prepare Sharded Training Data

```python
from brainstine import BrainstineTokenizer, ShardedTokenDataset, prepare_sharded_dataset

texts = [
    "First clean educational document.",
    "Second document covering punctuation, numbers 2026, and Unicode café.",
    # ... replace with real corpus documents in Phase 3
]

tokenizer = BrainstineTokenizer.train(texts, vocab_size=4096, min_pair_freq=2)
tokenizer.save("artifacts/tokenizer.json")

prepare_sharded_dataset(
    texts,
    tokenizer=tokenizer,
    output_dir="artifacts/dataset_shards",
    tokens_per_shard=50_000,
    val_fraction=0.1,
)

with ShardedTokenDataset("artifacts/dataset_shards", split="train", seq_len=256) as ds:
    for batch in ds.iter_batches(batch_size=8, shuffle=True, seed=42):
        # batch.input_ids, batch.targets, batch.attention_mask
        break
```

---

## 5. How to Start & Resume a Short Training Run

```python
from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    ShardedTokenDataset,
    TrainingConfig,
    create_optimizer,
    create_scheduler,
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
    train_accumulation_step,
)

train_cfg = TrainingConfig(
    batch_size=4,
    seq_len=64,
    learning_rate=3e-4,
    min_learning_rate=3e-5,
    warmup_steps=5,
    lr_schedule="cosine",
    grad_accum_steps=2,
    max_steps=20,
    checkpoint_interval=5,
)

model = BrainstineLM(BrainstineConfig.colab_starter(vocab_size=tokenizer.vocab_size))
optimizer = create_optimizer(model, learning_rate=train_cfg.learning_rate)
scheduler = create_scheduler(optimizer, train_cfg)

start_step = 0
latest = find_latest_checkpoint("artifacts/checkpoints")
if latest is not None:
    meta = load_checkpoint(
        latest,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        restore_rng=True,
    )
    start_step = meta["step"]

with ShardedTokenDataset("artifacts/dataset_shards", split="train", seq_len=train_cfg.seq_len) as ds:
    micro_batches = list(ds.iter_batches(batch_size=train_cfg.batch_size, shuffle=True, seed=42))

step = start_step
for i in range(0, len(micro_batches), train_cfg.grad_accum_steps):
    if step >= train_cfg.max_steps:
        break
    group = micro_batches[i : i + train_cfg.grad_accum_steps]
    metrics = train_accumulation_step(model, optimizer, group, scheduler=scheduler)
    step += 1
    if step % train_cfg.checkpoint_interval == 0 or step == train_cfg.max_steps:
        save_checkpoint(
            "artifacts/checkpoints",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            metrics={"loss": metrics.loss, "lr": metrics.learning_rate},
            training_config=train_cfg.to_dict(),
        )
```

---

## 6. Measured Pure-Python BPE Tokenizer Benchmark

Benchmarked directly on `data/pretraining/brainstine_general_cc0.jsonl` (`132` clean `CC0-1.0` educational documents, `47,283` UTF-8 characters) with `BrainstineTokenizer.train(..., vocab_size=4096, min_pair_freq=1, byte_fallback=True)` on this CPU environment:

- **Vocabulary built:** `4,096` tokens (`4` specials + `256` UTF-8 byte fallback tokens + `3,758` learned BPE merges + character entries)
- **Tokenizer training time:** `24.196 s` (`1,954 char/s`)
- **Encode throughput:** `430,016 char/s` (`143,484 tok/s`, producing `15,777` tokens across 132 documents in `~0.110 s`)
- **Decode throughput:** `2,188,360 tok/s` (`7,366,467 char/s`)
- **Round-trip integrity:** Exact lossless UTF-8 round-trip for ASCII, Unicode punctuation, math notation, non-Latin scripts, and emoji via byte-fallback tokens `<0x00>`..`<0xFF>`.

---

## 7. Known Limitations

- **Pure-Python BPE training speed:** Training throughput (`~1,954 char/s` on 47 KB corpus) scales well for KB–tens-of-MB corpora; multi-GB corpora should switch the BPE merge trainer loop to a faster native backend while keeping the `format_version=2` JSON format unchanged.
- **No `byte_fallback` below `vocab_size=260`:** Vocabularies smaller than `4 + 256 = 260` cannot hold all 256 byte tokens and fall back to legacy `<UNK>` behavior.
- **Shard token validation cost:** `ShardedTokenDataset` validates headers and file sizes at open time and full bounds lazily as slices are read; `verify_pretraining_dataset()` (Phase 5) explicitly scans every shard before training.
- **Document-boundary isolation (resolved in Phase 4+):** `isolate_documents=True` and `PreparedBatch.document_ids` now isolate attention across `<EOS>` document boundaries and packed SFT conversations.
- **Colab GPU execution untested in this CPU container:** Mixed-precision FP16 `GradScaler` and CUDA memory benchmarks remain gated until executed on a CUDA GPU runtime (`test_cuda_gpu_*` is skipped on CPU).

