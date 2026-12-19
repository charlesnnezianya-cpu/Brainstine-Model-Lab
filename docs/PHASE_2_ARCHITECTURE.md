# Brainstine Model Lab — Phase 2 Architecture Guide

This document explains how Brainstine's independent Phase 2 decoder-only Transformer works, how to test and run it on CPU or Google Colab, and what still remains before full-scale pretraining.

> **Status:** Phase 2 implements the complete model architecture, tokenizer, training interface, checkpoint system, and text generation engine with **randomly initialized weights**. No full pretraining has been performed, and no external language models or pretrained weights are used anywhere.

---

## 1. How Brainstine's Architecture Works

Brainstine is a **Pre-Norm decoder-only causal Transformer** written from scratch in PyTorch (`brainstine/model.py`). It reads a sequence of integer token IDs and predicts a probability distribution over the next token at every position.

### Default Configuration (`BrainstineConfig.colab_starter`)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `vocab_size` | `4096` | Maximum number of tokens in Brainstine's vocabulary |
| `context_length` | `256` | Maximum number of tokens the model can attend to at once |
| `d_model` | `256` | Width of each token's hidden vector representation |
| `n_layers` | `6` | Number of stacked Transformer decoder blocks |
| `n_heads` | `8` | Parallel attention heads (`d_head = d_model / n_heads = 32`) |
| `d_ff` | `1024` | Hidden width of each position-wise feed-forward network (`4 × d_model`) |
| `dropout` | `0.1` | Regularization probability during training (disabled in `eval()`) |
| `pos_encoding` | `"learned"` | Absolute positional embedding table (`"sinusoidal"` is also supported) |
| `tie_weights` | `True` | Shares weights between input token embeddings and the output projection |
| `norm_eps` | `1e-5` | Epsilon inside `LayerNorm` for numerical stability |

All dimensions are configurable through `BrainstineConfig`. Two additional presets are provided:
- `BrainstineConfig.tiny_debug()` — `85,504` parameters for ultra-fast CPU unit tests.
- `BrainstineConfig.colab_medium()` — `17,538,816` parameters for larger Colab T4 experiments.

---

## 2. What Each Component Does

| Module | Component | Role |
| :--- | :--- | :--- |
| `brainstine/config.py` | `BrainstineConfig`, `TrainingConfig` | Stores and validates hyperparameters; computes exact parameter counts and memory estimates |
| `brainstine/tokenizer.py` | `BrainstineTokenizer` | Independent pure-Python subword BPE tokenizer with UTF-8 byte fallback (`v3`: `<PAD>=0`, `<UNK>=1`, `<BOS>=2`, `<EOS>=3`, `[SYSTEM]=4`, `[USER]=5`, `[ASSISTANT]=6`, `[END_TURN]=7`) |
| `brainstine/model.py` | `LearnedPositionalEmbedding` / `SinusoidalPositionalEncoding` | Adds token position information so the Transformer knows word order |
| `brainstine/model.py` | `CausalSelfAttention` | Multi-head attention with a lower-triangular mask blocking future tokens |
| `brainstine/model.py` | `FeedForward` | Two-layer GELU MLP transforming each position independently |
| `brainstine/model.py` | `TransformerBlock` | Pre-Norm block combining residual attention + residual feed-forward network |
| `brainstine/model.py` | `BrainstineLM` | Full model tying embeddings, blocks, final `LayerNorm`, output `lm_head`, and FP32 loss |
| `brainstine/training.py` | `prepare_causal_lm_batch`, `train_step`, `evaluate_step` | Pads sequences, shifts targets, clips gradients, steps AdamW, and evaluates with no gradients |
| `brainstine/checkpoint.py` | `save_checkpoint`, `load_checkpoint` | Safe atomic `.pt` persistence (`weights_only=True`) with compatibility checks and RNG/optimizer resume |
| `brainstine/generation.py` | `generate_tokens`, `generate_text` | Autoregressive greedy, temperature, and top-k decoding with EOS stopping and context cropping |

### Tokenizer Strategy and Limitations

`BrainstineTokenizer` uses regex pre-tokenization (`\s+|\w+|[^\w\s]`) followed by iterative **Byte-Pair Encoding (BPE)** merges built directly from your training text:
- Preserves spaces, newlines, punctuation, and word pieces reversibly when all characters are seen during training.
- Recognizes explicit special tokens (`<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`).
- Maps unseen characters safely to `<UNK>` (ID `1`).
- **Limitations:** Pure-Python BPE training is ideal for kilobyte-to-megabyte corpora during early experimentation, but will be slow on multi-gigabyte pretraining corpora (where a native Rust trainer can replace the trainer loop in a later phase). Also, mapping unseen characters to `<UNK>` loses the original character on decode; adding byte-level fallback in Phase 3 will eliminate `<UNK>`.

---

## 3. How Tokens Move Through the Model

Assume a batch of `B = 2` sequences, each of length `T = 16`, using `colab_starter` (`d_model = 256`, `vocab_size = 4096`):

1. **Input token IDs:** `(2, 16)` integer tensor.
2. **Token embedding lookup:** `token_emb(ids)` → `(2, 16, 256)`.
3. **Add positional embeddings:** `token_emb + pos_emb(16)` → `(2, 16, 256)`.
4. **Repeat 6 Transformer blocks:**
   - `x = x + CausalSelfAttention(LayerNorm(x))` → `(2, 16, 256)`.
   - `x = x + FeedForward(LayerNorm(x))` → `(2, 16, 256)`.
5. **Final LayerNorm:** `(2, 16, 256)`.
6. **Language-model head:** `lm_head(x)` → `(2, 16, 4096)` raw unnormalized scores (**logits**), one vocabulary distribution per input position.

Notice that every Transformer block preserves the tensor shape `(B, T, d_model)`.

---

## 4. How Causal Attention Works

Inside `CausalSelfAttention`, each token creates three vectors: **Query (Q)**, **Key (K)**, and **Value (V)**. Attention scores are computed in FP32 for numerical stability:

```text
scores = (Q @ K^T) / sqrt(d_head)
```

Before applying softmax, a **lower-triangular causal mask** hides every future column (`j > i`):

```text
          Key position j:   0     1     2     3
Query position i = 0    [  ok,  -inf, -inf, -inf ]   # token 0 sees only 0
Query position i = 1    [  ok,   ok,  -inf, -inf ]   # token 1 sees 0..1
Query position i = 2    [  ok,   ok,   ok,  -inf ]   # token 2 sees 0..2
Query position i = 3    [  ok,   ok,   ok,   ok  ]   # token 3 sees 0..3
```

Because `exp(-inf) = 0`, softmax assigns **exact zero probability** to every future token. When an optional `attention_mask` (padding mask) is supplied, padded keys are also masked to `-inf`, and rows with no valid keys are guarded against `NaN`.

---

## 5. How Next-Token Prediction Works

Language modeling trains the model to predict the *next* token given all *previous* tokens. `prepare_causal_lm_batch` shifts every sequence by one position:

```text
Original tokens:   [ <BOS>,  "Brain", "stine", " ", "learns", <EOS> ]
input_ids (x):     [ <BOS>,  "Brain", "stine", " ", "learns" ]
targets   (y):     [ "Brain","stine", " ",     "learns", <EOS> ]
attention_mask:    [   1,      1,       1,      1,      1    ]
```

At position `t`:
- `logits[:, t, :]` predicts `targets[:, t]`.
- Padded target positions are set to `pad_token_id` (`0`) and excluded via `ignore_index=pad_token_id`.
- Cross-entropy loss is computed in FP32 (`logits.float()`) to avoid precision issues.

`BrainstineLM.forward` also supports `shift_targets=True` if you pass an unshifted sequence directly.

---

## 6. How Training Changes Model Weights

Each call to `train_step(...)` performs five steps:

1. **Forward pass:** Runs `model(input_ids, targets=targets)` and computes scalar cross-entropy loss.
2. **Zero gradients:** Clears old gradients (`optimizer.zero_grad(set_to_none=True)`).
3. **Backward pass:** Calls `loss.backward()` to compute the gradient of the loss with respect to every weight.
4. **Gradient clipping:** Scales gradients down if their global L2 norm exceeds `max_grad_norm` (default `1.0`) to prevent exploding updates.
5. **AdamW step:** Updates weights using adaptive first and second gradient moments (`weight_decay` is applied only to 2D+ matrices, not biases or LayerNorm parameters).

During `evaluate_step(...)`, the model runs in `eval()` mode inside `torch.no_grad()`, so dropout is disabled and **no weights or gradients change**.

---

## 7. Parameter Counts and Memory Estimates

Analytical formulas in `brainstine/config.py` match the actual PyTorch parameter counts exactly:

| Preset | Total Params | FP32 Weights | Grads + AdamW (FP32) | Est. Total (B=8, full ctx) | Est. Total (B=16, full ctx) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tiny_debug` (`ctx=32, d=64, L=2`) | `85,504` | `0.33 MiB` | `0.98 MiB` | `3.30 MiB` | `5.30 MiB` |
| `colab_starter` (`ctx=256, d=256, L=6`) | `5,853,184` | `22.33 MiB` | `66.99 MiB` | `481.31 MiB` (~0.47 GiB) | `873.31 MiB` (~0.85 GiB) |
| `colab_medium` (`ctx=512, d=384, L=8`) | `17,538,816` | `66.91 MiB` | `200.72 MiB` | `1,835.62 MiB` (~1.79 GiB) | `3,403.62 MiB` (~3.32 GiB) |

*Assumptions:* FP32 uses 4 bytes/param for weights, 4 bytes/param for gradients, and 8 bytes/param for AdamW `(m, v)` states. Activation estimates include projections, FFN tensors, FP32 attention score/probability matrices (`O(B × n_heads × T²)`), and FP32 output logits. Actual GPU usage also adds PyTorch allocator overhead and CUDA context memory (typically ~300–600 MiB).

### Effect of Sequence Length and Batch Size
- **Batch size (`B`)** scales activation and logit memory **linearly** (`2× B ≈ 2× activation memory`).
- **Sequence length (`T`)** scales attention matrix memory **quadratically** (`2× T ≈ 4× attention score memory`), making `T` the fastest lever to reduce out-of-memory errors.
- **Colab recommendation:** Start with `colab_starter` (`5.85M` params) at `batch_size=8` or `16`, `seq_len=256`. It leaves generous headroom inside a free 15–16 GB Colab T4 GPU.

---

## 8. How to Run Unit Tests

```bash
# Using your Python virtual environment with torch and pytest installed:
pytest
```

The test suite covers configuration validation, parameter counting, tokenizer round-trips/special tokens/unknowns, mathematical causal mask verification, padding loss masking, gradient flow, parameter updates, evaluation immutability, checkpoint save/load compatibility, greedy/temperature/top-k generation, context-window cropping, CPU execution, device selection, and a full end-to-end integration test.

---

## 9. How to Run a Tiny CPU Training Experiment

```python
import torch
from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    create_optimizer,
    generate_text,
    prepare_causal_lm_batch,
    train_step,
)

torch.manual_seed(0)
texts = [
    "Brainstine learns to predict the next token.",
    "Small Transformers can run tiny experiments on CPU.",
]

tokenizer = BrainstineTokenizer.train(texts, vocab_size=128, min_pair_freq=1)
config = BrainstineConfig.tiny_debug(vocab_size=max(tokenizer.vocab_size, 64))
model = BrainstineLM(config)
optimizer = create_optimizer(model, learning_rate=3e-3)

seqs = [tokenizer.encode(t, add_bos=True, add_eos=True) for t in texts]
batch = prepare_causal_lm_batch(seqs, pad_token_id=tokenizer.pad_token_id)

for step in range(1, 6):
    metrics = train_step(model, optimizer, batch.input_ids, batch.targets, batch.attention_mask)
    print(f"step={step} loss={metrics.loss:.4f} grad_norm={metrics.grad_norm:.4f}")

print(generate_text(model, tokenizer, "Brainstine", max_new_tokens=8, do_sample=False))
```

---

## 10. How to Use the Google Colab Notebook

1. Open `notebooks/brainstine_colab.ipynb` in Google Colab (Runtime → Change runtime type → T4 GPU if available, otherwise CPU works for sanity tests).
2. Make the repository folder available in Colab and set `PROJECT_DIR`.
3. Run Cell 2 to inspect the allocated device (CUDA/GPU name/VRAM or CPU).
4. In Cell 3, leave `USE_GOOGLE_DRIVE = True` only inside Colab to mount Drive and persist checkpoints to `DRIVE_CHECKPOINT_DIR` (or set `False` to use local storage).
5. Run Cells 4–6 to initialize the tokenizer & model, execute a short resumable sanity run, verify checkpoint reload logit equality, and test generation.

---

## 11. How to Save and Restore Checkpoints

Checkpoints are written **atomically** (temp file + rename) with `torch.save` and restored safely using `weights_only=True`:

```python
from brainstine import (
    find_latest_checkpoint,
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
)

# Save weights, config, optimizer state, step counter, metrics, and RNG states
ckpt_path = save_checkpoint(
    checkpoint_dir="./checkpoints",
    model=model,
    optimizer=optimizer,
    step=100,
    metrics={"loss": 4.21},
    name="brainstine_step_000100",
)

# Resume training into an existing model & optimizer
latest = find_latest_checkpoint("./checkpoints")
metadata = load_checkpoint(latest, model=model, optimizer=optimizer, restore_rng=True)
start_step = metadata["step"]

# Or reconstruct a model purely from a checkpoint file for inference
restored_model, metadata = load_model_from_checkpoint(latest, device="cpu")
```

Every checkpoint also writes a readable `<name>.config.json` sidecar file and rejects mismatched architectures via `CheckpointCompatibilityError`.

---

## 12. What Remains Unfinished Before Full Pretraining

Phase 2 intentionally stops at a verified architecture and basic training toolkit. Before large-scale pretraining in Phase 3+, Brainstine still needs:

1. **Curated pretraining dataset pipeline:** Streaming download, cleaning, deduplication, and binary token sharding (`uint16` memory-mapped shards) from permissively licensed educational text.
2. **Faster tokenizer trainer:** Optional Rust-backed BPE trainer for gigabyte-scale corpora plus byte-level fallback to eliminate `<UNK>`.
3. **Training schedule & efficiency features:** Cosine learning-rate decay with linear warmup, gradient accumulation, mixed-precision FP16/BF16 benchmarking on T4 GPUs, and document-boundary attention masking for packed sequences.
4. **Instruction-tuning (SFT) pipeline:** Prompt-masked cross-entropy loss (`ignore_index=-100` on user prompts) and chat formatting templates.
5. **Evaluation suite & benchmarks:** Held-out validation perplexity tracking and repeatable educational/arithmetic prompt benchmarks across checkpoints.
6. **Actual GPU pretraining run:** Multi-hour training on a curated corpus to replace random weights with genuinely learned language representations.
