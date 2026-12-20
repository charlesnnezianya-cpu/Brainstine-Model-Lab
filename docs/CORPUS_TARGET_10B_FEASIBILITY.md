# Brainstine Model Lab — 10-Billion-Token Pretraining Corpus Target & Technical Feasibility Assessment

**Document Version:** 2.0.0 (Phase 15 Independent Verification & Feasibility Correction)  
**Status:** Authoritative Specification & Technical Audit  
**Scope:** Brainstine Model Lab Corpus Infrastructure, Sharding, Pipeline, Storage Accounting, and Cloud Compute  

---

## 1. Executive Summary & Authoritative Target

Brainstine Model Lab has officially established its long-term pretraining corpus target:

$$\mathbf{10,000,000,000\text{ verified training tokens (10 Billion Tokens)}}$$

This target represents the authoritative pretraining objective for Brainstine AI as an independently developed, decoder-only Transformer language model (`BrainstineLM`). The project adheres to strict independence boundaries:
- Zero third-party pretrained model weights.
- Zero external LLM APIs (no paid AI APIs, no synthetic teacher models).
- Zero paid dataset acquisitions.
- Genuine pretraining from randomly initialized weights using established Phase 2 Transformer architecture (Pre-Norm LayerNorm, learned positional embeddings, multi-head causal self-attention, GELU feed-forward networks, and tied embeddings) with `BrainstineTokenizer v3` (4,096 vocab with byte fallback).

---

## 2. Official Progression Milestones

Progress toward the 10-billion-token target is governed by six official milestone checkpoints:

| Milestone Index | Milestone Label | Target Training Tokens | Binary Shards (uint16) | Relative Scale | Target Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Milestone 1** | `milestone_1,000,000_tokens` | **1,000,000** (1M) | ~1.86 MiB | 0.01% | In Progress |
| **Milestone 2** | `milestone_10,000,000_tokens` | **10,000,000** (10M) | ~18.63 MiB | 0.10% | Planned |
| **Milestone 3** | `milestone_100,000,000_tokens` | **100,000,000** (100M) | ~186.26 MiB | 1.00% | Planned |
| **Milestone 4** | `milestone_1,000,000,000_tokens` | **1,000,000,000** (1B) | ~1.86 GiB | 10.00% | Planned |
| **Milestone 5** | `milestone_5,000,000,000_tokens` | **5,000,000,000** (5B) | ~9.31 GiB | 50.00% | Planned |
| **Milestone 6** | `milestone_10,000,000,000_tokens` | **10,000,000,000** (10B) | ~18.63 GiB | **100.00%** | **Authoritative Target** |

### Strict Counting Principles
1. **Training Tokens Only:** Only verified, unique tokens in the training split count toward the milestone and target totals.
2. **Validation Split Exclusion:** Validation tokens (stored in `val_*.bin`) are tracked independently and must **never** be credited toward the training token count.
3. **No Padding Tokens in Shards:** Sharded binary files contain zero `<PAD>` tokens. Padding is applied strictly at batch generation time by data collators with explicit attention masks.
4. **Deduplication:** Only deduplicated documents (exact SHA-256 hash and near-duplicate MinHash/Jaccard filtering) are serialized into shards.
5. **Licensing & Provenance:** Only records from verified `APPROVED` sources in `SourceRegister` (CC0-1.0, CC-BY-SA-4.0, U.S. public domain) are admitted.

---

## 3. Storage Feasibility Assessment: Independent Recalculation

All storage calculations below strictly distinguish decimal gigabytes ($\text{GB} = 10^9\text{ bytes}$) from binary gibibytes ($\text{GiB} = 2^{30} = 1,073,741,824\text{ bytes}$).

### 3.1. Binary Tensor Shards (`uint16`)
- **Token Encoding:** Brainstine v3 vocabulary has 4,096 tokens, fitting completely within `uint16` (0 to 65,535).
- **Bytes per Token:** Exactly 2 bytes.
- **Shard Format (`BSTNSHD1`):** 28-byte header (`magic`, `format_version`, `dtype_code=2`, `num_tokens` uint64, `vocab_size` uint32) followed by contiguous little-endian uint16 integers.
- **Shard Header Overhead:**
  - At 1,000,000 tokens per shard: 10,000 shards $\times$ 28 bytes = 280,000 bytes (~0.27 MiB).
- **Exact Binary Shard Size:**
  $$\text{Payload} = 10,000,000,000 \times 2\text{ bytes} = 20,000,000,000\text{ bytes}$$
  $$\text{Total with Headers} = 20,000,280,000\text{ bytes} = \mathbf{20.000\text{ GB}} = \mathbf{18.626\text{ GiB}}$$
- **With 5% Held-Out Validation Split (500M tokens):**
  $$\text{Validation Shards} = 500,000,000 \times 2\text{ bytes} = 1,000,000,000\text{ bytes} = \mathbf{1.000\text{ GB}} = \mathbf{0.931\text{ GiB}}$$
  $$\text{Total Shards (Train + Val)} = 21,000,294,000\text{ bytes} = \mathbf{21.000\text{ GB}} = \mathbf{19.558\text{ GiB}}$$

### 3.2. Raw Text and JSONL Documents (Empirical Measurements)
Measurements taken directly from the verified Brainstine Phase 14 corpus (`336,807` exact tokens across 747 academic/educational articles):
- **Pure Text Characters per Token:** Measured at **2.5367 characters/token**.
- **Pure Text UTF-8 Bytes per Token:** Measured at **2.5404 bytes/token**.
- **Full JSONL Bytes per Token:** Measured at **6.0394 bytes/token** (including JSON keys: `"title"`, `"domain"`, `"license"`, `"source"`, `"attribution"`, `"provenance_status"`, and formatting).
- **Measured Gzip Compression Ratio:** **4.91 : 1** (compressed JSONL occupies 20.37% of uncompressed JSONL).

Applying these empirical measurements to 10 billion tokens:
1. **Pure Extracted Text:**
   $$10^{10} \times 2.5404\text{ bytes} = 25,404,000,000\text{ bytes} = \mathbf{25.40\text{ GB}} = \mathbf{23.66\text{ GiB}}$$
2. **Full Structured JSONL Archives:**
   $$10^{10} \times 6.0394\text{ bytes} = 60,394,000,000\text{ bytes} = \mathbf{60.39\text{ GB}} = \mathbf{56.25\text{ GiB}}$$
3. **Compressed JSONL Archives (`gzip`):**
   $$\frac{60,394,000,000\text{ bytes}}{4.91} \approx 12,300,203,665\text{ bytes} = \mathbf{12.30\text{ GB}} = \mathbf{11.45\text{ GiB}}$$

### 3.3. Checkpoint & Metadata Storage
- **Model Parameters:** Brainstine `colab_starter` has **5,853,184 parameters** ($P$).
- **FP32 Model Weights:** $5,853,184 \times 4\text{ bytes} = 23,412,736\text{ bytes} \approx 23.41\text{ MB}$ (22.33 MiB).
- **Adam Optimizer States:** First moment ($m$) and second moment ($v$) require $2 \times 23.41\text{ MB} = 46.83\text{ MB}$ (44.66 MiB).
- **Step / Metadata Overhead:** ~4.33 MB.
- **Total Single Checkpoint (`.pt`):** Exactly **74,569,315 bytes** = **74.57 MB** = **71.11 MiB**.
- **Retention Strategy (10 Periodic Checkpoints):**
  $$10 \times 74,569,315\text{ bytes} = 745,693,150\text{ bytes} = \mathbf{0.75\text{ GB}} = \mathbf{0.69\text{ GiB}}$$
- **Deduplication Hash Ledger:**
  At ~450 tokens/doc, 10B tokens contains ~22,222,222 documents.
  - 64-bit integer hash per document: $22,222,222 \times 8\text{ bytes} \approx 0.18\text{ GB}$ (0.17 GiB).
  - Full SHA-256 hex string ledger (65 bytes/doc): $22,222,222 \times 65\text{ bytes} \approx \mathbf{1.44\text{ GB}}$ ($\mathbf{1.34\text{ GiB}}$).
- **Manifests & Logs:** ~10,000 shard records $\approx \mathbf{0.05\text{ GB}}$ ($\mathbf{0.05\text{ GiB}}$).

### 3.4. Total Project Footprint

| Storage Component | Decimal Gigabytes (GB) | Binary Gibibytes (GiB) | Assumptions / Measurement Basis |
| :--- | :---: | :---: | :--- |
| **Raw Compressed Archives (`.jsonl.gz`)** | 12.30 GB | 11.45 GiB | Empirical 4.91:1 gzip ratio on full metadata JSONL |
| **Extracted Raw JSONL Text** | 60.39 GB | 56.25 GiB | Measured 6.04 bytes/token on Brainstine JSONL schema |
| **Deduplication Hash Ledger (`seen_hashes.txt`)** | 1.44 GB | 1.34 GiB | 22.2M docs $\times$ 65 bytes (SHA-256 hex + newline) |
| **Binary Training Shards (`uint16`)** | 20.00 GB | 18.63 GiB | Exact: $10^{10} \times 2\text{ bytes} + 280\text{ KB}$ headers |
| **Binary Validation Shards (`uint16`, 5%)** | 1.00 GB | 0.93 GiB | Exact: $5 \times 10^8 \times 2\text{ bytes}$ |
| **Checkpoints (10 Retained Snapshots)** | 0.75 GB | 0.69 GiB | Exact: $10 \times 74,569,315\text{ bytes}$ (`colab_starter`) |
| **Dataset Manifests, Logs & Metadata** | 0.05 GB | 0.05 GiB | Formatted JSON metadata for 10,000 shards |
| **Total Footprint (Unoptimized Lifecycle)** | **~95.93 GB** | **~89.34 GiB** | Retaining all intermediate extracted text & archives |
| **Total Footprint (Streaming Sharding Pipeline)** | **~23.24 GB** | **~21.64 GiB** | Decompressing & tokenizing in chunks, purging raw text |

---

## 4. GPU Feasibility Assessment: Correction & Honest Evaluation

### 4.1. Correction of Previous Unsupported Claims
The previous report suggested that 10 billion tokens could be trained in "one or two 12-hour Colab sessions (8 to 12 hours)." **That claim was incorrect and unsupported by empirical evidence.**
- It derived 6.5–12 hours by dividing theoretical FLOPs ($3.51 \times 10^{17}$) by a theoretical sustained throughput of 15 TFLOPS.
- **Why this is invalid:**
  1. Brainstine `colab_starter` is a compact 5.85M parameter model ($d_{model}=256, n_{layers}=6, n_{heads}=8, d_{ff}=1024$). Matrix multiplication dimensions at this scale ($256 \times 256$, $256 \times 1024$) are far too small to saturate Nvidia T4 Tensor Cores.
  2. Element-wise operations (LayerNorm, GELU, residual connections), kernel launch latency, and attention softmax dominate runtime, yielding a low fraction of peak arithmetic intensity.
  3. **No GPU benchmark exists:** Every GPU test in the test suite is currently skipped on CPU container runtimes (`CUDA GPU not available in this CPU environment`). **Actual training throughput on Nvidia T4 hardware remains empirically unverified.**

### 4.2. Grounded Pretraining Scenarios
Until a representative live GPU benchmark is conducted on an actual Nvidia T4 instance, training duration must be evaluated across realistic throughput ranges for small Transformers in standard PyTorch:

| Assumed GPU Throughput | FLOPs / Sec Equivalent | Training Time (10 Billion Tokens) | 12-Hour Colab Sessions Required |
| :---: | :---: | :---: | :---: |
| **20,000 tokens/sec** (Conservative) | ~0.70 TFLOPS | **138.9 hours (5.79 days)** | **~12 sessions** |
| **35,000 tokens/sec** (Realistic PyTorch T4) | ~1.23 TFLOPS | **79.4 hours (3.31 days)** | **~7 sessions** |
| **50,000 tokens/sec** (Well-Tuned Mixed Precision) | ~1.76 TFLOPS | **55.6 hours (2.31 days)** | **~5 sessions** |
| **100,000 tokens/sec** (Highly Optimized / Compiled) | ~3.51 TFLOPS | **27.8 hours (1.16 days)** | **~3 sessions** |

### 4.3. Algorithmic and System Overhead
- **Attention Complexity:** Standard causal attention requires $O(L^2)$ computation per block ($L=256$). While sequence length 256 is moderate, causal masking and softmax overhead remain significant.
- **Optimizer Updates:** Adam maintains two FP32 states per parameter (first and second moments, requiring 46.8 MB) and performs $8 \times P$ floating-point operations per parameter update.
- **Checkpoint I/O:** Serializing a 74.57 MB checkpoint to Google Drive or disk every 500–1000 steps introduces measurable I/O latency.
- **CPU Pretraining Reality:** Measured Phase 13 CPU throughput on a standard 4-core machine is **176 to 800 tokens/sec**. At 800 tokens/sec, pretraining 10B tokens requires **144.7 continuous days** (3,472 hours). CPU execution is strictly limited to debugging, unit tests, and bounded pilot runs.

---

## 5. Google Colab Feasibility & Technical Blockers

Inspection of `notebooks/brainstine_phase14_colab.ipynb` and pipeline scripts reveals several critical architectural blockers that must be resolved before large-scale execution:

1. **Memory Accumulation in Tokenization (`prepare_sharded_dataset_from_splits`):**
   - In `brainstine/dataset.py:prepare_sharded_dataset_from_splits`, all tokens are accumulated into an in-memory Python `List[int]` (`train_tokens.extend(...)`) before writing shards.
   - For 10 billion tokens, a Python `List[int]` consumes **~360 GB of RAM** (or ~20 GB if using `array('H')`).
   - Free Google Colab provides only **12.7 GB of system RAM**.
   - **Consequence:** Running the existing sharding script on 10B tokens will trigger an immediate kernel OOM crash. The sharding pipeline must be refactored into a streaming shard writer that emits a shard to disk as soon as $1,000,000$ tokens are accumulated.
2. **Absence of Google Drive Persistence in Phase 14 Notebook:**
   - `notebooks/brainstine_phase14_colab.ipynb` runs in ephemeral `/content` and does not mount Google Drive.
   - Any disconnect or session preemption wipes all downloaded files and checkpoints.
3. **Google Drive 15 GB Free Tier Ceiling:**
   - Google Drive Free Tier provides only 15 GB total shared storage across all Google services.
   - The binary shards alone require **18.63 GiB** (train) + **0.93 GiB** (val) = **19.56 GiB**, which exceeds the free Drive quota.
   - **Required Solution:** Either use an expanded Drive tier (100 GB tier is ~$1.99/mo), cloud bucket streaming (Google Cloud Storage / S3), or partition pretraining across separate 1B-token shard batches (~1.86 GiB each).
4. **Lack of Sharding Resumption:**
   - `scripts/build_phase14_acquisition.py` executes `shutil.rmtree(shards_dir)` before calling `build_shards_from_doc_jsonl`.
   - If sharding is interrupted, existing shards are wiped upon re-run rather than resumed.
5. **No Pre-Flight Disk Checks:**
   - The notebook does not verify available disk space before writing shards or downloading dumps.

---

## 6. Checkpoint Verification Audit

Direct inspection of physical `.pt` files in the repository confirms:

| Checkpoint Path | Actual File Size | Format Version | Architecture | Saved Step | Parameter Count | NaN / Inf Values | Optimizer State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/corpus_phase11/pilot_test_ckpt/brainstine_step_000005.pt` | 74,569,315 bytes | 2 | `brainstine_decoder_lm` | 5 | 5,853,184 unique | **None (False)** | Present & Valid |
| `data/corpus_phase13/progress_pilot_ckpt/brainstine_step_000010.pt` | 74,569,315 bytes | 2 | `brainstine_decoder_lm` | 10 | 5,853,184 unique | **None (False)** | Present & Valid |

- Both checkpoints load cleanly into PyTorch CPU tensors.
- Model hyperparameters match `BrainstineConfig.colab_starter` (`vocab_size=4096, context_length=256, d_model=256, n_layers=6, n_heads=8, d_ff=1024, tie_weights=True`).
- No other `.pt` checkpoints exist on disk.

---

## 7. Technical Infrastructure & Preserved Artifacts

1. **Authoritative Constant:** `brainstine.corpus_engineering.AUTHORITATIVE_CORPUS_TARGET_TOKENS = 10_000_000_000`.
2. **Official Milestones:** `brainstine.corpus_engineering.OFFICIAL_CORPUS_MILESTONES = (1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 5_000_000_000, 10_000_000_000)`.
3. **Pipeline Configuration:** `scripts/build_billion_token_pipeline.py::BillionTokenPipelineConfig.target_tokens` defaults to `AUTHORITATIVE_CORPUS_TARGET_TOKENS`.
4. **Preserved Datasets:**
   - Phase 10: `294,382` tokens (646 docs)
   - Phase 11: `294,160` tokens (647 docs)
   - Phase 14: `304,032` train tokens / `32,775` val tokens (672 train docs / 75 val docs)
5. **Test Suite Status:** **185 passed, 0 failed, 7 skipped** (all 7 skipped tests are attributable to absent GPU hardware or optional deployment directories).
