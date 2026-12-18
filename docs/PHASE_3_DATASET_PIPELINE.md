# Brainstine Model Lab — Phase 3: Verification Audit & Complete Dataset Pipeline

Phase 3 covers two deliverables:
1. Auditing and fixing outstanding issues from Phases 1, 2, and 2.1.
2. Implementing a complete, independent, streaming dataset-preparation pipeline.

> **Project integrity:** Brainstine remains a standalone decoder-only Transformer with randomly initialized weights. No pretrained weights, external LLMs, or paid APIs are used, and **no large-scale pretraining has been executed**.

---

## 1. Phase 1 Audit & Corrections

| Phase 1 Decision | Current Reality | Assessment / Correction |
| :--- | :--- | :--- |
| Decoder-only Transformer | Implemented in `brainstine/model.py` | Valid for independent language-model research. |
| Modern `RMSNorm + RoPE + GQA + SwiGLU` | Phase 2 intentionally built `LayerNorm + Learned/Sinusoidal + MHA + GELU` | Acceptable learning baseline; keep existing working architecture in Phase 2/3 and treat `RMSNorm/RoPE/GQA/SwiGLU` as an optional Phase 4+ upgrade config once pretraining throughput is benchmarked on GPU. |
| `vocab_size = 16,384` Byte-Level BPE | Phase 2.1 implemented `byte_fallback=True` (`format_version=2`, min `260`, default `4,096`) | Validated lossless on English, math, code, CJK, Arabic, Cyrillic, and emoji. Documented pure-Python trainer speed limits vs. future native backend. |
| Free Colab T4 / Kaggle workflow | `notebooks/brainstine_colab.ipynb` supports optional Drive mount + CPU fallback | Practical for experimentation; GPU AMP (`GradScaler`) and Drive mount still require verification inside a live Colab/Kaggle GPU session. |
| `uint16` memory-mapped binary shards | Implemented (`BSTNSHD1` header, `mmap`, SHA-256 checksums, `uint16`/`uint32`) | Matches Phase 1 plan without requiring `numpy`. |
| Missing Phase 1 dependencies | Earlier roadmap lacked document-boundary attention masking, SHA-256 shard checksums, and dataset licensing registry | **All three resolved in Phase 3.** |

---

## 2. Phase 2 & 2.1 Code Verification & Defects Fixed

Before building Phase 3, all 51 existing tests passed as baseline. Deep edge-case probing verified:
- Tokenizer edge cases (`\r\n`, `\t`, null byte `\x00`, `数学: x² + y² = z²`, `<PAD>test<EOS>`, exact minimum `vocab_size=260`): **100% lossless round-trip**.
- Trailing padding invariance: `max_diff = 1.19e-7` between padded and unpadded prefixes.
- Boolean `attention_mask` handling: finite outputs, no `NaN`.
- Scheduler `warmup_steps == max_steps`: `[0.3333, 0.6667, 1.0, 0.1, 0.1]` cleanly clamped.

### Defects Discovered & Fixed
1. **Discarded evaluation metrics in `run_training_loop` (`brainstine/training.py`):** Periodic `evaluate_batches()` ran and dropped its result. Added `on_eval(step, eval_metrics)` callback.
2. **Incomplete final accumulation group in `run_training_loop` (`brainstine/training.py`):** Previously always called `batch_provider` exactly `grad_accum_steps` times. Now if `batch_provider` returns `None`, any partial accumulated group is normalized and stepped cleanly before stopping.
3. **Missing document-boundary attention isolation (`brainstine/model.py`):** Added `build_document_ids()` plus optional `document_ids` / `isolate_documents=False` on `BrainstineLM.forward`, `TransformerBlock.forward`, and `CausalSelfAttention.forward`.
4. **Missing shard checksums & separate split manifests (`brainstine/dataset.py`):** Added streaming SHA-256 checksums per shard, tokenizer/source metadata inside manifests, separate `manifest_train.json` / `manifest_val.json`, and `validate_dataset_dir(...)`.
5. **Minor Phase 1→2 documentation drift:** Explicitly recorded above (`LayerNorm/MHA/GELU` baseline vs. `RMSNorm/RoPE/GQA/SwiGLU` future upgrade).

---

## 3. Dataset Pipeline Architecture (`brainstine/data_pipeline.py`)

### 3.1 Licensing & Source Registry (`DatasetRegistry`, `DatasetSource`)
- Tracks: `name`, `source_url`, `license`, `attribution`, `language`, `download_date`, `version`, `usage_restrictions`, `source_type`, `local_path`, `sha256`.
- Enforces `ALLOWED_LICENSES` (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-3.0`, `CC-BY-SA-3.0`, `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Public-Domain`, `User-Provided-Permitted`).
- Explicitly rejects empty, `"unknown"`, `"unclear"`, `"proprietary"`, `"copyrighted"`, `"all-rights-reserved"`, `"restricted"`, or unlisted licenses via `LicensingError`.

### 3.2 Streaming Import & Resumable Download
- Supported formats: **TXT** (`paragraphs`, `lines`, or `document`), **JSON** (incremental streaming array decoder), **JSONL**/**NDJSON**, and **CSV** (`DictReader`).
- Writes normalized JSONL staging records (`doc_id`, `source`, `license`, `language`, `text`) with `ImportStats` tracking malformed and empty records.
- `download_file_resumable()` sends HTTP `Range: bytes=<offset>-` headers to resume `.part` files and verifies optional SHA-256 digests before atomic rename.

### 3.3 Math/Code-Preserving Cleaning (`CleaningConfig`, `clean_text`)
- Uses Unicode **NFC** (not NFKC) so superscripts like `x²` and math/science symbols remain intact.
- Strips only whitelisted HTML tags and `<script>`/`<style>` blocks so math inequalities (`a < b`, `if x < 5:`) are preserved.
- Preserves leading indentation for code when `preserve_indentation=True`.
- Normalizes control characters, excessive blank lines, repeated prose spaces, exact duplicate paragraphs within documents, corrupted `\ufffd` documents, empty/short docs, and degenerate repeated-line spam — logging every drop count in `CleaningStats`.

### 3.4 Exact & Near-Duplicate Detection (`DeduplicationConfig`)
- **Exact:** Lowercased, whitespace-normalized SHA-256 digests (32 bytes per document).
- **Near:** Deterministic BLAKE2b MinHash (`num_perm=64`, `num_bands=16`, `shingle_size=5`, default `jaccard_threshold=0.85`). High threshold avoids falsely merging genuinely distinct educational documents covering the same subject.

### 3.5 Quality Evaluation (`evaluate_dataset_quality`, `save_quality_report`)
Outputs both `quality_report.json` and `quality_report.md` covering:
- `document_count`, `char_count`, `estimated_token_count` (exact via Brainstine tokenizer when provided, else `round(char_count / 4.0)`)
- `avg_doc_chars`, `min_doc_chars`, `max_doc_chars`
- `language_distribution` (metadata language or script heuristic fallback) & `source_distribution`
- `duplicate_rate`, `empty_document_rate`, `invalid_text_rate`
- `vocabulary_coverage`, `unique_tokens_observed`, `byte_fallback_token_rate` (when tokenizer provided)
- `repetition_4gram_rate`

### 3.6 Tokenizer & Optional Native Backend Notes
- Reuses `BrainstineTokenizer` (`byte_fallback=True`, v2 JSON format) with zero external dependencies.
- **Measured pure-Python BPE throughput** (16,800-char synthetic text, `vocab_size=400`): `~0.010s` (`~1.64M chars/sec` on repetitive small corpus). On diverse multi-gigabyte corpora, pair counting becomes the bottleneck; a future optional native Rust backend (not installed in this minimal environment) can plug into the same JSON v2 vocabulary schema without breaking compatibility.

### 3.7 Reproducible Splits, Binary Shards & Checksums
- `split_documents_jsonl()` assigns identical normalized document hashes to the same split and asserts **zero train/val overlap (`overlap_documents == 0`)**, preserving source metadata in `train_docs.jsonl` and `val_docs.jsonl`.
- `prepare_sharded_dataset_from_splits()` preserves the Phase 2.1 `BSTNSHD1` binary shard header (`uint16` for `vocab_size <= 65,536`, `uint32` otherwise), surrounds each document with `<BOS>`/`<EOS>`, stores SHA-256 checksums per shard, and emits `manifest.json`, `manifest_train.json`, and `manifest_val.json`.
- `validate_dataset_dir()` verifies manifest schema, shard headers, file sizes, SHA-256 checksums, and token ID bounds.

---

## 4. Document-Boundary Attention Masking

With `isolate_documents=True`, `build_document_ids()` increments a document counter after every `<EOS>` token (each `<EOS>` belongs to the document it terminates). `CausalSelfAttention` masks out any key position `j` where `doc_id[j] != doc_id[i]`.

- **Default mode:** `isolate_documents=False` preserves standard causal attention.
- **Measured CPU overhead** (`colab_starter`, `batch_size=4`, `seq_len=128`):
  - Plain causal attention: **`190.45 ms`** per forward pass
  - Document-isolated attention (`isolate_documents=True`): **`194.02 ms`** per forward pass (**`+1.9%` overhead**)

---

## 5. Dataset CLI (`python -m brainstine.cli` / `brainstine-data`)

Available subcommands:
- `register` — Register a permitted dataset source in `registry.json`
- `import` — Stream-import TXT, JSON, JSONL, CSV (or resumable `--download-url`)
- `clean` — Clean a JSONL corpus stream
- `dedup` — Deduplicate exact + near-duplicate documents
- `evaluate` — Emit `quality_report.json` and `quality_report.md`
- `train-tokenizer` — Train Brainstine BPE tokenizer from JSONL
- `encode` — Stream-encode JSONL documents to token IDs
- `build-shards` — Split reproducibly and build verified binary shards + manifests
- `validate` — Validate manifests, headers, SHA-256 checksums, and token bounds

---

## 6. Testing Instructions

```bash
# Run full test suite (all Phases 1–3 tests)
pytest -v

# Check CLI help
python -m brainstine.cli --help
```

---

## 7. Remaining Limitations
- No large real-world educational corpus has been downloaded or pretrained yet.
- Pure-Python BPE training and MinHash deduplication are suited for KB–tens-of-MB corpora; multi-GB corpora should add optional native/compiled backends or sharded distributed preprocessing in Phase 4.
- Language detection without metadata uses a lightweight script heuristic (Latin/Cyrillic/Arabic/CJK/mixed), not a statistical language ID model.
- Google Colab GPU execution (`drive.mount`, CUDA FP16 AMP `GradScaler`) remains unverified until run inside a live Colab/Kaggle GPU runtime.
- Current model remains unpretrained; generated text only proves inference wiring.
