# Brainstine Model Lab — Prioritized Next Development Steps

**Audit Date:** 2026-12-22  
This roadmap directly addresses the verified gaps, missing artifacts, failing tests, and misleading status endpoints found during the read-only audit.

---

## Priority 1 — Restore Verification Environment & Fix Code/Export Bugs

1. **Install/restore a Python environment with `torch`, `pytest`, and `numpy`** (or run verification in Google Colab / a container with `pip`) so all 22 direct-torch and 9 pytest-based test files can actually execute.
2. **Fix the broken top-level export `AUTHORITATIVE_CORPUS_TARGET_TOKENS`** in `brainstine/__init__.py` (currently fails `tests/test_corpus_target_10b.py` and `tests/test_phase15_pipeline.py` with `ImportError`).
3. **Decouple `brainstine/corpus_engineering.py` and `data_pipeline.py` from `torch`** (lazy-import `dataset.py`) so corpus verification, hashing, and reporting work in pure Python without PyTorch.
4. **Update stale parameter count docstrings** in `brainstine/frontier_lm.py` (`:9`, `:218`, `:234`, `:671`) and `brainstine/frontier_audio.py` (`:7`), and decide whether `moe_200b` should default to `5A` (`19.25B` active) instead of `8A` (`28.45B` active).

---

## Priority 2 — Reconcile Corpus State, Rebuild Shards & Restore Knowledge DB

5. **Clean up and reconcile `data/corpus_v2_20m/`:**
   - Remove the leftover partial file `data/corpus_v2_20m/shards/train_0019.bin.tmp` (`1,572,892` B).
   - Either recover the missing `2,917` train docs (`8,849,320` tokens) or regenerate `corpus_manifest.json` / `split_manifest.json` from the verified `3,287` on-disk train docs (`12,752,014` V3 tokens) so manifests never lie about disk contents.
   - Re-tokenize and rebuild all `.bin` shards (train/val/test) and verify shard SHA-256s.
6. **Reconcile the `1,367,079`-token C1B discrepancy** between `data/corpus_1b_v1/manifest_1b_progress.json` (`3,333,379` tokens / 775 docs) and `docs/MAJOR_TRAINING_EXECUTION_REPORT.json` (`4,700,458` tokens / 1,038 docs), and archive immutable `.bin` shards + SQLite dedup ledgers in persistent storage (e.g., Google Drive / object storage) rather than relying on ephemeral container disk.
7. **Train and persist `tokenizer_v4.json`** (leading-space BPE) alongside the preserved production `tokenizer_v3.json` so V3 vs V4 comparisons can be reproduced cleanly at GPU scale.
8. **Populate `data/brainstine_knowledge.db`** from permitted open docs (`data/knowledge_open/*.jsonl`) and re-run `tests.test_knowledge_regression` and `tests.test_general_intelligence` until 0 failures.

---

## Priority 3 — Fix Backend & Frontend Honesty Gaps

9. **Fix `server.ts` `/api/readiness`:** Compute `knowledge_engine_ready` from actual `document_count > 0` in `data/brainstine_knowledge.db`, **not** `fs.existsSync(knowledgeDbPath)`.
10. **Add `GET /api/models/registry`** serving `docs/FRONTIER_MULTIMODAL_REGISTRY.json` and real on-disk checkpoint/corpus stats (reading current `corpus_v2_20m` state rather than hardcoding stale Phase 19 text).
11. **Update `src/App.tsx`** to display accurate status (empty Knowledge DB warning when `document_count === 0`, actual corpus verification counts, and registry models marked `untrained` until real checkpoints exist) instead of hardcoded `(5.85M params)` / `Pre-Norm LayerNorm` / `GELU FFN`.

---

## Priority 4 — Real GPU Pretraining (Realistic Scale First)

12. **Do NOT attempt 70B Dense or 200B MoE training yet.** Both exceed single A100-80GB VRAM by >13× (`1,052 GiB` / `2,983 GiB` static BF16 AdamW) and require far more verified tokens than the `12.75M` on disk today.
13. **Execute `notebooks/brainstine_scaling_49subjects_colab.ipynb` on a Colab GPU (T4/L4/A100)** using `dense_dev_medium` (`13.97M`) or `colab_125m` (`78.66M`) on the verified 49-subject corpus — save **both** the executed notebook outputs (`execution_count` populated) and checksummed checkpoints to persistent storage.
14. **Decide V3 vs V4 tokenizer promotion** strictly from the GPU-scale held-out BPB, non-space perplexity, pure-space prediction rate, and 49-subject neural-only benchmark (`0/55` baseline to beat).
15. **Scale verified open-license text corpus** toward 100M → 250M → 1B+ unique tokens with persistent SHA-256 ledgers before training `BrainstineLMv2 4B` or larger MoE tiers.

---

## Priority 5 — Real Multimodal Data & Persistent Git History

16. **Ingest real licensed multimodal data** (Wikimedia Commons images/video, Met Open Access, LibriSpeech, Common Voice, FMA/Musopen) with real SHA-256/license tracking in `MultimodalDatasetRegistry` before claiming any multimodal training progress.
17. **Initialize Git with a remote backup** (and external artifact storage for `.pt` checkpoints and `.bin` shards) so container restarts never wipe history, `artifacts/`, or corpus splits again.
