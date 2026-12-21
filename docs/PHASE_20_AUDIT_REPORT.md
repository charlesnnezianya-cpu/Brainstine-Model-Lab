# Brainstine Model Lab — Phase 20 Audit Report

**Audit Date (UTC):** 2026-12-21T13:30:14Z  
**Workspace Root:** `/app/applet` (Git repository `.git`: absent)  
**Authoritative Architecture Preserved:** `BrainstineLM` (`BrainstineConfig.colab_starter`, 5,853,184 params, Pre-Norm LayerNorm, 6 layers, 8 heads, d_model=256, d_ff=1024, context_length=256, vocab_size=4096, tied embeddings) + `tokenizer_v3` (`vocab_sha256=4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`)

---

## 1. Executive Audit Summary

Phase 20 audited every active layer of Brainstine Model Lab against actual files on disk, strictly separating **code/data defects repaired in Phase 20** from **missing external `.pt` checkpoints** and **historical Phase 18 benchmark artifacts**.

- **Query Integrity, Typo Robustness & Subject Routing:** Fixed conservative single-typo resolution (`"What is a plaant?"` -> `"What is a plant?"`, `"What is photosyntheesis?"` -> `"What is photosynthesis?"`, `"What is an atomm?"` -> `"What is an atom?"`) while keeping negative controls (`"What is a plan?"`, `"What is a call?"`, `"What is a star?"`, `"Who won the 2099 Martian Olympics?"`) untouched. All plant/botany variants retrieve `"Plant"` cleanly with zero `"Cell"` or `"Agriculture"` contamination and complete 17-field diagnostics.
- **SQLite Read-Path Mutation Defect Caught & Repaired:** Live HTTP probing revealed `KnowledgeDatabase._init_schema()` previously ran `_fts5_probe` creation/drop, `schema_meta` writes, and `general_knowledge` backfill updates on every read/CLI open, mutating `data/brainstine_knowledge.db` SHA-256 per query. Adding an in-memory FTS5 probe and read-only fast-path made `database_sha256` 100% invariant (`d57fe39d0b2f7cf6f70e5e169ca2222e9894fd59807ff959e13d1aab1c36bb5d`) across all queries.
- **Preview Server & UI Integration (`server.ts`, `src/App.tsx`):** Replaced hardcoded stale Phase 7 status strings with real disk inspection of `.pt` checkpoints and SQLite KnowledgeEngine health, routed `chat`/`tutor` requests via `KnowledgeEngine` (`/v1/knowledge/ask` or `knowledge_cli`), and surfaced `"Interpreted as: ..."` when normalization occurs.
- **Phase 19 Corpus Snapshot Integrity:** Restored missing `data/corpus_phase19_v1/shards/splits/train_docs.jsonl` (`5,888` documents; `3,645` original JSONL records + `2,243` lossless decoded `wikipedia_en` shard records matching `.dedup_ledger.sqlite` 5,888/5,888 with valid `CC-BY-SA-4.0` `source_url`), preserving immutable `manifest.json` SHA-256 (`9e944f545e89356cdd0b4705722cc4873bcee310f4f49b9cc198fd8d0584b5db`). Verified `49/49` canonical subjects covered, `0` doc overlap across splits, and clean held-out leakage checks across both `NEURAL_COMPETENCE_SUITE_V2` (`32`) and `EXTENDED_NEURAL_COMPETENCE_SUITE` (`37`).
- **Neural Checkpoints vs Code Distinction:** Zero `.pt` files exist anywhere in this container (`artifacts/runs/` and `artifacts/evals/phase18_15domain_benchmark.json` are absent external artifacts). All `7` failures across the `255`-test suite stem strictly from these missing external `.pt`/Phase-18 files (`6` failures) or a Phase 16 test expecting legacy `"corpus_phase16_v1"` string in `notebooks/brainstine_track02_colab.ipynb` (`1` failure). Code-level tests pass `100%` (`240 passed`, `8 skipped`, `0 code failures`).

---

## 2. Detailed Issue Classification

See `docs/PHASE_20_ISSUE_REGISTER.json` for machine-readable severity and resolution metadata across all 8 tracked findings (`P20-01` through `P20-08`).

## 3. Colab GPU Readiness & Next Action

`notebooks/brainstine_track02_colab.ipynb` was repaired (`manifest['tokenizer']['vocab_sha256']`, optional missing anchor fallback, strict CUDA fail-fast guard, and explicit epoch vs unique-token accounting) and verified via `--verify-only` preflight (`track03_p19_colab_gpu_v1`) plus full code-cell execution in CPU safe mode. GPU neural training must be executed by the user on a Colab GPU runtime (`START_TRACK02_GPU = True`).
