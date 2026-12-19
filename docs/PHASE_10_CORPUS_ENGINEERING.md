# Phase 10 — Corpus Engineering, Dataset Acquisition & Training-Data Readiness

## 1. Scope and Hard Constraints

Phase 10 preserves the existing `BrainstineLM` architecture (`5,853,184` parameters in `colab_starter`, `vocab_size=4096`), `BrainstineTokenizer v3`, special-token IDs, all prior phase modules, and the original Phase 6 SFT datasets (`data/instruction/brainstine_sft_train_cc0.jsonl` = 72 records, `brainstine_sft_val_cc0.jsonl` = 30 records).

No model pretraining, instruction fine-tuning, checkpoint generation, external LLM calls, paid APIs, or multi-GB downloads were performed.

## 2. Repository Baseline (Before Phase 10 Expansion)

| Artifact | Records | Unique Docs | Words | License / Provenance | Notes |
| --- | ---: | ---: | ---: | --- | --- |
| `data/pretraining/brainstine_general_cc0.jsonl` | 224 | 224 | 7,908 | `CC0-1.0` (`project_self_asserted`) | 20,502 tokens under baseline v3 tokenizer (18,268 train / 2,234 val). |
| `data/knowledge_open/wikipedia_cc_by_sa_4.jsonl` | 269 | 268 | 77,635 | `CC-BY-SA-4.0` (`verified_external`) | 1 exact duplicate (`Television show`, line 209 == line 201); full `pageid`/`revid`/URL provenance. |
| `data/brainstine_knowledge.db` | 492 docs | 492 | — | Mixed | Contains exact union of `brainstine_general_cc0` (224) + `wikipedia_cc_by_sa_4` (268); 0 extra unique docs. |
| `data/pilot/brainstine_edu_pilot_cc0.jsonl` | 48 | 46 | — | README-declared `CC0-1.0` | Contains intentional HTML/math/code/empty/duplicate test fixtures; missing per-record `license`. |
| `data/instruction/brainstine_sft_train_cc0.jsonl` | 72 | 72 | 3,694 | `CC0-1.0` | 17/20 `PHASE6_TASK_CATEGORIES` (missing `nlu`, `general_knowledge`, `instruction_following`). Untouched. |
| `data/instruction/brainstine_sft_val_cc0.jsonl` | 30 | 30 | 1,350 | `CC0-1.0` | 17/20 `PHASE6_TASK_CATEGORIES` (same 3 missing). Untouched. |
| Pre-existing `.bin` shards / `.pt` checkpoints / `tokenizer*.json` | 0 | 0 | 0 | — | None existed before Phase 10. |

## 3. Machine-Readable Source & License Approval Register

Stored at `data/registry/brainstine_source_register.json` (11 sources evaluated on `2026-12-19`):

| Source ID | License | Decision | Reason / Key Conditions |
| --- | --- | --- | --- |
| `brainstine_general_cc0` | `CC0-1.0` | `APPROVED` | Repository-authored educational corpus (`project_self_asserted`). |
| `wikipedia_en` | `CC-BY-SA-4.0` | `APPROVED` | Wikimedia Foundation Terms of Use; text only, ShareAlike + attribution retained. |
| `simple_wikipedia_en` | `CC-BY-SA-4.0` | `APPROVED` | Wikimedia Foundation Terms of Use; text only, ShareAlike + attribution retained. |
| `wikibooks_en` | `CC-BY-SA-4.0` | `APPROVED` | Wikibooks Copyrights / Wikimedia Terms of Use; text only, ShareAlike + attribution retained. |
| `pmc_oa_commercial_cc_by` | `CC-BY-4.0` (per-record) | `APPROVED` | Commercial-Use Allowed OA Subset (`CC BY` / `CC0` only); strict NC/ND rejection enforced. Not yet fetched. |
| `project_gutenberg_us_pd` | `Public-Domain` (U.S.) | `NEEDS_MANUAL_REVIEW` | U.S. PD text requires per-title international copyright review and PG wrapper stripping. |
| `fineweb_edu` | `ODC-By-1.0` | `NEEDS_MANUAL_REVIEW` | Multi-GB; underlying Common Crawl pages retain third-party copyrights. |
| `openwebmath` | `ODC-By-1.0` | `NEEDS_MANUAL_REVIEW` | Multi-GB; underlying Common Crawl pages retain third-party copyrights. |
| `arxiv_fulltext_bulk` | Variable | `NEEDS_MANUAL_REVIEW` | Metadata is CC0; default full-text license is non-exclusive only (requires per-article CC-BY/CC0 filter). |
| `openstax_modern_catalog` | `CC-BY-NC-SA-4.0` | `REJECTED` | Non-commercial restriction incompatible with Brainstine's permissive allowlist. |
| `common_crawl_raw` | Third-party copyright | `REJECTED` | No blanket copyright waiver for underlying web pages. |

ShareAlike (`CC-BY-SA-4.0`) sources are **never** relabeled as `CC0-1.0`.

## 4. Pipeline & Adapter Engineering

- **`brainstine/corpus_engineering.py`:**
  - `SourceRegisterEntry` & `SourceRegister`: machine-readable approval enforcement (`APPROVED` / `REJECTED` / `NEEDS_MANUAL_REVIEW`), strict `verified_external` evidence URL checks, non-commercial/ND rejection even on `per_record_variable` approved sources, and conversion to Phase 3 `DatasetRegistry`.
  - `build_download_plan`: pre-flight download byte cap, free-disk margin, and approval gate checks.
  - `LocalJSONLAdapter`: streaming validation, per-record license/provenance verification, full metadata preservation (`pageid`, `revid`, `revision_timestamp`, `source_url`, `attribution`, `share_alike_required`, `processing_history`), and persistent SHA-256 duplicate ledger (`load_seen_hashes` / `save_seen_hashes`).
  - `WikimediaAPIAdapter`: official MediaWiki API adapter with polite delay, hard byte cap, resume support, revision pinning, `exlimit=max`, and automatic batch clamping (`batch=1` for full text, `<=20` for `exintro=1`) so requested titles are not silently dropped.
  - `ProjectGutenbergAdapter` & `strip_project_gutenberg_wrapper`: strips trademarked PG headers/footers and attaches international copyright caveats.
  - `clean_educational_text` & `clean_corpus_stream_enhanced`: strips MediaWiki reference/see-also boilerplate and nav lines, normalizes wiki headings to Markdown, preserves math formulas, code indentation, lists, tables, and UTF-8 multilingual text.
- **`scripts/build_phase10_corpus.py`:** End-to-end reproducible pipeline supporting live bounded API fetch and offline `--no-fetch` reproduction.

## 5. Exact Built Phase 10 Pretraining Corpus Composition

Built into `data/corpus_phase10/` using **`BrainstineTokenizer v3`** (`vocab_size=4096`, `byte_fallback=True`, `vocab_sha256=4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`):

| Source | License | Provenance | Usable Docs | Train Tokens | Val Tokens | Rejected | Duplicates |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `brainstine_general_cc0` | `CC0-1.0` | `project_self_asserted` | 224 | 19,767 | 2,866 | 0 | 0 |
| `wikipedia_en` | `CC-BY-SA-4.0` | `verified_external` | 268 | 179,776 | 19,055 | 0 | 1 |
| `simple_wikipedia_en` | `CC-BY-SA-4.0` | `verified_external` | 208 | 90,895 | 9,409 | 0 | 0 |
| `wikibooks_en` | `CC-BY-SA-4.0` | `verified_external` | 18 | 3,944 | 1,464 | 0 | 0 |
| **Total** | **CC-BY-SA-4.0 + CC0-1.0** | — | **718** | **294,382** | **32,794** | **0** | **1** |

- **By license (total tokens):** `CC-BY-SA-4.0`: **304,543** tokens; `CC0-1.0`: **22,633** tokens.
- **Total shards:** `9` train shards + `2` val shards (`654,660` bytes total), exact manifest token match (`True`).
- **EOS document boundaries:** `646` train / `72` val (`document_isolation_ready=True`).
- **Split leakage:** `doc_overlap_count=0`, 16-token n-gram overlap `9 / 32,769` (`0.000275`), `leakage_detected=False`.
- **Stale tokenizer defense:** synthetic `format_version=2` manifest confirmed rejected by `verify_pretraining_dataset`.
- **Offline reproduction:** verified via `scripts/build_phase10_corpus.py --no-fetch`.

### Staged Token Milestones

| Milestone | Target Train Tokens | Actual Train Tokens | Status | Shortfall |
| --- | ---: | ---: | --- | ---: |
| `milestone_100,000_tokens` | 100,000 | 294,382 | **REACHED** | 0 |
| `milestone_1,000,000_tokens` | 1,000,000 | 294,382 | NOT REACHED | 705,618 |
| `milestone_5,000,000_tokens` | 5,000,000 | 294,382 | NOT REACHED | 4,705,618 |
| `milestone_20,000,000_tokens` | 20,000,000 | 294,382 | NOT REACHED | 19,705,618 |

## 6. Instruction Dataset Coverage (20/20 Categories)

Original Phase 6 files remain untouched (`72` train / `30` val). Phase 10 adds disjoint CC0-1.0 splits and builds combined `v2` files:

- `data/instruction/brainstine_sft_train_v2_cc0.jsonl`: **87 examples**, **20/20** categories (`+15`: `4 nlu`, `4 general_knowledge`, `4 instruction_following`, `2 math`, `1 multi_step_instruction`).
- `data/instruction/brainstine_sft_val_v2_cc0.jsonl`: **36 examples**, **20/20** categories (`+6`: `2 nlu`, `2 general_knowledge`, `2 instruction_following`).
- `data/instruction/brainstine_sft_eval_phase10_cc0.jsonl`: **6 independent held-out examples** (`nlu`, `general_knowledge`, `instruction_following`, `math`, `science`, `document_understanding`).
- **3-way leakage:** `0` prompt overlaps and `0` ID overlaps across `train_v2 <-> val_v2`, `train_v2 <-> eval_phase10`, and `val_v2 <-> eval_phase10`.
- **Keyword alignment:** `0` mismatches across all 27 new Phase 10 records.

## 7. Known Gaps & Next Steps for Milestone 2 (1M+ Tokens)

- Current `294,382` train tokens (~16x baseline) is sufficient for **smoke/pilot pretraining verification** on `colab_starter` (`5.85M` params), **not** for capable general-purpose language modeling (Chinchilla ~20 tokens/param suggests ~117M+ tokens for serious capability).
- Recommended next acquisition (zero paid services):
  1. Expand `simple_wikipedia_en` and `wikipedia_en` with full-text revision-pinned batches (polite rate limit) across more domains.
  2. Fetch a bounded `pmc_oa_commercial_cc_by` slice filtered strictly per article to `CC BY` / `CC0`.
  3. Complete per-title international copyright review for selected pre-1920 works via `ProjectGutenbergAdapter`.
- Hardware note: this workspace is CPU-only (`cuda_available=False`); GPU/Colab execution remains unverified.
