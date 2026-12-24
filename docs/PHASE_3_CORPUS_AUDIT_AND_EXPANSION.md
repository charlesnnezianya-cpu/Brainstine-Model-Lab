# Brainstine Model Lab — Phase 3 Corpus Audit & Expansion Report

**Tokenizer:** Tokenizer V3 (`data/corpus_phase10/tokenizer_v3.json`, `vocab_size=4096`, `vocab_sha256=4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`)  
**Accounting Rule:** Only **materialized, checksum-verified, deduplicated `.bin` shard tokens on disk** count toward token milestones. Items in QA/reasoning suites are counted separately as **items**, never as tokens.

## 1. Reconciliation of Previously Reported Counts vs Disk Reality

| Directory | Manifest Claim (historical) | Materialized `.bin` Shards on Disk | Actual Verified Unique Tokens on Disk | Status |
| :--- | ---: | ---: | ---: | :--- |
| `data/corpus_v3_curated/` | `~9.53M` train | `24` `.bin` shards | `9,534,881` train / `578,965` val / `845,279` test (`2,534` train docs) | **Verified baseline** (`manifest_sha256=848354fa...bff8c`) |
| `data/corpus_v2_20m/` | `~20M` | `0` `.bin` shards (`3,287` JSONL lines) | `2,533` overlap V3; **`754` unique `v2-only` docs** | **Materialized in Phase 3 delta below** |
| `data/corpus_phase19_v1/` | `21,674,599` train | `0` `.bin` shards, `0` JSONL docs | `0` on disk | **Manifest-only (not present locally)** |
| `data/corpus_phase18_v1/` | `~3.52M` | `0` `.bin` shards | `0` on disk | **Manifest-only** |
| `data/corpus_phase16_v1/` | `~2.72M` | `0` `.bin` shards | `0` on disk | **Manifest-only** |
| `data/corpus_phase14/` | `~304K` | `0` `.bin` shards | `0` on disk | **Manifest-only** |
| `data/corpus_phase10/11/13` | `~294K` | `0` `.bin` shards | `0` on disk | **Manifest-only** |

> **Honest Reconciliation:** Prior reports referencing "~40M tokens" reflect cumulative historical manifests (mostly `corpus_phase19_v1` + `v3_curated` + `phase18` + `phase16`), NOT materialized shards currently present in this 4 GiB tmpfs container.

## 2. Main Training Corpus Expansion (`100M` Target — **NOT REACHED**)

Pipeline: `scripts/expand_phase3_corpus.py` (`mode="main"`).  
Manifest: `data/corpus_phase3/expansion_manifest.json`.

- **Deduplication against V3:** Scanned `3,287` docs in `data/corpus_v2_20m/splits/train_docs.jsonl` against `2,534` V3 train docs (`2,533` overlap skipped; **`754` unique new docs** retained).
- **Sources & Licenses:** `project_gutenberg_pd`: `746` (`Public-Domain`), `wikipedia_en`: `7` (`CC-BY-SA-4.0`), `wikibooks_en`: `1` (`CC-BY-SA-4.0`). Explicit CC-BY-SA-4.0 attribution recorded.
- **Materialized Shards (`data/corpus_phase3/shards/`, `valid=True`):**
  - `train`: `7` shards, **`3,022,471` verified NEW unique tokens**
  - `val`: `1` shard, **`160,630` verified tokens**
  - `phase3_new_docs.jsonl` SHA-256: `ac8e0a6af23ca7b987d3a7b1e550366bb21674832499ef656251ebe580f5696a`
  - `shards/manifest.json` SHA-256: `83256a319e55eeb695cbe3eb1b64df6fe7625a1813bdd89c8da2d12e3808cba9`
- **Combined Verified Unique Materialized Train Tokens (`V3 + Phase 3 delta`):** **`12,557,352`** (`3,288` unique docs).
- **100M Milestone Status:** **NOT REACHED** (`target_reached=false`, honest shortfall = **`87,442,648` tokens**).
- **Why capped here:** This container runs on a `4.0 GiB` shared tmpfs RAM filesystem (`~1.4 GiB` available, `0 B` swap). Materializing `100M` tokens (`~700–800 MiB` JSONL + binary shards) requires Google Colab Drive or external persistent storage; `scripts/expand_phase3_corpus.py` and `notebooks/brainstine_phase_3_training.ipynb` support running the remaining expansion there.

## 3. Secondary Corpus Expansion (`20M` Initial / `50M` Stretch — **NOT REACHED**)

Pipeline: `scripts/expand_phase3_corpus.py` (`mode="secondary"`). Logically isolated from Main Corpus (`duplicates_skipped_vs_main=0`, zero double-counting).  
Manifest: `data/corpus_phase3_secondary/expansion_manifest.json`.

- **Live Acquisition Source:** Simple English Wikipedia API (`CC-BY-SA-4.0`, single-title extract requests).
- **Documents Acquired:** `9` fresh docs (`mathematics`: `7`, `physics`: `2`).
- **Materialized Shards (`data/corpus_phase3_secondary/shards/`, `valid=True`):**
  - `verified_train_tokens`: **`21,293`**
  - `verified_val_tokens`: **`592`**
  - Total verified secondary tokens: **`21,885`**
  - `docs_sha256`: `4860cf6a659d5fd03ba780c6cf419edadfcca56af4d74f932af99bba1684689b`
  - `shards_manifest_sha256`: `d2dacd93a2fa9ceb4c18d95a67577cf41e21d6483cc960236a52e353e42a4e79`
- **Other On-Disk Secondary Candidate:** `data/knowledge_open/` (`528` JSONL lines, `1.32 MiB`, unsharded in Phase 3).
- **Milestone Status:** **NOT REACHED** (`milestone_20m_reached=false`, `milestone_50m_reached=false`, honest shortfall to `20M` = **`19,978,115` tokens**).

## 4. Smaller Collection Expansion (`3,000` Initial / `4,000` Stretch — **`3,000` MILESTONE REACHED**)

- **Identified `<2,000` Collection:** `data/reasoning_suite_v1/` (`513` items across `13` domains; preserved untouched).
- **Expanded Suite:** `data/reasoning_suite_phase3/` (`scripts/expand_phase3_reasoning_suite.py`, seed `20260303`).
- **Unit of Measurement:** `verified_reasoning_items_NOT_text_tokens`.
- **Totals:** **`3,200` unique verified items** (`train=2,240`, `val=480`, `test_ood=480`).
- **Origin Transparency:** `preserved_v1_items=513`, `programmatic_parametric_verified_items=2,687`.
- **Isolation Audits:** `cross_split_overlap={train_vs_val: 0, train_vs_test_ood: 0, val_vs_test_ood: 0}`, `phase2_eval_prompt_leakage=0`.
- **Split SHA-256 Checksums:**
  - `train.jsonl`: `e7bf4e5452d9ac8ee94fb43a70a70d8b8f13dcaaee33026fd95a36e8c67c3711`
  - `val.jsonl`: `3f7e0bdd186e2420b7429228157df6ef2f99eda920f1c2cf8e6b601f7e9a985b`
  - `test_ood.jsonl`: `87660bf01940b1a85e8d4012caabb15a56b91e55402a6bf25af94a75b28a5ee0`
- **Milestone Status:** **`initial_milestone_3000_reached=true`**; `stretch_milestone_4000_reached=false` (`800` items to stretch goal).
