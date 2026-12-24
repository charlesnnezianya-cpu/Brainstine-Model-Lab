# BrainstineLM Phase 1 — Corpus Verification & Coverage Audit

**Active Training Corpus:** Curated V3 (`data/corpus_v3_curated/`)  
**Tokenizer:** Production Tokenizer V3 (`data/corpus_phase10/tokenizer_v3.json`, `vocab_size=4096`, `vocab_sha256=4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`)  
**Shard Manifest SHA-256:** `848354fab4e46acb652cf567175387716ca3001e37fd9dd24edcdad4955bff8c`

---

## 1. Curated V3 Shard & Leakage Verification

All `24` `BSTNSHD1` `uint16` shards were materialized from `data/corpus_v3_curated/splits/*.jsonl` and validated with exact SHA-256 parity against `manifest.json`:

| Split | Tokens | Shards | Documents | Three-Way Doc Overlap | Eval Suite Overlap (`37` prompts) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | `9,534,881` | `20` | `2,534` (`49` subjects) | `0` | `0` (`clean=True`) |
| `val` | `578,965` | `2` | `163` | `0` | — |
| `test` | `845,279` | `2` | `257` | `0` | — |

- **16-gram shard overlap audit (`train` vs `val`, `100,000` sampled n-grams each):** `31` boilerplate matches (`0.031%`, `leakage_detected=False`).
- **Document isolation:** Enabled (`isolate_documents=True`, `mask_cross_document_targets=True`).
- **Unshuffled split-prefix composition (`32` batches, `16,512` shard tokens):**
  - `val` prefix: `{'project_gutenberg_pd': 16512}` (`5` docs, subject `['philosophy']`).
  - `test` prefix: `{'project_gutenberg_pd': 16512}` (`4` docs, subject `['literature']`).

---

## 2. Training Subject Distribution (`49` Subjects in `train_docs.jsonl`)

Total verified records: `2,534` documents, `9,534,881` tokens across `49` subjects.

### Top 5 Subjects by Token Count
| Subject | Tokens | Documents |
| :--- | ---: | ---: |
| `mathematics` | `375,178` | `97` |
| `mechanical_engineering` | `283,054` | `71` |
| `psychology` | `282,082` | `66` |
| `statistics` | `279,995` | `78` |
| `programming` | `265,121` | `66` |

### Bottom 5 Subjects by Token Count
| Subject | Tokens | Documents |
| :--- | ---: | ---: |
| `political_science` | `110,518` | `24` |
| `writing` | `108,435` | `24` |
| `philosophy` | `106,244` | `24` |
| `general_knowledge` | `99,968` | `25` |
| `law_civics` | `96,089` | `24` |

---

## 3. Exact Unique Corpus Coverage (Epoch `0`, `seed=42`)

Measured by `compute_corpus_coverage()` from `scripts/run_phase1_language_training.py`:

| Coverage Metric | Step `400` (`800` micro-steps) | Step `2,000` (`4,000` micro-steps) | Change |
| :--- | ---: | ---: | ---: |
| Total corpus tokens (`train`) | `9,534,881` | `9,534,881` | — |
| Total full windows (`seq_len=128`) | `73,913` | `73,913` | — |
| Batches per epoch (`batch_size=4`) | `18,479` | `18,479` | — |
| Epochs started | `1` | `1` | — |
| Unique windows seen | `3,200` (`4.33%`) | `16,000` (`21.65%`) | `+12,800` (`+17.32 pp`) |
| Unique window tokens covered | `409,600` (`4.30%`) | `2,048,000` (`21.48%`) | `+1,638,400` (`+17.18 pp`) |
| **Repeated window tokens** | **`0`** | **`0`** | **`0`** |
| Unique documents touched | `1,556 / 2,534` (`61.40%`) | `2,369 / 2,534` (`93.49%`) | `+813` (`+32.09 pp`) |
| Unique subjects touched | `49 / 49` | `49 / 49` | `100%` |

### Unique Tokens Exposed by Source

| Source | Total Corpus Tokens | Unique Exposed @ Step `400` | Unique Exposed @ Step `2,000` | Share of Source Seen |
| :--- | ---: | ---: | ---: | ---: |
| `wikipedia_en` | `6,382,798` | `274,760` | `1,385,111` | `21.70%` |
| `project_gutenberg_pd` | `1,713,945` | `74,924` | `371,579` | `21.68%` |
| `arxiv_open_abstracts` | `1,172,009` | `51,601` | `250,292` | `21.36%` |
| `simple_wikipedia_en` | `171,265` | `7,737` | `37,344` | `21.80%` |
| `wikibooks_en` | `94,864` | `3,778` | `19,674` | `20.74%` |

---

## 4. Additional Repository Data Assets (Audited, Not Mixed Into Curated V3 Shards)

The following files exist on disk and were kept separate from Phase 1 foundational pretraining shards:

| File | Records (Lines) | Size (Bytes) | Role |
| :--- | ---: | ---: | :--- |
| `data/instruction/brainstine_sft_train_v2_cc0.jsonl` | `87` | `69,986` | Instruction tuning (later SFT stage) |
| `data/instruction/brainstine_sft_val_v2_cc0.jsonl` | `36` | `28,354` | Instruction validation |
| `data/instruction/brainstine_sft_train_cc0.jsonl` | `72` | `56,840` | Legacy SFT train split |
| `data/instruction/brainstine_sft_val_cc0.jsonl` | `30` | `23,795` | Legacy SFT val split |
| `data/instruction/brainstine_sft_train_phase10_cc0.jsonl` | `15` | `13,146` | Phase 10 SFT train slice |
| `data/instruction/brainstine_sft_eval_phase10_cc0.jsonl` | `6` | `4,572` | Phase 10 SFT eval slice |
| `data/instruction/brainstine_sft_val_phase10_cc0.jsonl` | `6` | `4,559` | Phase 10 SFT val slice |
| `data/pretraining/brainstine_general_cc0.jsonl` | `224` | `72,883` | Small CC0 general pretraining seed |
| `data/knowledge_open/wikipedia_cc_by_sa_4.jsonl` | `269` | `697,454` | Wikimedia CC-BY-SA-4.0 snapshot |
| `data/knowledge_open/simple_wikipedia_cc_by_sa_4.jsonl` | `209` | `569,146` | Simple Wikipedia CC-BY-SA-4.0 snapshot |
| `data/knowledge_open/wikibooks_cc_by_sa_4.jsonl` | `18` | `38,900` | Wikibooks CC-BY-SA-4.0 snapshot |
| `data/knowledge_open/phase14_wikimedia_snapshot.jsonl` | `32` | `82,826` | Phase 14 Wikimedia snapshot |

---

## 5. Distance to Production Corpus Targets

Long-range repository targets remain **unchanged**:
- **Local materialized Curated V3 train corpus:** `9,534,881` tokens (`0.95%` of `1B` milestone, `0.019%` of `50B+` target).
- **Phase 1 tokens seen through Step `2,000`:** `2,047,458` tokens (`21.48%` of Epoch `0` unique windows).
- **Legacy `data/corpus_v2_20m/shards/`:** Not materialized on this container's disk (causes `test_first_lm_training_workflow.py::test_real_corpus_preflight_and_three_way_leakage` to skip/fail if invoked against V2 shards; Curated V3 is the authoritative Phase 1 dataset).
