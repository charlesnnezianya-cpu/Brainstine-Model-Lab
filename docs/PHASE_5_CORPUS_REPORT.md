# Brainstine Model Lab — Phase 5 Corpus & Reasoning Suite Expansion Report

**Generated (UTC):** `2026-12-24`  
**Accounting Policy:** Strictly separates **Main Pretraining Corpus unique train tokens**, **Secondary STEM Corpus tokens**, **Reasoning Suite verified items**, **Retrieval Knowledge DB documents**, and **Multimodal media samples/bytes**. Repeated epochs, validation/test tokens, upsampled curriculum mixtures, retrieval docs (`data/knowledge_open/`), and non-text media are **never** counted as unique training tokens.

---

## 1. Corpus Audit & Reconciled Counts

| Track / Artifact | Prior Verified Baseline | Phase 5 Verified Addition | Combined Verified Total | Target Milestone | Honest Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Main Corpus (`train` unique tokens)** | `12,557,352` | **`+1,942,368`** | **`14,499,720`** | `100,000,000` | In progress (`shortfall = 85,500,280`) |
| **Main Corpus (`val` isolated tokens)** | — | `+74,323` | `74,323` (Phase 5 val) | — | Valid & isolated (`0` leakage) |
| **Secondary STEM Corpus (`train + val`)** | `63,071` | **`+21,987`** (`17,684` train / `4,303` val) | **`85,058`** | `20,000,000` | Rate-limited by Wikimedia (`429`; `shortfall = 19,914,942`) |
| **Reasoning Suite (unique items)** | `3,200` | **`+1,000`** | **`4,200`** (`2,940` train / `630` val / `630` test_ood) | `4,000` stretch | **Reached (`4,200 >= 4,000`, `0` overlap)** |
| **Derived Curriculum Mixture (`corpus_phase5_curriculum`)** | `—` | `2,640,120` scheduled train tokens | Derived replay mixture (`+0` unique corpus tokens) | — | Validated & isolated V3 `val`/`test` |

---

## 2. Provenance, Licensing & Integrity Checks

1. **`data/corpus_phase5/` (`34` new deduplicated documents):**
   - **Sources:** `30` live `en.wikipedia.org` (`CC-BY-SA-4.0`) STEM/computing/economics/history articles + `4` live `gutenberg.org` (`Public-Domain`) classic science & logic texts (*The Chemical History of a Candle*, *How We Think*, *A System of Logic*, *Treatise on Light*).
   - **Integrity:** `docs_sha256 = d8b29ee91b4e4a21589c2ff221ad7bbf0d0b1323317ebf3accc6122bd569ddcb`, `shards_valid = true`, `leakage_detected = false` (`check_split_leakage` 16-gram + doc-level checks against all Phase 1–4 corpora).
   - **Rate-Limit Disclosure:** Additional Wikimedia Commons/Wikipedia requests encountered `HTTP 429` after sustained outbound requests; `scripts/expand_phase5_corpora.py` halted cleanly on `429` without fabricating sources or duplicating prior documents.
2. **`data/corpus_phase5_secondary/` (`8` new deduplicated documents):**
   - **Source:** `simple.wikipedia.org` (`CC-BY-SA-4.0`, mathematics & physics primers).
   - **Integrity:** `docs_sha256 = 9969b97f27a8d9a37420b1b87939c84aa1f85ff7da73a22154564dc1ec838d16`, `shards_valid = true`, `leakage_detected = false`.
3. **`data/reasoning_suite_phase5/` (`4,200` unique verified items):**
   - Preserves all `3,200` Phase 3 items untouched and adds `1,000` verified parametric items prioritizing underrepresented domains (`planning`, `explanation_generation`, `pattern_recognition`) across all `13` domains.
   - `cross_split_overlap`: `{"train_vs_val": 0, "train_vs_test_ood": 0, "val_vs_test_ood": 0}`; `phase2_eval_prompt_leakage = 0`.
