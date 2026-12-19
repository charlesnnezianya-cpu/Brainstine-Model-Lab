# Brainstine Internal Knowledge Engine — Root-Cause Repair & Expansion Report

## 1. Executive Summary

This report documents the root-cause diagnosis, engineering fixes, open-license corpus expansion, regression tests, and retrieval benchmarks completed for Brainstine's self-contained Internal Knowledge Engine (`./data/brainstine_knowledge.db`).

Before repair, asking **"What is science?"** returned passages about arithmetic, measurement, and unit consistency alongside unrelated topic tags (`plates`, `atmosphere`, `basins`). The corpus contained only 224 documents (~224 chunks, ~7,940 words) with missing foundational articles for `Science`, `Law`, `Fertilization`, `Television`, `Episode`, `Artificial intelligence`, `Mathematics`, and `Scientific method`.

After repair and expansion:
- **`./data/brainstine_knowledge.db`** contains **492 documents**, **1,099 searchable chunks**, **85,590 words**, and **4,967 noise-filtered topic relations** across **18/18 registered categories** (`coverage_ratio: 1.0`, `fts_in_sync: true`, `integrity_ok: true`).
- **10/10 required target questions** return `evidence_status: "sufficient"`, `answer_mode: "extractive_only"`, exact canonical definitions with verbatim lead sentences, and full `CC-BY-SA-4.0` provenance (`wikipedia_en` + article URL).
- **Production-DB IR benchmark (19 labelled queries):** `bm25_only` achieved **P@1 = 1.0000, P@3 = 0.4561, R@3 = 0.9474, Hit@3 = 1.0000, MRR = 1.0000**; `bm25_plus_tfidf` achieved **P@1 = 1.0000, P@3 = 0.4386, R@3 = 0.9298, Hit@3 = 1.0000, MRR = 1.0000**.
- **30/30** stdlib `unittest` tests pass (`test_knowledge_engine.py`, `test_general_intelligence.py`, `test_knowledge_regression.py`).

## 2. Root Causes Identified

1. **Unbounded OR-based FTS5 scoring & inflated relative BM25 normalization:** Dividing BM25 by the top hit forced weak incidental single-word matches to `bm25_score = 1.0`, allowing arithmetic/unit-consistency passages mentioning `"science"` in passing to pass as high-confidence definitions.
2. **Accidental `subject`-column term matches:** `matched_terms` counted hits from the internal `subject` metadata (e.g., `earth_science`), even when the query concept barely appeared in the passage body.
3. **Auto-generated keyword title false positives:** Comma-separated fallback titles such as `"heat, never, law"` matched substring title checks and earned `title_match = 0.85` for bare `"What is law?"`.
4. **Regex greediness bug in `_DEF_QUERY_RE`:** The optional article group `(?:a|an|the)?\s*` lacked a trailing space requirement inside the optional group, causing `"What is artificial intelligence?"` to strip `"a"` from `"artificial"` (`"rtificial intelligence"`), and similarly breaking words starting with `a`, `an`, or `the` (e.g., `"thermodynamics"`).
5. **Destructive stemming collisions:** `fertilization` needed clean separation from `fertility`, while 4-letter simple plurals such as `"laws"` were left unstemmed so `"law"` failed to match `"Newton's laws of motion"`.
6. **No definitional sentence gate or lead-sentence preference:** Extractive answers did not verify whether a sentence genuinely defined the target concept, and subordinate concessive sentences (`"While..."`, `"Although..."`) or modified subjects (`"Modern science..."`, `"Religious law..."`) could outrank canonical lead definitions.
7. **Noisy `topic_relations` graph & loose `LIKE` lookups:** `get_related_topics()` used substring `LIKE '%stem%'` queries, and `extract_topic_relations()` indexed filler verbs/adverbs, participles, and internal underscore subject keys (`earth_science`, `history_civics`). Conversely, `"science"` and `"scientific"` had been over-filtered in `_RELATED_NOISE_WORDS`.
8. **Missing PDF parser fallback (`5/6` imports):** The legacy minimal PDF fixture omitted `/Font`, `xref`, and `trailer`, and `extract_text_from_pdf()` raised immediately whenever an optional third-party reader (`pypdf`/`PyPDF2`/`fitz`) threw a parse error instead of falling back to the built-in FlateDecode parser.
9. **Corpus gaps:** The initial 224-document CC0 database lacked canonical entries for `Science`, legal `Law`, biological `Fertilization`, `Television`, `Episode`, `Artificial intelligence`, `Mathematics`, and `Scientific method`.

## 3. Files & Functions Modified

- **`brainstine/knowledge.py`**:
  - `_DEF_QUERY_RE`: fixed optional article group to `(?:(?:a|an|the)\s+)?`.
  - `_stem_light()`: separated `fertilization` from `fertility`; added safe 4-letter plural singularization (`laws -> law`).
  - `_extract_definition_target()`, `_phrase_regex()`, `_sentence_is_definitional()`, `_best_definition_signal()`, `_classify_passage_sense()`: added definition extraction, secondary-clause trimming, connector-tolerant phrase matching, head-noun title matching (for `"television episode"` → `Episode`), and polysemy sense classification.
  - `KnowledgeRetriever.search()`: added `preferred_categories`/`preferred_subjects`, Stage 1b exact-title lookup, saturated absolute+relative BM25 scoring, body-only `matched_terms`, comma-title penalty, incidental-mention penalty, ordinal-normalized scientific-law title matching (`0.82`), and calibrated `retrieval_confidence` capped at `0.96`.
  - `_select_best_evidence_sentences()`: boosted canonical unmodified lead definitions (`chunk_index == 0`, `s_idx == 0`) and demoted concessive openings and incidental mentions.
  - `KnowledgeEngine._evaluate_sufficiency()` & `_build_extractive_answer()`: strict definition gates (`title_match >= 0.80` for strong title match), empty evidence/sources/related topics on `insufficient_evidence`, sense-separated output for multi-sense matches, and DB-backed disambiguation note for bare `"What is law?"`.
  - `_RELATED_NOISE_WORDS`, `_is_valid_topic_term()`, `_clean_rel_term()`, `extract_topic_relations()`, `get_related_topics()`: removed underscore keys, adverbs (`-ly`), filler verbs/participles, and replaced `LIKE '%stem%'` with exact normalized matching scoped to `evidence_doc_ids`.
  - `extract_text_from_pdf()`: fixed operator/stream parsing and added fallback to the pure-Python FlateDecode parser when optional third-party PDF libraries fail on unencrypted PDFs (still rejecting missing `%PDF`, `/Encrypt`, and image-only PDFs).
- **`brainstine/task_router.py`**: added `preferred_subjects` and `is_ambiguous` to `RoutingDecision`; refined category/subject routing for TV/episodes, AI/computers, math, legal vs scientific laws.
- **`brainstine/platform.py`**, **`brainstine/knowledge_cli.py`**, **`brainstine/deployment.py`**: passed routed `preferred_categories`, `preferred_subjects`, and `top_k` into `KnowledgeEngine.answer()` and search endpoints.
- **`scripts/expand_knowledge_corpus.py`**: reproducible offline Wikipedia MediaWiki API fetcher & incremental ingester with Wikimedia-compliant `User-Agent`, batch size 10, polite pacing, retry/backoff on HTTP 429/5xx, full revision provenance logging, and `rebuild_all_topic_relations()`.
- **`tests/test_knowledge_engine.py`**: upgraded `_build_minimal_pdf()` to emit valid PDF 1.4 with `/Font`, `xref`, `trailer`, and `startxref`.
- **`tests/test_knowledge_regression.py`**: added 8 regression tests covering all 10 required queries, synthetic anti-incidental-match gates, PDF fallback under simulated `pypdf` failure, polysemy disambiguation, and production DB integrity/coverage.

## 4. Retrieval Engine Changes

Candidate discovery retains OR-based FTS5 discovery (plus Stage 1b exact-title supplementation) so recall stays high, while ranking and sufficiency apply strict precision controls:
- BM25 saturation (`raw / (raw + 2.5)`) blended with relative ranking prevents weak single-word hits from becoming `1.0`.
- `matched_terms` is strictly computed from `title`, `heading`, and `text` (never `subject` column accidents).
- Definition questions require both term coverage and genuine definitional sentence or strong non-keyword title evidence.
- Confidence scores are capped at `0.96` for extractive retrieval and capped at `0.32` for non-definitional incidental matches.

## 5. Sufficiency Evaluation Changes

`KnowledgeEngine._evaluate_sufficiency()` now distinguishes:
- **`sufficient`**: genuine definitional sentence (`definition_match` and `term_coverage >= 0.80`) or strong non-keyword title match (`title_match >= 0.80`, excluding physics-sense hits for bare `"law"`).
- **`partial`**: weaker definition evidence or ambiguous bare term returning 2+ distinct meanings without a single umbrella definition.
- **`insufficient`**: weak/incidental matches or missing topics. When `insufficient`, `answer_mode` is `"insufficient_evidence"` and `retrieved_evidence`, `sources`, and `related_topics` are cleared to `[]`.

## 6. Category Routing Changes

All 18 canonical `DEFAULT_KNOWLEDGE_CATEGORIES` are preserved for backward compatibility with `tests/test_general_intelligence.py`. Finer routing uses soft `preferred_categories` and `preferred_subjects` (so routing boosts relevant domains without hard-blocking valid cross-domain answers):
- Science / scientific method → `science_discoveries` (`science`, `earth_science`, `astronomy`)
- Television / episodes → `films_television`, `entertainment_pop_culture` (`films_television`, `television`)
- Artificial intelligence / computers → `technology_cs` (`computer_science`, `computing_concepts`)
- Mathematics → `mathematics`
- Bare `"What is law?"` → marked `is_ambiguous = True`, preferring `literature_philosophy` (`law`, `civics_law`, `law_civics`) while also acknowledging `physics_chemistry`; named scientific laws (`"Newton's first law of motion"`) prefer `physics_chemistry`.

## 7. Related-Topics Graph Repair

Legacy noisy relations were completely wiped and rebuilt across all 492 documents via `rebuild_all_topic_relations()`, yielding **4,967** clean edges (`entity_count: 1,179`). Examples after repair:
- `What is science?` → `['scientific', 'knowledge', 'sciences']`
- `What is law?` → `['criminal', 'jurisdictions', 'legal', 'legislature', 'crime', 'punishment']`
- `What is fertilization?` → `['fertilisation', 'fusion', 'gametes']`
- `What is photosynthesis?` → `['biological processes', 'energy', 'oxygen', 'cyanobacteria']`
- `What is Newton's first law of motion?` → `['forces', 'mechanics', 'newton']`

## 8. Database Expansion & Exact Counts

Executed offline via `python3 scripts/expand_knowledge_corpus.py` (snapshot saved at `data/knowledge_open/wikipedia_cc_by_sa_4.jsonl`):
- **Fetched:** 269/269 requested English Wikipedia intro extracts (0 missing, 0 skipped short, 78,842 raw words).
- **Ingested:** 268 new documents added, 1 exact duplicate skipped (`Television show`), 0 errors.
- **Database totals (`data/brainstine_knowledge.db`, 6,094,848 bytes, WAL enabled):**
  - Documents: **492** (up from 224)
  - Chunks / FTS5 rows: **1,099** (up from 224; `fts_in_sync: true`)
  - Words: **85,590** (up from ~7,940)
  - Registered categories populated: **18 / 18** (`coverage_ratio: 1.0`, `empty_categories: []`)
  - Category counts: `physics_chemistry` (67), `biology_medicine` (57), `literature_philosophy` (43), `mathematics` (43), `history_geography` (37), `science_discoveries` (35), `technology_cs` (30), `business_economics` (24), `everyday_practical` (24), `languages_linguistics` (23), `books_literature` (21), `art_music_culture` (19), `films_television` (17), `programming_engineering` (14), `entertainment_pop_culture` (12), `visual_image_knowledge` (11), `general_knowledge` (8), `video_motion_knowledge` (7).

## 9. Licensing & Provenance

- **`wikipedia_en` — 268 documents — `CC-BY-SA-4.0`:** Attribution: *"Wikipedia contributors, licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"*. Each JSONL record and DB document retains `pageid`, `revid`, `revision_timestamp`, `publication_date`, `source_url`, `wikipedia_title`, `api_endpoint`, and `fetched_at_utc`.
- **`brainstine_general_cc0` — 224 documents — `CC0-1.0`:** Existing locally bundled public-domain reference corpus.
- No paid APIs, external LLMs, or runtime internet dependencies are used. Runtime retrieval operates 100% locally against SQLite.

## 10. Multi-Format Ingestion & PDF Fix Verification

Verified all 6 formats (`TXT`, `MD`, `JSON`, `JSONL`, `CSV`, `PDF`) import cleanly (**6/6 added, 0 errors**) both with the compliant PDF 1.4 fixture in `tests/test_knowledge_engine.py` and under a simulated `pypdf.PdfReader` exception in `tests/test_knowledge_regression.py`.

## 11. Regression Test Results

Verified with `/usr/bin/python3` (`unittest`):
- `tests/test_knowledge_engine.py`: **13 / 13 OK**
- `tests/test_general_intelligence.py`: **9 / 9 OK** (includes scale benchmark: 600 docs ingested in 1.43s / 418.8 docs/s; 20 queries avg 1.27ms/query; P@1 = 1.0, MRR = 1.0)
- `tests/test_knowledge_regression.py`: **8 / 8 OK** (all 10 required queries, synthetic rejection tests, `pypdf` fallback 6/6, polysemy disambiguation, production DB integrity & coverage)
- **Total runnable in this environment:** **30 / 30 OK**.

### Test-Suite Environment Note
The other 18 test files in `tests/` could not be executed in this container because neither `pytest` nor `torch` is installed in `/usr/bin/python3` (2 files import `torch`; 16 files import `pytest`). No claims are made about those skipped suites.

## 12. Production-DB Retrieval Benchmark Results

Evaluated on `./data/brainstine_knowledge.db` (492 documents, 1,099 chunks) using 20 multi-domain labelled queries deduplicated at document level (19 queries with matching target articles present in the DB; `"What is climate change?"` had 0 matching docs in the catalog and was excluded from the denominator):

| Mode | Queries (`n`) | Precision@1 | Precision@3 | Recall@3 | Hit@3 | MRR | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 19 | **1.0000** | 0.4561 | **0.9474** | **1.0000** | **1.0000** | 53.22 ms |
| `bm25_plus_tfidf` | 19 | **1.0000** | 0.4386 | 0.9298 | **1.0000** | **1.0000** | 56.99 ms |

*Note on Precision@3:* Most single-concept definition queries in this benchmark only have 1 exact canonical article in the 492-doc corpus, so the theoretical ceiling for P@3 on those queries is `1/3 = 0.333`.

### Verified Target Query Outcomes

| Question | Status | Mode | Confidence | Top Document |
| --- | --- | --- | ---: | --- |
| What is science? | `sufficient` | `extractive_only` | 0.960 | `Science` |
| What is law? | `sufficient` | `extractive_only` | 0.960 | `Law` (+ scientific-law disambiguation note) |
| What is fertilization? | `sufficient` | `extractive_only` | 0.958 | `Fertilization` |
| What is photosynthesis? | `sufficient` | `extractive_only` | 0.960 | `Photosynthesis` |
| What is television? | `sufficient` | `extractive_only` | 0.960 | `Television` |
| What is a television episode? | `sufficient` | `extractive_only` | 0.876 | `Episode` |
| What is artificial intelligence? | `sufficient` | `extractive_only` | 0.960 | `Artificial intelligence` |
| What is mathematics? | `sufficient` | `extractive_only` | 0.960 | `Mathematics` |
| What is a computer? | `sufficient` | `extractive_only` | 0.960 | `Computer` |
| What is the scientific method? | `sufficient` | `extractive_only` | 0.960 | `Scientific method` |
| What is Newton's first law of motion? | `sufficient` | `extractive_only` | 0.785 | `Newton's laws of motion` |
| Who won the 2099 Martian Olympics? | `insufficient` | `insufficient_evidence` | 0.220 | *(none)* |

## 13. Remaining Limitations & Gaps

- **Knowledge coverage is finite:** The database holds 492 encyclopedic/reference documents (intro extracts, not full books). Queries outside the catalog (e.g., `"Treaty of Westphalia"`, `"climate change"`, `"2099 Martian Olympics"`) intentionally return `insufficient_evidence` rather than guessing.
- **Neural model status:** This container has no `torch` runtime and the standalone Brainstine Python inference server is not running; answers are honestly served in `extractive_only` mode (`model_used: false`) directly from the SQLite knowledge base with citations — never disguised as neural-model generation.
- **Single-pass BM25 vs BM25+TF-IDF latency:** Per-query latency on 1,099 chunks is ~53–57 ms; for tens of thousands of chunks, precomputing/caching document-frequency stats in SQLite will keep latency low.
- **Git repository state:** This workspace has no `.git` directory, so pushing to GitHub must be done through the AI Studio GitHub connection action rather than `git push` from the shell.
