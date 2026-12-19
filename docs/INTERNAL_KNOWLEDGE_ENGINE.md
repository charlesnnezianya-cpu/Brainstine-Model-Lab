# Brainstine Internal Knowledge Engine

**Status:** Implemented & Tested (13/13 `unittest` tests passing)  
**Module:** `brainstine/knowledge.py`, `brainstine/knowledge_cli.py`  
**Runtime Dependencies:** Pure Python standard library (`sqlite3` with FTS5, `zlib`, `json`, `csv`, `hashlib`). Zero paid APIs, zero external LLMs, zero external embedding services, and zero pretrained external weights. Optional `torch` is used only when attaching a local `BrainstineLM` checkpoint; optional `pypdf`/`PyPDF2`/`fitz` improves PDF extraction when installed.

---

## 1. Architecture Overview

The Internal Knowledge Engine extends Brainstine Model Lab (Phases 1–8) without replacing or rewriting the existing Transformer architecture, tokenizer, checkpoint format, or Phase 3–7 workflows.

```
                     ┌─────────────────────────────────────────┐
  TXT / MD / JSON /  │       Multi-Format Ingestion Tool       │
  JSONL / CSV / PDF ─► (license allowlist + provenance + clean)│
                     └────────────────────┬────────────────────┘
                                          ▼
                     ┌─────────────────────────────────────────┐
                     │     SQLite Persistent Knowledge Store   │
                     │  documents │ chunks │ chunks_fts (FTS5) │
                     │  schema_meta │ ingestion_log (WAL mode) │
                     └────────────────────┬────────────────────┘
                                          ▼
  User Question ───► ┌─────────────────────────────────────────┐
                     │  KnowledgeRetriever (FTS5 BM25 + TF-IDF)│
                     │  • safe FTS5 escaping                   │
                     │  • subject/source/doc_id isolation      │
                     │  • near-duplicate result filtering      │
                     └────────────────────┬────────────────────┘
                                          ▼
                     ┌─────────────────────────────────────────┐
                     │             KnowledgeEngine             │
                     │  • concept extraction (no auto-summary) │
                     │  • evidence sufficiency check           │
                     │  • numeric & polarity conflict detector │
                     │  • optional local BrainstineLM call     │
                     │  • coherence/grounding quality gate     │
                     │  • honest extractive fallback w/ cites  │
                     └────────────────────┬────────────────────┘
                                          ▼
          BrainstinePlatform  │  REST API (/v1/knowledge/*)  │  Express (/api/knowledge/*)
```

---

## 2. Database Schema (`SQLite` + `FTS5`)

Configured via constructor argument, CLI `--db`, or environment variable `BRAINSTINE_KNOWLEDGE_DB` (default: `artifacts/knowledge/brainstine_knowledge.sqlite3`).

Connection pragmas:
- `PRAGMA foreign_keys = ON`
- `PRAGMA journal_mode = WAL` (persistent disk databases)
- `PRAGMA synchronous = NORMAL`
- `PRAGMA busy_timeout = 10000`

Tables:
1. **`schema_meta(key PK, value)`** — Tracks `schema_version` (`1.0`) and `created_at_utc`.
2. **`documents`** — Stores `doc_id` (PK), `title`, `subject`, `topic`, `source_name`, `source_url`, `license`, `attribution`, `language`, `version`, `content_sha256` (`UNIQUE`), `minhash_json`, `raw_text`, `word_count`, `char_count`, `chunk_count`, `metadata_json`, `file_path`, `created_at_utc`, `updated_at_utc`. Indexed on `subject`, `source_name`, and `content_sha256`.
3. **`chunks`** — Stores sentence- and heading-aware overlapping passages with `chunk_id` (PK), `doc_id` (FK `ON DELETE CASCADE`), `chunk_index`, `heading`, `text`, `char_start`, `char_end`, `word_count`, `content_sha256`, `subject`, `topic`, `source_name`, `license`, `attribution`.
4. **`chunks_fts`** — SQLite FTS5 virtual table (`tokenize='porter unicode61'`) indexing `title`, `subject`, `topic`, `heading`, `text`, and `source_name` (with `chunk_id` and `doc_id` `UNINDEXED`). Kept transactionally synchronized on every insert, update, and delete.
5. **`ingestion_log`** — Records provenance audit counts (`records_read`, `documents_added`, `duplicates_skipped`, `errors`, `license`, `file_format`, `file_path`, `timestamp_utc`).

---

## 3. Ingestion Pipeline & Licensing Enforcement

Supported formats via `ingest_file()` and `ingest_directory()`:
- **TXT / `.text`** (document, paragraph-split, or line mode)
- **Markdown / `.md`** (preserves `#` document title and `##` section headings per chunk)
- **JSON** (single object or array with configurable field names)
- **JSONL / NDJSON** (streaming line-by-line; maps `domain` to `subject` automatically for Phase 3 corpora such as `data/pretraining/brainstine_general_cc0.jsonl`)
- **CSV** (column-aware, preserves extra columns in `metadata_json`)
- **PDF** (uses `pypdf`, `PyPDF2`, or `fitz` when installed; otherwise uses a built-in pure-Python `FlateDecode` stream + `Tj`/`TJ` text-operator extractor; rejects encrypted, corrupt, or image-only PDFs clearly with `KnowledgeIngestionError`)

Every imported document requires:
- A license present in Phase 3's `ALLOWED_LICENSES` allowlist (rejects missing, `unknown`, `proprietary`, `copyright`, `all rights reserved`, and non-allowlisted terms).
- Non-empty `source_name`, `attribution`, and `source_url`.
- Exact SHA-256 deduplication and MinHash + exact 5-gram Jaccard near-duplicate detection.

The knowledge database can be expanded, updated, or pruned **without rebuilding or retraining the Transformer**.

---

## 4. Internal Information Retrieval (`KnowledgeRetriever`)

- **Query processing:** Normalizes text, strips stopwords (reusing `brainstine/intelligence.py`), extracts key concepts, and escapes FTS5 special syntax so punctuation/operators (`C++`, `Newton's`, quotes, parentheses, `AND`/`OR`/`NOT`) never break queries.
- **Stage 1 — SQLite FTS5 BM25:** Weighted BM25 across `title` (2.2), `topic` (1.6), `subject` (1.5), `heading` (1.3), `text` (1.0), and `source_name` (0.4).
- **Stage 2 — Local TF-IDF cosine reranking:** Sublinear TF `(1 + log(tf))` with smoothed local IDF over the retrieved candidate pool (zero external embedding models).
- **Exact-term & phrase bonus:** Distinguishes exact surface-form matches (e.g., `fertilization`) from stem-only matches (e.g., `fertility`), and boosts exact query bigrams/phrases.
- **Filtering & Isolation:** Supports `subject`, `source_name`, strict `doc_ids` isolation (including empty `doc_ids=[]` returning zero results), near-duplicate passage filtering, and optional `include_neighbors=True` for surrounding chunk context.

---

## 5. Evidence-Based Answer Construction (`KnowledgeEngine`)

1. Receives a question and extracts key concepts **without automatically summarizing ordinary questions** (summarization is flagged only on explicit summary requests).
2. Retrieves, ranks, deduplicates, and filters evidence passages.
3. Evaluates evidence sufficiency (`sufficient`, `partial`, `insufficient`). Refuses to fabricate facts on empty databases or unsupported questions.
4. Detects potential conflicts across distinct documents:
   - `numeric_divergence`: different numeric values sharing the same unit and overlapping topic.
   - `polarity_conflict`: negation vs. positive assertions on closely aligned sentences.
5. Supplies retrieved evidence context to the attached local `BrainstineLM` (when available).
6. Runs `assess_generated_answer()` to reject:
   - empty or too-short outputs,
   - special-token leaks (`<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`, `[SYSTEM]`, `[USER]`, `[ASSISTANT]`, `[END_TURN]`),
   - character runs, adjacent token repeats (`the the the`), or repeated 3-gram loops,
   - corrupted/fragmented subword noise,
   - ungrounded claims (reusing `verify_claim_grounding`).
7. If no model is attached or the model output fails quality/grounding checks, returns a clearly labeled **`extractive_fallback`** / **`extractive_only`** response composed verbatim from the best matching passages with inline `[Source: title — source_name, license]` citations and explicit disclosure of `model_fallback_reason`.

---

## 6. Integration Points

- **`brainstine/platform.py`:** Accepts optional `knowledge_engine` on `BrainstinePlatform`. Preserves existing `context`-based isolated Chatbot/Tutor/Summarizer/Quiz workflows; routes general uncontextualized queries through `KnowledgeEngine` when attached.
- **`brainstine/deployment.py`:** Accepts `knowledge_db_path` in `run_deployment_server` (and `--knowledge-db` in `brainstine.train_cli serve`) and exposes:
  - `GET /v1/knowledge/health`
  - `GET /v1/knowledge/stats`
  - `GET /v1/knowledge/documents`
  - `POST /v1/knowledge/search`
  - `POST /v1/knowledge/ask`
  - `POST /v1/knowledge/ingest`
  - `DELETE /v1/knowledge/documents/<doc_id>`
- **`server.ts`:** Bridges `/api/knowledge/stats`, `/api/knowledge/health`, `/api/knowledge/documents`, `/api/knowledge/search`, `/api/knowledge/ask`, `/api/knowledge/ingest`, and `DELETE /api/knowledge/documents/:docId` to the local Python service (or directly via safe `execFile` invocation of `brainstine.knowledge_cli` with zero shell interpolation).
- **`brainstine/__init__.py`:** Exports all Knowledge Engine classes/functions and guards `torch`-only imports when PyTorch is absent so pure-CPU CLI execution works cleanly.

---

## 7. CLI Commands (`brainstine-knowledge` / `python3 -m brainstine.knowledge_cli`)

```bash
# Initialize & verify persistent database
python3 -m brainstine.knowledge_cli --db ./artifacts/knowledge/brainstine_knowledge.sqlite3 init

# Ingest the repository CC0 corpus (or any TXT/MD/JSON/JSONL/CSV/PDF file or directory)
python3 -m brainstine.knowledge_cli --db ./artifacts/knowledge/brainstine_knowledge.sqlite3 ingest \
  --input data/pretraining/brainstine_general_cc0.jsonl \
  --source-name brainstine_general_cc0 \
  --license CC0-1.0 \
  --attribution "Brainstine Model Lab CC0 General Educational Corpus"

# Search (add --no-tfidf for BM25-only, --subject or --doc-id to filter/isolate)
python3 -m brainstine.knowledge_cli search --query "What is fertilization?" --top-k 5

# Evidence-based answer construction
python3 -m brainstine.knowledge_cli ask --question "What is fertilization?"

# Inspect, check integrity, rebuild FTS5, delete
python3 -m brainstine.knowledge_cli stats
python3 -m brainstine.knowledge_cli check
python3 -m brainstine.knowledge_cli rebuild-fts
python3 -m brainstine.knowledge_cli list --subject biology
python3 -m brainstine.knowledge_cli get <doc_id> --chunks
python3 -m brainstine.knowledge_cli delete <doc_id>

# Online backup (with SHA-256 manifest) and verified restore
python3 -m brainstine.knowledge_cli backup --output ./backups/kb_backup.sqlite3
python3 -m brainstine.knowledge_cli restore --backup ./backups/kb_backup.sqlite3

# Evaluate Precision@K, Recall@K, Hit@K, and MRR
python3 -m brainstine.knowledge_cli eval --queries labelled_queries.json --k 3
```

---

## 8. Test Suite & Measured Retrieval Results

Test suite: `tests/test_knowledge_engine.py` (`python3 -m unittest tests/test_knowledge_engine.py -v`) — **13/13 passed in 2.374s**, covering:
- persistence across restart & integrity checks,
- license/provenance rejection,
- exact & near-duplicate detection,
- atomic update & cascading delete with FTS5 sync,
- TXT, MD, JSON, JSONL, CSV, and compressed PDF ingestion (+ corrupt PDF rejection),
- empty database & unsupported question refusal,
- strict `doc_ids` isolation & multi-subject filtering,
- numeric & polarity conflict detection,
- model output quality gate (repetitive, hallucinated, special-token leak rejection) & extractive fallback,
- backup creation, SHA-256 tamper detection, and restore,
- end-to-end CLI commands,
- real repository CC0 corpus ingestion & retrieval metrics.

### Measured Retrieval Benchmark (`data/pretraining/brainstine_general_cc0.jsonl`)
- **Corpus ingested:** 224 documents, 224 chunks, 7,940 words, 839,680 bytes on disk (`SQLite WAL`).
- **Query set:** 12 cross-subject labelled queries evaluated with `k = 3` (no subject filter).

| Mode | Precision@1 | Precision@3 | Recall@3 | Hit Rate@3 | MRR |
|---|---:|---:|---:|---:|---:|
| **FTS5 BM25-only (after exact-match bonus)** | **0.9167** (11/12) | 0.5556 | 0.7500 | **0.9167** | **0.9167** |
| **FTS5 BM25 + TF-IDF Hybrid (before exact-match bonus)** | **0.9167** (11/12) | 0.5833 | 0.7778 | **0.9167** | **0.9167** |
| **FTS5 BM25-only (before exact-match bonus)** | 0.8333 (10/12) | 0.5833 | 0.7778 | 0.9167 | 0.8750 |
| **FTS5 BM25 + TF-IDF Hybrid (after exact-match bonus)** | **0.9167** (11/12) | 0.5556 | 0.7500 | **0.9167** | **0.9167** |

The single missed query (`vaccines and immune systems`) had no matching passage in the 224-document CC0 pilot corpus. On `"What is fertilization?"`, the extractive answer ranked `"Pollination transfers pollen grains from flower anthers to receptive stigmas so fertilization can produce viable seeds and fruits."` #1 with full source attribution.

---

## 9. Deployment & Persistence Notes

- Set `BRAINSTINE_KNOWLEDGE_DB` to a **mounted persistent volume path** in container/cloud deployments (never `/tmp` or an ephemeral container filesystem). See `.env.example`.
- SQLite `backup()` uses the native SQLite Online Backup API so backups are safe while the service is running and produce a `.manifest.json` SHA-256 verification sidecar. `restore()` validates both the checksum and `PRAGMA integrity_check` before atomically replacing the target file and clearing stale `-wal`/`-shm` sidecars.

---

## 10. Honest Limitations

- **Retrieval is not reasoning:** High BM25/TF-IDF Precision@1 measures lexical passage retrieval accuracy, not deep reading comprehension or multi-hop reasoning.
- **Model scale:** Brainstine's current CPU pilot checkpoint (`5.83M` params, `13,418` assistant tokens) cannot reliably synthesize fluent explanations from evidence; the quality gate catches corrupted/ungrounded outputs and falls back honestly to clearly labeled extractive evidence.
- **PDF fallback:** The built-in pure-Python PDF parser handles uncompressed and `FlateDecode` text streams (`Tj`/`TJ`). Scanned/image-only PDFs, encrypted PDFs, and complex font-encoding maps require OCR or installing `pypdf`/`PyPDF2`/`fitz`.
- **Conflict detection:** Numeric divergence and negation polarity checks are heuristic and may miss subtle paraphrases or flag context-dependent differences (such as boiling point at sea level vs. high altitude).
- **Corpus coverage:** Answers are strictly bounded by what has been imported into the SQLite database.
- **Version control:** This workspace directory does not contain a `.git` repository, so no Git commit hash is available.
