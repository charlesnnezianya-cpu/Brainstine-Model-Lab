# Brainstine — General-Purpose Intelligence & Comprehensive Knowledge Expansion

This document describes the v2.0 expansion of Brainstine Model Lab's self-contained Internal Knowledge Engine into a modular, offline-capable, general-purpose intelligence architecture.

- **Database configuration:** `BRAINSTINE_KNOWLEDGE_DB=./data/brainstine_knowledge.db`
- **Runtime dependencies:** 100% pure Python standard library (`sqlite3` with FTS5, `zlib`, `ast`, `hashlib`, `json`, `csv`, `re`). Optional `torch` only when attaching a local `BrainstineLM` checkpoint; optional `pypdf`/`PyPDF2`/`fitz` for richer PDF parsing.
- **Zero external AI services:** No paid APIs, no external LLMs, no external embeddings, no mandatory internet at runtime.
- **Core Transformer preserved:** Existing Phase 1–8 decoder-only Transformer, tokenizer, checkpoints, training loops, and deployment server remain intact.

---

## 1. Architecture Overview

| Module | Role |
|---|---|
| `brainstine/knowledge.py` | SQLite v2.0 store (`KnowledgeDatabase`), 18 extensible categories, local entity/relation indexing, dual-stage FTS5 BM25 + TF-IDF retriever (`KnowledgeRetriever`), conflict detection, coverage/duplicate audits, incremental SHA-256 imports, and grounded answer engine (`KnowledgeEngine`). |
| `brainstine/task_router.py` | Internal question understanding & task router (`route_request`), safe AST arithmetic solver (`solve_math_expression`, no `eval()`), and task-aware grounded formatter (`construct_grounded_response`). |
| `brainstine/visual_capabilities.py` | Modular protocols for image/video understanding and generation, `VisualCapabilityRegistry`, knowledge-enriched prompt/instruction builder (`prepare_visual_instruction`), and verified catalog of locally runnable open-source visual models. |
| `brainstine/knowledge_cli.py` | CLI exposing `init`, `ingest` (`--incremental`), `search`, `ask`, `list`, `get`, `delete`, `stats`, `check`, `rebuild-fts`, `backup`, `restore`, `eval`, `categories`, `add-category`, `entities`, `related`, `coverage`, `route`, and `visual-plan`. |
| `brainstine/platform.py` | Orchestrator integrating `route_request`, `KnowledgeEngine`, and honest visual capability routing alongside existing NLU, document summarization, tutoring, and quiz tools. |
| `brainstine/deployment.py` | Python HTTP API adding `/v1/knowledge/categories`, `/v1/knowledge/coverage`, `/v1/knowledge/entities`, `/v1/knowledge/related`, `/v1/visual/models`, `/v1/route`, and `/v1/visual/plan`. |
| `server.ts` | Express bridge defaulting to `./data/brainstine_knowledge.db` and forwarding `/api/knowledge/*`, `/api/route`, and `/api/visual/plan` via Python HTTP server or safe `execFile` CLI fallback. |

---

## 2. Comprehensive Extensible Schema (v2.0)

Schema v2.0 migrates existing v1.0 databases idempotently via `PRAGMA table_info(documents)` + `ALTER TABLE`, and adds:

1. **`knowledge_categories`** — dynamically extensible category registry seeded with 18 core domains. New domains are added at runtime via `KnowledgeDatabase.register_category()` or `brainstine-knowledge add-category` with zero schema redesign.
2. **Expanded `documents` metadata** — `category_id`, `author_publisher`, `publication_date`, `source_quality_score` (heuristic `[0, 1]`), `freshness_status` (`fresh`, `aging`, `historical_or_stale`, `undated`), `import_date_utc`.
3. **`entities` & `document_entities`** — locally extracted proper nouns, TV/film episode refs (`S01E02`, `Season X Episode Y`), quoted titles, laws/theorems, years/dates, acronyms, and code identifiers (`ON DELETE CASCADE`).
4. **`topic_relations`** — local `(source_term, relation, target_term, doc_id, weight)` edges built from definitional/causal patterns and intra-document concept co-occurrence for related-topic discovery.
5. **`file_imports`** — SHA-256 tracking table enabling `incremental_ingest_file()` to skip unchanged source files.
6. **`chunks` & `chunks_fts`** — FTS5 virtual table using `porter unicode61` tokenization synced atomically on insert, update, and delete.

### The 18 Core Knowledge Categories

1. `general_knowledge` — General Knowledge
2. `science_discoveries` — Science & Scientific Discoveries
3. `mathematics` — Mathematics
4. `biology_medicine` — Biology & Medical Education
5. `physics_chemistry` — Physics & Chemistry
6. `history_geography` — History & Geography
7. `languages_linguistics` — Languages & Linguistics
8. `literature_philosophy` — Literature & Philosophy
9. `technology_cs` — Technology & Computer Science
10. `programming_engineering` — Programming & Software Engineering
11. `business_economics` — Business & Economics
12. `entertainment_pop_culture` — Entertainment & Popular Culture
13. `films_television` — Films & Television Series
14. `books_literature` — Books & Literature
15. `art_music_culture` — Art, Music & Culture
16. `everyday_practical` — Everyday Practical Knowledge
17. `visual_image_knowledge` — Visual & Image-Related Knowledge
18. `video_motion_knowledge` — Video & Motion-Related Knowledge

Legacy corpus subject tags (such as `computing_concepts`, `language_writing`, `history_civics`, `music_acoustics`, `climatology`, etc.) map cleanly to these 18 canonical IDs via `resolve_category_id()`.

---

## 3. Retrieval, Routing & Grounding

### Dual-Stage Local Retrieval
- **Stage 1:** SQLite FTS5 BM25 ranking with weighted columns (`title` 2.2, `topic` 1.6, `subject` 1.5, `heading` 1.3, `text` 1.0, `source_name` 0.4).
- **Stage 2:** Optional pure-Python TF-IDF cosine reranking blended with BM25 (60/40), phrase/bigram bonuses, exact surface-form token bonus, coverage scaling, and calibrated `retrieval_confidence` in `[0.0, 1.0]`.
- **Context & Verification:** Category/subject/source filtering, strict `doc_ids` document isolation, neighbor chunk expansion, duplicate-result filtering, multi-document synthesis grouping, conflict detection (`numeric_divergence` and `polarity_conflict`), and related-topic discovery.

### Task Router (`brainstine/task_router.py`)
Distinguishes 16+ pathways: `definition`, `explanation`, `historical`, `scientific`, `entertainment`, `mathematical`, `programming`, `comparison`, `research`, `document_question`, `creative`, `image_generation`, `image_understanding`, `video_generation`, `video_understanding`, `summarization`, and `general_qa`.

- Ordinary questions **never** auto-summarize (`auto_summarize=False` unless explicit summary wording is present).
- Arithmetic and percentage queries run through a deterministic **AST evaluator** (`solve_math_expression`) with no `eval()` and safe operator/exponent bounds.
- Output quality gate (`assess_generated_answer`) rejects empty, repetitive, corrupted, special-token-leaking, or ungrounded neural output and falls back transparently to clearly labelled extractive evidence with source citations.

---

## 4. Image & Video Capabilities (Honest Modular Design)

Brainstine's core Transformer is a **text-only** decoder model. It does **not** claim to generate or understand images/videos directly.

Instead, `brainstine/visual_capabilities.py` provides:
- Runtime-checkable protocols: `ImageUnderstandingBackend`, `ImageGenerationBackend`, `VideoUnderstandingBackend`, `VideoGenerationBackend`.
- `prepare_visual_instruction()`: parses subject, style, aspect ratio, duration, fps, and camera/motion cues, enriches the prompt with verified local knowledge from `KnowledgeEngine`, and explicitly returns `generation_executed: false` and `status: "backend_unavailable"` when no local backend is attached.
- `VisualCapabilityRegistry`: attaches locally runnable open-source backends without altering text Transformer weights.

### Open-Source Locally Runnable Visual Models Reference

| Model | Repo | Modality / Task | License | Typical Local VRAM |
|---|---|---|---|---|
| **FLUX.1-schnell** | `black-forest-labs/FLUX.1-schnell` | Image generation | Apache-2.0 | ~33 GB BF16; ~24 GB CPU offload; ~8–16 GB quantized |
| **SDXL 1.0** | `stabilityai/stable-diffusion-xl-base-1.0` | Image generation | CreativeML Open RAIL++-M | ~8–12 GB FP16/BF16; ~6 GB sliced/offloaded |
| **Wan2.1-T2V-1.3B** | `Wan-AI/Wan2.1-T2V-1.3B` | Video generation | Apache-2.0 | ~16–18 GB native; ~8–12 GB quantized/lower res |
| **Wan2.1-T2V-14B** | `Wan-AI/Wan2.1-T2V-14B` | Video generation | Apache-2.0 | Multi-GPU BF16; ~24 GB quantized + T5 offload |
| **CogVideoX-2B** | `zai-org/CogVideoX-2b` | Video generation | Apache-2.0 | ~12–16 GB FP16/BF16 |
| **CogVideoX-5B** | `zai-org/CogVideoX-5b` | Video generation | Custom CogVideoX License | ~24 GB BF16; ~7–9 GB quantized |
| **LTX-Video** | `Lightricks/LTX-Video` | Video generation | Custom Community License | ~32–80 GB dev/full; ~12–24 GB distilled/FP8 |
| **Qwen2.5-VL-3B/7B** | `Qwen/Qwen2.5-VL-7B-Instruct` | Image & video understanding | Apache-2.0 | ~6–8 GB (3B); ~14–18 GB (7B) / ~6–8 GB INT4 |
| **OpenCLIP** | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | Image understanding | MIT / Apache-2.0 (varies) | ~1–2 GB (ViT-B-32); ~4–10 GB (ViT-H/g-14) |
| **SigLIP** | `google/siglip-base-patch16-224` | Image understanding | Apache-2.0 | ~2–4 GB Base/Large; ~4–8 GB So400m |

---

## 5. Seeded Knowledge Database & Coverage Report

`./data/brainstine_knowledge.db` is initialized at schema v2.0 and seeded from the repository's real CC0-1.0 corpus (`data/pretraining/brainstine_general_cc0.jsonl`):

- **Documents:** 224 (`chunks`: 224, `fts_in_sync`: `true`, `integrity`: `ok`)
- **Total words:** 7,940
- **Extracted entities:** 11 | **Topic relations:** 1,440
- **Categories populated:** 12 / 18 (`coverage_ratio`: 0.667)
- **Duplicate audit:** clean (0 duplicate document hashes, 0 duplicate chunk hashes)
- **Source quality:** mean `0.73` (all records `CC0-1.0`, `undated` pending source publication dates)
- **Gaps honestly reported (0 docs in current corpus):** `entertainment_pop_culture`, `films_television`, `general_knowledge`, `programming_engineering`, `video_motion_knowledge`, `visual_image_knowledge`.
- **Expected-topic check:** `fertilization` and `photosynthesis` covered; `TV series episodes` honestly flagged as missing.

Note: `data/pilot/brainstine_edu_pilot_cc0.jsonl` contains an intentional whitespace-only record on line 42 (`{'text': '   '}`) used for Phase 3 data-cleaning rejection tests and was not forced into the clean production store.

---

## 6. Verification & Measured Benchmarks

Command:
```bash
python3 -m unittest tests/test_knowledge_engine.py tests/test_general_intelligence.py -v
```

- **Test suite:** **22 / 22 passed** (0 failures, 0 errors, ~4.4s).
- **Scale benchmark (600 licensed stress-test records in temporary DB):**
  - Ingestion: **1.52s** (**~395 docs/sec**)
  - Retrieval latency (20 queries, FTS5 BM25 + TF-IDF): **~0.47 ms / query**
  - Accuracy: **P@1 = 1.0**, **MRR = 1.0**
- **Real CC0 corpus benchmark (224 docs, 12 cross-subject queries, k=3):** documented in `docs/INTERNAL_KNOWLEDGE_ENGINE.md` (P@1 = `0.9167`, MRR = `0.9167`).

---

## 7. Known Limitations & Expansion Workflow

1. **Knowledge breadth is limited to ingested licensed material.** The seeded DB has 224 CC0 documents covering 12/18 categories. Brainstine does **not** possess unlimited world knowledge; missing topics are refused honestly rather than hallucinated.
2. **Retrieval is not model training.** Adding documents to SQLite expands verifiable retrieval context immediately without altering neural Transformer weights.
3. **Lexical retrieval vs dense semantics.** FTS5 BM25 + local TF-IDF handles exact/stemmed terms and rare keywords very fast on CPU, but pure synonyms with zero overlapping stems require either synonym/relation expansion or a future locally trained embedding model.
4. **Visual generation/understanding backends are not bundled.** Local GPU hardware and downloaded open-source weights are required before attaching a backend to `VisualCapabilityRegistry`.
5. **Recommended offline expansion workflow:**
   ```bash
   export BRAINSTINE_KNOWLEDGE_DB=./data/brainstine_knowledge.db
   python3 -m brainstine.knowledge_cli ingest --input <file_or_dir> --source-name <name> --license CC0-1.0 --attribution "<notice>" --incremental
   python3 -m brainstine.knowledge_cli check
   python3 -m brainstine.knowledge_cli coverage --expect-topic "<topic>"
   python3 -m brainstine.knowledge_cli backup --output ./backups/brainstine_knowledge.bak.db
   ```
   In container deployments, mount a persistent volume at `./data` so `brainstine_knowledge.db` survives restarts.
