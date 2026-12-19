# Brainstine Phase 6 `CC0-1.0` Instruction & Multi-Turn Evaluation Datasets

- **License:** `CC0-1.0` (Creative Commons Zero v1.0 Universal Public Domain Dedication)
- **Attribution:** Original general-purpose educational, reasoning, and multi-turn conversation datasets authored for Brainstine Model Lab.
- **Files:**
  - `brainstine_sft_train_cc0.jsonl` — `72` verified `CC0-1.0` training conversations across all `17` task categories (direct QA, explanation/teaching, tutoring, mathematics, science, language/writing, document understanding, summarization, quiz generation, content creation, logical reasoning, multi-step constraint following, structured outputs, multi-turn follow-ups, context-dependent replies, ambiguous input clarification, and honest boundary refusals; `< 5%` coding).
  - `brainstine_sft_val_cc0.jsonl` — `30` strictly disjoint held-out validation and behavioral evaluation conversations covering all `17` training task categories (including held-out `quiz_generation`, `tutoring`, `content_creation`, and `context_dependent` probes) with zero conversation or user-prompt overlap against training.
- **Leakage & Balance Policy:** Zero duplicate records, zero train/val prompt overlap, `0` contradictory `expected_keywords`, non-coding majority, and explicit `license`, `source`, and `attribution` metadata on every record.
