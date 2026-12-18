# Brainstine Phase 6 `CC0-1.0` Instruction & Multi-Turn Evaluation Datasets

- **License:** `CC0-1.0` (Creative Commons Zero v1.0 Universal Public Domain Dedication)
- **Attribution:** Original general-purpose educational, reasoning, and multi-turn conversation datasets authored for Brainstine Model Lab.
- **Files:**
  - `brainstine_sft_train_cc0.jsonl` — `72` verified `CC0-1.0` training conversations across direct QA, explanation/tutoring, mathematics, science, writing/grammar, document understanding, summarization, NLU, logical reasoning, multi-step constraint following, structured outputs, multi-turn follow-ups, context-dependent replies, ambiguous input clarification, honest boundary refusals, and minimal coding (`~2%`).
  - `brainstine_sft_val_cc0.jsonl` — `26` strictly disjoint held-out validation and behavioral evaluation conversations spanning the same capability categories with zero conversation or user-prompt overlap against training.
- **Leakage & Balance Policy:** Zero duplicate records, zero train/val prompt overlap, `< 5%` coding examples (`2.04%`), and explicit `license`, `source`, and `attribution` metadata on every record.
