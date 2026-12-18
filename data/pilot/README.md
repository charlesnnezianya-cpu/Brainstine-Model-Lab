# Brainstine Phase 4 Licensed Pilot Corpus

- **File:** `brainstine_edu_pilot_cc0.jsonl`
- **License:** `CC0-1.0` (public-domain dedication)
- **Origin:** 100% original short educational paragraphs authored specifically for Brainstine Model Lab Phase 4 pipeline and training-infrastructure verification.
- **Usage restrictions:** None.
- **Purpose:** Verify the full end-to-end pipeline (registration → ingestion → cleaning → deduplication → quality reporting → tokenizer training → encoding → binary sharding → integrity validation → leakage check → training → evaluation → atomic checkpoint saving → checkpoint resumption).
- **Intentional test fixtures included:**
  - 48 raw JSONL rows (1 blank/empty record, 1 exact duplicate record, 2 HTML-wrapped records, Python indentation blocks, math inequalities `a < b`, superscripts `x²`, and multilingual UTF-8 text `café`, `日本語`, `العربية`, `привет`).
  - Expected after import/clean/dedup: **46 unique clean documents**.
- **Scope caveat:** This is a **tiny pilot corpus** solely for verifying infrastructure and correctness—it is **not** a large-scale pretraining dataset and will **not** produce general language intelligence.
