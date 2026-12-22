# Brainstine Curated Corpus V3 Quality & Rebalancing Report

- **Generated (UTC):** `2026-12-22T14:51:58.235785+00:00`
- **Source (read-only):** `/app/applet/data/corpus_v2_20m/splits`
- **Curated Output:** `/app/applet/data/corpus_v3_curated`
- **Tokenizer V3 SHA-256:** `4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`
- **3-Way Cross-Split Overlap:** `{'train_removed_heldout_overlap': 0, 'train_val': 0, 'train_test': 0, 'val_test': 0}`

## Training Split Comparison (Corpus V2 vs Curated Corpus V3)

| Metric | Before (V2) | After (V3 Curated) |
| --- | ---: | ---: |
| Documents | 3,287 | 2,534 |
| Exact V3 Tokens | 12,755,301 | 9,534,881 |
| Single-Space Token Share (`id=264`) | 34.04% | 33.59% |
| All Whitespace Token Share | 35.89% | 34.96% |
| Multi-Space Anomaly Docs (`'  +'`) | 613 | 116 |
| Indented Prose Docs (`'^  +\S'`) | 613 | 116 |

### Source Mix (Training Split Tokens)

| Source | Before Docs / % Tok | After Docs / % Tok |
| --- | --- | --- |
| `arxiv_open_abstracts` | 239 docs (9.19%) | 239 docs (12.29%) |
| `project_gutenberg_pd` | 1,128 docs (38.44%) | 382 docs (17.98%) |
| `simple_wikipedia_en` | 123 docs (1.34%) | 123 docs (1.80%) |
| `wikibooks_en` | 19 docs (0.75%) | 19 docs (0.99%) |
| `wikipedia_en` | 1,778 docs (50.28%) | 1,771 docs (66.94%) |
