# Brainstine Phase 18 — Domain-Aware Knowledge & Corpus Coverage Report

- **Generated (UTC):** `2026-12-20T15:03:57.121199+00:00`
- **Separation Policy:** `retrieval_db_documents_and_neural_training_tokens_tracked_independently`

## 1. Two Separate Knowledge Layers (Never Conflated)

- **Neural Training Snapshot (`corpus_phase18_v1`):** `3,520,661` verified unique train tokens (`867` train docs, `102` val docs, `51` test docs).
- **Retrieval Knowledge DB (`/app/applet/data/brainstine_knowledge.db`):** `532` documents (`98,890` words) — indexed for grounded QA only, **0** counted toward neural training tokens.

## 2. Coverage Across All 6 Pillars (49 Canonical Subjects)

- **Neural Train Coverage:** `48 / 49` (`98.0%`)
- **Strong subjects:** `18` | **Weak subjects:** `10` | **Missing subjects:** `1`
- **Low-quality sources flagged:** `none`
- **Unlicensed neural records:** `0`

| Pillar | Subjects Covered (Train) | Total Subjects | Train Docs | Retrieval DB Docs |
| --- | ---: | ---: | ---: | ---: |
| `fundamental_sciences` | 10 | 10 | 402 | 200 |
| `technology_and_engineering` | 9 | 9 | 121 | 50 |
| `humanities_and_social_sciences` | 8 | 8 | 151 | 108 |
| `practical_and_professional` | 8 | 8 | 30 | 25 |
| `language_and_creative` | 8 | 8 | 93 | 79 |
| `everyday_knowledge` | 5 | 6 | 70 | 70 |

## 3. Gaps & Acquisition Priorities

- **Missing in Neural Train:** `everyday_mathematics`
- **Weak in Neural Train (<4 docs):** `robotics, mechanical_engineering, sociology, business, entrepreneurship, accounting, finance, communication, grammar, digital_literacy`
- **Strong in Neural Train (>=12 docs):** `mathematics, physics, chemistry, biology, astronomy, earth_science, computer_science, programming, world_history, geography, economics, philosophy, law_civics, literature, writing, design, general_knowledge, everyday_science`
