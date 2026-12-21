# Brainstine Phase 18 — Domain-Aware Knowledge & Corpus Coverage Report

- **Generated (UTC):** `2026-12-21T13:15:09.196523+00:00`
- **Separation Policy:** `retrieval_db_documents_and_neural_training_tokens_tracked_independently`

## 1. Two Separate Knowledge Layers (Never Conflated)

- **Neural Training Snapshot (`corpus_phase19_v1`):** `21,674,599` verified unique train tokens (`5888` train docs, `318` val docs, `213` test docs).
- **Retrieval Knowledge DB (`data/brainstine_knowledge.db`):** `533` documents (`99,531` words) — indexed for grounded QA only, **0** counted toward neural training tokens.

## 2. Coverage Across All 6 Pillars (49 Canonical Subjects)

- **Neural Train Coverage:** `49 / 49` (`100.0%`)
- **Strong subjects:** `44` | **Weak subjects:** `0` | **Missing subjects:** `0`
- **Low-quality sources flagged:** `none`
- **Unlicensed neural records:** `0`

| Pillar | Subjects Covered (Train) | Total Subjects | Train Docs | Retrieval DB Docs |
| --- | ---: | ---: | ---: | ---: |
| `fundamental_sciences` | 10 | 10 | 1329 | 200 |
| `technology_and_engineering` | 9 | 9 | 783 | 50 |
| `humanities_and_social_sciences` | 8 | 8 | 638 | 109 |
| `practical_and_professional` | 8 | 8 | 389 | 25 |
| `language_and_creative` | 8 | 8 | 274 | 79 |
| `everyday_knowledge` | 6 | 6 | 2475 | 70 |

## 3. Gaps & Acquisition Priorities

- **Missing in Neural Train:** `none`
- **Weak in Neural Train (<4 docs):** `none`
- **Strong in Neural Train (>=12 docs):** `mathematics, statistics, physics, chemistry, biology, botany, zoology, astronomy, earth_science, environmental_science, computer_science, programming, software_engineering, artificial_intelligence, machine_learning, robotics, electrical_engineering, mechanical_engineering, civil_engineering, world_history, geography, economics, philosophy, psychology, sociology, political_science, law_civics, business, entrepreneurship, accounting, finance, agriculture, education, communication, research_methodology, english_language, grammar, literature, writing, design, general_knowledge, everyday_science, digital_literacy, everyday_mathematics`
