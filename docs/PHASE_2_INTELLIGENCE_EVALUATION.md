# BrainstineLM Phase 2 — 10-Domain Intelligence Evaluation

**Generated (UTC):** `2026-12-24T19:29:42.123898+00:00`  
**Evaluated Checkpoint:** `step_002000_best_val`  
**Leakage Audit (`generalization_test` vs `train_docs.jsonl`):** `clean=True` (`20` prompts checked against `2534` train docs, `0` leaked)

> **Evaluation Discipline:** Memorization probes (`train_docs.jsonl` verbatim spans) are reported separately from unseen generalization tests. Chance MCQ accuracy across 4 options is `25.0%`.

## 1. Memorization vs Generalization Summary

| Split Kind | Metric | `step_000400_baseline` | `step_002000_best_val` | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `generalization_test` (`20` cases) | Mean loss (nats) | `4.6714` | `4.3241` | `-0.3473` |
| `generalization_test` | Mean perplexity | `106.85` | `75.50` | `-31.35` |
| `generalization_test` | MCQ accuracy (`20` items, chance `25%`) | `20.0%` | `10.0%` | `-10.0 pp` |
| `generalization_test` | Mean keyword hit rate | `0.00%` | `5.00%` | `+5.00 pp` |
| `generalization_test` | Mean distinct-1 / rep-3 | `0.325` / `0.000` | `0.640` / `0.000` | — |
| `memorization_probe` (`10` probes) | Mean loss (nats) | `4.0580` | `3.7479` | `-0.3101` |
| `memorization_probe` | Mean perplexity | `57.86` | `42.43` | `-15.43` |
| `memorization_probe` | Mean keyword hit rate | `0.00%` | `0.00%` | `+0.00 pp` |
| Gap (`gen - mem` loss) | nats | `0.613376` | `0.576195` | — |

## 2. Per-Domain Generalization Breakdown (`10` Domains)

| Domain | Cases | Mean Loss (nats) | PPL | MCQ Acc | Keyword Hit | Distinct-1 | Rep-3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `language_understanding` | `2` | `3.9829` | `53.67` | `0.0%` | `0.00%` | `0.588` | `0.000` |
| `reading_comprehension` | `2` | `4.4998` | `90.00` | `0.0%` | `0.00%` | `0.746` | `0.000` |
| `mathematics` | `2` | `2.8952` | `18.09` | `0.0%` | `0.00%` | `0.688` | `0.000` |
| `science` | `2` | `4.2353` | `69.08` | `0.0%` | `50.00%` | `0.945` | `0.000` |
| `general_knowledge` | `2` | `5.1549` | `173.28` | `0.0%` | `0.00%` | `0.428` | `0.000` |
| `instruction_following` | `2` | `4.3182` | `75.05` | `0.0%` | `0.00%` | `0.583` | `0.000` |
| `reasoning` | `2` | `3.8608` | `47.50` | `50.0%` | `0.00%` | `0.833` | `0.000` |
| `programming` | `2` | `4.7321` | `113.53` | `0.0%` | `0.00%` | `0.261` | `0.000` |
| `document_understanding` | `2` | `4.5228` | `92.09` | `0.0%` | `0.00%` | `0.646` | `0.000` |
| `context_retention` | `2` | `5.0395` | `154.39` | `50.0%` | `0.00%` | `0.688` | `0.000` |

## 3. Sample Verbatim Greedy Outputs (`generalization_test`)

- **`lang_synonym_01` (`language_understanding`)** — loss `3.752`, MCQ correct: `False`  
  Prompt: `In careful prose, a synonym for the word 'brief' is`  
  Output: `' the\nthe of the, the. The the-the thet the:'`
- **`lang_agreement_02` (`language_understanding`)** — loss `4.214`, MCQ correct: `False`  
  Prompt: `Choose the grammatical verb: Neither of the two clocks`  
  Output: `' the\n* A S M (D) (R) and the, '`
- **`rc_lamp_01` (`reading_comprehension`)** — loss `4.239`, MCQ correct: `False`  
  Prompt: `Passage: Maya placed her cobalt umbrella behind the oak door so it would dry before sunset. Question: Where di`  
  Output: `' I the\n* A the, the_ I\n*\n** S '`
- **`rc_train_02` (`reading_comprehension`)** — loss `4.761`, MCQ correct: `False`  
  Prompt: `Passage: Because dense fog blanketed the harbor, the ferry departed forty minutes after its scheduled noon lau`  
  Output: `' the\n* S A of the, of\n** M C B'`
- **`math_arith_01` (`mathematics`)** — loss `3.131`, MCQ correct: `False`  
  Prompt: `Question: What is 18 divided by 3? Answer:`  
  Output: `' The the the\n* of the, the--- the_ thet'`
- **`math_alg_02` (`mathematics`)** — loss `2.659`, MCQ correct: `False`  
  Prompt: `If 2x + 4 = 12, then x equals`  
  Output: `' the of the\n\\mathb{1 \\frac{\\mathm} \\math'`
