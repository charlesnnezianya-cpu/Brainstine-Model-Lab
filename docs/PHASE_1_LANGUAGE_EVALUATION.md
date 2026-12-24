# BrainstineLM Phase 1 — Language Evaluation Report

**Evaluated Checkpoints:** Step `0` (`step_000000_baseline.pt`), Step `400` (`step_000400_baseline.pt`), Step `2,000` (`best_val.pt` / `final_phase1.pt`)  
**Machine-Readable Sources:** `docs/PHASE_1_LANGUAGE_TRAINING_METRICS.json`, `checkpoints/phase1_lm/phase1_full_evaluation.json`, `checkpoints/phase1_lm/checkpoint_sweep.json`

---

## 1. Held-Out Validation & Test Comparison (Prefix vs Strided)

Evaluations used identical sequence length (`128`), batch size (`4`), `32` batches (`~16,384` non-pad tokens), `isolate_documents=True`, and Tokenizer V3 (`vocab_size=4096`).

### 1.1 Unshuffled Prefix Evaluation (`32` batches)

| Split | Metric | Step `0` | Step `400` | Step `2,000` | Step `400 -> 2,000` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `val_prefix` (`16,384` tok, `38,208` B) | Loss (nats) | `8.397740` | `3.812326` | `3.555233` | `-0.257093` |
| `val_prefix` | Perplexity | `4437.0274` | `45.2556` | `34.9960` | `-10.2596` |
| `val_prefix` | Bits per byte (BPB) | `5.195204` | `2.358469` | `2.199421` | `-0.159048` |
| `val_prefix` | Acc (all tokens) | `0.00%` | `39.57%` | `40.12%` | `+0.56 pp` |
| `val_prefix` | Acc (non-whitespace) | `0.00%` | `4.19%` | `5.25%` | `+1.06 pp` |
| `val_prefix` | Unique predicted tokens | `1,191` | `13` | `66` | `+53` (`5.1×`) |
| `val_prefix` | Pred pure-space fraction (true `37.28%`) | `3.44%` | `56.21%` | `52.27%` | `-3.94 pp` |
| `test_prefix` (`16,384` tok, `32,795` B) | Loss (nats) | `8.384560` | `4.436138` | `4.149591` | `-0.286547` |
| `test_prefix` | Perplexity | `4378.9332` | `84.4482` | `63.4081` | `-21.0401` |
| `test_prefix` | Bits per byte (BPB) | `6.043202` | `3.197363` | `2.990833` | `-0.206530` |
| `test_prefix` | Acc (all tokens) | `0.16%` | `32.62%` | `33.30%` | `+0.68 pp` |
| `test_prefix` | Acc (non-whitespace) | `0.24%` | `2.95%` | `4.13%` | `+1.18 pp` |
| `test_prefix` | Unique predicted tokens | `1,628` | `19` | `70` | `+51` (`3.7×`) |
| `test_prefix` | Pred pure-space fraction (true `30.57%`) | `5.28%` | `65.17%` | `58.78%` | `-6.39 pp` |

### 1.2 Domain-Balanced Strided Evaluation (`32` batches spanning all 5 sources)

| Split | Metric | Step `400` | Step `2,000` | Step `400 -> 2,000` |
| :--- | :--- | ---: | ---: | ---: |
| `val_strided` (`16,378` tok, `38,188` B) | Loss (nats) | `4.239605` | `3.910919` | `-0.328686` |
| `val_strided` | Perplexity | `69.3804` | `49.9448` | `-19.4356` |
| `val_strided` | BPB | `2.623215` | `2.419844` | `-0.203371` |
| `val_strided` | Acc (all tokens) | `36.67%` | `38.50%` | `+1.83 pp` |
| `val_strided` | Acc (non-whitespace) | `3.99%` | `7.19%` | `+3.20 pp` |
| `val_strided` | Unique predicted tokens | `19` | `95` | `+76` (`5.0×`) |
| `test_strided` (`16,380` tok, `35,499` B) | Loss (nats) | `4.192086` | `3.893924` | `-0.298162` |
| `test_strided` | Perplexity | `66.1607` | `49.1032` | `-17.0575` |
| `test_strided` | BPB | `2.790632` | `2.592148` | `-0.198484` |
| `test_strided` | Acc (all tokens) | `36.79%` | `37.82%` | `+1.03 pp` |
| `test_strided` | Acc (non-whitespace) | `3.78%` | `5.69%` | `+1.91 pp` |
| `test_strided` | Unique predicted tokens | `20` | `98` | `+78` (`4.9×`) |

### 1.3 Root Cause of the Prefix `val` vs `test` Gap (`3.8123` vs `4.4361` at Step `400`)

Direct inspection of `val_docs.jsonl` and `test_docs.jsonl` explains the entire gap:
- First `32` unshuffled `val` batches (`16,512` shard tokens): **`100.0%` `project_gutenberg_pd`**, `5` documents, subject: **`['philosophy']`**.
- First `32` unshuffled `test` batches (`16,512` shard tokens): **`100.0%` `project_gutenberg_pd`**, `4` documents, subject: **`['literature']`**.

Because `test` prefix has denser non-space tokens (`69.43%` non-space vs `62.72%` in `val` prefix), prefix loss is systematically higher on `test`. When evaluated evenly across the full split (`val_strided` vs `test_strided`), the gap disappears completely (`Step 400: 4.2396 vs 4.1921`; `Step 2,000: 3.9109 vs 3.8939`).

---

## 2. Extended Neural Competence Suite V2 (`37` Held-Out Cases)

All `37` prompts passed zero-overlap checking against all `2,534` training documents (`clean=True`).

| Decode Mode | Metric | Step `0` | Step `400` | Step `2,000` |
| :--- | :--- | ---: | ---: | ---: |
| `sampled_guarded` | `mean_keyword_hit_rate` | `0.0090` | `0.0090` | `0.0225` |
| `sampled_guarded` | `mean_distinct_1` | `1.0000` | `0.8460` | `0.8945` |
| `sampled_guarded` | `mean_distinct_2` | `0.8649` | `0.9946` | `0.9874` |
| `sampled_guarded` | `mean_repeated_word_trigram_rate` | `0.0000` | `0.0000` | `0.0000` |
| `sampled_guarded` | `mean_continuation_words` | `2.46` | — | `6.95` |
| `sampled_guarded` | `mean_alpha_char_ratio` | `0.9704` | — | `0.6766` |
| `greedy_guarded` | `mean_keyword_hit_rate` | — | `0.0090` | `0.0180` |
| `greedy_guarded` | `mean_distinct_1` | — | `0.3974` | `0.5073` |
| `greedy_guarded` | `mean_distinct_2` | — | `0.6376` | `0.7524` |
| `greedy_guarded` | `mean_repeated_word_trigram_rate` | — | `0.2458` | `0.0684` |
| `greedy_guarded` | `mean_continuation_words` | — | — | `6.57` |

### Step `2,000` Breakdown by Category (`sampled_guarded`)

| Category | Cases | Keyword Hit | Distinct-1 | Distinct-2 | Rep-3 | Continuation Words | Alpha Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `language_understanding_and_generation` | `10` | `0.0000` | `0.8131` | `0.9800` | `0.0000` | `8.10` | `0.6827` |
| `mathematics` | `8` | `0.0000` | `0.9375` | `1.0000` | `0.0000` | `5.50` | `0.6189` |
| `science` | `6` | `0.0000` | `0.9099` | `0.9833` | `0.0000` | `7.83` | `0.7693` |
| `reasoning` | `7` | `0.0714` | `0.9476` | `1.0000` | `0.0000` | `6.71` | `0.6330` |
| `programming` | `6` | `0.0555` | `0.8952` | `0.9722` | `0.0000` | `6.33` | `0.7012` |

---

## 3. Prompt Battery Aggregate (`22` Prompts)

| Aggregate Metric | Step `0` | Step `400` | Step `2,000` |
| :--- | ---: | ---: | ---: |
| `mean_distinct_1` | `1.0000` | `0.8225` | `0.8445` |
| `mean_distinct_2` | `0.9545` | `0.9934` | `0.9965` |
| `mean_distinct_3` | `0.9863` | `1.0000` | `1.0000` |
| `mean_repeated_word_trigram_rate` | `0.0000` | `0.0000` | `0.0000` |
| `repetition_loop_count` | `0` | `0` | `1` (`knowledge_physics`) |
| `total_glued_long_words` | `39` | `0` | `0` |
| `mean_alpha_char_ratio` | `0.9728` | `0.6797` | `0.6804` |

---

## 4. Verbatim Step `2,000` Generation Outputs

All outputs below are copied verbatim from `checkpoints/phase1_lm/phase1_full_evaluation.json`:

### `NEURAL_TASK_SUITE` (Representative Samples)
- **Prompt:** `The Earth orbits the Sun once every`  
  **Output:** `' a and the\nthe t or is which all the. Thim'` (`d1=0.8182`, `d2=1.0`, `rep3=0.0`, `glued=0`)
- **Prompt:** `In physics, acceleration is defined as the rate of change of`  
  **Output:** `'\nthis of-and to in number. To a all they a\n'` (`d1=0.8182`, `d2=1.0`, `rep3=0.0`, `glued=0`)
- **Prompt:** `Question: What gas do plants absorb during photosynthesis? Answer:`  
  **Output:** `' The to of the A that the\nis he the'` (`d1=0.7000`, `d2=1.0`, `rep3=0.0`, `glued=0`)
- **Prompt:** `Question: What is the chemical symbol for water? Answer:`  
  **Output:** `' he The of this we a the\n* the\n\nA'` (`d1=0.6667`, `d2=1.0`, `rep3=0.0`, `glued=0`)

### Custom Prompts (Representative Samples)
- **Prompt:** `In classical mechanics, energy is conserved within an isolated system because`  
  **Output:** `' that the can and to it a the\nof conp a\na a, him '` (`loop=True`, `d1=0.7143`, `d2=0.9231`)
- **Prompt:** `The opposite of expand is`  
  **Output:** `' be and their and, a the the\nre in that the. But his went '` (`d1=0.7857`, `d2=1.0`, `rep3=0.0`)
- **Prompt:** `Define what a prime number is in simple words:`  
  **Output:** `' is\n* of the example, the, a\n*\n*\n\nFel Tium Ie the'` (`d1=0.8000`, `d2=1.0`, `rep3=0.0`)

### Unseen Held-Out Test Document Prefixes
- **`mathematics` (`wikipedia_en`):** `In mathematics, nonstandard calculus is the modern application of infinitesimals, in the sense of nonstandard analysis, to infinitesimal`  
  **Output:** `' and are or inverse. However isioned that as on be from an isodated for '` (`d1=1.0`, `d2=1.0`, `glued=0`)
- **`literature` (`project_gutenberg_pd`):** `“Here they saw such huge troops of whales, that they were forced to proceed with a great deal`  
  **Output:** `' the that\nin it I and as for the, the\nor to\na d in d; and'` (`d1=0.7059`, `d2=1.0`, `glued=0`)

---

## 5. Next-Token Probability Diagnostic (Space-Token Dominance)

On `best_val.pt` (Step `2,000`), top-10 next-token probabilities immediately after `"The Earth orbits the Sun once every"`:

| Rank | Token ID | Probability | Decoded Token |
| ---: | ---: | ---: | :--- |
| `1` | `264` | `0.9814` | `' '` |
| `2` | `291` | `0.0053` | `'\n'` |
| `3` | `283` | `0.0021` | `','` |
| `4` | `297` | `0.0018` | `'-'` |
| `5` | `286` | `0.0017` | `'.'` |
| `6` | `308` | `0.0003` | `"'"` |
| `7` | `301` | `0.0003` | `'"'` |
| `8` | `266` | `0.0003` | `'t'` |
| `9` | `1270` | `0.0002` | `'\n\n'` |
| `10` | `323` | `0.0002` | `':'` |

This confirms the model has strongly learned word-boundary spacing and punctuation syntax (`0` glued long words vs `39` at Step `0`), while remaining heavily undertrained for semantic content words.
