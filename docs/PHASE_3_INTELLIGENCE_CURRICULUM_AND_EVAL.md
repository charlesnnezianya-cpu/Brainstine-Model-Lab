# Brainstine Model Lab — Phase 3 Curriculum, Neural Training & Intelligence Evaluation

## 1. Progressive 6-Stage Curriculum (`brainstine/phase3_curriculum.py`)

Exported manifest: `data/corpus_phase3/curriculum_manifest.json` (`contamination_free=true`, `heldout_eval_leakage_hits=[]`).

Covers all 11 required capabilities (`A–K`):
`A_language_understanding`, `B_reading_comprehension`, `C_mathematics`, `D_scientific_understanding`, `E_general_knowledge`, `F_logical_and_multi_step_reasoning`, `G_instruction_following`, `H_programming_and_code_understanding`, `I_educational_tutoring`, `J_document_understanding`, `K_context_retention_and_consistency`.

| Stage | ID | Mix Weight | LR Mult | Primary Sources |
| ---: | :--- | ---: | ---: | :--- |
| 1 | `foundational_language` | `0.40` | `1.00` | `corpus_v3_curated/shards`, `corpus_phase3/shards` |
| 2 | `instruction_qa` | `0.10` | `0.50` | `brainstine_sft_train_v2_cc0.jsonl` (`87` convs), `brainstine_instruction_cc0.jsonl` |
| 3 | `math_science` | `0.15` | `0.45` | `reasoning_suite_phase3/train.jsonl` (math & science domains) |
| 4 | `logical_reasoning` | `0.15` | `0.40` | `reasoning_suite_phase3/train.jsonl` (logic, multi-step, RC, planning, error correction) |
| 5 | `programming_structured` | `0.10` | `0.35` | `corpus_v3_curated` CS/algorithms + `instruction_execution` |
| 6 | `educational_tutoring` | `0.10` | `0.25` | `corpus_phase3_secondary/shards` + `explanation_generation` (with Stage 1 replay) |

**Status:** **Designed & Data-Mapped** (`2,240` verified reasoning train items, `87` SFT v2 conversations, `0` held-out leakage hits). Full 6-stage training awaits GPU runtime via `notebooks/brainstine_phase_3_training.ipynb`.

## 2. Executed Real Phase 3 Neural Continuation Run (`Step 2,000 -> 2,050`)

Runner: `scripts/run_phase3_pilot_training.py` -> `brainstine.phase2_training.run_phase2_training()`  
Full JSON record: `docs/PHASE_3_TRAINING_RUN.json`

| Field | Measured Value |
| :--- | :--- |
| `run_mode` | `exact_continuation` (`use_fresh_optimizer=False`, `reset_scheduler_on_resume=True`) |
| Preserved Baseline | `checkpoints/phase1_lm/best_val.pt` (`Step 2,000`, SHA-256 `7c861acb...fa7d`, **unchanged**) |
| New Phase 3 Checkpoint | `checkpoints/phase3_lm/brainstine_step_002050.pt` (`74,571,875` B, SHA-256 `82d2948a...aca4`) |
| Dataset Trained On | `data/corpus_phase3/shards/` (`manifest_sha256=83256a31...8cba9`, `0` leakage) |
| Unique Corpus Tokens (Phase 3 Delta) | `3,022,471` train / `160,630` val (combined `V3 + P3`: `12,557,352` unique train tokens) |
| Tokens Processed This Run (`50` steps) | `~51,192` non-pad tokens (`batch_size=4, seq_len=128, grad_accum=2`) |
| Cumulative Tokens Processed (`0 -> 2,050`) | `2,098,650` non-pad tokens (distinct from unique corpus size) |
| Real Weight Mutation | **`101 / 101` tensors changed**, `L2 delta = 2.788993` |
| Throughput & Wall Time | `988.57` tok/s mean (`56.96s` wall on 2-vCPU CPU) |
| LR Schedule | Cosine warmup (`warmup=5`, `peak=2.0e-4`, `min=5.0e-5`, `weight_decay=0.1`, `max_grad_norm=1.0`) |

### Unseen Phase 3 Delta Validation Progression (`8,191` non-pad tokens)

| Step | `val_loss` (nats) | `val_perplexity` | `val_accuracy` |
| ---: | ---: | ---: | ---: |
| `2,000` (baseline on new delta) | `3.953571` | `52.12` | `35.26%` |
| `2,025` | `3.867132` | `47.81` | `35.81%` |
| `2,050` | **`3.840008`** (`-0.1136`) | **`46.53`** (`-5.60`) | **`35.93%`** (`+0.67 pp`) |

## 3. 10-Domain Intelligence Evaluation (`Step 2,000` vs `Step 2,050`)

Full JSON record: `docs/PHASE_3_INTELLIGENCE_EVAL_RESULTS.json`  
Leakage audit: `clean=true` (`20` prompts checked against `2,534` V3 train docs, `0` leaked). Chance 4-way MCQ accuracy = `25.0%`.

| Split Kind | Metric | `Step 2,000` (Baseline) | `Step 2,050` (Phase 3) | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `generalization_test` (`20` cases) | Mean loss (nats) | `4.3241` | `4.3917` | `+0.0676` |
| `generalization_test` | Mean perplexity | `75.50` | `80.78` | `+5.28` |
| `generalization_test` | MCQ accuracy (`20` items) | `10.0%` | `20.0%` | `+10.0 pp` |
| `generalization_test` | Keyword hit rate | `5.0%` | `5.0%` | `0.0 pp` |
| `generalization_test` | Mean distinct-1 / rep loops | `0.640` / `9` | `0.582` / `6` | `-0.058` / `-3` |
| `memorization_probe` (`10` V3 probes) | Mean loss (nats) | `3.7479` | `3.8259` | `+0.0780` |
| `memorization_probe` | Mean perplexity | `42.43` | `45.88` | `+3.44` |
| `memorization_probe` | Mean distinct-1 / rep loops | `0.567` / `5` | `0.390` / `8` | `-0.177` / `+3` |

**Honest Interpretation:** On the newly introduced Gutenberg-heavy Phase 3 delta (`746/754` Public-Domain books), validation loss improved cleanly (`-0.1136` nats, `-5.60` PPL) and MCQ accuracy ticked from `10%` to `20%` (still below `25%` random chance — a `5.85M` model is not yet reasoning accurately). Meanwhile, slight loss drift on both V3 memorization probes (`+0.0780` nats) and the unseen 10-domain suite (`+0.0676` nats) demonstrates mild **domain-shift forgetting** when stepping solely on `corpus_phase3` without replay from `corpus_v3_curated`. This confirms the necessity of mixed-corpus Stage 1 training plus GPU-scale epochs.
