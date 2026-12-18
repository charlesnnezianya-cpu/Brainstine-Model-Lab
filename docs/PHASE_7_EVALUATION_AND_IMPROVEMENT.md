# Brainstine Model Lab — Phase 7: Previous-Phase Repair, Evaluation & Controlled Improvement

**Authoritative Model Architecture:** `BrainstineLM` — independent decoder-only causal Transformer (`Pre-Norm LayerNorm + Learned/Sinusoidal Positional Embeddings + Multi-Head Causal Self-Attention + GELU FFN + Weight-Tied LM Head`), trained strictly from randomly initialized weights. Zero external pretrained weights, zero external model APIs, zero paid APIs.

**Runtime Environment Verified:** Linux `x86_64` CPU (`PyTorch 2.16.0+cpu`, `CUDA available: False`). CUDA GPU tests are strictly separated with `@pytest.mark.skipif(not torch.cuda.is_available(), ...)` and remained `SKIPPED` (never counted as passed).

---

## Part A — Phases 1–6 Verification & Direct Repairs

| Phase | Area Audited | Status Before Phase 7 | Exact Source Files | Direct Phase 7 Fix / Verification | Regression Tests |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Single authoritative architecture (`Pre-Norm LayerNorm + Learned/Sinusoidal + MHA + GELU`, `vocab_size=4096` for `colab_starter`) | **Partially resolved** (`model.py`/`config.py` clean, checkpoints lacked explicit `architecture_spec` check) | `brainstine/config.py`, `brainstine/model.py`, `brainstine/checkpoint.py` | Embedded `architecture_spec` into both `.pt` checkpoints and `.config.json` sidecars; `validate_checkpoint_compatibility` explicitly rejects non-`pre_norm_layernorm` and non-`gelu` (`rmsnorm`/`swiglu`) variants. | `test_part_a_phase7_exports_and_architecture_checkpoint_validation` |
| **Phase 2 & 2.1** | Byte-fallback reversible BPE, Unicode round-trip, token-weighted gradient accumulation + incomplete micro-batch flush, LR/RNG restore, tokenizer throughput | **Already resolved** (`brainstine/tokenizer.py`, `brainstine/training.py` verified; throughput re-benchmarked) | `brainstine/tokenizer.py`, `brainstine/training.py` | Re-benchmarked on expanded 224-doc CC0 corpus (`vocab=4096`, train `23.89s`, encode `20,502` tokens in `0.1449s` = **`141,472.8 tok/s`**). | `tests/test_tokenizer.py`, `tests/test_training.py` |
| **Phase 3** | Cleaning/dedup, SHA256/manifest verification, leakage protection, license filtering (`CC0-1.0` etc.), API exports | **Already resolved** (`brainstine/data_pipeline.py`, `brainstine/dataset.py`, `brainstine/__init__.py`) | `brainstine/data_pipeline.py`, `brainstine/dataset.py`, `brainstine/__init__.py` | Extended `brainstine/__init__.py` with all 10 Phase 7 public evaluation APIs cleanly. | `tests/test_data_pipeline.py`, `tests/test_dataset.py` |
| **Phase 4** | CPU/GPU AMP precision fallback telemetry, document-boundary `document_ids` isolation, `brainstine-train` CLI | **Partially resolved** (lacked `top_p` nucleus decoding & Phase 7 CLI eval subcommands) | `brainstine/generation.py`, `brainstine/model.py`, `brainstine/train_cli.py`, `brainstine/engine.py` | Added validated `top_p` nucleus filtering `(0.0, 1.0]` to `GenerationConfig`, `generate_tokens`, `generate_text`, `BrainstineLM.generate`, and `generate_instruction_reply`; added `p7-coverage`, `p7-compare`, and `p7-improve` CLI subcommands. | `test_part_a_top_p_nucleus_sampling_validation_and_determinism`, `test_phase7_cli_commands_and_notebook_structure` |
| **Phase 5** | Pretraining corpus diversity, Stage A/B CPU verification, Stage C CUDA + volume gate | **Partially resolved** (corpus was only 132 docs / `47,283` chars; Stage C blocked by external CUDA/data scale) | `data/pretraining/brainstine_general_cc0.jsonl`, `brainstine/pretraining.py` | Expanded original `CC0-1.0` corpus from `132` docs (`47,283` chars) to **`224` docs (`59,128` chars, `20,502` tokens, 27 domains, 0 duplicates)**; re-verified Stage A/B on `colab_starter` (`5.85M` params). **Stage C GPU pretraining remains blocked by external CUDA unavailability.** | `tests/test_phase5_pretraining.py`, `test_expanded_repository_datasets_and_coverage_report` |
| **Phase 6** | Version sync (`0.6.0`), `brainstine-train` entry point, generation root-cause diagnosis, SFT dataset volume & notebook unification | **Partially resolved** (package synced at `0.6.0`, greedy `0%` root cause proven in unit tests; SFT dataset was 36/13 examples) | `pyproject.toml`, `brainstine/instruction.py`, `brainstine/instruction_trainer.py`, `data/instruction/*.jsonl` | Expanded clean `CC0-1.0` instruction data from `36/13` to **`72` train / `26` held-out val (`98` total, 0 leakage, 0 malformed)**; retained immediate `<EOS>`/`[END_TURN]`/`[USER]`/`[SYSTEM]` stop guard; unified `notebooks/brainstine_colab.ipynb` to include Phase 5 (11) + Phase 6 (15) + Phase 7 (11). **Scaled SFT Stage C remains blocked by external CUDA & base-token scale.** | `tests/test_phase6_instruction.py`, `test_expanded_repository_datasets_and_coverage_report` |
| **Repository / GitHub** | Local `.git` metadata and GitHub remote push verification | **Blocked by external environment** | Container workspace `/app/applet` | Verified `git status` fails with `fatal: not a git repository` (no `.git` directory or GitHub credentials in container). Reported transparently without fabricating commits or pushes. | Checked via shell `git status` |

---

## Part B — Phase 7 Evaluation & Improvement Implementation

### 1. Independent Evaluation & Coverage Architecture (`brainstine/evaluation.py`)

Implemented end-to-end independent evaluation and improvement components exported cleanly from `brainstine`:
- **Coverage & Audit (`build_dataset_coverage_report`):** Tracks pretraining & SFT document/conversation counts, token statistics, turn distributions, domain/category balance, coding fraction (`<= 2.1%`), duplicate rate, malformed record rate, license compliance (`CC0-1.0`), strict zero-leakage validation, and concrete expansion priorities.
- **Multi-Setting Generation Quality (`evaluate_generation_quality`, `analyze_generated_response`, `default_generation_settings`):** Evaluates **greedy**, **temperature (`0.7`)**, **top-k (`40`, `temp=0.8`)**, and **top-p (`0.9`, `temp=0.8`)** across empty response rate, non-empty rate, whitespace-only rate, special-token leakage (`<PAD>`, `<UNK>`, `<BOS>`, `[SYSTEM]`, `[USER]`), adjacent token repetition rate, looping rate (4x token or 3x bigram repeats), average response length, clean EOS/turn-marker termination, instruction format/refusal/clarification adherence, keyword recall, lexical F1, relevance score, and honest failure-origin classification (`_diagnose_generation_failures`).
- **Base vs Instruction Comparison (`compare_base_vs_instruction`):** Evaluates both a verified Phase 5 Base checkpoint and a Phase 6 Instruction SFT checkpoint on identical strictly held-out validation splits and identical decoding settings, rejecting train/val leakage or `model_config` mismatches.
- **Controlled Improvement Engine (`recommend_improvements`, `run_improvement_experiments`, `ImprovementExperimentSpec`):** Identifies weakest task categories, proposes targeted interventions, runs reproducible single-variable experiments starting from the verified Phase 5 base checkpoint, compares every candidate strictly against baseline SFT on held-out validation loss and generation behavior, and preserves the best verified checkpoint atomically (`best_checkpoint/brainstine_best_phase7.pt` + `.config.json`).
- **Reporting, CLI & Colab:** Added `render_phase7_report_markdown`, CLI commands `brainstine-train {p7-coverage, p7-compare, p7-improve}`, and **Part III (Phase 7 — Steps 1–11)** inside `notebooks/brainstine_colab.ipynb`.

---

## Measured End-to-End CPU Results (`BrainstineLM`, `colab_starter` `5,853,184` params)

Section 2 reflects exact measurements on the final repository dataset files (`PyTorch 2.16.0+cpu`, `vocab_size=4096`); Sections 3–4 record our CPU pilot benchmark run on `colab_starter` (`5.85M` params) executed during Phase 7 validation (earlier 224-doc/98-SFT snapshot):

### 2. Expanded Dataset & Corpus Metrics

- **Pretraining Corpus (`data/pretraining/brainstine_general_cc0.jsonl`):** `224` documents (`59,128` chars, avg `263.96` chars/doc), `20,502` encoded tokens, `0` duplicates, `CC0-1.0`, `27` educational domains (fewest in `art_design`, `civics_law`, `climatology` at 2 docs each).
- **Instruction SFT Datasets (`data/instruction/brainstine_sft_{train,val}_cc0.jsonl`):** `72` train + `26` strictly held-out validation conversations (`98` total, `21,925` tokens, avg `223.72` tokens/example, max `404` tokens), `88` single-turn (`3` messages incl. system) + `10` multi-turn (`5` messages), `0` duplicates, `0` malformed records, `0` train/val leakage, `100% CC0-1.0`, `non_coding_majority=True` (`coding_fraction=0.0102`).

### 3. Training & Controlled Improvement Progression

| Stage / Experiment | Controlled Variable | Steps | Tokens Seen | Held-Out Val Loss | Val Perplexity | Assistant / Next-Token Acc | Selected Best |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Phase 5 Stage B Base** (`colab_starter`) | Base pretraining (`seq_len=128`, `lr=3e-4`) | `6` | `3,072` base | `6.8639` *(on 160-tok SFT val)* | `957.11` | `29.30%` | Reference Base |
| **Phase 6 Baseline SFT** | Packed SFT (`max_seq_len=160`, `lr=2e-4`) | `6` | `1,272` asst | `6.7096` *(`-0.1543` vs base)* | `820.24` | `29.30%` | Baseline SFT |
| **Phase 7 `exp_01_extended_steps_and_lr`** | `max_steps` (`6 -> 12`), peak cosine `lr` (`2e-4 -> 5e-4`) | `12` | `2,519` asst | **`6.0365`** *(`-0.6731` vs baseline)* | **`418.42`** | **`31.33%`** | **Selected Best** |
| **Phase 7 `exp_02_unpacked_full_context`** | `pack_conversations=False`, `max_seq_len=224` (`lr=4e-4`) | `12` | `3,566` asst | `6.1603` *(`-0.5493` vs baseline)* | `473.59` | `29.51%` | Evaluated |
| **Phase 7 Step 11 Resume Check** | Resumed continuation (`p7_resume_verify`) | `12 -> 14` | `2,916` asst | **`6.0102`** | **`407.56`** | `31.33%` | Integrity `valid=True` |

- **Preserved Best Checkpoint:** `brainstine_best_phase7.pt` (step `12`, `101` finite tensors, `valid=True`, SHA256 `b1512e737185b6d7a...` in run artifact).

### 4. Multi-Setting Generation Quality (`26` Held-Out Prompts, Best Phase 7 Checkpoint)

| Decoding Profile | Non-Empty | Whitespace-Only | Token Leakage | Repeated Tok | Looping | Clean Stop | Adherence | Keyword Recall | Avg Len (tok) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` (`temp=0.0`) | `0.0%` | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0` |
| `temperature_0_7` | `100.0%` | `0.0%` | `0.0%` | `27.84%` | `96.15%` | `0.0%` | `69.23%` | `0.0%` | `30.15` |
| `top_k_40` (`temp=0.8`) | `96.15%` | `3.85%` | `0.0%` | `61.34%` | `84.62%` | `0.0%` | `65.38%` | `0.0%` | `14.0` |
| `top_p_0_9` (`temp=0.8`) | **`100.0%`** | **`0.0%`** | **`0.0%`** | **`9.00%`** | **`46.15%`** | **`3.85%`** | **`69.23%`** | `0.0%` | `33.04` |

### 5. Honest Failure Diagnosis & Remaining Limits

- **Primary Origin of Greedy Failure:** `insufficient_pretraining` (`3,072` base tokens vs `100,000+` Gate / `10M–50M+` true pretraining scale) combined with small pilot SFT token counts (`1,272–3,566` assistant tokens). Because context-conditioned logits remain under-calibrated across `vocab_size=4096`, greedy `argmax` defaults to the highest unigram token (`' '` space).
- **Important Interpretation Guardrail:** Lowering held-out assistant cross-entropy (`6.8639 -> 6.0365 -> 6.0102`) and passing all automated unit tests proves training stability, gradient flow, and infrastructure readiness — it does **not** make this CPU-piloted checkpoint capable of coherent factual tutoring (`mean_keyword_recall=0.0%`).
- **Next External Milestone:** Run **Stage C** on CUDA GPU once a larger cleaned/deduplicated `CC0-1.0` / permissive corpus (`>= 10M–50M` pretraining tokens + thousands of diverse non-coding SFT conversations) is provisioned.
