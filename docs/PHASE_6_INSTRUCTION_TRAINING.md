# Brainstine Model Lab — Phase 6: Instruction Training (SFT) & Previous-Phase Resolution

Phase 6 implements Brainstine's complete independent **Supervised Instruction Fine-Tuning (SFT)** pipeline (`brainstine/instruction.py`, `brainstine/instruction_trainer.py`, `brainstine/train_cli.py`, `data/instruction/*`, and Part II Steps 1–15 of `notebooks/brainstine_colab.ipynb`), alongside the **Part A previous-phase corrections** across Phases 1–5.

> **Strict independence & honesty notice:** Brainstine trains strictly from its own `BrainstineLM` weights (`Pre-Norm LayerNorm + Learned/Sinusoidal + MHA + GELU`, randomly initialized in Phase 5). Zero external LLMs, zero external pretrained weights, and zero paid APIs are used anywhere. On this CPU-only runtime (`torch 2.16.0+cpu`, `CUDA available: False`), Stage A and Stage B SFT mechanics, assistant-only `-100` loss masking, document isolation, checkpoint recovery, CLI commands, and held-out evaluation are **verified with real execution**. **Scaled Stage C GPU pretraining (Phase 5) and scaled Stage C GPU SFT (Phase 6) remain outstanding** until run on a CUDA GPU with a multi-million-token pretraining corpus.

---

## 1. Part A — Previous-Phase Problem Resolution Summary (Phases 1–5)

1. **Phase 1 → Phase 2 Architecture Reconciliation (`brainstine/config.py`, `brainstine/model.py`):**
   - Documented `AUTHORITATIVE_ARCHITECTURE_SPEC` explicitly (`Pre-Norm LayerNorm + Learned/Sinusoidal Positional Encoding + Multi-Head Causal Self-Attention + GELU MLP + weight-tied output head`).
   - Added `validate_architecture_consistency(config, model=None, tokenizer=None, strict_vocab_match=True)` enforcing `config ↔ model ↔ tokenizer ↔ checkpoint` agreement and cleanly rejecting mismatched specs (including unsupported Phase-1 draft fields `rmsnorm`, `rope`, `gqa`, `swiglu`).
2. **Phase 2 & 2.1 Hardening (`brainstine/tokenizer.py`, `brainstine/training.py`, `brainstine/checkpoint.py`, `docs/PHASE_2_1_HARDENING.md`):**
   - Verified lossless UTF-8 byte fallback (`v2`), legacy `v1` backward compatibility, token-weighted gradient accumulation with incomplete micro-batch flushes, warmup+cosine LR decay, and `v2` checkpoint recovery.
   - Executed and documented real pure-Python BPE throughput benchmarks on `data/pretraining/brainstine_general_cc0.jsonl` (`430,016 char/s` encode, `2,188,360 tok/s` decode).
3. **Phase 3 & 4 Consistency (`brainstine/__init__.py`, `pyproject.toml`, `brainstine/training.py`):**
   - Bumped version consistently to `0.6.0` across `pyproject.toml` and `brainstine/__init__.py` and exported all Phase 1–6 public APIs.
   - Extended `PreparedBatch` (`document_ids: Optional[torch.Tensor]`) and `run_training_loop(..., ignore_index=...)` so document-boundary isolation and custom ignore indices work uniformly across pretraining and instruction SFT.
4. **Phase 5 Status & Expanded Starter Corpus Check (`data/pretraining/brainstine_general_cc0.jsonl`, `docs/PHASE_5_PRETRAINING.md`):**
   - Created an expanded `CC0-1.0` general-domain educational corpus (`132` documents, `47,283` chars, `15,777` tokens at `vocab_size=4096`) spanning 15+ academic & everyday topics, and verified `BrainstineConfig.colab_starter` (`5,853,184` params) CPU training/resumption (`val_loss 8.3187 -> 5.3687`).
   - Kept Phase 5 status strictly honest: **infrastructure-verified; Stage C GPU pretraining outstanding**.

---

## 2. Phase 6 Conversation Dataset & Licensing Pipeline

### Files
- `data/instruction/README.md` — Dataset policy, schema, category distribution, and balance rules.
- `data/instruction/brainstine_sft_train_cc0.jsonl` — `72` verified `CC0-1.0` single-turn and multi-turn training conversations across `17` categories.
- `data/instruction/brainstine_sft_val_cc0.jsonl` — `30` strictly held-out `CC0-1.0` validation & behavioral evaluation conversations covering all `17/17` training task categories (`0` conversation overlap, `0` user-prompt overlap, `0` contradictory `expected_keywords`).

### Schema (`ConversationTurn` & `ConversationExample`)
Each JSONL row validates cleanly via `load_conversation_dataset(path, strict=True)`:
- `example_id`, `task_category`, `domain`, `license` (allowlisted via `ALLOWED_LICENSES`), `source`, `attribution`
- `messages`: ordered list of `{ "role": "system" | "user" | "assistant", "content": "..." }` containing non-empty content, at least one `user` turn, and at least one `assistant` turn
- Optional `context` (for document-grounded QA, summarization, and quiz tasks)
- Optional evaluation probe hints (`expected_keywords`, `expected_format`, `expects_clarification`, `expects_refusal`)

### General-Purpose Educational Mix (Minimal Coding)
Covers all `17` non-coding general-purpose categories (`coding_fraction = 0.0` in current `102`-record train/val splits):
- Direct factual QA, educational explanations, math step-by-step reasoning, science, language & writing improvement, document understanding, summarization, logical reasoning, multi-step constraint following, structured JSON/numbered-list outputs, multi-turn contextual dialogue, context-dependent reading comprehension, ambiguous prompt clarification requests, and safe refusal/missing-information honesty, plus quiz generation, tutoring, and content creation.

---

## 3. Serialization, Assistant-Only Loss Masking (`-100`), & Document Isolation

`serialize_conversation_segments()` and `encode_conversation_example()` format every conversation with explicit structural delimiters:

```text
<BOS>[SYSTEM]...system prompt...
[END_TURN][USER]...optional Context + user prompt...
[END_TURN][ASSISTANT]...assistant reply...
[END_TURN]<EOS>
```

For causal next-token targets (`input_ids = tokens[:-1]`, `targets = tokens[1:]`):
- Under `v3` tokenization (`[SYSTEM]=4, [USER]=5, [ASSISTANT]=6, [END_TURN]=7`), each role marker encodes atomically to a single token ID without merging into adjacent text.
- `<BOS>`, `[SYSTEM]`, system content, `[USER]`, document context, user content, turn delimiters after system/user, `[ASSISTANT]`, and padding receive `target = -100` (`SFT_IGNORE_INDEX`).
- **Only** assistant turn content tokens, assistant `[END_TURN]` delimiters, and final `<EOS>` receive real next-token target IDs.
- Long conversations exceeding `max_seq_len` (`6/72` train and `2/30` val at `max_seq_len=256` under `v3`) are handled by `segment_conversation_example()`, which splits along turn and sentence boundaries while preserving full assistant responses and final `[END_TURN]<EOS>` supervision rather than silently truncating answers mid-reply.
- When `pack_conversations=True`, `prepare_conversation_batch()` packs segmented sequences up to `max_seq_len`, inserts `<EOS> -> <BOS>` transitions with `target = -100` across boundaries, and passes explicit `document_ids` into `BrainstineLM` attention so no token in Conversation B can attend to tokens from Conversation A.

---

## 4. Phase 5 Base Checkpoint Handoff & Stage Budgets

`run_instruction_training()` and `run_staged_instruction_training()` (`brainstine/instruction_trainer.py`) enforce strict handoff discipline:
1. Requires a verified Phase 5 base checkpoint (`require_base_checkpoint=True` default) via `verify_and_inspect_base_checkpoint()` — refusing to fall back silently to fresh random weights.
2. Enforces `BrainstineConfig`, vocabulary size, and `tokenizer_metadata` compatibility (`CheckpointCompatibilityError` on mismatch).
3. Inspects `step` and `total_tokens_seen` in the base checkpoint and emits an explicit warning whenever `total_tokens_seen < 100_000`, making clear that Phase 6 SFT does **not** compensate for missing large-scale Phase 5 pretraining.
4. Supports three SFT stages:
   - `sft_stage_a_smoke`: fast pipeline & masking smoke verification.
   - `sft_stage_b_pilot`: controlled pilot with held-out assistant validation, pause/resume checkpoint verification (`stop_after_step` → `resume_from="latest"`), and overfitting checks (`analyze_training_health`).
   - `sft_stage_c_scale`: gated by `evaluate_sft_stage_c_readiness()` on **CUDA GPU** and **sufficiently pretrained Phase 5 base checkpoint** (`min_base_tokens_required >= 100,000`).

---

## 5. Colab Notebook & CLI Usage

### Google Colab (`notebooks/brainstine_colab.ipynb`)
- **Part I (`# Section 1:` .. `# Section 11:`):** Complete Phase 5 Base Model Pretraining Workbench.
- **Part II (`# Phase 6 — Step 1:` .. `# Phase 6 — Step 15:`):** All 15 ordered Phase 6 SFT cells (Drive mount, hardware check, package verify, Phase 5 base checkpoint verification, SFT dataset audit, token & `-100` mask preview, hyperparameters, initialization, Stage A smoke, Stage B pilot, held-out evaluation, Drive checkpoint save, checkpoint recovery & reload check, interactive prompt generation, and Markdown/JSON report export).

### CLI Subcommands (`brainstine-train`)
```bash
# Audit conversation train/val splits, licenses, balance, and assistant token masking
brainstine-train sft-audit \
  --train-dataset data/instruction/brainstine_sft_train_cc0.jsonl \
  --val-dataset data/instruction/brainstine_sft_val_cc0.jsonl \
  --tokenizer <TOKENIZER_JSON>

# Run staged Phase 6 SFT from a verified Phase 5 checkpoint
brainstine-train sft-stages \
  --base-checkpoint <PHASE5_CKPT_OR_DIR> \
  --tokenizer <TOKENIZER_JSON> \
  --train-dataset data/instruction/brainstine_sft_train_cc0.jsonl \
  --val-dataset data/instruction/brainstine_sft_val_cc0.jsonl \
  --work-dir <OUT_DIR>

# Evaluate a saved Phase 6 checkpoint on held-out probes (with train leakage check)
brainstine-train sft-eval \
  --checkpoint <SFT_CKPT> \
  --tokenizer <TOKENIZER_JSON> \
  --val-dataset data/instruction/brainstine_sft_val_cc0.jsonl \
  --train-dataset data/instruction/brainstine_sft_train_cc0.jsonl

# Generate a standalone assistant reply from a Phase 6 checkpoint
brainstine-train sft-generate \
  --checkpoint <SFT_CKPT> \
  --tokenizer <TOKENIZER_JSON> \
  --prompt "Explain kinetic energy in one sentence."
```

---

## 6. Actual Verified CPU Execution Results (No Unverified GPU Claims)

Executed directly end-to-end via `brainstine-train` CLI and `notebooks/brainstine_colab.ipynb` in this CPU-only container (`torch 2.16.0+cpu`, `fp32`, `BrainstineConfig.colab_starter`, `5,853,184` parameters, `vocab_size=4096`):

- **Base Phase 5 checkpoint used:** `brainstine_step_000006.pt` trained on `data/pretraining/brainstine_general_cc0.jsonl` (`6` steps, `1,536` base tokens seen, Phase 5 `val_loss=5.3687`, `ppl=214.59`). Explicitly flagged by Phase 6 base inspection as under-scale (`1,536 < 100,000` tokens).
- **Held-out SFT baseline (before SFT updates):** `val_loss = 6.1179`, `val_perplexity = 453.91`, `val_assistant_accuracy = 30.77%` (`702` unmasked assistant val tokens across `13` disjoint val conversations).

| SFT Stage | Steps | Assistant Tokens Seen | Throughput (`fp32`) | Val Loss Progression | Val Perplexity | Stable |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `sft_stage_a_smoke` | `0 → 2` | `220` | `142.44 tok/s` | `6.1179 → 6.0863` | `439.77` | `True` |
| `sft_stage_b_pilot_part1_pause` | `0 → 3` | `655` | `263.26 tok/s` | `6.1179 → 6.0605` | `428.58` | `True` |
| `sft_stage_b_pilot` (resumed) | `3 → 6` | `1,322` | `217.89 tok/s` | `6.0605 → 6.0365` | `418.42` | `True` |
| `sft_stage_c_scale` | `blocked` | `—` | `—` | **Blocked by Stage C gate** | `—` | `—` |

- **Behavioral probe outcome on tiny CPU budget (honest reporting):** Held-out assistant cross-entropy decreased smoothly (`6.1179 → 6.0365`), `sft_stage_c_scale` blocked cleanly (no CUDA GPU; `1,536` base tokens `< 100,000`), and greedy generation after only 6 CPU steps on `5.85M` params produced whitespace prior tokens (`'   ...'` → stripped `non_empty_reply_rate = 0.0%`, `keyword_recall = 0.0%`), confirming quantitatively that small CPU sanity steps verify **engineering & SFT loss-masking mechanics cleanly**, while coherent instruction following still awaits Phase 5 + Phase 6 GPU scaling.
