# BrainstineLM Phase 1 — Known Training Limitations & GPU Continuation Guide

**Recorded:** `2026-12-24`  
**Active Checkpoint:** `checkpoints/phase1_lm/best_val.pt` (`final_phase1.pt`, Step `2,000`, `2,047,458` non-pad tokens)

---

## 1. Environment & Compute Constraints

- **Hardware:** `2` vCPUs, `CUDA: False` (`fp32`), `4.0 GiB` RAM cgroup, `0 B` swap.
- **Tmpfs Memory Sharing:** Both `/` and `/tmp` are `tmpfs`-backed inside the `4.0 GiB` RAM budget. `/tmp/ml_venv` occupies `~1.1 GiB`, live training RSS is `~850–885 MiB`, and saving unpruned `74.5 MB` AdamW checkpoints eventually exhausts memory. Running safe `200`-step legs (`~173–185 s` each at `1,109–1,184` tokens/s) and pruning redundant intermediate checkpoints kept `1.2–1.5 GiB` available RAM through Step `2,000`.
- **Throughput Ceiling:** `~1,147` tokens/s on `2` CPU cores limits practical single-session CPU training to low millions of tokens (`~29.75 min` for `2.05M` tokens).

---

## 2. Undertraining & Data Scale Limitations

1. **Token Budget vs Chinchilla Scale:** At `5,853,184` parameters, a compute-optimal token budget (~`20×` parameters) is **`~117M` tokens**. Phase 1 CPU training processed **`2,047,458` tokens (`~57×` below Chinchilla)** and only **`0.21` epochs** (`21.48%` of unique windows) of Curated V3 (`9,534,881` tokens).
2. **Production Scale Targets Remain Future Work:**
   - Model target: `colab_starter` (`5.85M` params) is the Phase 1 development model; production targets (`70B` Dense / `200B` MoE, `131,072` vocab) require multi-GPU / distributed infrastructure.
   - Corpus target: Curated V3 (`9.53M` train tokens) is `0.95%` of the `1B`-token milestone and `0.019%` of the `50B+`-token target.
3. **Standalone Space Token Dominance (`id=264`):** Tokenizer V3 assigns `' '` as a standalone token (`~33.59%` of corpus tokens). On `best_val.pt`, after `"The Earth orbits the Sun once every"`, token `264` (`' '`) receives probability `0.9814`. While this rapidly eliminated glued words (`39 -> 0`), it biases early loss reduction toward whitespace/punctuation boundaries rather than semantic content tokens.
4. **Qualitative Fluency Gap:** Function-word scaffolding (`"the"`, `"of"`, `"and"`, `"a"`) and occasional domain vocabulary (`"number"`, `"inverse"`, `"However"`) are visible, and greedy repetition dropped `3.6×` (`0.2458 -> 0.0684`), but outputs are **not yet fluent or factually accurate** (`sampled` keyword hit `2.25%` on `37` held-out competence cases; `1` loop flag out of `22` prompt-battery prompts on `knowledge_physics`).
5. **Prefix-Only Evaluation Artifact:** Evaluating the unshuffled first `32` batches hits `100.0%` `project_gutenberg_pd` (`philosophy` in `val`, `literature` in `test`). Always use `evaluate_strided_split_bpb()` alongside prefix evaluation when comparing checkpoints.
6. **Legacy `corpus_v2_20m` Shards Absent:** `data/corpus_v2_20m/shards/` is not present on this container disk; only `data/corpus_v3_curated/shards/` is materialized. Accordingly, `tests/test_first_lm_training_workflow.py::test_real_corpus_preflight_and_three_way_leakage` fails if executed without V2 shards.
7. **Brief Step `800` Collapse Warning:** The `24`-batch sweep flagged `whitespace_prediction_collapse` at Step `800` (`non_ws=4.78%`), before recovering cleanly at Steps `1,200`, `1,600`, and `2,000` (`non_ws=5.55% -> 6.33% -> 6.67%`, `stable=True`, `warnings=[]`).

---

## 3. Recommended Continuation on Colab GPU (T4 / L4 / A100)

Use the updated single authoritative notebook: `notebooks/brainstine_phase_1_language_training.ipynb`.

1. Open the notebook in Google Colab and set **Runtime → Change runtime type → T4 / L4 / A100 GPU**.
2. Upload/seed `checkpoints/phase1_lm/step_000400_baseline.pt` (preserved baseline) and `checkpoints/phase1_lm/best_val.pt` (Step `2,000`) into `/content/drive/MyDrive/brainstine_phase1_lm/`.
3. Keep `ALLOW_CPU_FALLBACK = False` and run Sections `1–6`. Section `4` automatically resumes from the latest checkpoint and applies `reset_scheduler_on_resume=True` when extending `TARGET_MAX_STEPS` beyond the checkpoint's previous cosine horizon (`2,000`), preserving all learned weights and AdamW moments.
4. Recommended GPU target: `TARGET_MAX_STEPS = 12000` with `BATCH_SIZE = 16`, `SEQ_LEN = 256`, `GRAD_ACCUM = 2` (`8,192` tok/step) -> `~81.9M` additional tokens (`~8.6` epochs over Curated V3, approaching Chinchilla scale for `5.85M` params), while monitoring `val_strided` loss/BPB to stop before overfitting.
