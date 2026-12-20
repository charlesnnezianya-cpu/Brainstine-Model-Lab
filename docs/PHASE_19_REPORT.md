# Brainstine Model Lab — Phase 19 Report

**Generated (UTC):** 2026-12-20  
**Scope:** Track A Neural Training & Evaluation (`track03_p19_*`), Track B Verified 20M-Token Corpus Acquisition (`data/corpus_phase19_v1/`), Controlled Tokenizer v3/v4 Comparison, Retrieval Repair (`15/15`), Deployment Hardening, and Colab Multi-Epoch GPU Preparation.  
**Constraint Compliance:** Free resources only, zero fabricated training/GPU/dataset metrics, strict separation of neural weights vs SQLite retrieval vs deterministic symbolic solvers, `BrainstineLM` architecture and `tokenizer_v3` preserved intact.

---

## 1. Audited Starting State (Container Reality Check)

- `data/corpus_phase18_v1/shards/manifest.json` verified intact: SHA-256 `3874b08c2473bb17abeb7892d126c9e1a588895d40188215ec1fedc72f24bbfe` (`3,520,661` train / `521,040` val / `265,206` test tokens; `48/49` subjects, missing `everyday_mathematics`).
- Pre-existing `.pt` checkpoints from Phases 16–18 (`track02_p18_v3_continued/brainstine_step_000448.pt`) were **not present** inside the repository container (`0` `.pt` files on disk, `.git` absent). Rather than fabricating or substituting a checkpoint, Phase 19 initiated a clean, reproducible Track 03 baseline on `corpus_phase18_v1` and continued its verified weights, optimizer, and RNG state onto `corpus_phase19_v1`.
- CUDA was unavailable locally (`cpu` only, `torch 2.16.0+cpu`).

## 2. Track B — Verified Corpus Expansion (`corpus_phase19_v1`)

Built immutable snapshot `data/corpus_phase19_v1/shards/` (`manifest_sha256`: `9e944f545e89356cdd0b4705722cc4873bcee310f4f49b9cc198fd8d0584b5db`):

- **Verified Unique Train Tokens (`tokenizer_v3`):** **`21,674,599`** (`+18,153,938` net new vs Phase 18's `3,520,661`; **1M and 10M milestones reached; 20M Phase 19 milestone exceeded**)
- **Validation Tokens:** `1,308,858` (`318` docs)
- **Test Tokens:** `894,460` (`213` docs)
- **Total Tokens Across All Splits:** `23,877,917` (`6,419` docs total)
- **Domain Coverage:** **`49 / 49` (`100.0%`)** canonical subjects (`49` strong, `0` weak, `0` missing; `everyday_mathematics`: `517,496` tokens)
- **Approved Commercial-Safe Licenses (`Train + Val`):** `CC-BY-SA-4.0` (`22,961,492` tokens across `wikipedia_en`, `wikibooks_en`, `simple_wikipedia_en`) + `CC0-1.0` (`21,965` tokens across `brainstine_general_cc0`); `0` CC-BY-NC/ND or unlicensed records.
- **Anti-Leakage Audit:** `doc_overlap_count = 0`, `leakage_detected = False`; Phase 18 held-out `val`/`test` documents locked out of Phase 19 `train`.

## 3. Track A — Executed CPU Neural Pretraining & Evaluation (`v2`)

1. **Stage 1 (`artifacts/runs/track03_p19_p18base` on `corpus_phase18_v1`):**
   - Trained `0 -> 160` steps across two resumed legs (`--stop-after-step 80` + `--resume latest --stop-after-step 160`), processing `163,840` non-pad tokens (`~1,008–1,370 tok/s`).
   - Validation trajectory: `val_loss` `4.7299 -> 4.5888 -> 4.4566 -> 4.4031` (`PPL 113.28 -> 81.70`).
2. **Stage 2 (`artifacts/runs/track03_p19_v1_continued` on `corpus_phase19_v1`):**
   - Continued via `--continue-from ...brainstine_step_000160.pt --reset-scheduler` from step `160 -> 280 -> 400` (`409,600` cumulative non-pad tokens, `~0.0189` epochs of `21,674,599` train tokens).
   - Held-out Phase 19 evaluation (`step_000000` -> selected best `step_000400`):
     - Val BPB: `4.5307 -> 2.3271` | Test BPB: `4.5749 -> 2.2278`
     - Val Loss: `8.3928 -> 4.3108` (`PPL 4415.27 -> 74.50`) | Test Loss: `8.4024 -> 4.0916` (`PPL 4457.55 -> 59.83`)
     - Val/Test Non-WS Acc: `0.10% / 0.02% -> 2.36% / 3.76%`
     - Early vocabulary collapse (`2–7` unique top-1 predictions at steps 40–240) recovered to `15` unique predicted tokens (`stable_and_non_collapsed=True`) by steps 280–400.
     - Best checkpoint SHA-256: `2313a041c2004518d212617817cd8a37df93940aea644c2491f85d6f8e90cbee`.
   - **Honest Capability Assessment:** At `409,600` cumulative tokens (`1.89%` of 1 epoch on `21.67M`), free generation outputs are still function-word dominant (`0.0%` keyword hit rate on the 32 held-out `neural_eval_v2` prompts). Multi-epoch GPU training (`1–2+` epochs = `21.7M–43.3M` tokens) via Colab is required next for coherent semantic generation.

## 4. Controlled Tokenizer v3 vs v4 Comparison (`corpus_phase19_v1`, 120 Steps Each)

- **Tokenization Efficiency (`train_docs`):** `v3` = `21,674,599` tokens (`2.672 B/tok`) vs `v4` = `14,594,211` tokens (`3.804 B/tok`, **`1.485x`** compression).
- **Matched-Compute 120-Step Results (`122,880` tok/run, CPU):**
  - `v3` Val/Test BPB: **`2.4658 / 2.3478`** vs `v4`: `2.5639 / 2.5182`
  - `v3` Val/Test Non-WS Acc: `2.17% / 3.46%` vs `v4`: **`5.64% / 6.14%`**
  - `v3` Pred Space %: `62.7% / 61.1%` vs `v4`: **`0.0% / 0.0%`**
  - `v3` Throughput: `1,201.2 tok/s` (`3,210 B/s`) vs `v4`: `1,143.5 tok/s` (**`4,350 B/s`**)
- **Decision:** Keep **`tokenizer_v3`** as production (`v3` achieved lower BPB at matched short CPU steps; `v4` remains experimental for multi-seed GPU validation).

## 5. Retrieval (`15/15`), Symbolic (`15/15`), Deployment & Colab GPU Readiness

- **Retrieval Layer (`data/brainstine_knowledge.db`, 533 docs):** Fixed deductive reasoning gap -> **`15/15`**. Kept strictly separate from neural weights and neural token totals.
- **Symbolic Layer:** Preserved at **`15/15`**.
- **Inference Foundations (`brainstine/deployment.py`):** Enforced tokenizer `vocab_sha256` verification, exposed readiness SHAs, added `mode="raw"|"instruction"` and repetition/suppression controls; verified end-to-end against `brainstine_step_000400.pt`.
- **Colab Multi-Epoch GPU Continuation (`notebooks/brainstine_track02_colab.ipynb`):** Upgraded in-place with automatic T4/L4/A100 detection, Drive atomic checkpoints, `--continue-from ...brainstine_step_000400.pt`, `--resume latest`, and `--verify-only` verification passed locally. User action to run multi-epoch GPU training: open `notebooks/brainstine_track02_colab.ipynb` in Google Colab, select a free GPU runtime, set `START_TRACK02_GPU = True`, and execute Cells 1–3.
