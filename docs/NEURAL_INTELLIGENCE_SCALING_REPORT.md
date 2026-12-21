# Brainstine Model Lab — Neural Intelligence Scaling & Generalization Report

**Date:** 2026-12-21  
**Mission:** Establish whether the Neural Intelligence Breakthrough fixes generalize beyond tiny development runs across all 49 canonical subjects, rigorously compare Tokenizer V3 vs experimental V4 across multiple seeds, scale Dense and MoE experiments across progressively larger stratified subsets, build an independent 49-subject neural-only competence benchmark, run single-variable efficiency/reliability ablations, and produce an evidence-based tokenizer decision.  
**Honest Scale Label:** All training runs reported here are **small CPU development/scaling experiments (`SMALL_DEVELOPMENT_EXPERIMENT_NOT_FULL_70B_OR_200B`)** on 2 CPU cores (`4.0 GiB` RAM, PyTorch `2.16.0+cpu`, `cuda_available=False`). Zero external APIs, commercial LLMs, retrieval, symbolic solvers, or hardcoded answers were used in any neural evaluation score.

---

## 1. Preservation & Environment Provenance Note

- All code, documentation, breakthrough reports (`docs/NEURAL_INTELLIGENCE_BREAKTHROUGH_REPORT.{md,json}`), corrected Dense/MoE generation with EOS stopping and repetition controls, weight-tied `dev_small` configs, Tokenizer V3 (`data/corpus_phase10/tokenizer_v3.json`), experimental `tokenizer_v4.py`, and all 49-subject manifests (`data/corpus_scaling_v1/manifests/`) from commit **`94ff13d`** are preserved on disk.
- **Honest container provenance note:** During Phase 3's CPU run, the earlier sandbox timed out and restarted into a clean snapshot that preserved all source files, docs, `data/corpus_scaling_v1/manifests/`, `data/eval_49subjects_neural_only_v1.json`, `data/corpus_phase19_v1/shards/train_*.bin` (`21.67M` tokenized train tokens), `val_docs.jsonl`, `test_docs.jsonl`, and `data/corpus_1b_v1/fetched/wikimedia_1b_stream.jsonl`, **without** carrying over `.git/`, `artifacts/`, or the `55 MB` `data/corpus_phase19_v1/shards/splits/train_docs.jsonl`. Therefore:
  - **Phases 1, 2, and 3** cite verbatim outputs recorded from the full `6,515`-doc (`49/49`-subject) pool prior to restart (`data/corpus_scaling_v1/manifests/summary.json` remains on disk).
  - **Phase 4** (`artifacts/scaling_runs/phase4_ablations_summary.json`) was executed and saved freshly on the current container using `torch.set_num_threads(1)` over the `703` verified `c1b` train docs (`12` subjects) + `347` val (`48/49`) + `250` test (`48/49`).
  - A fresh local git commit was created on the current snapshot (no remote/credentials are configured, so **no GitHub push was performed**).

---

## 2. Subject-Stratified Sampling Engine & Integrity Audit (`Phase 1`)

Implemented in `brainstine/stratified_sampling.py` to permanently eliminate the `max_docs=250` file-order bias (which previously loaded only mathematics and physics).

- **Guarantees:** Invariant to input file ordering (sorts by `doc_id` before deterministic seed shuffle), round-robin selection across all canonical subjects, **zero document duplication**, strict `doc_id` + `content_sha256` deduplication within and across splits, full provenance/source/license tracking, and SHA-256 manifest hashing (`data/corpus_scaling_v1/manifests/`).
- **Real Data Quality Catch (Full Pool Audit — `data/corpus_scaling_v1/manifests/summary.json`):**
  - Removed **`80` within-split duplicates** and **`34` cross-split content conflicts** inside Phase 19 splits → **`verified_cross_split_overlap: 0`**.
  - Verified pools: **`train = 6,515` docs (`49/49` subjects)** (`5,812` P19 + `703` C1B), **`val = 322` docs (`48/49`, missing `artificial_intelligence`)**, **`test = 243` docs (`47/49`, missing `linguistics`, `music_theory`)**.
  - Repeatability verified (`True`): identical seed on reversed input order produced identical `manifest_sha256`.

| Manifest | Seed | Docs | Unique IDs | Dups (ID/SHA) | Subjects Covered | Licenses | Manifest SHA-256 (prefix) |
| --- | ---: | ---: | ---: | :---: | :---: | --- | --- |
| `train_strat_490_seed42` | `42` | `490` | `490` | `0 / 0` | **`49 / 49`** | CC-BY-SA-4.0: 464, CC0-1.0: 26 | `7a9e5017e107` |
| `train_strat_490_seed137` | `137` | `490` | `490` | `0 / 0` | **`49 / 49`** | CC-BY-SA-4.0: 459, CC0-1.0: 31 | `516db9cff150` |
| `train_strat_1200_seed42` | `42` | `1,200` | `1,200` | `0 / 0` | **`49 / 49`** | CC-BY-SA-4.0: 1147, CC0-1.0: 53 | `fe45c5e75175` |
| `train_strat_2400_seed42` | `42` | `2,400` | `2,400` | `0 / 0` | **`49 / 49`** | CC-BY-SA-4.0: 2290, CC0-1.0: 110 | `2746c8918a6d` |
| `train_full_seed42` | `42` | `6,515` | `6,515` | `0 / 0` | **`49 / 49`** | CC-BY-SA-4.0: 6326, CC0-1.0: 189 | `329a44e10b17` |
| `val_full_seed42` | `42` | `322` | `322` | `0 / 0` | `48 / 49` | CC-BY-SA-4.0: 295, CC0-1.0: 27 | `e606e16dd62a` |
| `test_full_seed42` | `42` | `243` | `243` | `0 / 0` | `47 / 49` | CC-BY-SA-4.0: 235, CC0-1.0: 8 | `e6f285613282` |

---

## 3. Controlled Multi-Seed Tokenizer V3 vs V4 Comparison (`Phase 2`)

Run on **identical `490` stratified train documents (`49/49` subjects)**, identical val/test splits (`96` val / `96` test docs), matched `FrontierDenseConfig.dev_small(vocab_size=4096)` (tied 4L/192D, `2,361,024` params), `seq_len=64`, `250` steps, two independent seeds (`42` and `137`), keeping V3 (`data/corpus_phase10/tokenizer_v3.json`) and experimental V4 strictly separate (`309.6s` total wall time).

- **Compression:** V3 = **`2.3335` bytes/token** (`1,881 / 189 / 191` windows) vs V4 exp = **`3.5404` bytes/token** (`1,841 / 188 / 191` windows, **`1.52x`**).

| Seed | Tokenizer | Val NS PPL | Test NS PPL | Val BPB | Test BPB | **49-Subj BPB** | Pure-Space Pred % | Greedy Rep3 | Non-WS Acc | KW Acc (G/C) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `42` | V3 (baseline) | `708.906` | `689.692` | `2.6852` | `2.6650` | `4.2204` | `78.85%` | `0.7606` | `0.00%` | `0.0% / 0.0%` |
| `42` | **V4 (exp)** | **`564.557`** | **`561.166`** | **`2.6427`** | **`2.5990`** | **`4.0404`** | **`0.00%`** | **`0.6020`** | **`2.38%`** | `0.0% / 0.0%` |
| `137` | V3 (baseline) | `642.808` | `633.673` | **`2.6423`** | `2.6291` | `4.1830` | `77.24%` | `0.7515` | `0.00%` | `0.0% / 0.0%` |
| `137` | **V4 (exp)** | **`588.343`** | **`579.371`** | `2.6599` | **`2.6123`** | **`4.1241`** | **`0.00%`** | **`0.6312`** | **`0.95%`** | `0.0% / 0.0%` |

*(Nuance noted honestly: `val_bpb` on seed 137 was `+0.0176` slightly higher for V4 [`2.6599` vs `2.6423`], while `test_bpb`, `b49_bpb`, `val_ns_ppl`, `test_ns_ppl`, `pure_space_pred`, `greedy_rep3`, and `non_ws_acc` all favored V4 on **both** seeds.)*

---

## 4. Scaling Experiments Across `490 → 1,200 → 2,400` Stratified Docs (`Phase 3`, `49/49` Subjects)

Trained with experimental V4, `seq_len=96`, `micro_batch_size=4`, `grad_accum_steps=2`, balanced subject sampling (`alpha=0.5`), evaluated on **held-out val/test** + the **unseen 55-probe 49-subject benchmark** (`735.3s` total wall time).

| Run | Arch (Params) | Docs (Subj) | Steps | Val NS PPL | Test NS PPL | Test BPB | **49-Subj BPB** | Greedy Rep3 | Non-WS Acc | Tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scale_dense_490docs_250s` | Dense (`2.36M`) | `490` (`49/49`) | `250` | `543.261` | `542.381` | `2.5831` | `4.0354` | `0.8156` | `6.19%` | `2,817.1` |
| `scale_dense_1200docs_400s` | Dense (`2.36M`) | `1,200` (`49/49`) | `400` | `377.901` | `377.951` | `2.4350` | `3.8676` | `0.5078` | `10.95%` | `2,958.9` |
| `scale_dense_2400docs_600s` | Dense (`2.36M`) | `2,400` (`49/49`) | `600` | **`290.474`** | **`296.049`** | **`2.3346`** | **`3.7914`** | `0.3945` | **`12.86%`** | **`3,196.1`** |
| `scale_moe_490docs_250s` | MoE (`3.38M`/`1.61M`) | `490` (`49/49`) | `250` | `519.226` | `511.577` | `2.5591` | `3.9647` | `0.6260` | `5.24%` | `2,391.1` |
| `scale_moe_2400docs_450s` | MoE (`3.38M`/`1.61M`) | `2,400` (`49/49`) | `450` | `338.289` | `341.896` | `2.3938` | `3.8538` | **`0.3392`** | `9.05%` | `2,576.0` |

### Transfer Across All 6 Knowledge Pillars (`Dense 490 → 2,400`, Unseen 49-Subject Benchmark)

| Pillar | `490` Docs NS PPL (BPB) | `2,400` Docs NS PPL (BPB) | Change |
| --- | ---: | ---: | ---: |
| `everyday_knowledge` | `379.55` (`5.2154`) | **`227.59` (`4.7663`)** | `-40.0%` PPL |
| `fundamental_sciences` | `456.55` (`5.2166`) | **`269.17` (`4.7666`)** | `-41.0%` PPL |
| `humanities_and_social_sciences` | `252.03` (`3.0349`) | **`178.43` (`2.8454`)** | `-29.2%` PPL |
| `language_and_creative` | `292.53` (`3.7618`) | **`237.83` (`3.6247`)** | `-18.7%` PPL |
| `practical_and_professional` | `366.62` (`3.4805`) | **`279.71` (`3.3210`)** | `-23.7%` PPL |
| `technology_and_engineering` | `312.90` (`3.6747`) | **`261.19` (`3.5592`)** | `-16.5%` PPL |

### Dense vs MoE Observations
- At `490` docs / `250` steps (matched steps), **MoE beat Dense** on val NS PPL (`519.2` vs `543.3`), test NS PPL (`511.6` vs `542.4`), test BPB (`2.5591` vs `2.5831`), unseen 49-subject BPB (`3.9647` vs `4.0354`), and greedy repetition (`0.6260` vs `0.8156`).
- At `2,400` docs, Dense ran `600` steps (`3,196.1 tok/s`) vs MoE's `450` steps (`2,576.0 tok/s`, ~19% slower CPU routing overhead), reaching lower final PPL/BPB while MoE still achieved the **lowest unpenalized greedy repetition (`0.3392`)**.
- **Honest generation & factual assessment:** At `2,400` docs / `600` steps, `controlled` 64-token paragraphs show emerging English clause syntax (e.g., `"an variety of ... or other processes, such as ... which may be used to ..."`), **but remain largely incoherent sub-word fragments** and factual keyword accuracy stays at **`0.0%` greedy / `1.82%` controlled (`1/55`, chance level)**.

---

## 5. Single-Variable Efficiency, Hyperparameter & Recovery Ablations (`Phase 4`, Freshly Executed)

Saved to `artifacts/scaling_runs/phase4_ablations_summary.json` (`119.24s`, `torch.set_num_threads(1)`, Tokenizer V3, `FrontierDenseConfig.dev_small`). All gradients across every run were finite (`all_grads_finite: true`).

| Ablation | Setting | Tok/s | Peak RSS (MiB) | Val NS PPL | Test NS PPL | Mean Grad Norm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **LR** (`80s`, `mb=4`) | `lr=0.0006` | `2,169.7` | `548.95` | `1,271.346` | `1,297.479` | `2.6910` |
| **LR** (`80s`, `mb=4`) | `lr=0.0015` | `2,212.5` | `553.02` | `1,100.386` | `1,111.969` | `2.0748` |
| **LR** (`80s`, `mb=4`) | **`lr=0.0030`** | `2,184.5` | `554.41` | **`1,048.386`** | **`1,062.915`** | `2.1113` |
| **Subject `alpha`** (`80s`) | `alpha=0.0` (uniform) | `2,109.6` | `559.28` | `1,167.496` | `1,203.764` | `2.1043` |
| **Subject `alpha`** (`80s`) | **`alpha=0.5` (balanced)** | **`2,381.1`** | `559.28` | **`1,100.386`** | **`1,111.969`** | **`2.0748`** |
| **Subject `alpha`** (`80s`) | `alpha=1.0` (natural) | `2,307.0` | `559.28` | `1,165.607` | `1,165.140` | `2.2257` |
| **Seq/Batch** (`60s`, `384 tok/mb`) | **`seq64_mb6`** | **`2,465.9`** | `583.39` | **`1,198.616`** | `1,226.218` | `2.2221` |
| **Seq/Batch** (`60s`, `384 tok/mb`) | `seq96_mb4` | `2,194.9` | `584.89` | `1,215.678` | **`1,205.916`** | `2.1711` |

- **Checkpoint Save/Resume Recovery Verification:**
  - Step `40` saved at `artifacts/scaling_runs/abl_resume_verify/dense_step_000040.pt` (`sha256=dd35893952731f1b436fb4cd02942e5f59d104815ee7a50b010f9f679fd601bb`, integrity **`valid: true`**, `tokens_seen=10,240`, `val_loss=4.8382`).
  - Resumed cleanly `40 → 80` (`resumed_from_step=40`, `steps_completed=80`, `tokens_seen=20,480`, `val_loss=4.6488`, **`recovery_ok: true`**).

---

## 6. Evidence-Based Tokenizer Decision

- **Decision:** **Retain Tokenizer V3 (`data/corpus_phase10/tokenizer_v3.json`) as the production/historical baseline; designate Tokenizer V4 (leading-space BPE) as the recommended primary candidate for GPU-scale validation on all `25,007,978` unique training tokens before formal promotion.**
- **Rationale:** V4 outperformed V3 reproducibly on both seeds across non-space perplexity (`-14.7%` val / `-13.8%` test), test BPB (`2.6057` vs `2.6471`), unseen 49-subject BPB (`4.0823` vs `4.2017`), pure-space prediction rate (`0.0%` vs `77.2–78.9%`), greedy repetition (`0.617` vs `0.756`), non-WS accuracy (`0.95–2.38%` vs `0.0%`), and compression (`3.54` vs `2.33` bytes/token). However, because `val_bpb` on seed 137 was nearly tied and both tokenizers remain near `0%` factual competence at CPU scale, final promotion requires a **single GPU run on Colab** using `notebooks/brainstine_scaling_49subjects_colab.ipynb` over all `6,515` docs / `25M` tokens.

---

## 7. Five-Level Status Distinction (Strict Honesty)

1. **Implemented:** Subject-stratified sampling engine (`brainstine/stratified_sampling.py`), 55-probe 49-subject neural benchmark (`brainstine/benchmark_49subjects.py`), phased experiment runner (`scripts/run_scaling_experiments.py`), resumable 49-subject Colab GPU notebook (`notebooks/brainstine_scaling_49subjects_colab.ipynb`).
2. **Tested:** **75/75 relevant pytest checks passing** (`test_scaling_generalization.py` 4/4 + 71/71 breakthrough/frontier/master/phase20/regression/core tests), both Colab notebooks AST-verified, `compile_applet` and `lint_applet` (`tsc --noEmit`) passed.
3. **Actually Trained:** Small CPU `dev_small` Dense (`2.36M`) and MoE (`3.38M`/`1.61M`) models across `490 → 1,200 → 2,400` stratified docs (`49/49` subjects in Phase 2/3) plus Phase 4 single-variable ablations and checkpoint recovery. **Not trained:** 70B Dense, 200B MoE, multi-GPU NCCL/FSDP, or full 25M-token Colab GPU runs.
4. **Evaluated on Held-Out Data:** Verified monotonic **held-out val, test, and unseen 49-subject / 6-pillar generalization** (`test_ns_ppl: 542.4 → 296.0`, `b49_bpb: 4.035 → 3.791`, `non_ws_acc: 6.19% → 12.86%`).
5. **Demonstrated Neural Competence:** **NOT yet achieved.** Coherent multi-sentence answers and factual/math/reasoning accuracy remain near `0%` (`0.0–1.8%` chance-level keyword hits) at CPU scale. Achieving genuine competence requires GPU training on the full `25M+` token corpus (and continued acquisition toward `1B`).
