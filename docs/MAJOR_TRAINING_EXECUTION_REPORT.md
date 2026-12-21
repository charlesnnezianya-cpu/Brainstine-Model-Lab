# Brainstine Model Lab — Major Training Execution Report

- **Date (UTC):** `2026-12-21`
- **Base Commit:** `70b96a3` (zero remotes configured; **local commit only**, nothing pushed)
- **Hardware Used:** `2 CPU cores`, `4.0 GiB RAM`, `CUDA = False` (all training runs executed single-threaded CPU-safe)

---

## 1. Foundation & Honest Recovery State

- **Git ancestry note:** Historical commit `94ff13d` is not present in the current `.git` ancestry due to the earlier container snapshot restart at `70b96a3`, though all Breakthrough and Scaling code, manifests, and reports remain preserved on disk.
- **Phase 19 shard verification:** All `42` train shards (`21,674,599` tokens), `3` val shards (`1,308,858` tokens), and `2` test shards (`894,460` tokens) pass SHA-256 verification with zero mismatches. (`data/corpus_phase19_v1/shards/splits/train_docs.jsonl` is absent in this snapshot; `val_docs.jsonl` and `test_docs.jsonl` are present.)
- **SQLite integrity:** Both `.dedup_ledger.sqlite` (P19) and `.dedup_ledger_1b.sqlite` (C1B) pass `PRAGMA integrity_check = ok`.

---

## 2. Corpus Integrity & Real Open-Licensed Expansion

Fixed two real bugs in `scripts/acquire_1b_corpus.py`:
1. Previously, un-fetched category titles beyond `max_new_docs` were prematurely recorded in `seen_titles` and `completed_categories`, leaving 37 canonical subjects un-fetched.
2. Added round-robin selection prioritizing missing subjects, full 49-subject Wikipedia/Simple Wikipedia mappings, explicit license allowlist checks, text-quality/repetition filtering, and `data/corpus_1b_v1/rejected_log.jsonl`.

### Verified Cumulative Corpus Accounting
| Metric | Value |
| --- | ---: |
| Phase 19 immutable train tokens | `21,674,599` |
| Previous C1B train tokens | `3,333,379` |
| **Net new verified unique train tokens added (post-snapshot recovery)** | **`+1,367,079`** (`4,700,458` total C1B train tokens) |
| **Total verified unique train tokens** | **`26,375,057`** |
| Target 1B tokens | `1,000,000,000` |
| **Percent completed / Remaining gap** | **`2.6375%` / `973,624,943`** |
| Validation tokens (excluded from train) | `1,555,095` |
| Test tokens (excluded from train) | `1,152,916` |
| C1B total docs (`train`/`val`/`test`) | `1,038` (`936` / `47` / `55`) |
| Canonical subjects covered in C1B train | **`49 / 49`** |
| License audit (C1B) | `1,038` `CC-BY-SA-4.0`, **`0` disallowed** |
| Duplicates skipped / Rejected (C1B) | `441` / `112` |
| Cross-split overlap / Overlap with P19 | **`0` / `0`** |

- **`wikimedia_1b_stream.jsonl` SHA-256:** `8c2e02420cfc3359ead2b34a6fef603270738ea5f18705274e33748495aac3e3`

---

## 3. Training Engine & Recovery Hardening

Updated `brainstine/frontier_train.py`:
- Persists and restores `shuffled_indices` inside checkpoints so non-balanced resume continues the **exact deterministic batch sequence** (verified bit-close via regression test).
- Adds `torch.amp.GradScaler("cuda", ...)` for `fp16` GPUs (e.g., Colab T4 16GB) with `scaler_state_dict` checkpoint persistence.
- Adds `math.isfinite` loss/grad-norm guard skipping corrupt optimizer updates and recording `non_finite_skips`.

---

## 4. Controlled 49-Subject Experiments (V3 vs V4 & Dense vs MoE)

All runs are strictly labeled **`SMALL_DEVELOPMENT_EXPERIMENT_NOT_FULL_70B_OR_200B`**, trained on `1,047` train docs (**`49 / 49` canonical subjects**, `11.77 MB` UTF-8) and evaluated on `131` val docs, `136` test docs, and **all 55 unseen probes across 49/49 canonical subjects** (zero external assistance).

- **Tokenizer V3 (Production Baseline Preserved):** `2.3297` bytes/token, **`34.05%` standalone space tokens (`id=264`)**
- **Tokenizer V4 (Experimental — Not Promoted):** `3.4617` bytes/token (**`+48.6%` compression**), **`0.24%` standalone space tokens**

| Run | Model | Steps | Val NS PPL | Test NS PPL | Test BPB | 49-Subj BPB | Pure Space | Greedy Rep3 | Ctrl Rep3 | Factual KW | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `major_v3_dense_160s` | Dense `2.36M` | 160 | 914.609 | 839.183 | 2.7042 | 4.4857 | `78.53%` | 0.8750 | 0.0000 | `0/55` | 33.4s |
| `major_v4_dense_160s` | Dense `2.36M` | 160 | 847.889 | 812.841 | 2.8460 | 4.6757 | **`0.00%`** | 0.9293 | 0.0000 | `0/55` | 32.4s |
| `major_v4_moe_160s` | MoE `3.38M`/`1.61M` | 160 | **778.817** | **743.712** | 2.8086 | 4.7796 | **`0.00%`** | **0.6425** | 0.0000 | `0/55` | 37.0s |
| `major_v3_dense_320s` | Dense `2.36M` | 320 | 669.926 | 612.715 | **2.5665** | 4.4482 | `78.85%` | 0.8409 | 0.0000 | `0/55` | 58.5s |
| `major_v4_dense_320s` | Dense `2.36M` | 320 | **588.596** | **565.376** | 2.6923 | **4.4273** | **`0.00%`** | **0.4506** | 0.0000 | `0/55` | 57.1s |

- **Why keep V3 as production baseline?** V4 decisively eliminates standalone-space collapse (`0.0%` vs `78.85%`), nearly halves greedy repetition (`0.4506` vs `0.8409`), improves `test_ns_ppl` (`565.4` vs `612.7`), and beats V3 on unseen `b49_bpb` (`4.4273` vs `4.4482`) — **but** V3 still edges V4 on held-out Wikipedia `test_bpb` (`2.5665` vs `2.6923`) at 320 CPU steps. V4 stays experimental until GPU-scale runs confirm wins across every metric.
- **Verbatim Failure/Sample Examples (320 steps, strictly neural-only):**
  - `major_v3_dense_320s` `[s_phys]`: greedy=`' the the the the the the the the the the'` | ctrl=`' and the The a study are theations to:\n\n#'`
  - `major_v4_dense_320s` `[s_phys]`: greedy=`' the term, and the term.\nThe term, the term, the term, and the term'` | ctrl=`' the doly\nIn the used of a first and the used is a sameing for re'`

---

## 5. Upgraded Google Colab Scaling Workflow

Upgraded `notebooks/brainstine_scaling_49subjects_colab.ipynb` (6 cells, **AST OK**, **not GPU-executed in this sandbox**) with GPU/VRAM auto-tier selection (`A100 80GB`, `A100 40GB`, `L4 24GB`, `T4 16GB`, `CPU_FALLBACK`), dataset/tokenizer SHA-256 verification, Drive-persistent best+periodic checkpoints with integrity-checked auto-resume, `fp16 GradScaler` awareness, throughput/VRAM logging, and `colab_evidence_export.json`.

---

## 6. Frontier Architecture Targets & Multimodal Infrastructure

Verified in `artifacts/major_execution/frontier_architectures_verified.json` (**none of the frontier models are trained**):
- **Dense 70B** (`vocab/ctx=131,072`): `meta`-device exact = **`70,599,843,840`** (`match=True`), `131k` KV = `40.0 GiB`, min `80GB A100` GPUs = `24`
- **MoE 200B/8a (`64E/8A`):** total = **`200,207,372,288`**, active = **`28,450,623,488`**, min `80GB A100` GPUs = `48`
- **MoE 200B/5a (`64E/5A`):** total = **`200,207,372,288`**, active = **`19,249,369,088`**, min `80GB A100` GPUs = `48`
- **6 Multimodal targets** (Vision `2B`, Image DiT `5B`, Video Und `3B`, Video DiT `10B`, Audio Und `1.5B`, Audio Gen `3B`): **`296,427,883,280`** unique params across all 8 models (zero double counting).
- **Multimodal data pipeline specs:** Added `data/multimodal_datasets_v1/multimodal_pipeline_specs.json` covering all 7 components with approved open-licensed sources & preprocessing specs; **`0` real media samples downloaded**, **`0` counted as text tokens**.

---

## 7. Automated Quality Control

- `py_compile`: passed on all modified/created scripts & tests.
- `pytest` (active + regression + frontier + multimodal + core): **`66 / 66` passed** (`tests/test_major_training_hardening.py` 5/5, `tests/test_scaling_generalization.py` 4/4, `tests/test_breakthrough_fixes.py` 10/10, `tests/test_frontier_suite.py` 7/7, `tests/test_master_multimodal.py` 8/8, `tests/test_master_repair_pure_python.py` 5/5, `tests/test_phase20_plant_preview.py` 5/5, `tests/test_tokenizer.py` 9/9, `tests/test_checkpoint.py` 6/6, `tests/test_model.py` 7/7).
- Legacy snapshot tests (`test_phase13_expansion.py`, `test_phase15_pipeline.py`, `test_phase16.py`, `test_phase17.py`, `test_phase18.py`, `test_phase19.py`): `10` historical artifact checks fail solely because `.gitignore`-excluded historical files (e.g., `train_docs.jsonl` `55 MB` and legacy `.pt` checkpoints) were absent from the recovered `70b96a3` container snapshot; historical tests were preserved untouched rather than weakened.
- Notebooks AST: both Colab notebooks valid.
- Frontend build & lint: `compile_applet` succeeded; `lint_applet` (`tsc --noEmit`) succeeded.

---

## 8. Clear Separation of Status

| Category | Status |
| --- | --- |
| **Implemented** | All 8 frontier specs, corpus acquisition v2 (`49/49` subjects), hardened training engine (`GradScaler`, `shuffled_indices`, non-finite guard), Colab v2 notebook, multimodal specs |
| **Tested** | `66/66` pytest tests, `meta`-device Dense 70B check, tiny Dense/MoE forward smoke, single-process `gloo` `all_reduce`, notebook AST, build/lint |
| **Actually trained** | 5 controlled CPU `dev_small` runs (`2.36M` Dense, `3.38M`/`1.61M` MoE, 160–320 steps) |
| **Evaluated held-out** | `131` val docs, `136` test docs, `55` unseen probes across `49/49` subjects (strictly neural-only) |
| **Demonstrated neural competence** | Fluency/entropy drop & elimination of space collapse (`V4`: `0.0%` pure space, `c_rep3=0.0`, `test_ns_ppl=565.4`); **`0/55` factual keyword accuracy** at CPU scale |
