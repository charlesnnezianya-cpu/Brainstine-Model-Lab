# Brainstine Model Lab — Phase 5 Curriculum, Unseen Generalization & MCQ Diagnostic Report

**Evaluated Artifacts:** `brainstine/phase5_curriculum.py`, `data/corpus_phase5_curriculum/shards/`, `docs/PHASE_5_INTELLIGENCE_EVAL_RESULTS.json`  
**Contamination Audit:** `audit_phase5_curriculum()` confirmed **`0` overlap hits** across all `31` held-out generalization prompts (`20` Phase 2 10-domain + `11` Phase 5 unseen A–K) against all Stage 1–6 training splits (`v3_train`, `phase5_main`, `phase5_secondary`, `sft_v2`, `instruction_cc0`, `reasoning_phase5/train`).

---

## 1. Updated 6-Stage Curriculum Covering All 11 Capabilities (`A–K`)

`PHASE5_CURRICULUM_STAGES` maps all `11` capability priorities (`A` Language Understanding through `K` Context Retention & Consistency) across:
1. `foundational_language` (`0.45`): `corpus_v3_curated/shards` + `corpus_phase5/shards` (`14.50M` unique Main Corpus train tokens).
2. `instruction_qa` (`0.15`): `brainstine_sft_train_v2_cc0.jsonl` + `brainstine_instruction_cc0.jsonl` using atomic `[SYSTEM]`/`[USER]`/`[ASSISTANT]`/`[END_TURN]` tokens (`4`–`7`).
3. `math_science` (`0.15`): `reasoning_suite_phase5/train.jsonl` math & science rationales.
4. `logical_reasoning` (`0.10`): `reasoning_suite_phase5/train.jsonl` logic, multi-step reasoning, planning, error correction, reading comprehension.
5. `programming_structured` (`0.08`): CS/programming articles + structured execution tasks.
6. `educational_tutoring` (`0.07`): Secondary STEM primers (`phase3_secondary`, `phase3_secondary_ext`, `phase5_secondary`) + `explanation_generation`.

---

## 2. Controlled Quantitative Evaluation: Step 2,000 -> Step 2,200 -> Step 2,350

| Metric / Held-Out Split | `Step 2,000` (Phase 1 `best_val.pt`) | `Step 2,200` (Phase 4) | **`Step 2,350` (Phase 5)** | Step `2,200 -> 2,350` Delta |
| :--- | ---: | ---: | ---: | ---: |
| Isolated `V3 val` loss / PPL | `3.5291` (`34.09`) | `3.4948` (`32.94`) | `3.5164` (`33.66`) | `+0.0216` (`best_val_phase5 @2275 = 3.5024`) |
| Isolated `V3 test` loss / PPL | `4.2105` (`67.39`) | `4.1226` (`61.72`) | `4.1737` (`64.96`) | `+0.0511` (better than Step 2,000) |
| **Isolated `Phase 5 Main val` loss / PPL** | `4.2327` (`68.90`) | `4.2320` (`68.86`) | **`4.1850` (`65.70`)** | **`-0.0470` nats (`-3.16` PPL)** |
| **Held-Out `Reasoning Phase 5 test_ood` answer loss / PPL** | `4.0481` (`57.29`) | `4.0360` (`56.60`) | **`3.6491` (`38.44`)** | **`-0.3869` nats (`-18.16` PPL)** |
| **`Phase 2 10-Domain Generalization` (`20` cases) mean loss / PPL** | `4.3241` (`75.50`) | `4.3207` (`75.25`) | **`4.1402` (`62.81`)** | **`-0.1806` nats (`-12.43` PPL)** |
| `Phase 2 Memorization Probes` (`10` train spans) mean loss | `3.7479` | `3.7641` | `3.7827` | `+0.0186` (**gen-mem gap shrank `+0.557 -> +0.357`!**) |
| **`Phase 5 Unseen 11-Capability` (`11` cases A–K) mean loss / PPL** | `4.3193` (`75.13`) | `4.3365` (`76.44`) | **`4.1402` (`62.81`)** | **`-0.1963` nats (`-13.62` PPL)** |
| **`Phase 2 MCQ` (`mean_nll` / `sum_nll` / `pmi_nll`)** | `10%` / `15%` / `35%` | `10%` / `15%` / `30%` | **`20%` / `25%` / `40%`** | **`+10 pp` across ALL 3 metrics** |
| **`Phase 5 Unseen MCQ` (`mean_nll` / `sum_nll` / `pmi_nll`)** | `45.5%` / `18.2%` / `54.5%` | `45.5%` / `18.2%` / `54.5%` | **`54.5%` / `27.3%` / `54.5%`** | **`+9.1 pp` on `mean_nll` & `sum_nll`** |

---

## 3. Root-Cause Diagnosis of the 10% Phase 4 MCQ Result

Controlled comparison (`diagnose_mcq_scoring()` on `PHASE2_GENERALIZATION_CASES`) ruled out random-weight bugs and isolated two real causes:
1. **Unconditioned Subword-Frequency Prior Bias (`30% -> 40%` PMI jump):** At `Step 2,200`, length-normalized `mean_nll` scored `10%` (`2/20`, average margin `-0.4498` nats), unnormalized `sum_nll` scored `15%` (`3/20`), while **PMI-calibrated scoring** (`sum_nll(choice | prompt) - sum_nll(choice | "Answer:")`) immediately jumped to **`30%` at Step `2,200` and `40%` at Step `2,350`**. Because `BrainstineLM` has only processed `2.41M` cumulative tokens (`<0.2` epochs), rare entity/symbol choices (`" O(log n)"`, `" Tokyo"`, `" 100 degrees Celsius"`) carry heavy unconditioned subword-prior penalties under raw NLL.
2. **Absence of QA / Reasoning Exposure Prior to Phase 5:** Before Step `2,200`, the model had trained solely on raw prose (`corpus_v3_curated` + Gutenberg/Wiki prose) with `0` steps of `Question -> Rationale -> Answer` or `[USER]/[ASSISTANT]` formatting. Introducing just `150` CPU curriculum+replay steps reduced `test_ood` answer perplexity from `56.60` to **`38.44`**, tightened the average Phase 2 `mean_nll` margin (`-0.4498 -> -0.3556`), doubled Phase 2 MCQ (`10% -> 20%` `mean_nll`, `30% -> 40%` PMI), and lifted Phase 5 Unseen MCQ (`45.5% -> 54.5%`) — without touching any eval items.

**Honest Residual Weakness:** Free-form greedy generation keyword hits remain `5%` (`Phase 2`) / `0%` (`Phase 5 unseen`), with repetition loops occurring in `4`–`13` short completions. Sustained multi-epoch GPU training (`+2,500`–`10,000` steps) in Colab using `notebooks/brainstine_phase_5_gpu_training.ipynb` is required to convert these probability calibration gains into fluent free-form answers.
