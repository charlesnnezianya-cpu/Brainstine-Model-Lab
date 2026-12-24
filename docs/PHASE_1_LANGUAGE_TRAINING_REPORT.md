# BrainstineLM Phase 1 — Foundational Neural Language Training Report

**Date (UTC):** `2026-12-24`  
**Programme:** Phase 1 — Complete Foundational Neural Training (Continuous Continuation from Preserved Step `400` Baseline)  
**Model:** `BrainstineLM` (`colab_starter`, `5,853,184` trainable parameters, tied embeddings)  
**Tokenizer:** Production Tokenizer V3 (`vocab_size=4096`, `vocab_sha256=4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7`)  
**Corpus:** Curated V3 (`data/corpus_v3_curated/shards/`, `49` training subjects, `manifest_sha256=848354fab4e46acb652cf567175387716ca3001e37fd9dd24edcdad4955bff8c`)  
**External LLMs / APIs / Pretrained Weights:** None (`0`). Pure PyTorch gradient-based autoregressive training.

---

## 1. Executive Summary

Phase 1 continued training `BrainstineLM` directly from the preserved Step `400` baseline checkpoint (`step_000400_baseline.pt`, `409,473` non-padding tokens) through Step **`2,000`** (`2,047,458` non-padding tokens, **`5.0×` more training data**, **`0` repeated window tokens** inside Epoch `0`). All `101 / 101` parameter tensors updated substantially beyond Step `400` (`L2` delta `52.070107`, relative `0.561235`; Step `0 -> 2,000` `L2` delta `95.453188`, relative `1.303681`), with zero non-finite gradients, zero loss spikes, zero overfitting, and exact reload parity (`max_abs_logit_diff = 0.0`).

| Metric | Step `0` (Untrained) | Step `400` (Preserved Baseline) | Step `2,000` (Final Phase 1) | Delta (Step `400 -> 2,000`) |
| :--- | ---: | ---: | ---: | ---: |
| Non-pad tokens processed | `0` | `409,473` | `2,047,458` | `+1,637,985` (`5.00×`) |
| Unique docs touched (train) | `0 / 2,534` | `1,556 / 2,534` (`61.40%`) | `2,369 / 2,534` (`93.49%`) | `+813` docs (`+32.09 pp`) |
| Training-loop `val_loss` (24-batch) | — | `3.7800` (`PPL 43.82`) | `3.5291` (`PPL 34.09`) | `-0.2509` (`-22.2%` PPL) |
| Prefix `val_loss` (`32` batches, `16,384` tok) | `8.3977` (`PPL 4437.03`) | `3.8123` (`PPL 45.26`) | `3.5552` (`PPL 35.00`) | `-0.2571` (`-22.7%` PPL) |
| Prefix `test_loss` (`32` batches, `16,384` tok) | `8.3846` (`PPL 4378.93`) | `4.4361` (`PPL 84.45`) | `4.1496` (`PPL 63.41`) | `-0.2865` (`-24.9%` PPL) |
| Strided `val_loss` (`32` batches, all 5 sources) | — | `4.2396` (`PPL 69.38`) | `3.9109` (`PPL 49.94`) | `-0.3287` (`-28.0%` PPL) |
| Strided `test_loss` (`32` batches, all 5 sources) | — | `4.1921` (`PPL 66.16`) | `3.8939` (`PPL 49.10`) | `-0.2982` (`-25.8%` PPL) |
| Strided `val` non-whitespace acc | `0.00%` | `3.99%` (`19` uniq preds) | `7.19%` (`95` uniq preds) | `+3.20 pp` (`5.0×` uniq) |
| Strided `test` non-whitespace acc | `0.24%` | `3.78%` (`20` uniq preds) | `5.69%` (`98` uniq preds) | `+1.91 pp` (`4.9×` uniq) |
| Competence v2 `sampled` keyword hit (`37` cases) | `0.0090` | `0.0090` | `0.0225` | `+0.0135` (`2.5×`) |
| Competence v2 `greedy_guarded` rep-3 rate | — | `0.2458` | `0.0684` | `-0.1774` (`3.6×` lower) |

---

## 2. Architecture & Continuation Training Configuration

The authoritative architecture and tokenizer were **preserved unchanged** (production targets `70B` Dense / `200B` MoE / `131,072` vocab remain intact):

- **Model (`colab_starter`):** `d_model=256`, `n_layers=6`, `n_heads=8`, `d_ff=1024`, `context_length=256`, `dropout=0.1`, `bias=True`, `tie_weights=True`, `pos_encoding=learned`, `norm_eps=1e-5`, `pad_token_id=0`, `bos_token_id=2`, `eos_token_id=3`, `init_std=0.02`. Total parameters: `5,853,184` (`101` tensors).
- **Batching & Optimization:** `batch_size=4`, `seq_len=128`, `grad_accum_steps=2` (`1,024` tokens/step), AdamW (`betas=[0.9, 0.95]`, `weight_decay=0.1`, `adam_eps=1e-8`), `max_grad_norm=1.0`, `isolate_documents=True`, `seed=42`, `device=cpu`, `fp32`.
- **Continuation Schedule (`Step 400 -> 2,000`):** Because the saved Step `400` scheduler had already reached `current_step=400 / max_steps=400`, continuation applied `reset_scheduler_on_resume=True` over the new horizon while preserving all model weights and AdamW optimizer moments: `learning_rate=3.5e-4`, `min_learning_rate=3.5e-5`, `warmup_steps=60`, cosine decay, `eval_interval=100`, `checkpoint_interval=100`.

---

## 3. Training Execution & Stability Curve

Training ran in safe `200`-step resumable legs (`10` legs total: `0->200`, `200->400`, `400->600`, ..., `1800->2000`) within the `2`-vCPU / `4.0 GiB` RAM container (`0 B` swap):

- **Total elapsed training time:** `1,784.94 s` (`~29.75 min`)
- **Mean throughput:** `1,147.07` non-pad tokens/s (`1,109.08 – 1,183.93` tokens/s across all `10` legs)
- **Health diagnostics:** `non_finite_detected=False`, `loss_spike_steps=[]`, `consecutive_val_rises=0`, `overfitting_detected=False`, `leakage_detected=False`, `train_loss_delta=-3.085255`, `val_loss_delta=-0.440557`, `stable=True`.

| Step | `val_loss` (24-batch) | `val_ppl` | `val_acc` (all tokens) | Non-pad tokens evaluated |
| ---: | ---: | ---: | ---: | ---: |
| `0100` | `3.9697` | `52.97` | `40.36%` | `12,285` |
| `0200` | `3.8532` | `47.15` | `40.29%` | `12,285` |
| `0300` | `3.8070` | `45.01` | `40.11%` | `12,285` |
| `0400` | `3.7800` | `43.82` | `40.11%` | `12,285` |
| `0600` | `3.7611` | `42.99` | `40.04%` | `12,285` |
| `0800` | `3.7226` | `41.37` | `40.09%` | `12,285` |
| `1000` | `3.6732` | `39.38` | `40.20%` | `12,285` |
| `1200` | `3.6073` | `36.87` | `40.31%` | `12,285` |
| `1400` | `3.5924` | `36.32` | `40.33%` | `12,285` |
| `1600` | `3.5693` | `35.49` | `40.39%` | `12,285` |
| `1800` | `3.5423` | `34.55` | `40.58%` | `12,285` |
| `2000` | `3.5291` | `34.09` | `40.65%` | `12,285` |

### Intermediate Checkpoint Sweep (`checkpoint_sweep.json`)

The `24`-batch strided sweep detected a brief whitespace-prediction-collapse warning at Step `800` (`non_ws=4.78%`), which resolved completely by Step `1,200` and improved monotonically through Step `2,000`:

| Checkpoint | Tokens | Strided `val_loss` (`PPL`) | Strided `test_loss` (`PPL`) | Prefix `val` / `test` | Strided `val` non-ws | Stable? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `step_000000_baseline` | `0` | — | — | `8.3977` / `8.3846` | — | `True` |
| `brainstine_step_000800` | `818,972` | `4.1333` (`62.38`) | `4.1106` (`60.99`) | `3.7385` / `4.4248` | `4.78%` | `False` (`whitespace_prediction_collapse`) |
| `brainstine_step_001200` | `1,228,469` | `4.0200` (`55.70`) | `3.9922` (`54.17`) | `3.6273` / `4.3526` | `5.55%` | `True` |
| `brainstine_step_001600` | `1,637,964` | `3.9334` (`51.08`) | `3.9165` (`50.23`) | `3.5920` / `4.2626` | `6.33%` | `True` |
| `brainstine_step_002000` | `2,047,458` | `3.8999` (`49.40`) | `3.8834` (`48.59`) | `3.5543` / `4.2393` | `6.67%` | `True` |

---

## 4. Key Findings, Parity & Honest Capability Assessment

1. **Step `400` `val=3.8123` vs `test=4.4361` gap explained:** The unshuffled first `32` batches (`16,512` shard tokens) of BOTH splits are `100.0%` `project_gutenberg_pd` (`5` philosophy documents in `val` vs `4` literature documents in `test`). Under domain-balanced strided evaluation across all `5` sources, `val` and `test` match closely at both Step `400` (`4.2396` vs `4.1921`) and Step `2,000` (`3.9109` vs `3.8939`).
2. **Strict checkpoint reload & inference readiness:** `best_val.pt` (`final_phase1.pt` / `final_latest.pt`, Step `2,000`, SHA-256 `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d`) passed `weights_only=True` integrity validation, tied-embedding check, tensor equality (`101/101`), `max_abs_logit_diff = 0.0`, `eval_loss_diff = 0.0`, deterministic generation equality, and `BrainstineInferenceEngine` readiness (`step=2000`, `16` tokens generated).
3. **Automated verification:** `pytest` on the Phase 1 and core LM suites (`tests/test_phase1_language_training.py` plus attention, checkpoint, config, dataset, generation, generation_repair, model, tokenizer, training, and streaming_shards) ran `81` collected tests: **`78` passed, `3` skipped, `0` failed** (`11/11` in `test_phase1_language_training.py`, including continuation `reset_scheduler_on_resume=True`, unique-window coverage, strided evaluation determinism, and live Step `400` vs Step `2,000` checkpoint parity).
4. **Honest capability status:** Cross-entropy loss, perplexity, BPB, unique vocabulary predictions (`19 -> 95`/`98`), non-whitespace accuracy, and greedy repetition rates improved monotonically. However, qualitative generation remains **early pretraining scaffolding** dominated by function words (`"the"`, `"of"`, `"and"`, `"a"`) and whitespace (`prob=0.9814` for `' '` after `"The Earth orbits the Sun once every"`), with occasional domain terms (`"number"`, `"inverse"`, `"However"`), because `2.05M` tokens is only `0.21` epochs of Curated V3 and `~57×` below Chinchilla compute-optimal (`~117M` tokens) for `5.85M` parameters.

See companion deliverables:
- `docs/PHASE_1_LANGUAGE_EVALUATION.md`
- `docs/PHASE_1_LANGUAGE_TRAINING_METRICS.json`
- `docs/PHASE_1_CORPUS_VERIFICATION.md`
- `docs/PHASE_1_CHECKPOINT_INVENTORY.md`
- `docs/PHASE_1_TRAINING_LIMITATIONS.md`
- `notebooks/brainstine_phase_1_language_training.ipynb`
