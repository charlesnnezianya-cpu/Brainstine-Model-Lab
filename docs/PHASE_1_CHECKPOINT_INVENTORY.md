# BrainstineLM Phase 1 — Checkpoint Inventory & Parity Verification

**Directory:** `checkpoints/phase1_lm/`  
**Format:** Atomic PyTorch v2 checkpoint bundles with `.config.json` and `.sha256` sidecars  
**Safety Policy:** All checkpoints verified with `weights_only=True`.

---

## 1. Live Checkpoints On Disk (`9` `.pt` Files)

| File | Step | Tokens Seen | Size (Bytes) | SHA-256 | Role |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `step_000000_baseline.pt` | `0` | `0` | `27,656,415` | `981bdcb0f1d3ccd63a239635612aa68acc6cec8b44fe09df84a0d6e3de264b43` | Untrained initial baseline (no AdamW moments) |
| `step_000400_baseline.pt` | `400` | `409,473` | `74,573,027` | `505e5e01c039d7e29fc940f06a9ba2505089c6d21f9a9bc24b2393464f58fd59` | Preserved Step `400` baseline |
| `brainstine_step_000800.pt` | `800` | `818,972` | `74,573,283` | `e255400b75bd6e34e5e298b3d5e553538de78a3044a7e527330beaafea9a7168` | Retained continuation snapshot |
| `brainstine_step_001200.pt` | `1,200` | `1,228,469` | `74,573,603` | `a04849c9ccefd82a5031e482afdb13e54e721f8ee2ea0221cbb03c474803c33c` | Retained continuation snapshot |
| `brainstine_step_001600.pt` | `1,600` | `1,637,964` | `74,573,923` | `00a1947ed427d37c4c86d09db2206279ebfd1d93a30c4b3b166af8f6525d2da5` | Retained continuation snapshot |
| `brainstine_step_002000.pt` | `2,000` | `2,047,458` | `74,574,243` | `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d` | Final Step `2,000` training checkpoint |
| `best_val.pt` | `2,000` | `2,047,458` | `74,574,243` | `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d` | Selected best validation & composite checkpoint (copy of Step `2,000`) |
| `final_latest.pt` | `2,000` | `2,047,458` | `74,574,243` | `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d` | Latest resumable alias (copy of Step `2,000`) |
| `final_phase1.pt` | `2,000` | `2,047,458` | `74,574,243` | `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d` | Canonical Phase 1 completion export (copy of Step `2,000`) |

Each `.pt` file is accompanied by its matching `.config.json` and `.pt.sha256` sidecar. Metadata/evaluation logs retained in the same directory:
- `baseline_eval.json`
- `checkpoint_sweep.json`
- `phase1_full_evaluation.json`
- `run_summary.json`
- `train_metrics.jsonl`
- `training_legs.jsonl`

> **Storage Pruning Note:** This container mounts `/` and `/tmp` on `tmpfs` backed by the `4.0 GiB` RAM cgroup (`0 B` swap). Intermediate checkpoints (`200`, `600`, `1000`, `1400`, `1800`, and non-milestone steps) were pruned after verification to maintain `1.2–1.5 GiB` available RAM during training and evaluation while keeping the full trajectory metrics inside `train_metrics.jsonl` and `training_legs.jsonl`.

---

## 2. Parameter Weight Mutation Verification

| Transition | Tensors Changed | Total `L2` Delta | Relative `L2` Delta | Embeddings | Attention | Feed-Forward | Layer Norms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step `0 -> 2,000` | `101 / 101` | `95.453188` | `1.303681` | `65.128596` | `13.501933` | `21.014624` | `65.158733` |
| Step `400 -> 2,000` | `101 / 101` | `52.070107` | `0.561235` | `34.591333` | `10.451329` | `14.386685` | `34.619774` |

Every parameter tensor across embeddings, attention (`q/k/v/out`), feed-forward (`fc1/fc2`), and layer norms mutated materially between Step `0`, Step `400`, and Step `2,000`.

---

## 3. Strict Reload Parity & Inference Engine Readiness (`best_val.pt`)

| Check | Result |
| :--- | :--- |
| `weights_only_integrity_valid` | `True` |
| `tied_weights_preserved` | `True` (`lm_head.weight` shares storage with `token_emb.weight`) |
| `all_parameter_tensors_equal` | `True` (`101 / 101`) |
| `max_abs_logit_diff` | `0.0` |
| `eval_loss_diff` | `0.0` |
| `deterministic_generation_equal` | `True` |
| `inference_engine_ready` | `True` (`BrainstineInferenceEngine`, `step=2000`, `16` tokens generated) |

Live automated assertion confirmed via `tests/test_phase1_language_training.py::test_live_phase1_checkpoints_integrity_and_parity_if_present`.
