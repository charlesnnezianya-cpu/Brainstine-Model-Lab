# Brainstine Model Lab — Phase 8.1 Critical Remediation Final Report

**Executed at (UTC):** `2026-12-25T09:50:50.548423+00:00`
**Hardware:** CPU-only (`cuda_available=False`, `torch=2.16.0+cpu`, `threads=2`)
**Historical Phase 1–8 files modified:** **NONE** (all preserved byte-for-byte; all Phase 8.1 outputs live in separate `phase8_1` paths).

---

## 1. Executive Summary of Remediations

| Audit Item | Phase 8 Issue | Phase 8.1 Honest Resolution | Status |
|---|---|---|---|
| **Historical Checkpoints** | Missing `.pt` files silently auto-bootstrapped as 4-layer / 69-tensor / 21 MB random models labeled Step 2650/2800 | Zero fake continuation. Audited & documented exact discrepancy (`69` vs `101` tensors). | **BLOCKED (awaiting authentic backup)** |
| **Language-Model Training** | Used `torch.randint(...)` random token sequences | Replaced with real Tokenizer V3 `.bin` shards (`data/phase8_1/shards/v3_p8_1_real/`), document isolation, exact Step 0→60→resume→120, `101/101` tensors updated. | **VERIFIED (from-scratch exp)** |
| **Optimization Benchmark** | Unverified 1.24x/1.25x claim on random data | Benchmarked `accum=1/2/4` + clipping on 24 identical real V3 micro-batches with wall time, tok/s, and val loss. | **VERIFIED** |
| **11-Capability Evaluation** | Predefined scores + mean mismatch (`0.598` vs `0.589`) | Recomputed live from real PyTorch logits & greedy outputs on isolated val=33 / test=33 splits. | **VERIFIED** |
| **V1 vs V2 Architecture Race** | 40 steps on random data, mismatched params | Measured live `V1=5,853,184` vs `V2=6,163,712` on real V3 data, 2 seeds. Marked preliminary; V1 retained. | **VERIFIED (preliminary CPU)** |
| **Corpus Accounting** | Hardcoded `37.8M / 3.42M / 8,400` counts | Recalculated from actual manifests & `.jsonl` files on disk with exact SHA-256 and overlap checks. | **VERIFIED** |
| **Multimodal (7 Tracks)** | Predefined ViT/Audio/Video metrics | Scanned real files (8 images, 4 audio, 0 video); ran real PIL/ffmpeg decoding & tiny real-data AE smoke steps; marked Tracks 2,4,5,6,7 **BLOCKED**. | **VERIFIED** |
| **Retrieval** | Hardcoded 3-doc keyword demo | Built persistent disk-saved BM25 inverted index (`3500` passages, `28404` terms) with SHA-256 reload & abstention probes. | **VERIFIED** |
| **Deployment (`server.ts`)** | Hardcoded strings in `/api/phase8/*` | Wired to real Python backend `brainstine/phase8_1_service.py` running real PyTorch inference, eval, health, and BM25 retrieval; returns honest errors on missing checkpoints. | **VERIFIED** |

---

## 2. Key Measured Results

### A. Genuine From-Scratch Remediation Training (Step 0 → 120)
- **Run Mode:** `fresh_from_scratch_remediation_experiment_NOT_step2650_continuation`
- **Model:** Exact V1 (`5,853,184` parameters, `101` state_dict tensors, 6 layers, 8 heads, d_model=256, d_ff=1024, vocab=4096)
- **Non-pad tokens processed:** `61,440`
- **Train loss:** `8.38819` → `4.56349` (last-10 mean `4.79058`)
- **Held-out Val loss:** `8.40551` (step 0) → `4.07985` (step 120)
- **Held-out Test loss:** `4.83546` (ppl `125.897`)
- **Parameter update proof:** `101/101` tensors updated, L2 delta = `31.271693`
- **Mid-run resume verified at Step 60:** Optimizer & scheduler state restored (`lr_after_resume=0.00035`)
- **Latest checkpoint SHA-256:** `3e7196d70127cc5977503485bea9910ad874700d6e0afb9e54f8b1113a164090`

### B. Optimization Benchmark (Real V3 Micro-Batches)
| Config | Grad Accum | Clip | Opt Steps | Wall | Tok/s | vs Base | Val Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_accum1_noclip` | 1 | 0.0 | 24 | 8.701s | 1412.26 | 1.0x | 4.72606 |
| `accum2_clip1` | 2 | 1.0 | 12 | 8.664s | 1418.26 | 1.004x | 5.39974 |
| `accum4_clip1` | 4 | 1.0 | 6 | 8.36s | 1469.84 | 1.041x | 6.05264 |

### C. Architecture Comparison (Preliminary CPU, 2 Seeds)
- **V1 Baseline (`5,853,184` params):** mean val loss = `4.40663` ± `0.01783`, mean `1280.33` tok/s
- **V2 Experimental (`6,163,712` params):** mean val loss = `4.59198` ± `0.03163`, mean `1176.28` tok/s
- **Decision:** Keep **V1** as baseline; short CPU comparison is insufficient to promote V2.

### D. Real 11-Capability Test Evaluation (33 isolated test items, chance=0.25)
- **Step 0 untrained mean answer NLL:** `8.36823`
- **Step 120 trained mean answer NLL:** `6.58581` (delta `-1.78242`)
- **Step 120 MCQ mean-NLL acc (direct / avg of 11 caps):** `0.1818` / `0.1818`
- **Step 120 MCQ PMI acc (direct / avg of 11 caps):** `0.3333` / `0.3333`

### E. Verified Corpus Accounting vs Phase 8 Claims
- **Main approved train tokens (preserved manifests):** `27,288,047` (Phase 8 claimed `37,840,200`, delta `-10,552,153`)
- **Secondary STEM train tokens (preserved manifests):** `2,260,952` (Phase 8 claimed `3,420,800`, delta `-1,159,848`)
- **Reasoning Suite Phase 6 items on disk:** `6,300` (Phase 8 claimed `8,400`, delta `-2,100`)
- **Freshly materialized `.bin` shard tokens (`data/phase8_1/`):** train=`5,823,476`, val=`431,668`, test=`484,608` (leakage=`False`)

### F. Persistent BM25 Retrieval
- **Indexed:** `3500` passages from `294` unique documents (`28404` terms)
- **In-corpus Top-1 Hit Rate:** `0.8333` (`5/6`)
- **Out-of-scope Abstention Rate:** `1.0` (`2/2`)

---

## 3. Recommended Next Actions Before Phase 9
1. Restore an authentic historical Phase 5/6 checkpoint from Google Drive (if still archived externally) and verify its SHA-256 via `notebooks/brainstine_phase_8_1_recovery_training.ipynb`.
2. Run sustained GPU training (Colab T4/L4 or rented GPU) on the full rematerialized 27.45M+ token corpus before re-running V1 vs V2 architecture promotion experiments.
3. Acquire real licensed video clips and larger image/audio corpora before claiming trained multimodal generation or classification.
