# Brainstine Model Lab — AI Studio-Assisted Independent Training Workflow

**Independence Guarantee:** AI Studio assists with **repository inspection, code/notebook generation & repair, SHA-256 verification, and diagnostics**. The **actual `BrainstineLM` training runtime has zero Gemini imports, zero paid API calls, and zero third-party pretrained weights**.

## 1. Workflow Components

| Component | Path | Purpose |
| :--- | :--- | :--- |
| Recovery & Notebook Assistant CLI | `scripts/ai_studio_training_assistant.py` | Recursively audits checkpoints, checks `.gitignore`, verifies hashes & compatibility, builds/repairs/validates notebooks, and outputs strict recovery decisions. |
| Transfer Bundle Manifest | `checkpoints/recovery_transfer_manifest.json` | Lists exact byte sizes & SHA-256 hashes of verified checkpoints, Tokenizer V3, and dataset manifests for safe Drive/Release transfer. |
| Executable Colab Recovery Notebook | `notebooks/brainstine_phase_3_recovery_and_training.ipynb` | AST-validated, Gemini-free 7-cell notebook with Drive mount, auto-discovery, hard-stop no-silent-reinit gate, GPU/CPU auto-tuning, atomic `.sha256` sidecars, and 10-domain evaluation. |
| Incremental Secondary Corpus Script | `scripts/expand_phase3_secondary_batch.py` | Continues Phase 3 open-license STEM expansion into `data/corpus_phase3_secondary_ext/` without touching prior data. |
| Automated Recovery Tests | `tests/test_checkpoint_recovery.py` | Proves all 10 checkpoints + sidecars valid, Step `2,050` exact-continuation selected, empty dir hard-stops, corrupt `.pt` rejected, and notebook Gemini-free. |

## 2. CLI Commands (Local / Colab Terminal)

```bash
# Audit all checkpoints across one or more directories
PYTHONPATH=. python scripts/ai_studio_training_assistant.py audit --roots checkpoints /content/drive/MyDrive/brainstine_phase3_lm

# Regenerate portable SHA-256 transfer manifest
PYTHONPATH=. python scripts/ai_studio_training_assistant.py verify-bundle

# Rebuild / repair the executable Colab recovery notebook
PYTHONPATH=. python scripts/ai_studio_training_assistant.py build-notebook

# Validate notebook JSON, Python AST, and Gemini/LLM runtime independence
PYTHONPATH=. python scripts/ai_studio_training_assistant.py check-notebook --path notebooks/brainstine_phase_3_recovery_and_training.ipynb
```

## 3. Running Training on Free Hardware

### Option A — Free Google Colab T4 GPU (Recommended)
1. Upload these files from AI Studio into Google Drive folder `MyDrive/brainstine_phase3_lm/checkpoints/` (since `.gitignore` keeps `*.pt` and `*.bin` out of Git):
   - `checkpoints/phase3_lm/brainstine_step_002050.pt` + `.sha256`
   - `checkpoints/phase1_lm/best_val.pt` + `.sha256` (recommended pre-drift anchor)
   - `checkpoints/recovery_transfer_manifest.json`
2. Open `notebooks/brainstine_phase_3_recovery_and_training.ipynb` in Google Colab, set **Runtime -> Change runtime type -> T4 GPU**.
3. Run Cells 1–4 first to confirm **GPU detected**, **SHA-256 match**, and **SELECTED MODE = `exact_continuation`**. (Do **not** enable `ALLOW_FRESH_INIT` unless you explicitly want to train from random Step `0`.)
4. Run Cell 5 to execute training with automatic mixed precision (`bf16`/`fp16`), Drive checkpointing, and `.sha256` sidecars, then Cell 6 for 10-domain evaluation.

### Option B — Free Kaggle Notebook (`T4 x2` / `P100`)
- Upload the same verified checkpoint + shard bundle as a private Kaggle Dataset, clone the repository, point `search_roots` in Cell 3 to `/kaggle/input/...`, and run the exact same `run_phase2_training()` workflow.

### Option C — Local CPU (Bounded Runs Only)
- On 2-vCPU / 4 GiB RAM containers (`~989–1,140 tok/s` for `5.85M` params), run bounded `25–50` step checks only — never multi-epoch `12.5M+` token training or `>100M` param models.

## 4. Training Status Safety Rule

No training run is considered started or completed until **actual execution logs, updated checkpoint bytes, SHA-256 hashes, and evaluation outputs** are verified on disk.
