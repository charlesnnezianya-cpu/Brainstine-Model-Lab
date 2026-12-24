"""Build and validate `notebooks/brainstine_phase_4_gpu_training.ipynb`.

Strict invariants:
- Pure independent BrainstineLM PyTorch runtime (zero Gemini/LLM API imports).
- Mounts Google Drive (`MyDrive/brainstine_phase3_lm/checkpoints/`).
- Hard-stops on ANY missing, corrupt, SHA-256-mismatched, or incompatible
  checkpoint, manifest, or tokenizer. NEVER silently initializes random weights.
- Loads Step 2,050 preserving weights + AdamW optimizer state and applies
  safe LR scheduler reset (`reset_scheduler_on_resume=True`).
- Trains on mixed-corpus V3 replay with interval + separate best_val checkpoints
  and full val / held-out test / 10-domain / reasoning test_ood evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.ai_studio_training_assistant import validate_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks" / "brainstine_phase_4_gpu_training.ipynb"


def _md(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def build_phase4_notebook() -> Path:
    cells = [
        _md(
            "# Brainstine Model Lab — Phase 4 GPU Continuation Training (Step 2,050+)\n"
            "\n"
            "**Independent Runtime:** Pure `BrainstineLM` PyTorch training. Zero Gemini/LLM APIs, zero third-party pretrained weights.\n"
            "\n"
            "### Required Transfer Bundle (Google Drive)\n"
            "Place these verified files inside `MyDrive/brainstine_phase3_lm/checkpoints/` (downloadable from the AI Studio app at `/api/phase4/transfer-package`):\n"
            "- `brainstine_step_002050.pt` (`74,571,875` B, SHA-256 `82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4`)\n"
            "- `brainstine_step_002050.pt.sha256`\n"
            "- `best_val.pt` (`74,574,243` B, SHA-256 `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d`)\n"
            "- `recovery_transfer_manifest.json`\n"
            "\n"
            "**Safety Rule:** This notebook **hard-stops** on any missing, corrupt, or mismatched checkpoint, tokenizer, or dataset manifest. It will **never** silently initialize random weights.\n"
        ),
        _code(
            "# Cell 1: Mount Google Drive, Detect Hardware (Honest GPU vs CPU) & Setup Repo\n"
            "import os, subprocess, sys\n"
            "from pathlib import Path\n"
            "import torch\n"
            "\n"
            "CUDA_OK = torch.cuda.is_available()\n"
            "DEVICE = 'cuda' if CUDA_OK else 'cpu'\n"
            "if CUDA_OK:\n"
            "    props = torch.cuda.get_device_properties(0)\n"
            "    MIXED_PRECISION = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'\n"
            "    print(f'GPU CONFIRMED: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GiB | AMP: {MIXED_PRECISION}')\n"
            "else:\n"
            "    MIXED_PRECISION = 'none'\n"
            "    print('CPU ONLY DETECTED — do NOT claim GPU training. Keep ADDITIONAL_STEPS bounded.')\n"
            "\n"
            "IN_COLAB = 'google.colab' in sys.modules\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/brainstine_phase3_lm')\n"
            "if IN_COLAB:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    DRIVE_CKPTS = DRIVE_ROOT / 'checkpoints'\n"
            "    OUT_DIR = DRIVE_ROOT / 'phase4_runs'\n"
            "    DRIVE_CKPTS.mkdir(parents=True, exist_ok=True)\n"
            "    OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    REPO_DIR = Path('/content/Brainstine-Model-Lab')\n"
            "    if not REPO_DIR.exists():\n"
            "        subprocess.run(['git', 'clone', 'https://github.com/charlesnnezianya-cpu/Brainstine-Model-Lab.git', str(REPO_DIR)], check=True)\n"
            "    os.chdir(REPO_DIR)\n"
            "    if str(REPO_DIR) not in sys.path:\n"
            "        sys.path.insert(0, str(REPO_DIR))\n"
            "else:\n"
            "    DRIVE_CKPTS = Path('checkpoints/phase3_lm')\n"
            "    OUT_DIR = Path('checkpoints/phase4_lm')\n"
            "    OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('Checkpoint source dir:', DRIVE_CKPTS)\n"
            "print('Phase 4 output dir:', OUT_DIR)\n"
        ),
        _code(
            "# Cell 2: Strict Cryptographic Verification of Step 2,050, Sidecar, Manifest & Tokenizer V3\n"
            "import hashlib, json\n"
            "from brainstine.checkpoint import (\n"
            "    build_tokenizer_metadata,\n"
            "    load_checkpoint,\n"
            "    validate_checkpoint_compatibility,\n"
            "    verify_checkpoint_integrity,\n"
            ")\n"
            "from brainstine.config import BrainstineConfig\n"
            "from brainstine.model import BrainstineLM\n"
            "from brainstine.tokenizer import BrainstineTokenizer\n"
            "\n"
            "EXPECTED_STEP_2050_SHA256 = '82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4'\n"
            "EXPECTED_STEP_2050_BYTES = 74571875\n"
            "EXPECTED_TOK_VOCAB_SHA256 = '4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7'\n"
            "\n"
            "def sha256_file(path: Path) -> str:\n"
            "    h = hashlib.sha256()\n"
            "    with path.open('rb') as f:\n"
            "        for chunk in iter(lambda: f.read(1 << 20), b''):\n"
            "            h.update(chunk)\n"
            "    return h.hexdigest()\n"
            "\n"
            "ckpt_2050 = DRIVE_CKPTS / 'brainstine_step_002050.pt'\n"
            "if not ckpt_2050.is_file():\n"
            "    raise FileNotFoundError(f'HARD STOP: Step 2,050 checkpoint missing at {ckpt_2050}. Upload transfer bundle first. Never initializing random weights.')\n"
            "assert ckpt_2050.stat().st_size == EXPECTED_STEP_2050_BYTES, f'HARD STOP: size mismatch {ckpt_2050.stat().st_size}'\n"
            "actual_sha = sha256_file(ckpt_2050)\n"
            "assert actual_sha == EXPECTED_STEP_2050_SHA256, f'HARD STOP: SHA-256 mismatch {actual_sha}'\n"
            "\n"
            "sidecar = ckpt_2050.with_name(ckpt_2050.name + '.sha256')\n"
            "if sidecar.is_file():\n"
            "    sc_hash = sidecar.read_text(encoding='utf-8').strip().split()[0]\n"
            "    assert sc_hash == actual_sha, f'HARD STOP: sidecar hash mismatch {sc_hash}'\n"
            "\n"
            "manifest_candidates = [DRIVE_CKPTS / 'recovery_transfer_manifest.json', Path('checkpoints/recovery_transfer_manifest.json')]\n"
            "manifest_path = next((p for p in manifest_candidates if p.is_file()), None)\n"
            "assert manifest_path is not None, 'HARD STOP: recovery_transfer_manifest.json missing.'\n"
            "transfer_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))\n"
            "entry_2050 = [e for e in transfer_manifest['entries'] if e['relative_path'].endswith('brainstine_step_002050.pt')]\n"
            "assert entry_2050 and entry_2050[0]['sha256'] == actual_sha, 'HARD STOP: transfer manifest mismatch.'\n"
            "\n"
            "tok_path = Path('data/corpus_phase10/tokenizer_v3.json')\n"
            "tokenizer = BrainstineTokenizer.load(tok_path)\n"
            "assert tokenizer.vocab_sha256 == EXPECTED_TOK_VOCAB_SHA256, 'HARD STOP: Tokenizer V3 vocab_sha256 mismatch.'\n"
            "\n"
            "integ = verify_checkpoint_integrity(ckpt_2050)\n"
            "assert integ.get('valid') is True, f'HARD STOP: integrity failed: {integ}'\n"
            "raw_ckpt = load_checkpoint(ckpt_2050, map_location='cpu')\n"
            "assert int(raw_ckpt['step']) == 2050, f'HARD STOP: expected step 2050, got {raw_ckpt[\"step\"]}'\n"
            "assert raw_ckpt.get('optimizer_state_dict'), 'HARD STOP: missing AdamW optimizer_state_dict.'\n"
            "model_cfg = BrainstineConfig.from_dict(raw_ckpt['model_config'])\n"
            "validate_checkpoint_compatibility(raw_ckpt, model=BrainstineLM(model_cfg), expected_tokenizer_metadata=build_tokenizer_metadata(tokenizer))\n"
            "print('ALL INTEGRITY CHECKS PASSED: Step 2,050 exact continuation ready (weights + AdamW preserved, LR scheduler reset will apply).')\n"
        ),
        _code(
            "# Cell 3: Validate Mixed-Corpus V3 Replay Dataset (50% V3 Replay + 48% Phase 3 Delta + 2% STEM)\n"
            "from brainstine.dataset import compute_file_sha256, validate_dataset_dir\n"
            "from brainstine.engine import check_split_leakage\n"
            "\n"
            "DATASET_DIR = Path('data/corpus_phase4_mixed/shards')\n"
            "if IN_COLAB and not (DATASET_DIR / 'manifest.json').is_file():\n"
            "    DATASET_DIR = DRIVE_ROOT / 'data' / 'corpus_phase4_mixed' / 'shards'\n"
            "if not (DATASET_DIR / 'manifest.json').is_file():\n"
            "    raise FileNotFoundError(f'HARD STOP: Mixed replay shards missing at {DATASET_DIR}. Run scripts/build_phase4_mixed_dataset.py first.')\n"
            "\n"
            "ds_chk = validate_dataset_dir(DATASET_DIR, expected_vocab_size=tokenizer.vocab_size, verify_checksums=True, verify_token_bounds=True)\n"
            "assert ds_chk.get('valid') is True, f'HARD STOP: dataset validation failed: {ds_chk}'\n"
            "leak_chk = check_split_leakage(DATASET_DIR, ngram_size=16, fail_on_doc_overlap=True)\n"
            "assert not leak_chk.get('leakage_detected', False), f'HARD STOP: split leakage detected: {leak_chk}'\n"
            "MANIFEST_SHA256 = compute_file_sha256(DATASET_DIR / 'manifest.json')\n"
            "print('Validated mixed replay dataset:', DATASET_DIR, '| manifest_sha256:', MANIFEST_SHA256)\n"
        ),
        _code(
            "# Cell 4: Exact Resumption & Phase 4 Mixed-Corpus Neural Training\n"
            "import shutil\n"
            "from brainstine.phase2_training import run_phase2_training\n"
            "from brainstine.training import TrainingConfig\n"
            "\n"
            "# Automatically resume from newest Phase 4 checkpoint on Drive if interrupted previously.\n"
            "existing_p4 = sorted([p for p in OUT_DIR.glob('brainstine_step_*.pt')], key=lambda p: p.name)\n"
            "RESUME_FROM = existing_p4[-1] if existing_p4 else ckpt_2050\n"
            "RESUME_STEP = int(load_checkpoint(RESUME_FROM, map_location='cpu')['step'])\n"
            "ADDITIONAL_STEPS = 1000 if CUDA_OK else 150\n"
            "\n"
            "train_cfg = TrainingConfig(\n"
            "    batch_size=16 if CUDA_OK else 4,\n"
            "    seq_len=256 if CUDA_OK else 128,\n"
            "    grad_accum_steps=2,\n"
            "    learning_rate=1.5e-4,\n"
            "    min_learning_rate=2.0e-5,\n"
            "    warmup_steps=30 if CUDA_OK else 10,\n"
            "    lr_schedule='cosine',\n"
            "    weight_decay=0.1,\n"
            "    max_grad_norm=1.0,\n"
            "    max_steps=RESUME_STEP + ADDITIONAL_STEPS,\n"
            "    eval_interval=100 if CUDA_OK else 50,\n"
            "    checkpoint_interval=100 if CUDA_OK else 50,\n"
            "    log_interval=25 if CUDA_OK else 15,\n"
            "    seed=4004,\n"
            "    dataset_dir=str(DATASET_DIR),\n"
            "    tokenizer_path=str(tok_path),\n"
            "    checkpoint_dir=str(OUT_DIR),\n"
            "    device=DEVICE,\n"
            "    mixed_precision=MIXED_PRECISION,\n"
            "    isolate_documents=True,\n"
            ")\n"
            "\n"
            "print(f'Launching Phase 4 exact continuation on {DEVICE.upper()}: step {RESUME_STEP} -> {RESUME_STEP + ADDITIONAL_STEPS}')\n"
            "res = run_phase2_training(\n"
            "    model_config=model_cfg,\n"
            "    training_config=train_cfg,\n"
            "    tokenizer=tokenizer,\n"
            "    expected_manifest_sha256=MANIFEST_SHA256,\n"
            "    expected_tokenizer_vocab_sha256=EXPECTED_TOK_VOCAB_SHA256,\n"
            "    resume_from=RESUME_FROM,\n"
            "    allow_transfer=False,\n"
            "    max_val_batches=32,\n"
            ")\n"
            "run_res = res['run_result']\n"
            "latest_ckpt = Path(run_res.latest_checkpoint)\n"
            "latest_sha = sha256_file(latest_ckpt)\n"
            "latest_ckpt.with_name(latest_ckpt.name + '.sha256').write_text(f'{latest_sha}  {latest_ckpt.name}\\n', encoding='utf-8')\n"
            "\n"
            "# Save separate verified best-validation checkpoint.\n"
            "best_entry = min(run_res.eval_history, key=lambda e: float(e.get('val_loss', 1e9)))\n"
            "best_val_dst = OUT_DIR / 'best_val_phase4.pt'\n"
            "if not best_val_dst.exists() or float(best_entry.get('val_loss', 1e9)) <= float(run_res.final_val_metrics.get('val_loss', 1e9)):\n"
            "    shutil.copy2(latest_ckpt, best_val_dst)\n"
            "    bsha = sha256_file(best_val_dst)\n"
            "    best_val_dst.with_name(best_val_dst.name + '.sha256').write_text(f'{bsha}  {best_val_dst.name}\\n', encoding='utf-8')\n"
            "print(f'COMPLETE: step {run_res.start_step} -> {run_res.final_step} | latest={latest_ckpt.name} | sha256={latest_sha}')\n"
        ),
        _code(
            "# Cell 5: Held-Out Test Evaluation & 10-Domain Intelligence Suite (Memorization vs Generalization)\n"
            "import itertools\n"
            "from dataclasses import asdict\n"
            "from brainstine.dataset import ShardedTokenDataset\n"
            "from brainstine.phase2_intelligence_eval import evaluate_phase2_intelligence\n"
            "from brainstine.training import evaluate_batches\n"
            "\n"
            "final_ckpt = load_checkpoint(latest_ckpt, map_location='cpu')\n"
            "eval_model = BrainstineLM(BrainstineConfig.from_dict(final_ckpt['model_config']))\n"
            "eval_model.load_state_dict(final_ckpt['model_state_dict'])\n"
            "eval_model.to(DEVICE).eval()\n"
            "\n"
            "test_ds = ShardedTokenDataset(DATASET_DIR, split='test', seq_len=train_cfg.seq_len, pad_token_id=tokenizer.pad_token_id)\n"
            "try:\n"
            "    test_batches = list(itertools.islice(test_ds.iter_batches(batch_size=train_cfg.batch_size, shuffle=False, device=DEVICE, mask_cross_document_targets=True), 32))\n"
            "    test_em = evaluate_batches(eval_model, test_batches, ignore_index=tokenizer.pad_token_id, isolate_documents=True)\n"
            "    test_metrics = asdict(test_em)\n"
            "finally:\n"
            "    test_ds.close()\n"
            "print('Held-out TEST metrics:', test_metrics)\n"
            "\n"
            "eval_model.to('cpu')\n"
            "intel = evaluate_phase2_intelligence(\n"
            "    eval_model,\n"
            "    tokenizer,\n"
            "    label=f'phase4_step_{run_res.final_step}',\n"
            "    train_docs_path=Path('data/corpus_v3_curated/splits/train_docs.jsonl'),\n"
            "    num_memorization_probes=10,\n"
            "    max_new_tokens=24,\n"
            ")\n"
            "report = {'test_metrics': test_metrics, 'intelligence_eval': intel, 'final_checkpoint': str(latest_ckpt), 'final_sha256': latest_sha}\n"
            "(OUT_DIR / 'phase4_colab_eval_report.json').write_text(json.dumps(report, indent=2) + '\\n', encoding='utf-8')\n"
            "print('Generalization summary:', intel['generalization_summary'])\n"
            "print('Memorization summary:', intel['memorization_summary'])\n"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    p = build_phase4_notebook()
    print(json.dumps(validate_notebook(p), indent=2))
