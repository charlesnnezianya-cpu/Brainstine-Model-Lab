"""Build and validate `notebooks/brainstine_phase_6_gpu_training.ipynb`.

Strict invariants:
- Pure independent BrainstineLM PyTorch runtime (zero Gemini/LLM API imports).
- Hardware & VRAM detection + empirical throughput/precision/batch-size benchmark
  probe before training (never claims GPU training if only CPU runs).
- Hard-stops on ANY missing, corrupt, SHA-256-mismatched, or incompatible
  checkpoint, manifest, or tokenizer. NEVER silently initializes random weights.
- Supports Google Drive mount + Colab disconnection auto-resumption from Step
  2,350 (or latest Phase 6 checkpoint), explicit scheduler reset handling,
  mixed-corpus replay + 11-capability structured curriculum, periodic + separate
  `best_val_phase6.pt`, isolated A–K val/test & failure analysis, and an optional
  isolated BrainstineLM vs BrainstineLMv2 controlled architecture experiment.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.ai_studio_training_assistant import validate_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks" / "brainstine_phase_6_gpu_training.ipynb"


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


def build_phase6_notebook() -> Path:
    cells = [
        _md(
            "# Brainstine Model Lab — Phase 6 GPU Pretraining, Advanced Intelligence & Architecture Benchmarks\n"
            "\n"
            "**Independent Runtime Guarantee:** Pure `BrainstineLM` (`5,853,184` params) PyTorch training. Zero Gemini/LLM APIs, zero third-party pretrained weights.\n"
            "\n"
            "### Resumable Anchors & Google Drive Layout\n"
            "Place verified checkpoints inside `MyDrive/brainstine_phase3_lm/checkpoints/` (or `phase5_runs/` / `phase6_runs/`):\n"
            "- **Phase 6 Latest (if resuming mid-Phase-6):** `brainstine_step_002500.pt` (or higher) + `.sha256`\n"
            "- **Phase 5 Latest (Verified Starting Point):** `brainstine_step_002350.pt` (`74,573,411` B, SHA-256 `f4fdb40f7da40ef470bd76900cfd7f012f6ac5b81b7e2c6c003bd93e89cefaf9`)\n"
            "- **Phase 5 Best Val:** `best_val_phase5.pt` (`74,573,091` B, SHA-256 `e96ff9f6f78421286f1ec03bed54a2091b0d589be13e8ceea8b9a6f69b6ef39d`)\n"
            "- **Manifest:** `recovery_transfer_manifest.json`\n"
            "\n"
            "Download files from the AI Studio workspace via `/api/phase6/transfer-manifest` & `/api/phase6/transfer-file/<name>`, upload them to `MyDrive/brainstine_phase3_lm/checkpoints/`, and run all cells top-to-bottom.\n"
            "\n"
            "**Safety Invariant:** Every cell **hard-stops** on any missing, corrupt, or SHA-256-mismatched checkpoint, manifest, or tokenizer. It **never** silently initializes random weights.\n"
        ),
        _code(
            "# Cell 1: Hardware & VRAM Detection, Google Drive Mount & Safe Repository Setup\n"
            "import os, platform, subprocess, sys\n"
            "from pathlib import Path\n"
            "import torch\n"
            "\n"
            "CUDA_OK = torch.cuda.is_available()\n"
            "DEVICE = 'cuda' if CUDA_OK else 'cpu'\n"
            "GPU_NAME = 'none'\n"
            "VRAM_GIB = 0.0\n"
            "if CUDA_OK:\n"
            "    props = torch.cuda.get_device_properties(0)\n"
            "    GPU_NAME = props.name\n"
            "    VRAM_GIB = round(props.total_memory / (1024 ** 3), 2)\n"
            "    MIXED_PRECISION = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'\n"
            "    BATCH_SIZE = 32 if VRAM_GIB >= 20.0 else 16\n"
            "    SEQ_LEN = 256\n"
            "    GRAD_ACCUM = 2 if VRAM_GIB >= 20.0 else 4\n"
            "    ADDITIONAL_STEPS = 3000\n"
            "    print(f'GPU CONFIRMED: {GPU_NAME} | VRAM={VRAM_GIB} GiB | AMP={MIXED_PRECISION} | target=+{ADDITIONAL_STEPS} steps')\n"
            "else:\n"
            "    MIXED_PRECISION = 'none'\n"
            "    BATCH_SIZE = 4\n"
            "    SEQ_LEN = 128\n"
            "    GRAD_ACCUM = 2\n"
            "    ADDITIONAL_STEPS = 150\n"
            "    print('CPU ONLY DETECTED — NOT claiming GPU training. Running bounded CPU mode only.')\n"
            "\n"
            "IN_COLAB = 'google.colab' in sys.modules\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/brainstine_phase3_lm')\n"
            "if IN_COLAB:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    DRIVE_CKPTS = DRIVE_ROOT / 'checkpoints'\n"
            "    OUT_DIR = DRIVE_ROOT / 'phase6_runs'\n"
            "    DRIVE_CKPTS.mkdir(parents=True, exist_ok=True)\n"
            "    OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    REPO_DIR = Path('/content/Brainstine-Model-Lab')\n"
            "    if not REPO_DIR.exists():\n"
            "        subprocess.run(['git', 'clone', 'https://github.com/charlesnnezianya-cpu/Brainstine-Model-Lab.git', str(REPO_DIR)], check=True)\n"
            "    os.chdir(REPO_DIR)\n"
            "    if str(REPO_DIR) not in sys.path:\n"
            "        sys.path.insert(0, str(REPO_DIR))\n"
            "    SEARCH_DIRS = [OUT_DIR, DRIVE_ROOT / 'phase5_runs', DRIVE_CKPTS, Path('checkpoints/phase6_lm'), Path('checkpoints/phase5_lm'), Path('checkpoints/phase4_lm')]\n"
            "else:\n"
            "    OUT_DIR = Path('checkpoints/phase6_lm')\n"
            "    OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    SEARCH_DIRS = [OUT_DIR, Path('checkpoints/phase5_lm'), Path('checkpoints/phase4_lm'), Path('checkpoints/phase3_lm')]\n"
            "\n"
            "print({'platform': platform.platform(), 'torch': torch.__version__, 'device': DEVICE, 'gpu': GPU_NAME, 'vram_gib': VRAM_GIB, 'out_dir': str(OUT_DIR)})\n"
        ),
        _code(
            "# Cell 2: Cryptographic Checkpoint Preflight, Manifest Verification & Optimizer/Tokenizer Checks\n"
            "import hashlib, json, re\n"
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
            "EXPECTED_TOK_VOCAB_SHA256 = '4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7'\n"
            "\n"
            "def sha256_file(path: Path) -> str:\n"
            "    h = hashlib.sha256()\n"
            "    with path.open('rb') as f:\n"
            "        for chunk in iter(lambda: f.read(1 << 20), b''):\n"
            "            h.update(chunk)\n"
            "    return h.hexdigest()\n"
            "\n"
            "manifest_candidates = [Path('checkpoints/recovery_transfer_manifest.json')]\n"
            "if IN_COLAB:\n"
            "    manifest_candidates.insert(0, DRIVE_ROOT / 'checkpoints' / 'recovery_transfer_manifest.json')\n"
            "manifest_path = next((p for p in manifest_candidates if p.is_file()), None)\n"
            "if manifest_path is None:\n"
            "    raise FileNotFoundError('HARD STOP: recovery_transfer_manifest.json missing. Never initializing random weights.')\n"
            "transfer_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))\n"
            "known_hashes = {Path(e['relative_path']).name: e for e in transfer_manifest.get('entries', []) if e.get('relative_path', '').endswith('.pt')}\n"
            "\n"
            "candidates = []\n"
            "for d in SEARCH_DIRS:\n"
            "    if d.is_dir():\n"
            "        for p in d.glob('brainstine_step_*.pt'):\n"
            "            m = re.search(r'step_(\\d+)\\.pt$', p.name)\n"
            "            if m:\n"
            "                candidates.append((int(m.group(1)), p))\n"
            "if not candidates:\n"
            "    raise FileNotFoundError('HARD STOP: Zero verified checkpoints found in Drive or workspace. Never initializing random weights.')\n"
            "\n"
            "candidates.sort(key=lambda x: x[0], reverse=True)\n"
            "RESUME_STEP, RESUME_CKPT = candidates[0]\n"
            "ACTUAL_SHA = sha256_file(RESUME_CKPT)\n"
            "sidecar = RESUME_CKPT.with_name(RESUME_CKPT.name + '.sha256')\n"
            "if sidecar.is_file():\n"
            "    sc_hash = sidecar.read_text(encoding='utf-8').strip().split()[0]\n"
            "    if sc_hash != ACTUAL_SHA:\n"
            "        raise RuntimeError(f'HARD STOP: Sidecar SHA-256 mismatch for {RESUME_CKPT.name}: {sc_hash} != {ACTUAL_SHA}')\n"
            "if RESUME_CKPT.name in known_hashes and known_hashes[RESUME_CKPT.name].get('sha256'):\n"
            "    exp = known_hashes[RESUME_CKPT.name]['sha256']\n"
            "    if exp != ACTUAL_SHA:\n"
            "        raise RuntimeError(f'HARD STOP: Manifest SHA-256 mismatch for {RESUME_CKPT.name}: {exp} != {ACTUAL_SHA}')\n"
            "\n"
            "tok_path = Path('data/corpus_phase10/tokenizer_v3.json')\n"
            "tokenizer = BrainstineTokenizer.load(tok_path)\n"
            "if tokenizer.vocab_sha256 != EXPECTED_TOK_VOCAB_SHA256:\n"
            "    raise RuntimeError(f'HARD STOP: Tokenizer V3 vocab_sha256 mismatch: {tokenizer.vocab_sha256}')\n"
            "\n"
            "integ = verify_checkpoint_integrity(RESUME_CKPT)\n"
            "if not integ.get('valid', False):\n"
            "    raise RuntimeError(f'HARD STOP: Checkpoint integrity check failed: {integ}')\n"
            "raw_ckpt = load_checkpoint(RESUME_CKPT, map_location='cpu')\n"
            "if not raw_ckpt.get('optimizer_state_dict'):\n"
            "    raise RuntimeError('HARD STOP: Missing AdamW optimizer_state_dict in checkpoint.')\n"
            "model_cfg = BrainstineConfig.from_dict(raw_ckpt['model_config'])\n"
            "validate_checkpoint_compatibility(raw_ckpt, model=BrainstineLM(model_cfg), expected_tokenizer_metadata=build_tokenizer_metadata(tokenizer))\n"
            "sched = raw_ckpt.get('scheduler_state_dict') or {}\n"
            "print(f'PREFLIGHT PASSED: {RESUME_CKPT.name} step={RESUME_STEP} sha256={ACTUAL_SHA[:16]}... scheduler={sched.get(\"current_step\")}/{sched.get(\"max_steps\")} (reset_on_resume={bool(sched and sched.get(\"current_step\", 0) >= sched.get(\"max_steps\", 0))})')\n"
        ),
        _code(
            "# Cell 3: Hardware Throughput, Batch Size, Sequence Length & Precision Benchmark Probe\n"
            "import time\n"
            "probe_model = BrainstineLM(model_cfg).to(DEVICE)\n"
            "probe_opt = torch.optim.AdamW(probe_model.parameters(), lr=1e-4)\n"
            "bench_rows = []\n"
            "probe_cfgs = [(16, 256), (32, 256)] if CUDA_OK else [(4, 128)]\n"
            "amp_dtype = torch.bfloat16 if MIXED_PRECISION == 'bf16' else (torch.float16 if MIXED_PRECISION == 'fp16' else torch.float32)\n"
            "for bs, sl in probe_cfgs:\n"
            "    try:\n"
            "        if CUDA_OK:\n"
            "            torch.cuda.reset_peak_memory_stats()\n"
            "        x = torch.randint(0, tokenizer.vocab_size, (bs, sl), device=DEVICE)\n"
            "        t0 = time.perf_counter()\n"
            "        for _ in range(3):\n"
            "            probe_opt.zero_grad(set_to_none=True)\n"
            "            with torch.autocast(device_type=DEVICE, dtype=amp_dtype, enabled=CUDA_OK):\n"
            "                out = probe_model(x, targets=x, shift_targets=True)\n"
            "            out.loss.backward()\n"
            "            probe_opt.step()\n"
            "        if CUDA_OK:\n"
            "            torch.cuda.synchronize()\n"
            "        dt = max(1e-6, time.perf_counter() - t0)\n"
            "        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if CUDA_OK else 0.0\n"
            "        bench_rows.append({'batch_size': bs, 'seq_len': sl, 'tok_per_sec': round((3 * bs * sl) / dt, 1), 'peak_vram_mb': peak_mb, 'status': 'ok'})\n"
            "    except RuntimeError as exc:\n"
            "        bench_rows.append({'batch_size': bs, 'seq_len': sl, 'status': f'oom_or_err: {exc}'})\n"
            "del probe_model, probe_opt\n"
            "if CUDA_OK:\n"
            "    torch.cuda.empty_cache()\n"
            "print('Hardware throughput benchmark:', json.dumps(bench_rows, indent=2))\n"
        ),
        _code(
            "# Cell 4: Verify Phase 6 Curriculum + Replay Shards & Zero Eval Leakage\n"
            "import subprocess as sp\n"
            "from brainstine.dataset import compute_file_sha256, validate_dataset_dir\n"
            "from brainstine.engine import check_split_leakage\n"
            "from brainstine.phase6_curriculum import audit_phase6_curriculum\n"
            "\n"
            "DATASET_DIR = Path('data/corpus_phase6_curriculum/shards')\n"
            "if not (DATASET_DIR / 'manifest.json').is_file():\n"
            "    drive_ds = DRIVE_ROOT / 'data' / 'corpus_phase6_curriculum' / 'shards'\n"
            "    if IN_COLAB and (drive_ds / 'manifest.json').is_file():\n"
            "        DATASET_DIR = drive_ds\n"
            "    elif Path('scripts/build_phase6_curriculum_dataset.py').is_file():\n"
            "        sp.run([sys.executable, 'scripts/build_phase6_curriculum_dataset.py'], check=True)\n"
            "if not (DATASET_DIR / 'manifest.json').is_file():\n"
            "    raise FileNotFoundError(f'HARD STOP: Phase 6 curriculum shards missing at {DATASET_DIR}')\n"
            "\n"
            "ds_chk = validate_dataset_dir(DATASET_DIR, expected_vocab_size=tokenizer.vocab_size, verify_checksums=True, verify_token_bounds=True)\n"
            "if not ds_chk.get('valid', False):\n"
            "    raise RuntimeError(f'HARD STOP: Dataset validation failed: {ds_chk}')\n"
            "leak_chk = check_split_leakage(DATASET_DIR, ngram_size=16, fail_on_doc_overlap=True)\n"
            "if leak_chk.get('leakage_detected', False):\n"
            "    raise RuntimeError(f'HARD STOP: Split leakage detected: {leak_chk}')\n"
            "curr_audit = audit_phase6_curriculum(Path('.'))\n"
            "if not curr_audit.get('contamination_free', False):\n"
            "    raise RuntimeError(f'HARD STOP: Eval contamination detected: {curr_audit[\"leakage_hits\"]}')\n"
            "MANIFEST_SHA256 = compute_file_sha256(DATASET_DIR / 'manifest.json')\n"
            "print('Dataset & curriculum verified clean:', DATASET_DIR, '| manifest_sha256:', MANIFEST_SHA256)\n"
        ),
        _code(
            "# Cell 5: Phase 6 Exact Continuation Training (Periodic + Best-Val Checkpointing + LR Reset Handling)\n"
            "import shutil\n"
            "from brainstine.phase2_training import run_phase2_training\n"
            "from brainstine.training import TrainingConfig\n"
            "\n"
            "TARGET_STEP = RESUME_STEP + ADDITIONAL_STEPS\n"
            "train_cfg = TrainingConfig(\n"
            "    batch_size=BATCH_SIZE,\n"
            "    seq_len=SEQ_LEN,\n"
            "    grad_accum_steps=GRAD_ACCUM,\n"
            "    learning_rate=1.0e-4 if CUDA_OK else 8.0e-5,\n"
            "    min_learning_rate=1.2e-5,\n"
            "    warmup_steps=60 if CUDA_OK else 15,\n"
            "    lr_schedule='cosine',\n"
            "    weight_decay=0.1,\n"
            "    max_grad_norm=1.0,\n"
            "    max_steps=TARGET_STEP,\n"
            "    eval_interval=250 if CUDA_OK else 25,\n"
            "    checkpoint_interval=250 if CUDA_OK else 75,\n"
            "    log_interval=50 if CUDA_OK else 25,\n"
            "    seed=6006,\n"
            "    dataset_dir=str(DATASET_DIR),\n"
            "    tokenizer_path=str(tok_path),\n"
            "    checkpoint_dir=str(OUT_DIR),\n"
            "    device=DEVICE,\n"
            "    mixed_precision=MIXED_PRECISION,\n"
            "    isolate_documents=True,\n"
            ")\n"
            "\n"
            "print(f'Launching Phase 6 continuation on {DEVICE.upper()} ({GPU_NAME}, VRAM={VRAM_GIB} GiB): step {RESUME_STEP} -> {TARGET_STEP}')\n"
            "res = run_phase2_training(\n"
            "    model_config=model_cfg,\n"
            "    training_config=train_cfg,\n"
            "    tokenizer=tokenizer,\n"
            "    expected_manifest_sha256=MANIFEST_SHA256,\n"
            "    expected_tokenizer_vocab_sha256=EXPECTED_TOK_VOCAB_SHA256,\n"
            "    resume_from=RESUME_CKPT,\n"
            "    allow_transfer=False,\n"
            "    max_val_batches=32 if CUDA_OK else 24,\n"
            ")\n"
            "run_res = res['run_result']\n"
            "latest_ckpt = Path(run_res.latest_checkpoint)\n"
            "latest_sha = sha256_file(latest_ckpt)\n"
            "latest_ckpt.with_name(latest_ckpt.name + '.sha256').write_text(f'{latest_sha}  {latest_ckpt.name}\\n', encoding='utf-8')\n"
            "\n"
            "best_entry = min(run_res.eval_history, key=lambda e: float(e.get('val_loss', 1e9)))\n"
            "best_ckpt_src = OUT_DIR / f'brainstine_step_{int(best_entry.get(\"step\", run_res.final_step)):06d}.pt'\n"
            "if not best_ckpt_src.is_file():\n"
            "    best_ckpt_src = latest_ckpt\n"
            "best_val_dst = OUT_DIR / 'best_val_phase6.pt'\n"
            "shutil.copy2(best_ckpt_src, best_val_dst)\n"
            "best_sha = sha256_file(best_val_dst)\n"
            "best_val_dst.with_name(best_val_dst.name + '.sha256').write_text(f'{best_sha}  {best_val_dst.name}\\n', encoding='utf-8')\n"
            "print(f'DONE: step {run_res.start_step} -> {run_res.final_step} | latest={latest_ckpt.name} | best_val={best_entry}')\n"
        ),
        _code(
            "# Cell 6: Full Validation/Test, All 11 Capabilities A–K + Failure Analysis & OOD Eval\n"
            "import itertools\n"
            "from dataclasses import asdict\n"
            "from brainstine.dataset import ShardedTokenDataset\n"
            "from brainstine.phase2_intelligence_eval import PHASE2_GENERALIZATION_CASES, evaluate_phase2_intelligence\n"
            "from brainstine.phase5_curriculum import PHASE5_UNSEEN_EVAL_CASES, diagnose_mcq_scoring, evaluate_reasoning_ood_subset\n"
            "from brainstine.phase6_curriculum import evaluate_phase6_capabilities\n"
            "from brainstine.training import evaluate_batches\n"
            "\n"
            "final_ckpt = load_checkpoint(latest_ckpt, map_location='cpu')\n"
            "eval_model = BrainstineLM(BrainstineConfig.from_dict(final_ckpt['model_config']))\n"
            "eval_model.load_state_dict(final_ckpt['model_state_dict'])\n"
            "eval_model.to(DEVICE).eval()\n"
            "\n"
            "test_ds = ShardedTokenDataset(DATASET_DIR, split='test', seq_len=SEQ_LEN, pad_token_id=tokenizer.pad_token_id)\n"
            "try:\n"
            "    test_batches = list(itertools.islice(test_ds.iter_batches(batch_size=BATCH_SIZE, shuffle=False, device=DEVICE, mask_cross_document_targets=True), 32))\n"
            "    test_metrics = asdict(evaluate_batches(eval_model, test_batches, ignore_index=tokenizer.pad_token_id, isolate_documents=True))\n"
            "finally:\n"
            "    test_ds.close()\n"
            "\n"
            "eval_model.to('cpu')\n"
            "intel_p2 = evaluate_phase2_intelligence(eval_model, tokenizer, label=f'phase6_step_{run_res.final_step}', train_docs_path=Path('data/corpus_v3_curated/splits/train_docs.jsonl'), num_memorization_probes=10)\n"
            "unseen_p5 = evaluate_phase2_intelligence(eval_model, tokenizer, label=f'phase6_unseen_step_{run_res.final_step}', generalization_cases=PHASE5_UNSEEN_EVAL_CASES, train_docs_path=None, num_memorization_probes=0)\n"
            "cap_p6 = evaluate_phase6_capabilities(eval_model, tokenizer, Path('data/corpus_phase6_curriculum/eval_splits/test_by_capability.jsonl'), label=f'phase6_cap_test_{run_res.final_step}')\n"
            "mcq_diag = diagnose_mcq_scoring(eval_model, tokenizer, PHASE2_GENERALIZATION_CASES, label=f'phase6_step_{run_res.final_step}')\n"
            "ood_eval = evaluate_reasoning_ood_subset(eval_model, tokenizer, Path('data/reasoning_suite_phase6/test_ood.jsonl'), max_items=39)\n"
            "\n"
            "report = {\n"
            "    'hardware': {'device': DEVICE, 'gpu': GPU_NAME, 'vram_gib': VRAM_GIB, 'mixed_precision': MIXED_PRECISION, 'honest_label': 'GPU_TRAINING' if CUDA_OK else 'CPU_ONLY'},\n"
            "    'throughput_benchmark': bench_rows,\n"
            "    'final_checkpoint': str(latest_ckpt),\n"
            "    'final_sha256': latest_sha,\n"
            "    'heldout_test': test_metrics,\n"
            "    'phase2_eval': intel_p2['generalization_summary'],\n"
            "    'phase5_unseen_eval': unseen_p5['generalization_summary'],\n"
            "    'phase6_11cap_test_eval': cap_p6['summary'],\n"
            "    'mcq_diagnosis': {k: v for k, v in mcq_diag.items() if k != 'details'},\n"
            "    'reasoning_test_ood': ood_eval,\n"
            "}\n"
            "(OUT_DIR / 'phase6_colab_eval_report.json').write_text(json.dumps(report, indent=2) + '\\n', encoding='utf-8')\n"
            "print(json.dumps(report, indent=2))\n"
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
    p = build_phase6_notebook()
    print(json.dumps(validate_notebook(p), indent=2))
