#!/usr/bin/env python3
"""Build reproducible Google Colab notebook: notebooks/brainstine_final_pretraining.ipynb.

Covers GPU/VRAM/CUDA detection, Google Drive mount (/content/drive/MyDrive/BrainstineLM/),
GitHub synchronization (charlesnnezianya-cpu/Brainstine-Model-Lab), dependency setup,
config/model/tokenizer/dataset verification, exact parameter audit, leakage checks,
GPU memory preflight, adaptive batch sizing & OOM guard, Stage A & Stage B pretraining,
checkpoint saving/resume recovery (never silent fresh restart), independent capability
evaluation, and zero paid APIs or third-party pretrained weights.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_PATH = Path("notebooks/brainstine_final_pretraining.ipynb")


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    ast.parse(text)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def build_notebook() -> dict:
    cells = [
        _md(
            "# Brainstine AI — Final Consolidated Model Expansion & Pretraining (Google Colab)\n"
            "\n"
            "Standalone, open-source pretraining workflow for **Brainstine Model Lab** (`https://github.com/charlesnnezianya-cpu/Brainstine-Model-Lab`).\n"
            "\n"
            "- **Zero external/commercial LLM APIs** (no ChatGPT, Gemini, Groq, or third-party `from_pretrained` weights).\n"
            "- **Preserves historical V1 (`5.85M`), V2-Comparable (`5.77M`), and V2-100M (`99.31M`) baselines untouched.**\n"
            "- **Supports Expanded Models:** `brainstine_v1_20m` (`20,025,376` params, `V3-15K`), "
            "`brainstine_v2_comparable_20m` (`20,050,240` params, `V2-30K`), and `brainstine_v2_150m` (`150,093,440` params, `V2-30K`).\n"
            "- **Google Drive Persistence (`/content/drive/MyDrive/BrainstineLM/`)**: Safe interrupt recovery with strict optimizer/scheduler/RNG resume guards.\n"
        ),
        _code(
            "# Cell 1: Hardware, GPU, VRAM & CUDA Detection (Free Colab Friendly)\n"
            "import os, platform, sys\n"
            "import torch\n"
            "\n"
            "print('Python:', sys.version.split()[0], '| Platform:', platform.platform())\n"
            "print('PyTorch:', torch.__version__)\n"
            "HAS_CUDA = torch.cuda.is_available()\n"
            "GPU_NAME = None\n"
            "VRAM_GIB = 0.0\n"
            "if HAS_CUDA:\n"
            "    props = torch.cuda.get_device_properties(0)\n"
            "    GPU_NAME = props.name\n"
            "    VRAM_GIB = props.total_memory / (1024 ** 3)\n"
            "    print(f'CUDA GPU detected: {GPU_NAME} | VRAM: {VRAM_GIB:.2f} GiB | BF16 supported: {torch.cuda.is_bf16_supported()}')\n"
            "else:\n"
            "    print('WARNING: No CUDA GPU detected. Only small CPU smoke tests should run; full 20M/150M pretraining requires a GPU runtime.')\n"
        ),
        _code(
            "# Cell 2: Google Drive Mounting (/content/drive/MyDrive/BrainstineLM/) & Recovery Audit\n"
            "from pathlib import Path\n"
            "\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/BrainstineLM')\n"
            "if Path('/content').exists():\n"
            "    try:\n"
            "        from google.colab import drive  # type: ignore\n"
            "        if not Path('/content/drive/MyDrive').exists():\n"
            "            drive.mount('/content/drive')\n"
            "    except Exception as exc:\n"
            "        print('Non-Colab or Drive unavailable:', exc)\n"
            "\n"
            "DRIVE_AVAILABLE = Path('/content/drive/MyDrive').is_dir()\n"
            "if DRIVE_AVAILABLE:\n"
            "    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "    phase1_dir = DRIVE_ROOT / 'Phase1'\n"
            "    print('Drive root ready:', DRIVE_ROOT)\n"
            "    print('Authentic Phase1 checkpoint dir present:', phase1_dir.is_dir())\n"
            "    if phase1_dir.is_dir():\n"
            "        print('Phase1 files:', [p.name for p in sorted(phase1_dir.iterdir())[:20]])\n"
            "else:\n"
            "    print('Google Drive not mounted; falling back to local ./drive_backup/BrainstineLM for dry-run safety.')\n"
            "    DRIVE_ROOT = Path('drive_backup/BrainstineLM')\n"
            "    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)\n"
        ),
        _code(
            "# Cell 3: GitHub Synchronization & Open-Source Dependency Setup (Zero Paid APIs)\n"
            "import subprocess\n"
            "\n"
            "REPO_URL = 'https://github.com/charlesnnezianya-cpu/Brainstine-Model-Lab.git'\n"
            "if not Path('brainstine').is_dir():\n"
            "    if not Path('Brainstine-Model-Lab').is_dir():\n"
            "        subprocess.check_call(['git', 'clone', REPO_URL, 'Brainstine-Model-Lab'])\n"
            "    else:\n"
            "        subprocess.check_call(['git', '-C', 'Brainstine-Model-Lab', 'pull', '--ff-only'])\n"
            "    os.chdir('Brainstine-Model-Lab')\n"
            "else:\n"
            "    print('Using existing workspace:', os.getcwd())\n"
            "\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'numpy', 'pillow', 'pytest'])\n"
            "if os.getcwd() not in sys.path:\n"
            "    sys.path.insert(0, os.getcwd())\n"
            "print('Synced repository commit:', subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip())\n"
        ),
        _code(
            "# Cell 4: Select Target Model Config & Execution Mode (Never Silently Overwrite or Restart)\n"
            "SELECTED_MODEL_CONFIG = os.environ.get('BRAINSTINE_MODEL_CONFIG', 'configs/brainstine_v2_comparable_20m.json')\n"
            "# Options:\n"
            "#   'configs/brainstine_v1_20m.json'             (20,025,376 params, V3-15K)\n"
            "#   'configs/brainstine_v2_comparable_20m.json'  (20,050,240 params, V2-30K)\n"
            "#   'configs/brainstine_v2_150m.json'            (150,093,440 params, V2-30K)\n"
            "STAGE_A_RUN_MODE = 'auto'  # 'auto' resumes if latest Drive/local checkpoint exists, never silently discards\n"
            "RUN_LONG_TRAINING = False  # Gate: must remain False until preflight & smoke checks pass!\n"
            "\n"
            "import json\n"
            "model_spec = json.loads(Path(SELECTED_MODEL_CONFIG).read_text(encoding='utf-8'))\n"
            "MODEL_ID = model_spec['model_id']\n"
            "STAGE_A_DIR = DRIVE_ROOT / 'final_checkpoints' / MODEL_ID / 'stage_a'\n"
            "STAGE_B_DIR = DRIVE_ROOT / 'final_checkpoints' / MODEL_ID / 'stage_b'\n"
            "STAGE_A_DIR.mkdir(parents=True, exist_ok=True)\n"
            "STAGE_B_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('Selected:', model_spec['display_name'], '| exact_params:', model_spec['exact_parameters'])\n"
            "print('Tokenizer:', model_spec['tokenizer_path'], '| Shards:', model_spec['shards_dir'])\n"
        ),
        _code(
            "# Cell 5: Model Parameter Audit, Tokenizer Verification, Corpus Materialization & Split Leakage Check\n"
            "from training.model_parameter_audit import run_parameter_audit\n"
            "from training.dataset_integrity_audit import run_dataset_integrity_audit\n"
            "from scripts.bootstrap_local_runtime import main as bootstrap_runtime\n"
            "\n"
            "shards_train_manifest = Path(model_spec['shards_dir']) / 'train/manifest.json'\n"
            "if not (Path(model_spec['shards_dir']) / 'train/shard_0000.bin').is_file():\n"
            "    print('Materializing missing uint16 tokenized shards and dedup splits from verified local corpus...')\n"
            "    sys.argv = ['bootstrap_local_runtime.py', '--skip-checkpoints']\n"
            "    bootstrap_runtime()\n"
            "\n"
            "param_audit = run_parameter_audit()\n"
            "assert param_audit['all_analytical_match_meta'], 'Exact parameter mismatch detected!'\n"
            "data_audit = run_dataset_integrity_audit(write_mm_manifest=False)\n"
            "assert data_audit['text_corpus_splits']['leakage_checks']['leakage_free'], 'DATA LEAKAGE DETECTED! Halting.'\n"
            "\n"
            "tok_key = 'v3_15k' if 'v3_15k' in model_spec['tokenizer_id'] else 'v2_30k'\n"
            "tok_info = data_audit['tokenizers_and_shards'][tok_key]\n"
            "assert tok_info['roundtrip_ok'], 'Tokenizer lossless roundtrip failed!'\n"
            "print(f'Audit PASSED | Unique train docs={data_audit[\"text_corpus_splits\"][\"train\"][\"docs\"]} | '\n"
            "      f'{tok_key} train tokens={tok_info[\"actual_train_tokens\"]:,} | '\n"
            "      f'Immediate target={tok_info[\"immediate_train_target\"]:,} | '\n"
            "      f'Shortfall={tok_info[\"shortfall_vs_immediate_target\"]:,}')\n"
        ),
        _code(
            "# Cell 6: GPU Memory Preflight, Adaptive Batch Sizing & Safe Stop on Insufficient VRAM\n"
            "ALLOW_CPU_SMOKE_ONLY = os.environ.get('BRAINSTINE_ALLOW_CPU_SMOKE', '0') == '1'\n"
            "exact_params = int(model_spec['exact_parameters'])\n"
            "\n"
            "if HAS_CUDA:\n"
            "    from training.validate_pretraining import estimate_gpu_vram_gib\n"
            "    acfg_dict = model_spec['architecture_config']\n"
            "    probe_seq = 512 if exact_params > 100_000_000 else 1024\n"
            "    vram_est = estimate_gpu_vram_gib(\n"
            "        num_params=exact_params,\n"
            "        n_layers=int(acfg_dict['n_layers']),\n"
            "        d_model=int(acfg_dict['d_model']),\n"
            "        d_ff=int(acfg_dict['d_ff']),\n"
            "        vocab_size=int(acfg_dict['vocab_size']),\n"
            "        seq_len=probe_seq,\n"
            "        batch_size=1,\n"
            "        gradient_checkpointing=(exact_params > 100_000_000),\n"
            "        mixed_precision=True,\n"
            "    )\n"
            "    req_vram_gib = float(vram_est['total_estimated_gib'])\n"
            "    print(f'Estimated VRAM for {MODEL_ID} (seq={probe_seq}, bs=1, mp=True): {req_vram_gib:.2f} GiB | Available: {VRAM_GIB:.2f} GiB')\n"
            "    if VRAM_GIB < req_vram_gib:\n"
            "        raise RuntimeError(f'INSUFFICIENT_VRAM: {VRAM_GIB:.2f} GiB < required {req_vram_gib:.2f} GiB for {MODEL_ID}. Stop cleanly.')\n"
            "    DEVICE = 'cuda'\n"
            "    MP = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'\n"
            "    if VRAM_GIB >= 36:\n"
            "        SEQ_LEN, BATCH_SIZE, GRAD_ACCUM, STAGE_A_STEPS, STAGE_B_STEPS = 1024, 4, 8, 2000, 500\n"
            "    elif VRAM_GIB >= 20:\n"
            "        SEQ_LEN, BATCH_SIZE, GRAD_ACCUM, STAGE_A_STEPS, STAGE_B_STEPS = 1024, 2, 16, 1500, 400\n"
            "    else:  # Free Colab T4 15 GiB\n"
            "        if exact_params > 100_000_000:\n"
            "            SEQ_LEN, BATCH_SIZE, GRAD_ACCUM, STAGE_A_STEPS, STAGE_B_STEPS = 512, 1, 16, 1000, 250\n"
            "        else:\n"
            "            SEQ_LEN, BATCH_SIZE, GRAD_ACCUM, STAGE_A_STEPS, STAGE_B_STEPS = 512, 2, 8, 1200, 300\n"
            "    PREFLIGHT_OK = True\n"
            "else:\n"
            "    DEVICE, MP = 'cpu', 'none'\n"
            "    SEQ_LEN, BATCH_SIZE, GRAD_ACCUM, STAGE_A_STEPS, STAGE_B_STEPS = 64, 1, 1, 4, 2\n"
            "    PREFLIGHT_OK = ALLOW_CPU_SMOKE_ONLY\n"
            "    if not PREFLIGHT_OK:\n"
            "        print('GPU missing and BRAINSTINE_ALLOW_CPU_SMOKE!=1 -> Long training gated OFF.')\n"
            "\n"
            "print(f'Configured plan -> device={DEVICE}, mp={MP}, seq_len={SEQ_LEN}, bs={BATCH_SIZE}, accum={GRAD_ACCUM}, preflight_ok={PREFLIGHT_OK}')\n"
        ),
        _code(
            "# Cell 7: Forward / Backward / Optimizer & Resume Guard Smoke Tests\n"
            "from training.validate_pretraining import run_validation\n"
            "\n"
            "if exact_params <= 30_000_000:\n"
            "    smoke = run_validation(smoke_steps=2)\n"
            "    assert smoke['all_cpu_validations_passed'], f'Smoke validation failed: {smoke}'\n"
            "    print('Stage A -> Resume -> Stage B + Mismatch Guards PASSED on 20M models.')\n"
            "else:\n"
            "    # Fast CUDA or meta verification for 150M before committing compute\n"
            "    from training.final_pretraining import load_model_and_tokenizer_from_config\n"
            "    from brainstine.phase8_2_model import build_model, count_unique_parameters\n"
            "    spec, acfg, tok, _ = load_model_and_tokenizer_from_config(SELECTED_MODEL_CONFIG)\n"
            "    with torch.device('cuda' if HAS_CUDA else 'meta'):\n"
            "        m_test = build_model(spec['model_family'], acfg, device='cuda' if HAS_CUDA else 'meta')\n"
            "        assert count_unique_parameters(m_test, trainable_only=False) == spec['exact_parameters']\n"
            "    del m_test\n"
            "    print('V2-150M architecture & parameter check PASSED.')\n"
            "\n"
            "ALL_CHECKS_PASSED = bool(PREFLIGHT_OK)\n"
            "print('ALL_CHECKS_PASSED =', ALL_CHECKS_PASSED)\n"
        ),
        _code(
            "# Cell 8: Stage A — Base Causal LM Pretraining (Random Init or Exact Interrupt Recovery)\n"
            "from training.final_pretraining import run_stage_a_pretraining\n"
            "\n"
            "latest_a = STAGE_A_DIR / f'{MODEL_ID}_stage_a_latest.pt'\n"
            "stage_a_summary = None\n"
            "if ALL_CHECKS_PASSED and (HAS_CUDA or ALLOW_CPU_SMOKE_ONLY):\n"
            "    eff_mode = 'resume' if latest_a.is_file() else 'fresh'\n"
            "    if STAGE_A_RUN_MODE == 'fresh' and latest_a.is_file():\n"
            "        raise RuntimeError(f'SAFETY_STOP: Checkpoint exists at {latest_a}; refusing silent restart from scratch!')\n"
            "    stage_a_summary = run_stage_a_pretraining(\n"
            "        model_config_path=SELECTED_MODEL_CONFIG,\n"
            "        output_dir=STAGE_A_DIR,\n"
            "        run_mode=eff_mode,\n"
            "        resume_checkpoint=str(latest_a) if eff_mode == 'resume' else None,\n"
            "        drive_sync_dir=DRIVE_ROOT / 'mirror_sync' / MODEL_ID / 'stage_a',\n"
            "        seq_len=SEQ_LEN,\n"
            "        batch_size=BATCH_SIZE,\n"
            "        grad_accum_steps=GRAD_ACCUM,\n"
            "        max_steps=STAGE_A_STEPS,\n"
            "        warmup_steps=max(2, STAGE_A_STEPS // 10),\n"
            "        eval_interval=max(2, STAGE_A_STEPS // 10),\n"
            "        checkpoint_interval=max(2, STAGE_A_STEPS // 5),\n"
            "        device=DEVICE,\n"
            "        mixed_precision=MP,\n"
            "    )\n"
            "    print('Stage A completed:', json.dumps(stage_a_summary, indent=2))\n"
            "else:\n"
            "    print('Stage A skipped: preflight checks or GPU runtime requirement not satisfied.')\n"
        ),
        _code(
            "# Cell 9: 3-Condition 11-Capability Evaluation (Neural Alone, KB Alone, Hybrid + Quality Gate)\n"
            "from training.capability_eval import run_capability_eval\n"
            "\n"
            "cap_report = run_capability_eval()\n"
            "print('Condition A (Neural alone):', {k: (v.get('passed_prompts'), v.get('total_prompts'), v.get('overall_score_pct')) for k, v in cap_report['condition_a_neural_alone'].items()})\n"
            "cb = cap_report['condition_b_kb_alone']\n"
            "cc = cap_report['condition_c_hybrid_with_quality_gate']\n"
            "print('Condition B (KB alone):', cb.get('passed_prompts'), '/', cb.get('total_prompts'), cb.get('overall_score_pct'))\n"
            "print('Condition C (Hybrid + Gate):', cc.get('passed_prompts'), '/', cc.get('total_prompts'), cc.get('overall_score_pct'))\n"
            "Path('docs/COLAB_CAPABILITY_EVAL_LATEST.json').write_text(json.dumps(cap_report, indent=2) + '\\n', encoding='utf-8')\n"
        ),
        _code(
            "# Cell 10: Stage B — Continued Pretraining (Requires Verified Stage A Checkpoint; NOT Instruction Tuning)\n"
            "from training.continued_pretraining import run_stage_b_continued_pretraining\n"
            "\n"
            "stage_b_summary = None\n"
            "if stage_a_summary is not None and Path(stage_a_summary['latest_checkpoint']).is_file():\n"
            "    stage_b_summary = run_stage_b_continued_pretraining(\n"
            "        model_config_path=SELECTED_MODEL_CONFIG,\n"
            "        stage_a_checkpoint=stage_a_summary['latest_checkpoint'],\n"
            "        output_dir=STAGE_B_DIR,\n"
            "        drive_sync_dir=DRIVE_ROOT / 'mirror_sync' / MODEL_ID / 'stage_b',\n"
            "        seq_len=SEQ_LEN,\n"
            "        batch_size=BATCH_SIZE,\n"
            "        grad_accum_steps=GRAD_ACCUM,\n"
            "        additional_steps=STAGE_B_STEPS,\n"
            "        warmup_steps=max(1, STAGE_B_STEPS // 10),\n"
            "        eval_interval=max(1, STAGE_B_STEPS // 5),\n"
            "        checkpoint_interval=max(1, STAGE_B_STEPS // 2),\n"
            "        device=DEVICE,\n"
            "        mixed_precision=MP,\n"
            "    )\n"
            "    assert stage_b_summary['stage_a_preserved_intact'], 'Stage A checkpoint must remain intact!'\n"
            "    print('Stage B Continued Pretraining completed:', json.dumps(stage_b_summary, indent=2))\n"
            "else:\n"
            "    print('Stage B skipped: verified Stage A checkpoint required.')\n"
        ),
        _code(
            "# Cell 11: Final Run Summary & Evidence Report Export\n"
            "final_run_report = {\n"
            "    'model_id': MODEL_ID,\n"
            "    'exact_parameters': exact_params,\n"
            "    'gpu_detected': HAS_CUDA,\n"
            "    'gpu_name': GPU_NAME,\n"
            "    'vram_gib': round(VRAM_GIB, 2),\n"
            "    'drive_root': str(DRIVE_ROOT),\n"
            "    'stage_a_summary': stage_a_summary,\n"
            "    'stage_b_summary': stage_b_summary,\n"
            "    'external_ai_apis_used': False,\n"
            "}\n"
            "report_out = DRIVE_ROOT / f'{MODEL_ID}_colab_run_report.json'\n"
            "report_out.write_text(json.dumps(final_run_report, indent=2) + '\\n', encoding='utf-8')\n"
            "print('Saved Colab run report to:', report_out)\n"
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
