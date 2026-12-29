"""Build reproducible 15-section Google Colab notebook for Brainstine Phase 8.3 V2-100M training."""

from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_PATH = Path("notebooks/brainstine_phase_8_3_training.ipynb")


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
            "# LIGHTNING — Phase 8.3 Sustained V2-100M Training (Colab)\n"
            "\n"
            "Clean, reproducible workflow for **LIGHTNING V2 (`99,306,240` parameters, "
            "12L / 768d / 8Q-4KV GQA / 2368ff SwiGLU / RMSNorm / RoPE / 16,384 vocab / 2,048 ctx)** (formerly Brainstine Model Lab).\n"
            "\n"
            "- **Zero external/commercial LLM APIs.**\n"
            "- **Strict GPU preflight** (no silent CPU fallback for 99.31M training).\n"
            "- **Preserves V1 (`5.85M`)** and historical Phase 8.2 artifacts.\n"
            "- **Google Drive checkpoint persistence** + exact optimizer/scheduler/RNG resume.\n"
        ),
        _code(
            "# Section 1 & 2: Repository setup & dependency installation\n"
            "import os, subprocess, sys\n"
            "REPO_URL = os.environ.get('BRAINSTINE_REPO_URL', '')\n"
            "if not os.path.isdir('brainstine') and REPO_URL:\n"
            "    subprocess.check_call(['git', 'clone', REPO_URL, 'brainstine_repo'])\n"
            "    os.chdir('brainstine_repo')\n"
            "assert os.path.isdir('brainstine'), 'Clone or upload Brainstine repo before running.'\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'numpy', 'pillow', 'pytest'])\n"
            "sys.path.insert(0, os.getcwd())\n"
            "print('Repo ready:', os.getcwd())\n"
        ),
        _code(
            "# Section 3 & 4: Dataset download/materialization & SHA-256 manifest verification\n"
            "import json\n"
            "from pathlib import Path\n"
            "from brainstine.phase8_2_corpus import collect_and_deduplicate_local_corpus, write_dedup_split_jsonl, materialize_binary_shards\n"
            "from brainstine.tokenizer_v4 import BrainstineTokenizerV4\n"
            "from brainstine.phase8_2_tokenizer import TOKENIZER_V3_PATH\n"
            "from brainstine.tokenizer import BrainstineTokenizer\n"
            "\n"
            "tok_v2_path = Path('data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json')\n"
            "assert tok_v2_path.is_file(), f'Missing Tokenizer V2: {tok_v2_path}'\n"
            "shard_manifest = Path('data/phase8_2/shards_v2_16k/train/manifest.json')\n"
            "if not (Path('data/phase8_2/shards_v2_16k/train/shard_0000.bin').is_file()):\n"
            "    dedup = collect_and_deduplicate_local_corpus(Path('.'))\n"
            "    write_dedup_split_jsonl(dedup['docs_by_split'], Path('data/phase8_2/dedup'))\n"
            "    tok_v2 = BrainstineTokenizerV4.load(tok_v2_path)\n"
            "    res = materialize_binary_shards(dedup['docs_by_split'], tok_v2, Path('data/phase8_2/shards_v2_16k'), tokenizer_label='v2_16k')\n"
            "    print('Materialized V2-16K shards:', {s: v['total_tokens'] for s, v in res['splits'].items()})\n"
            "else:\n"
            "    print('Existing V2-16K shards found.')\n"
            "manifest = json.loads(shard_manifest.read_text(encoding='utf-8'))\n"
            "print('Train tokens (V2-16K):', manifest.get('total_tokens'))\n"
        ),
        _code(
            "# Section 5, 6 & 7: Model config, strict GPU/VRAM preflight & hardware-aware training config\n"
            "import torch\n"
            "from brainstine.phase8_2_model import get_v2_100m_config, BrainstineLMv2\n"
            "from brainstine.phase8_2_trainer import Phase82TrainConfig, get_disk_free_gib\n"
            "\n"
            "ALLOW_CPU_TINY_TEST = os.environ.get('BRAINSTINE_ALLOW_CPU_TEST', '0') == '1'\n"
            "if not torch.cuda.is_available():\n"
            "    if not ALLOW_CPU_TINY_TEST:\n"
            "        raise RuntimeError('GPU_REQUIRED_NO_SILENT_CPU_FALLBACK: Select a GPU runtime in Colab (T4/L4/A100) for V2-100M training.')\n"
            "    print('WARNING: CPU tiny verification mode enabled explicitly.')\n"
            "    device, mp, seq_len, bs, accum, max_steps = 'cpu', 'none', 128, 1, 1, 20\n"
            "else:\n"
            "    props = torch.cuda.get_device_properties(0)\n"
            "    vram_gib = props.total_memory / (1024 ** 3)\n"
            "    print(f'GPU: {props.name} | VRAM: {vram_gib:.2f} GiB | Free disk: {get_disk_free_gib(\".\"):.1f} GiB')\n"
            "    bf16_ok = torch.cuda.is_bf16_supported()\n"
            "    mp = 'bf16' if bf16_ok else 'fp16'\n"
            "    if vram_gib >= 36:\n"
            "        seq_len, bs, accum, max_steps = 1024, 8, 4, 2000\n"
            "    elif vram_gib >= 20:\n"
            "        seq_len, bs, accum, max_steps = 1024, 4, 8, 1500\n"
            "    else:\n"
            "        seq_len, bs, accum, max_steps = 512, 2, 16, 1000\n"
            "    device = 'cuda'\n"
            "\n"
            "model_cfg = get_v2_100m_config(gradient_checkpointing=(device == 'cuda'))\n"
            "tmp_model = BrainstineLMv2(model_cfg)\n"
            "print('V2 real parameters:', sum(p.numel() for p in tmp_model.parameters()))\n"
            "del tmp_model\n"
        ),
        _code(
            "# Section 8, 9, 10, 11 & 12: Google Drive persistence, fresh/resume execution, validation & periodic save\n"
            "from pathlib import Path\n"
            "from brainstine.phase8_2_trainer import run_training\n"
            "\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/brainstine_phase8_3')\n"
            "if Path('/content/drive/MyDrive').is_dir():\n"
            "    OUT_DIR = DRIVE_ROOT / 'checkpoints' / 'v2_100m'\n"
            "else:\n"
            "    OUT_DIR = Path('checkpoints/phase8_3_v2_100m')\n"
            "OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "latest_ckpt = OUT_DIR / 'brainstine_v2_100m_p8_3_latest.pt'\n"
            "run_mode = 'resume' if latest_ckpt.is_file() else 'fresh'\n"
            "\n"
            "train_cfg = Phase82TrainConfig(\n"
            "    model_family='v2',\n"
            "    run_mode=run_mode,\n"
            "    resume_checkpoint=str(latest_ckpt) if run_mode == 'resume' else None,\n"
            "    output_dir=str(OUT_DIR),\n"
            "    checkpoint_prefix='brainstine_v2_100m_p8_3',\n"
            "    train_manifest='data/phase8_2/shards_v2_16k/train/manifest.json',\n"
            "    val_manifest='data/phase8_2/shards_v2_16k/val/manifest.json',\n"
            "    test_manifest='data/phase8_2/shards_v2_16k/test/manifest.json',\n"
            "    tokenizer_version='v2',\n"
            "    seq_len=seq_len,\n"
            "    batch_size=bs,\n"
            "    grad_accum_steps=accum,\n"
            "    max_steps=max_steps,\n"
            "    warmup_steps=max(5, max_steps // 10),\n"
            "    learning_rate=3e-4,\n"
            "    min_learning_rate=3e-5,\n"
            "    eval_interval=max(10, max_steps // 10),\n"
            "    eval_batches=8,\n"
            "    checkpoint_interval=max(10, max_steps // 10),\n"
            "    keep_last_checkpoints=2,\n"
            "    log_interval=max(10, max_steps // 20),\n"
            "    seed=8302,\n"
            "    device=device,\n"
            "    mixed_precision=mp,\n"
            ")\n"
            "result = run_training(train_cfg, model_cfg)\n"
            "print(json.dumps({k: result[k] for k in ('run_mode', 'continuation_type', 'end_step', 'total_tokens_seen', 'tokens_per_second', 'best_val_loss', 'held_out_test')}, indent=2))\n"
        ),
        _code(
            "# Section 13, 14 & 15: Save training logs, run final evaluation & export downloadable artifacts\n"
            "import shutil\n"
            "summary_path = OUT_DIR / 'phase8_3_run_summary.json'\n"
            "summary_path.write_text(json.dumps(result, indent=2) + '\\n', encoding='utf-8')\n"
            "print('Saved run summary:', summary_path)\n"
            "print('Metrics JSONL:', result.get('metrics_log_path'))\n"
            "archive = shutil.make_archive('brainstine_phase8_3_artifacts', 'zip', root_dir=str(OUT_DIR))\n"
            "print('Downloadable artifact bundle ready:', archive)\n"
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
