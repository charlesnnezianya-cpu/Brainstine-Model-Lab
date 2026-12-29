"""Generate and policy-validate the clean-runtime Phase 8.2 Colab training notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List

FORBIDDEN_SUBSTRINGS = (
    "openai", "anthropic", "groq", "gemini", "huggingface", "from_pretrained", "torch.randint", "transformers",
)


def _md(lines: List[str]) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}


def _code(lines: List[str]) -> Dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in lines]}


def build_notebook() -> Dict[str, Any]:
    cells: List[Dict[str, Any]] = [
        _md([
            "# LIGHTNING — Phase 8.2 Scaling & Recovery Training (V1 & V2 100M)",
            "",
            "Formerly Brainstine Model Lab. Preserves all architecture IDs and checkpoints.",
            "",
            "- **V1 (`BrainstineLM`)**: 5,853,184 params, 101 tensors, Tokenizer V3 (4,096), ctx 256",
            "- **V2 (`BrainstineLMv2`)**: 99,306,240 params (~100M), GQA-4 + RoPE + RMSNorm + SwiGLU, Tokenizer V2 (16,384), ctx 2,048",
            "",
            "Zero external or commercial model APIs. Explicit `fresh` vs `resume` mode guards.",
        ]),
        _code([
            "# 1. Configuration",
            'REPO_URL = "https://github.com/YOUR_ORG/brainstine-model-lab.git"',
            'REPO_DIR = "/content/brainstine-model-lab"',
            'MODEL_FAMILY = "v2"  # "v1" or "v2"',
            'RUN_MODE = "fresh"   # "fresh" or "resume" (HARD STOP if missing/incompatible)',
            'RESUME_CHECKPOINT = ""',
            "USE_GOOGLE_DRIVE = True",
            'DRIVE_OUT_DIR = "/content/drive/MyDrive/brainstine_phase8_2"',
            'LOCAL_OUT_DIR = "checkpoints/phase8_2_colab"',
            "MAX_STEPS = 5000",
            "WARMUP_STEPS = 200",
            "BATCH_SIZE = 0",
            "GRAD_ACCUM_STEPS = 0",
            "SEQ_LEN = 0",
            "LEARNING_RATE = 3e-4",
            "MIN_LEARNING_RATE = 3e-5",
            "EVAL_INTERVAL = 250",
            "CHECKPOINT_INTERVAL = 500",
            "KEEP_LAST_CHECKPOINTS = 3",
            "SEED = 42",
        ]),
        _code([
            "# 2. Dependencies & repo check",
            "import os, subprocess, sys",
            "from pathlib import Path",
            "if not Path('brainstine').is_dir():",
            "    if Path(REPO_DIR).is_dir():",
            "        os.chdir(REPO_DIR)",
            "    else:",
            "        raise RuntimeError(f'Repo not found at {REPO_DIR}. Clone REPO_URL first.')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch', 'numpy', 'pillow', 'pytest'], check=True)",
        ]),
        _code([
            "# 3. Python/PyTorch/GPU/VRAM + Google Drive mount",
            "import platform, shutil, torch",
            "print('Python:', platform.python_version(), '| PyTorch:', torch.__version__)",
            "CUDA_OK = torch.cuda.is_available()",
            "VRAM_GIB = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if CUDA_OK else 0.0",
            "print(f'CUDA={CUDA_OK} | VRAM={VRAM_GIB:.2f} GiB | Disk free={shutil.disk_usage(\".\").free / (1024 ** 3):.2f} GiB')",
            "OUTPUT_DIR = LOCAL_OUT_DIR",
            "if USE_GOOGLE_DRIVE:",
            "    try:",
            "        from google.colab import drive",
            "        drive.mount('/content/drive')",
            "        Path(DRIVE_OUT_DIR).mkdir(parents=True, exist_ok=True)",
            "        OUTPUT_DIR = DRIVE_OUT_DIR",
            "    except Exception as exc:",
            "        print('Drive unavailable, using local dir:', LOCAL_OUT_DIR, exc)",
        ]),
        _code([
            "# 4. Safe hardware-aware batch/context config",
            "if MODEL_FAMILY == 'v1':",
            "    eff_seq, eff_bs, eff_ga = SEQ_LEN or 256, BATCH_SIZE or (32 if CUDA_OK and VRAM_GIB >= 12 else 4), GRAD_ACCUM_STEPS or (2 if CUDA_OK else 1)",
            "elif CUDA_OK and VRAM_GIB >= 22:",
            "    eff_seq, eff_bs, eff_ga = SEQ_LEN or 2048, BATCH_SIZE or 4, GRAD_ACCUM_STEPS or 8",
            "elif CUDA_OK and VRAM_GIB >= 14:",
            "    eff_seq, eff_bs, eff_ga = SEQ_LEN or 1024, BATCH_SIZE or 2, GRAD_ACCUM_STEPS or 8",
            "else:",
            "    eff_seq, eff_bs, eff_ga = SEQ_LEN or 128, BATCH_SIZE or 1, GRAD_ACCUM_STEPS or 4",
            "print(f'Resolved -> family={MODEL_FAMILY} mode={RUN_MODE} seq={eff_seq} bs={eff_bs} accum={eff_ga}')",
        ]),
        _code([
            "# 5. Verify Tokenizers & rebuild missing binary shards from approved JSONLs",
            "from pathlib import Path",
            "from brainstine.tokenizer import BrainstineTokenizer",
            "from brainstine.tokenizer_v4 import BrainstineTokenizerV4",
            "from brainstine.phase8_2_tokenizer import train_and_save_tokenizer_v2_16k, verify_tokenizer_v2_roundtrip",
            "from brainstine.phase8_2_corpus import collect_and_deduplicate_local_corpus, materialize_binary_shards",
            "repo_root = Path.cwd()",
            "tok_v3 = BrainstineTokenizer.load(repo_root / 'data/corpus_phase10/tokenizer_v3.json')",
            "corpus = collect_and_deduplicate_local_corpus(repo_root)",
            "assert not corpus['contamination']['leakage_detected']",
            "tok_v2_p = repo_root / 'data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json'",
            "tok_v2 = BrainstineTokenizerV4.load(tok_v2_p) if tok_v2_p.is_file() else train_and_save_tokenizer_v2_16k([d['text'][:3500] for d in corpus['docs_by_split']['train'][:750]], tok_v2_p.parent)[0]",
            "assert verify_tokenizer_v2_roundtrip(tok_v2)['all_passed']",
            "active_tok, tok_label = (tok_v3, 'v3_4k') if MODEL_FAMILY == 'v1' else (tok_v2, 'v2_16k')",
            "shard_dir = repo_root / f'data/phase8_2/shards_{tok_label}'",
            "if not (shard_dir / 'train/manifest.json').is_file():",
            "    materialize_binary_shards(corpus['docs_by_split'], active_tok, shard_dir, tokenizer_label=tok_label)",
            "print('Shards ready at', shard_dir)",
        ]),
        _code([
            "# 6. Strict fresh/resume check + 2-step smoke test + configurable sustained training",
            "import json",
            "from brainstine.phase8_2_model import get_v1_authoritative_config, get_v2_100m_config, load_full_checkpoint",
            "from brainstine.phase8_2_trainer import Phase82TrainConfig, run_training",
            "model_cfg = get_v1_authoritative_config() if MODEL_FAMILY == 'v1' else get_v2_100m_config(gradient_checkpointing=True)",
            "if RUN_MODE == 'resume':",
            "    assert RESUME_CHECKPOINT and Path(RESUME_CHECKPOINT).is_file(), 'HARD STOP: resume checkpoint missing'",
            "    load_full_checkpoint(RESUME_CHECKPOINT, expected_family=MODEL_FAMILY, expected_config=model_cfg, expected_tokenizer_sha256=active_tok.vocab_sha256, require_optimizer_state=True)",
            "else:",
            "    assert not RESUME_CHECKPOINT, 'HARD STOP: fresh mode must not supply RESUME_CHECKPOINT'",
            "smoke = run_training(Phase82TrainConfig(model_family=MODEL_FAMILY, run_mode='fresh', output_dir='checkpoints/phase8_2_smoke', checkpoint_prefix='smoke', train_manifest=str(shard_dir/'train/manifest.json'), val_manifest=str(shard_dir/'val/manifest.json'), tokenizer_version=tok_label, tokenizer_sha256=active_tok.vocab_sha256, seq_len=min(eff_seq, 64), batch_size=1, max_steps=2, warmup_steps=1, eval_interval=2, eval_batches=1, checkpoint_interval=2, log_interval=1, seed=SEED), model_cfg)",
            "assert smoke['updated_floating_tensors'] > 0 and smoke['all_weights_finite']",
            "if not CUDA_OK and MODEL_FAMILY == 'v2':",
            "    print('CPU-only runtime detected: switch Colab to T4/L4/A100 GPU for sustained V2-100M training.')",
            "else:",
            "    res = run_training(Phase82TrainConfig(model_family=MODEL_FAMILY, run_mode=RUN_MODE, resume_checkpoint=(RESUME_CHECKPOINT if RUN_MODE=='resume' else None), output_dir=OUTPUT_DIR, checkpoint_prefix=f'brainstine_p8_2_{MODEL_FAMILY}', train_manifest=str(shard_dir/'train/manifest.json'), val_manifest=str(shard_dir/'val/manifest.json'), test_manifest=str(shard_dir/'test/manifest.json'), tokenizer_version=tok_label, tokenizer_sha256=active_tok.vocab_sha256, seq_len=eff_seq, batch_size=eff_bs, grad_accum_steps=eff_ga, max_steps=MAX_STEPS, warmup_steps=WARMUP_STEPS, learning_rate=LEARNING_RATE, min_learning_rate=MIN_LEARNING_RATE, eval_interval=EVAL_INTERVAL, checkpoint_interval=CHECKPOINT_INTERVAL, keep_last_checkpoints=KEEP_LAST_CHECKPOINTS, seed=SEED), model_cfg)",
            "    (Path(OUTPUT_DIR) / f'training_summary_{MODEL_FAMILY}.json').write_text(json.dumps(res, indent=2) + '\\n')",
            "    print('Done! step=', res['end_step'], 'val=', res['final_val'], 'test=', res['held_out_test'])",
        ]),
    ]
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}}, "cells": cells}


def main() -> None:
    out = Path("notebooks/brainstine_phase_8_2_scaling_training.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            for b in FORBIDDEN_SUBSTRINGS:
                assert b not in src.lower(), f"Forbidden token {b!r} in cell {i}"
            ast.parse(src, filename=f"cell_{i}.py")
    out.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Generated and validated {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
