#!/usr/bin/env python3
"""Build CPU-only Google Colab notebook for LIGHTNING Corpus Expansion (120M V3-15K / 100M V2-30K + beyond)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_PATH = Path("notebooks/lightning_corpus_expansion.ipynb")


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
            "# LIGHTNING — Corpus Expansion & Verified Shard Pipeline (CPU Runtime)\n"
            "\n"
            "Run this notebook on a **CPU-only Colab runtime** to avoid wasting GPU quota during corpus acquisition, deduplication, tokenization, and shard verification.\n"
            "\n"
            "- **Official Immediate Targets (minimums):** **V3-15K `>= 120,000,000`** unique approved train tokens | **V2-30K `>= 100,000,000`** unique approved train tokens.\n"
            "- **Long-Term Scale Goals (separate):** `1B` / `50B+` tokens.\n"
            "- **Zero external LLM APIs**, strict open-license checks, exact & near-duplicate protection, isolated `train`/`val`/`test` splits, and single-EOS boundary verification.\n"
            "- **All expensive operations default to `False`** until explicitly authorized.\n"
        ),
        _code(
            "# 1. Explicit Safety Gates (keep False until you authorize acquisition)\n"
            "EXPAND_CORPUS_NOW = False\n"
            "ALLOW_REDUCED_CORPUS = False\n"
            "AUTO_BOOTSTRAP_INCOMPLETE_CORPUS = False\n"
            "RUN_LONG_TRAINING = False\n"
            "\n"
            "TARGET_V3_15K = 120_000_000\n"
            "TARGET_V2_30K = 100_000_000\n"
            "EXTRA_BUDGET_TOKENS = 0  # Set > 0 to acquire beyond minimums\n"
            "DRIVE_ROOT = '/content/drive/MyDrive/LIGHTNING'\n"
            "LEGACY_DRIVE_ROOT = '/content/drive/MyDrive/BrainstineLM'\n"
            "print('Safety gates initialized | V3-15K target:', TARGET_V3_15K, '| V2-30K target:', TARGET_V2_30K)\n"
        ),
        _code(
            "# 2. Environment Check & Google Drive Mount\n"
            "import os, shutil, sys\n"
            "from pathlib import Path\n"
            "print('Python:', sys.version.split()[0])\n"
            "free_gb = shutil.disk_usage('.').free / (1024 ** 3)\n"
            "print(f'Local disk free: {free_gb:.2f} GiB')\n"
            "if Path('/content').exists():\n"
            "    try:\n"
            "        from google.colab import drive\n"
            "        drive.mount('/content/drive')\n"
            "        Path(DRIVE_ROOT).mkdir(parents=True, exist_ok=True)\n"
            "        print('Drive mounted at', DRIVE_ROOT)\n"
            "        if Path(LEGACY_DRIVE_ROOT).exists():\n"
            "            print('Legacy Drive detected (read-only recovery candidate):', LEGACY_DRIVE_ROOT)\n"
            "    except Exception as exc:\n"
            "        print('Drive mount skipped:', exc)\n"
        ),
        _code(
            "# 3. Authoritative Tokenizer & Existing Shard Verification (Read-Only)\n"
            "import hashlib, json\n"
            "from pathlib import Path\n"
            "from scripts.acquire_1b_corpus import TARGET_V3_15K_TOKENS, TARGET_V2_30K_TOKENS\n"
            "assert TARGET_V3_15K_TOKENS == TARGET_V3_15K, f'Config drift: {TARGET_V3_15K_TOKENS}'\n"
            "assert TARGET_V2_30K_TOKENS == TARGET_V2_30K, f'Config drift: {TARGET_V2_30K_TOKENS}'\n"
            "\n"
            "for label, cfg_path in [\n"
            "    ('v3_4k', 'configs/tokenizer_v3_4k.json'),\n"
            "    ('v2_16k', 'configs/tokenizer_v2_16k.json'),\n"
            "    ('v3_15k', 'configs/tokenizer_v3_15k.json'),\n"
            "    ('v2_30k', 'configs/tokenizer_v2_30k.json'),\n"
            "]:\n"
            "    c = json.loads(Path(cfg_path).read_text(encoding='utf-8'))\n"
            "    tp = Path(c.get('tokenizer_path') or c.get('output_path'))\n"
            "    ok = tp.is_file()\n"
            "    fsha = hashlib.sha256(tp.read_bytes()).hexdigest()[:12] if ok else 'MISSING'\n"
            "    print(f'{label:8s} | vocab={c[\"vocab_size\"]:>6,d} | file_ok={ok} | sha12={fsha}')\n"
        ),
        _code(
            "# 4. Authorized Resumable Corpus Expansion (Official Wikimedia CC-BY-SA-4.0 XML Dumps)\n"
            "import subprocess, sys\n"
            "from pathlib import Path\n"
            "if not EXPAND_CORPUS_NOW:\n"
            "    print('SKIPPED: Set EXPAND_CORPUS_NOW = True to download official Wikimedia dumps and expand toward 120M/100M.')\n"
            "else:\n"
            "    out_dir = Path(DRIVE_ROOT) / 'corpus_1b_v1' if Path(DRIVE_ROOT).exists() else Path('data/corpus_1b_v1')\n"
            "    dump_dir = out_dir / 'raw_dumps'\n"
            "    dump_dir.mkdir(parents=True, exist_ok=True)\n"
            "    dumps = [\n"
            "        ('enwiki-latest-pages-articles1.xml-p1p41242.bz2', 'https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles1.xml-p1p41242.bz2'),\n"
            "        ('enwiki-latest-pages-articles2.xml-p41243p151573.bz2', 'https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles2.xml-p41243p151573.bz2'),\n"
            "    ]\n"
            "    for name, url in dumps:\n"
            "        dest = dump_dir / name\n"
            "        if not dest.is_file():\n"
            "            subprocess.check_call(['curl', '-L', '--fail', '--retry', '3', '-C', '-', '-o', str(dest), url])\n"
            "        cmd = [\n"
            "            sys.executable, 'scripts/expand_corpus_from_wikimedia_dump.py',\n"
            "            '--dump-path', str(dest),\n"
            "            '--out-dir', str(out_dir),\n"
            "            '--target-v3-15k', str(TARGET_V3_15K + EXTRA_BUDGET_TOKENS),\n"
            "            '--target-v2-30k', str(TARGET_V2_30K + EXTRA_BUDGET_TOKENS),\n"
            "            '--margin-tokens', '10000000',\n"
            "            '--checkpoint-every', '1000',\n"
            "        ]\n"
            "        print('Running:', ' '.join(cmd))\n"
            "        subprocess.check_call(cmd)\n"
        ),
        _code(
            "# 5. Cross-Corpus Dedup, Low-Memory Streaming Binary Shards & Independent Integrity Audit\n"
            "import json, subprocess, sys\n"
            "from pathlib import Path\n"
            "if AUTO_BOOTSTRAP_INCOMPLETE_CORPUS or EXPAND_CORPUS_NOW:\n"
            "    dedup_cmd = [sys.executable, 'scripts/bootstrap_local_runtime.py', '--skip-checkpoints', '--skip-kb', '--skip-shards', '--force-rebuild-dedup']\n"
            "    if ALLOW_REDUCED_CORPUS:\n"
            "        dedup_cmd.append('--allow-smaller-corpus')\n"
            "    subprocess.check_call(dedup_cmd)\n"
            "    for lbl in ('v3_15k', 'v2_30k'):\n"
            "        subprocess.check_call([sys.executable, 'scripts/build_shards_streaming.py', '--shard-set', lbl, '--reset'])\n"
            "subprocess.check_call([sys.executable, 'training/dataset_integrity_audit.py', '--out', 'docs/FINAL_DATASET_INTEGRITY_AUDIT.json'])\n"
            "audit = json.loads(Path('docs/FINAL_DATASET_INTEGRITY_AUDIT.json').read_text(encoding='utf-8'))\n"
            "for tid in ('v3_15k', 'v2_30k', 'v3_4k', 'v2_16k'):\n"
            "    info = audit['tokenizers_and_shards'].get(tid, {})\n"
            "    print(\n"
            "        tid, '| train=', f\"{info.get('actual_train_tokens', 0):,}\",\n"
            "        '| target=', f\"{info.get('immediate_train_target', 0):,}\",\n"
            "        '| shortfall=', f\"{info.get('shortfall_vs_immediate_target', 0):,}\",\n"
            "        '| in_range=', info.get('all_shard_token_ids_in_range'),\n"
            "        '| match=', info.get('all_shard_manifests_match'),\n"
            "    )\n"
            "print('Leakage-free:', audit['text_corpus_splits']['leakage_checks']['leakage_free'])\n"
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
