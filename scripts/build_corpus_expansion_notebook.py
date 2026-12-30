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
            "# LIGHTNING — Full Corpus Expansion & Verified Binary Shard Materialization (CPU Runtime)\n"
            "\n"
            "Run this notebook on a **CPU-only Google Colab runtime** with Google Drive mounted at **`/content/drive/MyDrive/LIGHTNING`**.\n"
            "\n"
            "- **Official Final Binary-Shard Minimums (post cross-corpus dedup):** **V3-15K `>= 120,000,000`** actual training tokens | **V2-30K `>= 100,000,000`** actual training tokens.\n"
            "- **Persistent Root:** Every dump, stream, SQLite ledger, checkpoint, dedup split, staging dir, promoted shard dir, `.sha256` sidecar, manifest, and audit report resolves explicitly to `/content/drive/MyDrive/LIGHTNING`.\n"
            "- **Safe Atomic Promotion:** Shards are built inside `_staging_*`, independently verified (SHA-256, sidecars, even byte size, token bounds, zero double-EOS across/within shards, exact `EOS == docs`, exact vocab hash), and only then atomically swapped into live dirs while preserving `.prev_*` backups.\n"
            "- **Automatic Shortfall Loop:** If either dataset is still below `120M` / `100M` in actual binary shards after dedup, the loop automatically advances to the next approved CC-BY-SA-4.0 Wikimedia dump chunk until both targets pass.\n"
            "- **All expensive operations default to `False`** until explicitly authorized.\n"
        ),
        _code(
            "# 1. Explicit Safety Gates & Single Persistent Drive Root\n"
            "EXPAND_CORPUS_NOW = False\n"
            "ALLOW_LOCAL_NON_DRIVE = False  # Keep False on Colab so writes never land on ephemeral disk\n"
            "ALLOW_REDUCED_CORPUS = False\n"
            "RUN_LONG_TRAINING = False\n"
            "\n"
            "TARGET_V3_15K = 120_000_000\n"
            "TARGET_V2_30K = 100_000_000\n"
            "EXTRA_BUDGET_TOKENS = 0  # Set > 0 to acquire headroom beyond minimums\n"
            "\n"
            "DRIVE_ROOT_STR = '/content/drive/MyDrive/LIGHTNING'\n"
            "LEGACY_DRIVE_ROOT_STR = '/content/drive/MyDrive/BrainstineLM'\n"
            "print('Safety gates initialized | V3-15K min:', f'{TARGET_V3_15K:,}', '| V2-30K min:', f'{TARGET_V2_30K:,}')\n"
            "print('Persistent root:', DRIVE_ROOT_STR)\n"
        ),
        _code(
            "# 2. Environment Check, Google Drive Mount & Explicit Persistent Layout\n"
            "import os, shutil, sys\n"
            "from pathlib import Path\n"
            "\n"
            "print('Python:', sys.version.split()[0])\n"
            "if Path('/content').exists() and not ALLOW_LOCAL_NON_DRIVE:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    PERSIST_ROOT = Path(DRIVE_ROOT_STR)\n"
            "    PERSIST_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "    probe = PERSIST_ROOT / '.write_probe'\n"
            "    probe.write_text('ok', encoding='utf-8')\n"
            "    assert probe.read_text(encoding='utf-8') == 'ok', 'Drive write probe failed'\n"
            "    probe.unlink()\n"
            "    print('Drive mounted and verified writable at:', PERSIST_ROOT)\n"
            "elif ALLOW_LOCAL_NON_DRIVE:\n"
            "    PERSIST_ROOT = Path('data/lightning_local_persist').resolve()\n"
            "    PERSIST_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "    print('WARNING: ALLOW_LOCAL_NON_DRIVE=True — using local dir:', PERSIST_ROOT)\n"
            "else:\n"
            "    raise RuntimeError('Colab /content not detected and ALLOW_LOCAL_NON_DRIVE=False. Mount Google Drive at /content/drive/MyDrive/LIGHTNING before continuing.')\n"
            "\n"
            "DRIVE_CORPUS = PERSIST_ROOT / 'corpus_1b_v1'\n"
            "DRIVE_DUMPS = DRIVE_CORPUS / 'raw_dumps'\n"
            "DRIVE_STREAM = DRIVE_CORPUS / 'fetched' / 'wikimedia_1b_stream.jsonl'\n"
            "DRIVE_LEDGER = DRIVE_CORPUS / '.dedup_ledger_1b.sqlite'\n"
            "DRIVE_DEDUP = PERSIST_ROOT / 'data' / 'phase8_2' / 'dedup'\n"
            "DRIVE_SHARDS_ROOT = PERSIST_ROOT / 'data' / 'phase8_3'\n"
            "DRIVE_SHARDS_V3_15K = DRIVE_SHARDS_ROOT / 'shards_v3_15k'\n"
            "DRIVE_SHARDS_V2_30K = DRIVE_SHARDS_ROOT / 'shards_v2_30k'\n"
            "DRIVE_STAGING_V3_15K = DRIVE_SHARDS_ROOT / '_staging_shards_v3_15k'\n"
            "DRIVE_STAGING_V2_30K = DRIVE_SHARDS_ROOT / '_staging_shards_v2_30k'\n"
            "DRIVE_DOCS = PERSIST_ROOT / 'docs'\n"
            "DRIVE_AUDIT_OUT = DRIVE_DOCS / 'FINAL_DATASET_INTEGRITY_AUDIT.json'\n"
            "for p in (DRIVE_DUMPS, DRIVE_STREAM.parent, DRIVE_DEDUP, DRIVE_SHARDS_ROOT, DRIVE_DOCS):\n"
            "    p.mkdir(parents=True, exist_ok=True)\n"
            "free_gb = shutil.disk_usage(str(PERSIST_ROOT)).free / (1024 ** 3)\n"
            "print(f'Persistent storage free: {free_gb:.2f} GiB')\n"
            "if Path(LEGACY_DRIVE_ROOT_STR).exists():\n"
            "    print('Legacy Drive detected (read-only recovery candidate):', LEGACY_DRIVE_ROOT_STR)\n"
        ),
        _code(
            "# 3. Stage 0 — Read-Only Recovery Inspection & Authoritative Tokenizer Verification\n"
            "import hashlib, json\n"
            "from pathlib import Path\n"
            "from scripts.acquire_1b_corpus import TARGET_V3_15K_TOKENS, TARGET_V2_30K_TOKENS\n"
            "\n"
            "assert TARGET_V3_15K_TOKENS == TARGET_V3_15K, f'Config drift: {TARGET_V3_15K_TOKENS}'\n"
            "assert TARGET_V2_30K_TOKENS == TARGET_V2_30K, f'Config drift: {TARGET_V2_30K_TOKENS}'\n"
            "\n"
            "EXPECTED_VOCAB_SHA = {\n"
            "    'v3_15k': 'ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553',\n"
            "    'v2_30k': 'ba8c9425647e3e464ea0be1e23741444cb28963749793bc327e1b1842209ccf5',\n"
            "}\n"
            "from brainstine.tokenizer import BrainstineTokenizer\n"
            "from brainstine.tokenizer_v4 import BrainstineTokenizerV4\n"
            "for label, cfg_path, cls in [\n"
            "    ('v3_15k', 'configs/tokenizer_v3_15k.json', BrainstineTokenizer),\n"
            "    ('v2_30k', 'configs/tokenizer_v2_30k.json', BrainstineTokenizerV4),\n"
            "]:\n"
            "    c = json.loads(Path(cfg_path).read_text(encoding='utf-8'))\n"
            "    tp = Path(c.get('tokenizer_path') or c.get('output_path'))\n"
            "    tok = cls.load(tp)\n"
            "    assert tok.vocab_sha256 == EXPECTED_VOCAB_SHA[label], f'VOCAB_HASH_MISMATCH for {label}: {tok.vocab_sha256}'\n"
            "    print(f'TOKENIZER OK | {label:8s} | vocab={tok.vocab_size:>6,d} | vocab_sha256={tok.vocab_sha256}')\n"
            "\n"
            "print('--- Stage 0 Persistent Storage Inventory (actual files on disk) ---')\n"
            "print('Stream JSONL:', DRIVE_STREAM, '| exists=', DRIVE_STREAM.is_file(), '| bytes=', DRIVE_STREAM.stat().st_size if DRIVE_STREAM.is_file() else 0)\n"
            "print('SQLite ledger:', DRIVE_LEDGER, '| exists=', DRIVE_LEDGER.is_file(), '| bytes=', DRIVE_LEDGER.stat().st_size if DRIVE_LEDGER.is_file() else 0)\n"
            "for sp in ('train', 'val', 'test'):\n"
            "    p = DRIVE_DEDUP / f'{sp}_docs.jsonl'\n"
            "    print(f'Dedup {sp:5s}:', p.is_file(), '| bytes=', p.stat().st_size if p.is_file() else 0)\n"
            "for name, sdir in [('v3_15k', DRIVE_SHARDS_V3_15K), ('v2_30k', DRIVE_SHARDS_V2_30K)]:\n"
            "    tr = sdir / 'train'\n"
            "    bins = sorted(tr.glob('*.bin')) if tr.is_dir() else []\n"
            "    scs = sorted(tr.glob('*.bin.sha256')) if tr.is_dir() else []\n"
            "    bin_names = {b.name for b in bins}\n"
            "    orphaned = [s.name for s in scs if s.name[:-len('.sha256')] not in bin_names]\n"
            "    print(f'Live {name}: bins={len(bins)} | sidecars={len(scs)} | orphaned_sidecars={len(orphaned)}')\n"
            "    if orphaned:\n"
            "        print('  WARNING: orphaned sidecars detected (manifest totals are NOT trusted until rebuilt in staging & verified):', orphaned[:5])\n"
        ),
        _code(
            "# 4. Authorized Resumable Expansion Loop with Automatic Shortfall Continuation\n"
            "import json, subprocess, sys\n"
            "from pathlib import Path\n"
            "\n"
            "APPROVED_DUMPS = [\n"
            "    ('en.wikipedia.org', 'enwiki-latest-pages-articles1.xml-p1p41242.bz2', 'https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles1.xml-p1p41242.bz2'),\n"
            "    ('en.wikipedia.org', 'enwiki-latest-pages-articles2.xml-p41243p151573.bz2', 'https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles2.xml-p41243p151573.bz2'),\n"
            "    ('en.wikipedia.org', 'enwiki-latest-pages-articles3.xml-p151574p311329.bz2', 'https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles3.xml-p151574p311329.bz2'),\n"
            "    ('en.wikipedia.org', 'enwiki-latest-pages-articles4.xml-p311330p558391.bz2', 'https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles4.xml-p311330p558391.bz2'),\n"
            "    ('simple.wikipedia.org', 'simplewiki-latest-pages-articles.xml.bz2', 'https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2'),\n"
            "]\n"
            "\n"
            "def _run_dedup_build_and_audit():\n"
            "    dedup_cmd = [\n"
            "        sys.executable, 'scripts/bootstrap_local_runtime.py',\n"
            "        '--stream-jsonl', str(DRIVE_STREAM),\n"
            "        '--dedup-dir', str(DRIVE_DEDUP),\n"
            "        '--audit-out', str(DRIVE_AUDIT_OUT),\n"
            "        '--skip-checkpoints', '--skip-kb', '--skip-shards', '--force-rebuild-dedup',\n"
            "    ]\n"
            "    if ALLOW_REDUCED_CORPUS:\n"
            "        dedup_cmd.append('--allow-smaller-corpus')\n"
            "    subprocess.check_call(dedup_cmd)\n"
            "    for lbl, live_dir, stg_dir in [\n"
            "        ('v3_15k', DRIVE_SHARDS_V3_15K, DRIVE_STAGING_V3_15K),\n"
            "        ('v2_30k', DRIVE_SHARDS_V2_30K, DRIVE_STAGING_V2_30K),\n"
            "    ]:\n"
            "        subprocess.check_call([\n"
            "            sys.executable, 'scripts/build_shards_streaming.py',\n"
            "            '--shard-set', lbl,\n"
            "            '--dedup-dir', str(DRIVE_DEDUP),\n"
            "            '--out-dir', str(live_dir),\n"
            "            '--staging-dir', str(stg_dir),\n"
            "            '--promote', '--reset',\n"
            "        ])\n"
            "    subprocess.check_call([\n"
            "        sys.executable, 'training/dataset_integrity_audit.py',\n"
            "        '--dedup-dir', str(DRIVE_DEDUP),\n"
            "        '--shards-v3-15k', str(DRIVE_SHARDS_V3_15K),\n"
            "        '--shards-v2-30k', str(DRIVE_SHARDS_V2_30K),\n"
            "        '--out', str(DRIVE_AUDIT_OUT),\n"
            "    ])\n"
            "    return json.loads(DRIVE_AUDIT_OUT.read_text(encoding='utf-8'))\n"
            "\n"
            "if not EXPAND_CORPUS_NOW:\n"
            "    print('SKIPPED: Set EXPAND_CORPUS_NOW = True to run authorized expansion + atomic shard promotion on persistent Drive.')\n"
            "else:\n"
            "    # Seed locked val/test splits on Drive from repo baseline on first run if absent\n"
            "    import shutil as _sh\n"
            "    for sp in ('val', 'test'):\n"
            "        src_sp = Path('data/phase8_2/dedup') / f'{sp}_docs.jsonl'\n"
            "        dst_sp = DRIVE_DEDUP / f'{sp}_docs.jsonl'\n"
            "        if src_sp.is_file() and not dst_sp.is_file():\n"
            "            _sh.copy2(src_sp, dst_sp)\n"
            "            print('Seeded locked held-out split to Drive:', dst_sp)\n"
            "\n"
            "    margin = 12_000_000  # Cushion so post-dedup binary shards clear 120M/100M without extra pass\n"
            "    for host, name, url in APPROVED_DUMPS:\n"
            "        dest = DRIVE_DUMPS / name\n"
            "        if not dest.is_file():\n"
            "            subprocess.check_call(['curl', '-L', '--fail', '--retry', '3', '-C', '-', '-o', str(dest), url])\n"
            "        exp_cmd = [\n"
            "            sys.executable, 'scripts/expand_corpus_from_wikimedia_dump.py',\n"
            "            '--dump-path', str(dest),\n"
            "            '--host', host,\n"
            "            '--out-dir', str(DRIVE_CORPUS),\n"
            "            '--dedup-dir', str(DRIVE_DEDUP),\n"
            "            '--target-v3-15k', str(TARGET_V3_15K + EXTRA_BUDGET_TOKENS),\n"
            "            '--target-v2-30k', str(TARGET_V2_30K + EXTRA_BUDGET_TOKENS),\n"
            "            '--margin-tokens', str(margin),\n"
            "            '--checkpoint-every', '1000',\n"
            "        ]\n"
            "        print('Running:', ' '.join(exp_cmd))\n"
            "        subprocess.check_call(exp_cmd)\n"
            "        audit = _run_dedup_build_and_audit()\n"
            "        gate = audit['corpus_recovery_gate']\n"
            "        print(\n"
            "            'POST-SHARD GATE | V3-15K=', f\"{gate['v3_15k_verified_train_tokens']:,}\",\n"
            "            '| V2-30K=', f\"{gate['v2_30k_verified_train_tokens']:,}\",\n"
            "            '| recovery_complete=', gate['recovery_complete'],\n"
            "        )\n"
            "        if gate['recovery_complete']:\n"
            "            print('SUCCESS: Both actual binary shard targets passed all integrity gates!')\n"
            "            break\n"
            "        margin += 15_000_000\n"
            "        print('SHORTFALL REMAINING — continuing automatically with next approved dump chunk...')\n"
            "    else:\n"
            "        print('STOPPED: Exhausted configured APPROVED_DUMPS list; inspect DRIVE_AUDIT_OUT for exact remaining shortfall.')\n"
        ),
        _code(
            "# 5. Independent Final Gate & Persistence / Restart Verification (Read-Only)\n"
            "import json, subprocess, sys\n"
            "for lbl, live_dir, min_tok in [\n"
            "    ('v3_15k', DRIVE_SHARDS_V3_15K, TARGET_V3_15K),\n"
            "    ('v2_30k', DRIVE_SHARDS_V2_30K, TARGET_V2_30K),\n"
            "]:\n"
            "    res = subprocess.run([\n"
            "        sys.executable, 'scripts/build_shards_streaming.py',\n"
            "        '--shard-set', lbl, '--out-dir', str(live_dir),\n"
            "        '--verify-existing', '--min-train-tokens', str(min_tok),\n"
            "    ], capture_output=True, text=True)\n"
            "    print(f'=== VERIFY {lbl} (rc={res.returncode}) ===')\n"
            "    print(res.stdout or res.stderr)\n"
            "\n"
            "subprocess.check_call([\n"
            "    sys.executable, 'training/dataset_integrity_audit.py',\n"
            "    '--dedup-dir', str(DRIVE_DEDUP),\n"
            "    '--shards-v3-15k', str(DRIVE_SHARDS_V3_15K),\n"
            "    '--shards-v2-30k', str(DRIVE_SHARDS_V2_30K),\n"
            "    '--out', str(DRIVE_AUDIT_OUT),\n"
            "])\n"
            "audit = json.loads(DRIVE_AUDIT_OUT.read_text(encoding='utf-8'))\n"
            "print(json.dumps(audit['corpus_recovery_gate'], indent=2))\n"
            "print('Persisted audit JSON:', DRIVE_AUDIT_OUT)\n"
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
