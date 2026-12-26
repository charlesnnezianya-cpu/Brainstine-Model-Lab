#!/usr/bin/env python3
"""Rebuild local runtime artifacts that are excluded by .gitignore (dedup JSONL, KB DB, uint16 shards, Phase 8.2 CPU starter checkpoints)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.phase8_2_corpus import (  # noqa: E402
    collect_and_deduplicate_local_corpus,
    materialize_binary_shards,
    write_dedup_split_jsonl,
)
from brainstine.phase8_2_model import (  # noqa: E402
    get_v1_authoritative_config,
    get_v2_comparable_cpu_config,
)
from brainstine.phase8_2_tokenizer import TOKENIZER_V3_PATH  # noqa: E402
from brainstine.phase8_2_trainer import Phase82TrainConfig, run_training  # noqa: E402
from brainstine.tokenizer import BrainstineTokenizer  # noqa: E402
from brainstine.tokenizer_v4 import BrainstineTokenizerV4  # noqa: E402
from scripts.populate_phase8_2_kb import populate  # noqa: E402


def _load_split_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj.get("domain"), str) and "domains" not in obj:
            obj["domains"] = [obj["domain"]]
        rows.append(obj)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore Brainstine local runtime artifacts")
    parser.add_argument("--skip-checkpoints", action="store_true")
    args = parser.parse_args()

    dedup_dir = REPO_ROOT / "data/phase8_2/dedup"
    if not (dedup_dir / "train_docs.jsonl").is_file():
        corpus = collect_and_deduplicate_local_corpus(REPO_ROOT)
        write_dedup_split_jsonl(corpus["docs_by_split"], dedup_dir)
        print("Rebuilt dedup splits:", {k: len(v) for k, v in corpus["docs_by_split"].items()})
    else:
        print("Dedup train_docs.jsonl already present.")

    kb_path = REPO_ROOT / "data/brainstine_knowledge.db"
    doc_count = 0
    if kb_path.is_file():
        conn = sqlite3.connect(kb_path)
        try:
            doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        except Exception:
            doc_count = 0
        finally:
            conn.close()
    if doc_count < 255:
        populate(str(kb_path), limit=255)
        print("Repopulated KB database with 255 FTS5 documents.")
    else:
        print(f"KB database already contains {doc_count} documents.")

    docs = {s: _load_split_jsonl(dedup_dir / f"{s}_docs.jsonl") for s in ("train", "val", "test")}

    shard_specs = [
        ("v3_4k", "v3", REPO_ROOT / TOKENIZER_V3_PATH, REPO_ROOT / "data/phase8_2/shards_v3_4k"),
        ("v2_16k", "v4", REPO_ROOT / "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json", REPO_ROOT / "data/phase8_2/shards_v2_16k"),
        ("v3_15k", "v3", REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json", REPO_ROOT / "data/phase8_3/shards_v3_15k"),
        ("v2_30k", "v4", REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v2_30k.json", REPO_ROOT / "data/phase8_3/shards_v2_30k"),
    ]
    for label, kind, tok_p, out_dir in shard_specs:
        if not (out_dir / "train/shard_0000.bin").is_file():
            tok = BrainstineTokenizer.load(tok_p) if kind == "v3" else BrainstineTokenizerV4.load(tok_p)
            m = materialize_binary_shards(docs, tok, out_dir, tokenizer_label=label, shard_size_tokens=2_000_000)
            print(f"Materialized {label} train tokens:", m["splits"]["train"]["total_tokens"])
        else:
            print(f"Shards for {label} already present.")

    if not args.skip_checkpoints:
        tok_v3 = BrainstineTokenizer.load(REPO_ROOT / TOKENIZER_V3_PATH)
        tr = str(REPO_ROOT / "data/phase8_2/shards_v3_4k/train/manifest.json")
        va = str(REPO_ROOT / "data/phase8_2/shards_v3_4k/val/manifest.json")
        te = str(REPO_ROOT / "data/phase8_2/shards_v3_4k/test/manifest.json")
        v1_ckpt = REPO_ROOT / "checkpoints/phase8_2_v1_fresh_test/brainstine_v1_p8_2_latest.pt"
        if not v1_ckpt.is_file():
            p1 = run_training(Phase82TrainConfig(
                model_family="v1", run_mode="fresh", output_dir=str(v1_ckpt.parent),
                checkpoint_prefix="brainstine_v1_p8_2", train_manifest=tr, val_manifest=va, test_manifest=te,
                tokenizer_version="v3", tokenizer_sha256=tok_v3.vocab_sha256,
                seq_len=128, batch_size=2, grad_accum_steps=1, max_steps=80, warmup_steps=8,
                learning_rate=5e-4, min_learning_rate=5e-5, eval_interval=40, eval_batches=4, checkpoint_interval=40, seed=42,
            ), get_v1_authoritative_config(), interrupt_at_step=40)
            run_training(Phase82TrainConfig(
                model_family="v1", run_mode="resume", resume_checkpoint=p1["latest_checkpoint"]["path"],
                output_dir=str(v1_ckpt.parent), checkpoint_prefix="brainstine_v1_p8_2",
                train_manifest=tr, val_manifest=va, test_manifest=te,
                tokenizer_version="v3", tokenizer_sha256=tok_v3.vocab_sha256,
                seq_len=128, batch_size=2, grad_accum_steps=1, max_steps=80, warmup_steps=8,
                learning_rate=5e-4, min_learning_rate=5e-5, eval_interval=40, eval_batches=4, checkpoint_interval=40, seed=42,
            ), get_v1_authoritative_config())
            print("Rebuilt V1 Step-80 checkpoint.")
        v2_ckpt = REPO_ROOT / "checkpoints/phase8_2_v2_comparable/brainstine_v2_comp_p8_2_latest.pt"
        if not v2_ckpt.is_file():
            run_training(Phase82TrainConfig(
                model_family="v2", run_mode="fresh", output_dir=str(v2_ckpt.parent),
                checkpoint_prefix="brainstine_v2_comp_p8_2", train_manifest=tr, val_manifest=va, test_manifest=te,
                tokenizer_version="v3", tokenizer_sha256=tok_v3.vocab_sha256,
                seq_len=128, batch_size=2, grad_accum_steps=1, max_steps=80, warmup_steps=8,
                learning_rate=5e-4, min_learning_rate=5e-5, eval_interval=40, eval_batches=4, checkpoint_interval=40, seed=42,
            ), get_v2_comparable_cpu_config())
            print("Rebuilt V2-Comparable Step-80 checkpoint.")


if __name__ == "__main__":
    main()
