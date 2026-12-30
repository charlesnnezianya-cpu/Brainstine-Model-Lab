#!/usr/bin/env python3
"""Rebuild local runtime artifacts that are excluded by .gitignore.

Protections:
- Refuses to silently replace a larger reported corpus with a smaller one unless
  --allow-smaller-corpus is explicitly passed.
- Updates dedup_summary.json atomically whenever deduplication runs so metadata
  never drifts out of sync with train_docs.jsonl.
- Deterministically populates the SQLite FTS5 Knowledge Base and checks FTS5 sync.
- Verifies shard manifests against actual binary shard token counts and SHA-256.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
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
from brainstine.tokenizer import BrainstineTokenizer  # noqa: E402
from brainstine.tokenizer_v4 import BrainstineTokenizerV4  # noqa: E402
from scripts.populate_phase8_2_kb import populate  # noqa: E402


def _load_split_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            domains = obj.get("domains")
            if isinstance(obj.get("domain"), str) and not domains:
                domains = [obj["domain"]]
            rows.append({
                "text": str(obj.get("text") or ""),
                "domains": domains or (),
            })
    return rows


def _expected_min_train_docs(dedup_dir: Path | None = None, audit_out: Path | None = None) -> int:
    best = 0
    candidates = [
        REPO_ROOT / "data/phase8_2/dedup/dedup_summary.json",
        REPO_ROOT / "docs/FINAL_DATASET_INTEGRITY_AUDIT.json",
    ]
    if dedup_dir is not None:
        candidates.append(dedup_dir / "dedup_summary.json")
    if audit_out is not None:
        candidates.append(audit_out)
    for p in candidates:
        if not p.is_file():
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if "split_doc_counts" in obj:
                best = max(best, int(obj["split_doc_counts"].get("train", 0)))
            if "text_corpus_splits" in obj:
                best = max(best, int(obj["text_corpus_splits"].get("train", {}).get("docs", 0)))
        except Exception:
            continue
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore LIGHTNING (formerly Brainstine) local runtime artifacts safely")
    parser.add_argument("--skip-checkpoints", action="store_true")
    parser.add_argument("--allow-smaller-corpus", action="store_true", help="Explicitly permit rebuilding fewer train docs than previously recorded")
    parser.add_argument("--force-rebuild-dedup", action="store_true", help="Rebuild dedup splits from all available local sources (still refuses downgrade without --allow-smaller-corpus)")
    parser.add_argument("--force-rebuild-shards", action="store_true", help="Rematerialize binary shard sets")
    parser.add_argument("--shard-set", choices=("all", "v3_4k", "v2_16k", "v3_15k", "v2_30k"), default="all")
    parser.add_argument("--skip-shards", action="store_true", help="Skip shard checks/rebuild")
    parser.add_argument("--skip-kb", action="store_true", help="Skip SQLite Knowledge Base repopulation")
    parser.add_argument("--verify-only", action="store_true", help="Only run independent integrity audit; do not rebuild files")
    parser.add_argument("--kb-limit", type=int, default=255)
    parser.add_argument("--min-train-docs", type=int, default=0)
    parser.add_argument("--stream-jsonl", type=Path, default=None, help="Optional override path for wikimedia_1b_stream.jsonl (e.g. persistent Drive path)")
    parser.add_argument("--dedup-dir", type=Path, default=None, help="Optional override directory for dedup train/val/test JSONL splits")
    parser.add_argument("--shards-root", type=Path, default=None, help="Optional override root directory for shards_v3_15k / shards_v2_30k")
    parser.add_argument("--kb-path", type=Path, default=None, help="Optional override path for SQLite knowledge base")
    parser.add_argument("--audit-out", type=Path, default=None, help="Optional audit JSON path consulted for prior max train docs")
    args = parser.parse_args()

    dedup_dir = args.dedup_dir if args.dedup_dir is not None else (REPO_ROOT / "data/phase8_2/dedup")
    dedup_dir.mkdir(parents=True, exist_ok=True)
    kb_path = args.kb_path if args.kb_path is not None else (REPO_ROOT / "data/brainstine_knowledge.db")

    if args.verify_only:
        from training.dataset_integrity_audit import run_dataset_integrity_audit
        shards_root = args.shards_root
        res = run_dataset_integrity_audit(
            write_mm_manifest=False,
            dedup_dir=dedup_dir,
            shards_v3_15k=(shards_root / "shards_v3_15k") if shards_root else None,
            shards_v2_30k=(shards_root / "shards_v2_30k") if shards_root else None,
            kb_db=kb_path,
        )
        print(json.dumps(res["corpus_recovery_gate"], indent=2))
        return

    train_jsonl = dedup_dir / "train_docs.jsonl"
    prior_max_train = max(int(args.min_train_docs), _expected_min_train_docs(dedup_dir, args.audit_out))

    need_dedup = (not train_jsonl.is_file()) or args.force_rebuild_dedup
    if need_dedup:
        has_locked_held_out = (dedup_dir / "val_docs.jsonl").is_file() or (dedup_dir / "test_docs.jsonl").is_file()
        corpus = collect_and_deduplicate_local_corpus(
            REPO_ROOT,
            stream_jsonl_override=args.stream_jsonl,
            locked_split_dir=dedup_dir if has_locked_held_out else None,
        )
        new_train_count = len(corpus["docs_by_split"]["train"])
        if prior_max_train > 0 and new_train_count < prior_max_train and not args.allow_smaller_corpus:
            raise RuntimeError(
                f"CORPUS_DOWNGRADE_BLOCKED: Refusing to silently replace prior {prior_max_train:,}-doc corpus "
                f"with smaller {new_train_count:,}-doc reconstruction. Restore Wikimedia corpus "
                f"(e.g. scripts/acquire_1b_corpus.py) or pass --allow-smaller-corpus explicitly."
            )
        write_dedup_split_jsonl(corpus["docs_by_split"], dedup_dir)
        summary_path = dedup_dir / "dedup_summary.json"
        existing_summary = {}
        if summary_path.is_file():
            try:
                existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                existing_summary = {}
        existing_summary.update({
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "rebuilt_by": "scripts/bootstrap_local_runtime.py",
            "stream_jsonl_used": str(args.stream_jsonl) if args.stream_jsonl else "data/corpus_1b_v1/fetched/wikimedia_1b_stream.jsonl",
            "dedup_dir": str(dedup_dir),
            "locked_held_out_preserved": bool(has_locked_held_out),
            "prior_recorded_max_train_docs": prior_max_train,
            "allow_smaller_corpus_used": bool(args.allow_smaller_corpus),
            "split_doc_counts": {k: len(v) for k, v in corpus["docs_by_split"].items()},
            "split_char_counts": {
                k: sum(len(str(d.get("text") or "")) for d in v)
                for k, v in corpus["docs_by_split"].items()
            },
            "dedup_stats": corpus.get("dedup_stats", existing_summary.get("dedup_stats", {})),
            "contamination": corpus.get("contamination", existing_summary.get("contamination", {})),
            "source_stats": corpus.get("source_stats", existing_summary.get("source_stats", [])),
        })
        summary_tmp = summary_path.with_name(summary_path.name + f".{os.getpid()}.tmp")
        summary_tmp.write_text(json.dumps(existing_summary, indent=2) + "\n", encoding="utf-8")
        os.replace(summary_tmp, summary_path)
        print("Rebuilt dedup splits:", {k: len(v) for k, v in corpus["docs_by_split"].items()}, "->", dedup_dir, flush=True)
        del corpus
        gc.collect()
    else:
        existing_train = 0
        with train_jsonl.open("r", encoding="utf-8", errors="replace") as tf:
            for line in tf:
                if line.strip():
                    existing_train += 1
        print(f"Dedup train_docs.jsonl already present ({existing_train:,} docs) at {dedup_dir}.", flush=True)

    if not args.skip_kb:
        doc_count = chunk_count = fts_count = 0
        if kb_path.is_file():
            conn = sqlite3.connect(kb_path)
            try:
                doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                fts_count = int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
            except Exception:
                doc_count = chunk_count = fts_count = 0
            finally:
                conn.close()
        if doc_count < args.kb_limit or chunk_count != fts_count:
            populate(str(kb_path), limit=args.kb_limit)
            conn = sqlite3.connect(kb_path)
            try:
                doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                fts_count = int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
            finally:
                conn.close()
            print(f"Repopulated KB database: {doc_count} docs, {chunk_count} chunks, {fts_count} FTS rows (in_sync={chunk_count == fts_count}).")
        else:
            print(f"KB database already contains {doc_count} docs, {chunk_count} chunks, {fts_count} FTS rows (in_sync={chunk_count == fts_count}).")
    else:
        print("KB repopulation skipped (--skip-kb).")

    if not args.skip_shards:
        docs = {s: _load_split_jsonl(dedup_dir / f"{s}_docs.jsonl") for s in ("train", "val", "test")}
        tok_v3_path = REPO_ROOT / "data/corpus_phase10/tokenizer_v3.json"
        if args.shards_root is not None:
            shard_specs = [
                ("v3_4k", "v3", tok_v3_path, args.shards_root / "shards_v3_4k"),
                ("v2_16k", "v4", REPO_ROOT / "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json", args.shards_root / "shards_v2_16k"),
                ("v3_15k", "v3", REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json", args.shards_root / "shards_v3_15k"),
                ("v2_30k", "v4", REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v2_30k.json", args.shards_root / "shards_v2_30k"),
            ]
        else:
            shard_specs = [
                ("v3_4k", "v3", tok_v3_path, REPO_ROOT / "data/phase8_2/shards_v3_4k"),
                ("v2_16k", "v4", REPO_ROOT / "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json", REPO_ROOT / "data/phase8_2/shards_v2_16k"),
                ("v3_15k", "v3", REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json", REPO_ROOT / "data/phase8_3/shards_v3_15k"),
                ("v2_30k", "v4", REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v2_30k.json", REPO_ROOT / "data/phase8_3/shards_v2_30k"),
            ]
        for label, kind, tok_p, out_dir in shard_specs:
            if args.shard_set != "all" and args.shard_set != label:
                continue
            if args.force_rebuild_shards or not (out_dir / "train/shard_0000.bin").is_file():
                tok = BrainstineTokenizer.load(tok_p) if kind == "v3" else BrainstineTokenizerV4.load(tok_p)
                m = materialize_binary_shards(docs, tok, out_dir, tokenizer_label=label, shard_size_tokens=2_000_000)
                print(f"Materialized {label} train tokens:", m["splits"]["train"]["total_tokens"])
            else:
                print(f"Shards for {label} already present at {out_dir}.")

    if not args.skip_checkpoints:
        from brainstine.phase8_2_model import (
            get_v1_authoritative_config,
            get_v2_comparable_cpu_config,
        )
        from brainstine.phase8_2_tokenizer import TOKENIZER_V3_PATH
        from brainstine.phase8_2_trainer import Phase82TrainConfig, run_training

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
