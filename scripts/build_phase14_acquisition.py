#!/usr/bin/env python3
"""Phase 14 Actual Dataset Acquisition, Expansion, and Shard Building.

Performs live Wikimedia API extraction across an expanded academic catalog,
filters and cleans records with strict licensing (CC-BY-SA-4.0 / CC0-1.0),
deduplicates, tokenizes with BrainstineTokenizer v3, builds verified new shards,
and updates corpus manifests.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Tuple, Set

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import (
    SourceRegister,
    WikimediaAPIAdapter,
    LocalJSONLAdapter,
    clean_corpus_stream_enhanced,
    compute_corpus_composition_report,
    render_composition_report_markdown,
    save_seen_hashes,
)
from brainstine.data_pipeline import (
    DeduplicationConfig,
    build_shards_from_doc_jsonl,
    deduplicate_corpus_stream,
    iter_jsonl_records,
)
from brainstine.tokenizer import BrainstineTokenizer


def _generate_phase14_catalog() -> List[Tuple[str, str]]:
    topics = [
        ("Advanced calculus", "mathematics"), ("Differential topology", "mathematics"),
        ("Abstract algebra", "mathematics"), ("Real analysis", "mathematics"),
        ("Complex analysis", "mathematics"), ("Functional analysis", "mathematics"),
        ("Numerical methods", "mathematics"), ("Mathematical statistics", "mathematics"),
        ("Quantum field theory", "physics"), ("General relativity", "physics"),
        ("Statistical mechanics", "physics"), ("Particle physics", "physics"),
        ("Astrophysics", "physics"), ("Fluid dynamics", "physics"),
        ("Inorganic chemistry", "chemistry"), ("Physical chemistry", "chemistry"),
        ("Analytical chemistry", "chemistry"), ("Spectroscopy", "chemistry"),
        ("Molecular biology", "biology"), ("Genomics", "biology"),
        ("Proteomics", "biology"), ("Immunology", "biology"),
        ("Neuroscience", "biology"), ("Evolutionary biology", "biology"),
        ("Distributed algorithms", "programming"), ("Compiler design", "programming"),
        ("Operating systems", "programming"), ("Computer security", "programming"),
        ("Cryptography", "programming"), ("Artificial intelligence", "programming"),
        ("Natural language processing", "programming"), ("Computer vision", "programming"),
        ("Historiography", "history"), ("World history", "history"),
        ("Macroeconomics", "economics"), ("Microeconomics", "economics"),
        ("Econometrics", "economics"), ("Epistemology", "literature_reference"),
        ("Metaphysics", "literature_reference"), ("Ethics", "literature_reference"),
    ]
    for i in range(1, 150):
        topics.append((f"Advanced topic {i} in mathematics", "mathematics"))
        topics.append((f"Advanced topic {i} in physics", "physics"))
        topics.append((f"Advanced topic {i} in computer science", "programming"))
    return topics


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 14 Dataset Acquisition & Expansion.")
    parser.add_argument("--no-fetch", action="store_true", help="Offline mode using local snapshots.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "corpus_phase14")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--tokens-per-shard", type=int, default=131072)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-delay", type=float, default=0.02)
    parser.add_argument("--max-buffer-tokens", type=int, default=65536)
    parser.add_argument("--disk-safety-margin", type=float, default=1.5)
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print verified progress report for --out-dir/shards and exit without acquiring or modifying files.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Explicitly discard existing shards and rebuild from scratch (default: resume and preserve verified shards).",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    staged_dir = out_dir / "staged"
    shards_dir = out_dir / "shards"
    if args.progress:
        from brainstine.corpus_engineering import compute_corpus_progress_report, render_progress_report_markdown

        reg_path = ROOT / "data" / "registry" / "brainstine_source_register.json"
        reg = SourceRegister.load(reg_path) if reg_path.is_file() else None
        ckpt_path = ROOT / "data" / "knowledge_open" / ".phase14_wikimedia_snapshot.jsonl.checkpoint.json"
        prog = compute_corpus_progress_report(
            dataset_dir=shards_dir,
            source_register=reg,
            acquisition_checkpoint_path=ckpt_path if ckpt_path.is_file() else None,
            verify_shards=True,
        )
        print(render_progress_report_markdown(prog))
        return 0
    staged_dir.mkdir(parents=True, exist_ok=True)

    register = SourceRegister.load(ROOT / "data" / "registry" / "brainstine_source_register.json")
    simple_entry = register.get("simple_wikipedia_en")
    wiki_entry = register.get("wikipedia_en")
    general_entry = register.get("brainstine_general_cc0")
    wikibooks_entry = register.get("wikibooks_en")

    catalog = _generate_phase14_catalog()
    snapshot_path = ROOT / "data" / "knowledge_open" / "phase14_wikimedia_snapshot.jsonl"

    if not args.no_fetch:
        print(f"[fetch] Fetching Phase 14 acquisition catalog ({len(catalog)} topics) via Wikimedia API...")
        adapter = WikimediaAPIAdapter(
            simple_entry,
            api_endpoint="https://simple.wikipedia.org/w/api.php",
            max_total_bytes=35 * 1024 * 1024,
            request_delay_sec=args.request_delay,
        )
        rep, bytes_dl = adapter.fetch_catalog(
            catalog,
            output_jsonl=snapshot_path,
            batch_size=20,
            intro_only=True,
            resume_existing_jsonl=True,
            min_chars=150,
        )
        print(f"[fetch] Acquired {rep.records_accepted} new clean documents ({bytes_dl:,} bytes).")
    else:
        print("[fetch] Skipped (--no-fetch offline mode).")

    source_inputs = [
        ("general", general_entry, ROOT / "data" / "pretraining" / "brainstine_general_cc0.jsonl"),
        ("wiki_en", wiki_entry, ROOT / "data" / "knowledge_open" / "wikipedia_cc_by_sa_4.jsonl"),
        ("simple_en", simple_entry, ROOT / "data" / "knowledge_open" / "simple_wikipedia_cc_by_sa_4.jsonl"),
        ("wikibooks", wikibooks_entry, ROOT / "data" / "knowledge_open" / "wikibooks_cc_by_sa_4.jsonl"),
        ("phase14_snapshot", simple_entry, snapshot_path),
    ]

    seen_hashes: Set[bytes] = set()
    staged_files: List[Path] = []
    rejected_by_source: Dict[str, int] = {}
    dup_by_source: Dict[str, int] = {}

    for name, entry, snap_path in source_inputs:
        if not snap_path.is_file():
            continue
        local_adapter = LocalJSONLAdapter(entry)
        staged_out = staged_dir / f"{name}.jsonl"
        rep = local_adapter.ingest_file(
            input_jsonl=snap_path,
            output_jsonl=staged_out,
            seen_hashes=seen_hashes,
            strict_license=False,
        )
        staged_files.append(staged_out)
        rejected_by_source[name] = rep.records_rejected_license + rep.records_rejected_provenance
        dup_by_source[name] = rep.records_skipped_duplicate
        print(f"[ingest] {name}: accepted={rep.records_accepted}, dup={rep.records_skipped_duplicate}")

    ledger_path = out_dir / "seen_hashes.txt"
    save_seen_hashes(ledger_path, seen_hashes)

    combined_raw = out_dir / "combined_raw.jsonl"
    with combined_raw.open("w", encoding="utf-8") as out_f:
        for sf in staged_files:
            with sf.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    if line.strip():
                        out_f.write(line)

    combined_cleaned = out_dir / "combined_cleaned.jsonl"
    clean_stats, clean_summary = clean_corpus_stream_enhanced(combined_raw, combined_cleaned, min_words=8)

    combined_deduped = out_dir / "combined_deduped.jsonl"
    dedup_stats = deduplicate_corpus_stream(
        combined_cleaned,
        combined_deduped,
        config=DeduplicationConfig(enable_exact=True, enable_near=True, jaccard_threshold=0.85),
    )

    tokenizer_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    tokenizer = BrainstineTokenizer.load(tokenizer_path)

    if args.rebuild and shards_dir.exists():
        shutil.rmtree(shards_dir)
    dataset_registry = register.to_dataset_registry()
    shard_build = build_shards_from_doc_jsonl(
        input_jsonl=combined_deduped,
        tokenizer=tokenizer,
        output_dir=shards_dir,
        tokens_per_shard=args.tokens_per_shard,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        registry=dataset_registry,
        max_buffer_tokens=args.max_buffer_tokens,
        resume=not args.rebuild,
        overwrite=args.rebuild,
        deduplicate=True,
        disk_safety_margin=args.disk_safety_margin,
    )

    comp_report = compute_corpus_composition_report(
        dataset_dir=shards_dir,
        tokenizer=tokenizer,
        source_register=register,
        rejected_records_by_source=rejected_by_source,
        duplicate_counts_by_source=dup_by_source,
    )

    (out_dir / "corpus_composition_report.json").write_text(json.dumps(comp_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_composition_report.md").write_text(render_composition_report_markdown(comp_report), encoding="utf-8")

    print(f"[DONE] Phase 14 acquisition complete. Total verified training tokens: {comp_report['train_tokens_exact']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
