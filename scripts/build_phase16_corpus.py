#!/usr/bin/env python3
"""Brainstine Phase 16 — Real Corpus Acquisition, Deduplication & Snapshot Builder.

Builds the separate, immutable ``data/corpus_phase16_v1`` corpus snapshot targeting
>= 1,000,000 verified, unique, approved training tokens (strict 3-way train/val/test
split; validation, test, padding, duplicates, and unapproved sources NEVER count
toward the training token total).

Reuses existing Phase 15 infrastructure directly:
  - SourceRegister (data/registry/brainstine_source_register.json)
  - WikimediaAPIAdapter (resumable, revision-pinned, CC-BY-SA-4.0)
  - LocalJSONLAdapter (read-only reuse of Phase 14 verified local snapshots)
  - SQLiteHashLedger (persistent cross-run exact deduplication)
  - clean_corpus_stream_enhanced & deduplicate_corpus_stream
  - build_shards_from_doc_jsonl (streaming uint16 binary shards + 3-way split)
  - compute_corpus_composition_report & compute_corpus_progress_report

Never mutates data/corpus_phase14 or any earlier corpus snapshot.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.corpus_engineering import (
    AUTHORITATIVE_CORPUS_TARGET_TOKENS,
    LocalJSONLAdapter,
    SourceRegister,
    WikimediaAPIAdapter,
    clean_corpus_stream_enhanced,
    compute_corpus_composition_report,
    compute_corpus_progress_report,
    render_composition_report_markdown,
    render_progress_report_markdown,
    save_seen_hashes,
)
from brainstine.data_pipeline import (
    DeduplicationConfig,
    build_shards_from_doc_jsonl,
    deduplicate_corpus_stream,
)
from brainstine.dedup_store import SQLiteHashLedger
from brainstine.tokenizer import BrainstineTokenizer


TODAY_TARGET_TRAIN_TOKENS = 1_000_000

# Curated, high-signal, educational full-article catalog for English Wikipedia (CC-BY-SA-4.0).
EN_WIKIPEDIA_CATALOG: List[Tuple[str, str]] = [
    # Mathematics & Logic
    ("Calculus", "mathematics"),
    ("Linear algebra", "mathematics"),
    ("Probability theory", "mathematics"),
    ("Statistics", "mathematics"),
    ("Number theory", "mathematics"),
    ("Discrete mathematics", "mathematics"),
    ("Differential equation", "mathematics"),
    ("Graph theory", "mathematics"),
    ("Set theory", "mathematics"),
    ("Mathematical logic", "logic_reasoning"),
    ("Abstract algebra", "mathematics"),
    ("Real analysis", "mathematics"),
    ("Complex analysis", "mathematics"),
    ("Numerical analysis", "mathematics"),
    ("Mathematical optimization", "mathematics"),
    ("Combinatorics", "mathematics"),
    ("Topology", "mathematics"),
    ("Vector space", "mathematics"),
    ("Eigenvalues and eigenvectors", "mathematics"),
    ("Fourier transform", "mathematics"),
    ("Bayes' theorem", "mathematics"),
    ("Information theory", "mathematics"),
    ("Game theory", "mathematics"),
    ("Propositional calculus", "logic_reasoning"),
    ("First-order logic", "logic_reasoning"),
    ("Logical fallacy", "logic_reasoning"),
    ("Deductive reasoning", "logic_reasoning"),
    ("Inductive reasoning", "logic_reasoning"),
    # Physics & Astronomy
    ("Classical mechanics", "physics"),
    ("Electromagnetism", "physics"),
    ("Thermodynamics", "physics"),
    ("Quantum mechanics", "physics"),
    ("Special relativity", "physics"),
    ("General relativity", "physics"),
    ("Optics", "physics"),
    ("Fluid dynamics", "physics"),
    ("Statistical mechanics", "physics"),
    ("Nuclear physics", "physics"),
    ("Solid-state physics", "physics"),
    ("Acoustics", "physics"),
    ("Newton's laws of motion", "physics"),
    ("Conservation of energy", "physics"),
    ("Maxwell's equations", "physics"),
    ("Entropy", "physics"),
    ("Solar System", "astronomy"),
    ("Astrophysics", "astronomy"),
    ("Star", "astronomy"),
    ("Galaxy", "astronomy"),
    ("Black hole", "astronomy"),
    ("Cosmology", "astronomy"),
    # Chemistry
    ("Chemistry", "chemistry"),
    ("Organic chemistry", "chemistry"),
    ("Inorganic chemistry", "chemistry"),
    ("Physical chemistry", "chemistry"),
    ("Biochemistry", "chemistry"),
    ("Periodic table", "chemistry"),
    ("Chemical bond", "chemistry"),
    ("Chemical reaction", "chemistry"),
    ("Acid–base reaction", "chemistry"),
    ("Electrochemistry", "chemistry"),
    ("Stoichiometry", "chemistry"),
    ("Chemical kinetics", "chemistry"),
    # Biology & Medicine
    ("Biology", "biology"),
    ("Cell (biology)", "biology"),
    ("DNA", "biology"),
    ("Genetics", "biology"),
    ("Evolution", "biology"),
    ("Ecology", "biology"),
    ("Photosynthesis", "biology"),
    ("Cellular respiration", "biology"),
    ("Protein", "biology"),
    ("Microbiology", "biology"),
    ("Immunology", "biology"),
    ("Neuroscience", "biology"),
    ("Human anatomy", "medicine_education"),
    ("Epidemiology", "medicine_education"),
    ("Antibiotic", "medicine_education"),
    ("Vaccine", "medicine_education"),
    # Computer Science, Programming & AI
    ("Computer science", "programming"),
    ("Algorithm", "programming"),
    ("Data structure", "programming"),
    ("Python (programming language)", "programming"),
    ("C (programming language)", "programming"),
    ("JavaScript", "programming"),
    ("SQL", "programming"),
    ("Operating system", "programming"),
    ("Computer network", "programming"),
    ("Database", "programming"),
    ("Compiler", "programming"),
    ("Cryptography", "programming"),
    ("Computer security", "programming"),
    ("Distributed computing", "programming"),
    ("Software engineering", "programming"),
    ("Software testing", "programming"),
    ("Version control", "programming"),
    ("Object-oriented programming", "programming"),
    ("Functional programming", "programming"),
    ("Recursion (computer science)", "programming"),
    ("Dynamic programming", "programming"),
    ("Sorting algorithm", "programming"),
    ("Hash table", "programming"),
    ("Binary search tree", "programming"),
    ("Artificial intelligence", "programming"),
    ("Machine learning", "programming"),
    ("Neural network (machine learning)", "programming"),
    ("Transformer (deep learning architecture)", "programming"),
    ("Natural language processing", "programming"),
    ("Computer vision", "programming"),
    ("Reinforcement learning", "programming"),
    # Engineering & Earth Science
    ("Electrical engineering", "engineering"),
    ("Mechanical engineering", "engineering"),
    ("Civil engineering", "engineering"),
    ("Control theory", "engineering"),
    ("Signal processing", "engineering"),
    ("Robotics", "engineering"),
    ("Semiconductor", "engineering"),
    ("Transistor", "engineering"),
    ("Solar cell", "engineering"),
    ("Geology", "earth_science"),
    ("Plate tectonics", "earth_science"),
    ("Meteorology", "earth_science"),
    ("Climate change", "earth_science"),
    ("Oceanography", "earth_science"),
    ("Water cycle", "earth_science"),
    # History, Economics & Civics
    ("Scientific method", "science"),
    ("Scientific Revolution", "history"),
    ("Industrial Revolution", "history"),
    ("Renaissance", "history"),
    ("Age of Enlightenment", "history"),
    ("Ancient Greece", "history"),
    ("Roman Empire", "history"),
    ("Ancient Egypt", "history"),
    ("World War II", "history"),
    ("History of mathematics", "history"),
    ("History of computing", "history"),
    ("Economics", "economics"),
    ("Macroeconomics", "economics"),
    ("Microeconomics", "economics"),
    ("Supply and demand", "economics"),
    ("Inflation", "economics"),
    ("International trade", "economics"),
    ("Democracy", "history_civics"),
    ("Rule of law", "history_civics"),
    ("United Nations", "history_civics"),
    # Language, Reading, Philosophy & Reasoning
    ("Linguistics", "language_writing"),
    ("Grammar", "language_writing"),
    ("Rhetoric", "language_writing"),
    ("Reading comprehension", "language_writing"),
    ("Critical thinking", "logic_reasoning"),
    ("Epistemology", "literature_reference"),
    ("Ethics", "literature_reference"),
    ("Philosophy of science", "literature_reference"),
    ("Cognitive bias", "logic_reasoning"),
    ("Problem solving", "logic_reasoning"),
    ("Decision theory", "logic_reasoning"),
    ("Systems thinking", "logic_reasoning"),
]

# Structured educational pages from Simple English Wikipedia (CC-BY-SA-4.0).
SIMPLE_WIKIPEDIA_CATALOG: List[Tuple[str, str]] = [
    ("Algorithm", "programming"),
    ("Algebra", "mathematics"),
    ("Geometry", "mathematics"),
    ("Fraction (mathematics)", "mathematics"),
    ("Prime number", "mathematics"),
    ("Electricity", "physics"),
    ("Magnetism", "physics"),
    ("Gravity", "physics"),
    ("Wave", "physics"),
    ("Atom", "chemistry"),
    ("Molecule", "chemistry"),
    ("Water", "chemistry"),
    ("Ecosystem", "biology"),
    ("Human brain", "biology"),
    ("Computer programming", "programming"),
    ("Internet", "programming"),
    ("Artificial intelligence", "programming"),
    ("Volcano", "earth_science"),
    ("Earthquake", "earth_science"),
    ("Atmosphere", "earth_science"),
    ("Continents", "geography"),
    ("Ocean", "geography"),
    ("Writing", "language_writing"),
    ("Logic", "logic_reasoning"),
    ("Philosophy", "literature_reference"),
    ("Economics", "economics"),
    ("History", "history"),
    ("Science", "science"),
]

# Structured textbook pages from English Wikibooks (CC-BY-SA-4.0).
WIKIBOOKS_CATALOG: List[Tuple[str, str]] = [
    ("Python Programming/Basic Syntax", "programming"),
    ("Python Programming/Control Flow", "programming"),
    ("Python Programming/Functions", "programming"),
    ("Python Programming/Data Types", "programming"),
    ("Python Programming/Lists", "programming"),
    ("Python Programming/Dictionaries", "programming"),
    ("Python Programming/Object-Oriented Programming", "programming"),
    ("Python Programming/Exceptions", "programming"),
    ("Algorithms/Introduction", "programming"),
    ("Data Structures/Introduction", "programming"),
    ("Data Structures/Arrays", "programming"),
    ("Data Structures/Linked Lists", "programming"),
    ("Data Structures/Stacks and Queues", "programming"),
    ("Data Structures/Trees", "programming"),
    ("Calculus/Limits", "mathematics"),
    ("Calculus/Differentiation", "mathematics"),
    ("Calculus/Integration", "mathematics"),
    ("Linear Algebra/Vectors", "mathematics"),
    ("Linear Algebra/Matrices", "mathematics"),
    ("Statistics/Summary", "mathematics"),
    ("General Chemistry/Atomic Structure", "chemistry"),
    ("General Chemistry/Chemical Bonding", "chemistry"),
    ("General Biology/Cells", "biology"),
    ("General Biology/Genetics", "biology"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _safe_out_dir_check(out_dir: Path) -> None:
    resolved = str(out_dir.resolve()).replace("\\", "/")
    for protected in ("corpus_phase10", "corpus_phase11", "corpus_phase12", "corpus_phase13", "corpus_phase14"):
        if f"/{protected}" in resolved or resolved.endswith(protected):
            raise ValueError(f"Refusing to mutate protected corpus snapshot: {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Brainstine Phase 16 Corpus Acquisition & Snapshot Builder")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "corpus_phase16_v1")
    parser.add_argument("--tokenizer-path", type=Path, default=ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json")
    parser.add_argument("--tokens-per-shard", type=int, default=131072)
    parser.add_argument("--max-buffer-tokens", type=int, default=65536)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-delay", type=float, default=0.05)
    parser.add_argument("--max-en-wiki", type=int, default=len(EN_WIKIPEDIA_CATALOG))
    parser.add_argument("--max-simple-wiki", type=int, default=len(SIMPLE_WIKIPEDIA_CATALOG))
    parser.add_argument("--max-wikibooks", type=int, default=len(WIKIBOOKS_CATALOG))
    parser.add_argument("--no-fetch", action="store_true", help="Reuse only already-fetched local Phase 14 & Phase 16 files.")
    parser.add_argument("--rebuild-shards", action="store_true", help="Rebuild shards dir inside --out-dir from combined_deduped.jsonl.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    _safe_out_dir_check(out_dir)

    t_start = time.perf_counter()
    raw_fetch_dir = out_dir / "fetched"
    staged_dir = out_dir / "staged"
    shards_dir = out_dir / "shards"
    for d in (raw_fetch_dir, staged_dir):
        d.mkdir(parents=True, exist_ok=True)

    ledger_path = out_dir / "dedup_ledger.sqlite3"
    ledger = SQLiteHashLedger(ledger_path)

    register = SourceRegister.load(ROOT / "data" / "registry" / "brainstine_source_register.json")
    wiki_entry = register.get("wikipedia_en")
    simple_entry = register.get("simple_wikipedia_en")
    wikibooks_entry = register.get("wikibooks_en")
    general_entry = register.get("brainstine_general_cc0")

    # Ensure prior Phase 14 snapshot hashes are read-only verified
    p14_manifest_path = ROOT / "data" / "corpus_phase14" / "shards" / "manifest.json"
    p14_manifest_sha_before = _sha256_file(p14_manifest_path) if p14_manifest_path.is_file() else None
    p14_baseline_train_tokens = 0
    if p14_manifest_path.is_file():
        p14_m = json.loads(p14_manifest_path.read_text(encoding="utf-8"))
        p14_baseline_train_tokens = int(p14_m.get("total_train_tokens", 0))

    en_wiki_jsonl = raw_fetch_dir / "en_wikipedia_full_phase16.jsonl"
    simple_wiki_jsonl = raw_fetch_dir / "simple_wikipedia_full_phase16.jsonl"
    wikibooks_jsonl = raw_fetch_dir / "wikibooks_full_phase16.jsonl"

    fetch_reports: Dict[str, Any] = {}
    total_bytes_downloaded = 0

    if not args.no_fetch:
        jobs = [
            (
                "wikipedia_en_full",
                wiki_entry,
                "https://en.wikipedia.org/w/api.php",
                EN_WIKIPEDIA_CATALOG[: args.max_en_wiki],
                en_wiki_jsonl,
                60 * 1024 * 1024,
            ),
            (
                "simple_wikipedia_en_full",
                simple_entry,
                "https://simple.wikipedia.org/w/api.php",
                SIMPLE_WIKIPEDIA_CATALOG[: args.max_simple_wiki],
                simple_wiki_jsonl,
                25 * 1024 * 1024,
            ),
            (
                "wikibooks_en_full",
                wikibooks_entry,
                "https://en.wikibooks.org/w/api.php",
                WIKIBOOKS_CATALOG[: args.max_wikibooks],
                wikibooks_jsonl,
                20 * 1024 * 1024,
            ),
        ]
        for job_name, entry, endpoint, catalog, out_jsonl, max_bytes in jobs:
            if not catalog:
                continue
            print(f"[fetch] {job_name}: {len(catalog)} full-article titles from {endpoint}", flush=True)
            t_job = time.perf_counter()
            adapter = WikimediaAPIAdapter(
                entry,
                api_endpoint=endpoint,
                max_total_bytes=max_bytes,
                request_delay_sec=args.request_delay,
                timeout_sec=20,
                max_retries=3,
                backoff_base_sec=0.5,
            )
            rep, n_bytes = adapter.fetch_catalog(
                catalog,
                output_jsonl=out_jsonl,
                batch_size=1,
                intro_only=False,  # Full educational articles (effective_batch=1 avoids MediaWiki exlimit drop)
                resume_existing_jsonl=True,
                min_chars=300,
                dedup_ledger=ledger,
            )
            dt_job = time.perf_counter() - t_job
            total_bytes_downloaded += int(n_bytes)
            fetch_reports[job_name] = {
                "catalog_size": len(catalog),
                "records_read": rep.records_read,
                "records_accepted": rep.records_accepted,
                "records_skipped_duplicate": rep.records_skipped_duplicate,
                "records_rejected_license": rep.records_rejected_license,
                "records_rejected_provenance": rep.records_rejected_provenance,
                "records_rejected_malformed": rep.records_rejected_malformed,
                "bytes_downloaded": int(n_bytes),
                "bytes_written": int(rep.bytes_written),
                "elapsed_sec": round(dt_job, 2),
                "error_count": len(rep.errors),
                "sample_errors": rep.errors[:5],
            }
            print(
                f"[fetch] {job_name} done in {dt_job:.1f}s: accepted={rep.records_accepted} "
                f"dup={rep.records_skipped_duplicate} rejected={rep.records_rejected_license + rep.records_rejected_provenance + rep.records_rejected_malformed} "
                f"bytes_dl={n_bytes:,} errors={len(rep.errors)}",
                flush=True,
            )
    else:
        print("[fetch] Skipped (--no-fetch mode).", flush=True)

    # Combine Phase 14 verified local inputs (read-only) + newly acquired Phase 16 snapshots
    # Use a fresh in-memory seen set for staging because dedup_ledger already has Phase 16 fetch hashes;
    # exact + near deduplication runs authoritatively over the combined stream below.
    source_inputs = [
        ("general_cc0_p14", general_entry, ROOT / "data" / "pretraining" / "brainstine_general_cc0.jsonl"),
        ("wiki_en_p14", wiki_entry, ROOT / "data" / "knowledge_open" / "wikipedia_cc_by_sa_4.jsonl"),
        ("simple_en_p14", simple_entry, ROOT / "data" / "knowledge_open" / "simple_wikipedia_cc_by_sa_4.jsonl"),
        ("wikibooks_p14", wikibooks_entry, ROOT / "data" / "knowledge_open" / "wikibooks_cc_by_sa_4.jsonl"),
        ("wikimedia_snap_p14", simple_entry, ROOT / "data" / "knowledge_open" / "phase14_wikimedia_snapshot.jsonl"),
        ("wiki_en_p16", wiki_entry, en_wiki_jsonl),
        ("simple_en_p16", simple_entry, simple_wiki_jsonl),
        ("wikibooks_p16", wikibooks_entry, wikibooks_jsonl),
    ]

    seen_hashes: Set[bytes] = set()
    staged_files: List[Path] = []
    ingest_stats: Dict[str, Any] = {}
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
        ingest_stats[name] = {
            "source_id": entry.source_id,
            "license_id": entry.license_id,
            "input_path": str(snap_path),
            "records_read": rep.records_read,
            "records_accepted": rep.records_accepted,
            "records_skipped_duplicate": rep.records_skipped_duplicate,
            "records_rejected_license": rep.records_rejected_license,
            "records_rejected_provenance": rep.records_rejected_provenance,
            "records_rejected_malformed": rep.records_rejected_malformed,
            "bytes_written": rep.bytes_written,
        }
        print(
            f"[ingest] {name}: accepted={rep.records_accepted} dup={rep.records_skipped_duplicate} "
            f"rej={rejected_by_source[name]}",
            flush=True,
        )

    save_seen_hashes(out_dir / "seen_hashes.txt", seen_hashes)

    combined_raw = out_dir / "combined_raw.jsonl"
    with combined_raw.open("w", encoding="utf-8") as out_f:
        for sf in staged_files:
            with sf.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    if line.strip():
                        out_f.write(line)

    combined_cleaned = out_dir / "combined_cleaned.jsonl"
    clean_stats, clean_summary = clean_corpus_stream_enhanced(combined_raw, combined_cleaned, min_words=10)
    print(
        f"[clean] seen={clean_stats.total_seen} kept={clean_stats.kept} "
        f"dropped_short={clean_stats.dropped_too_short} dropped_empty={clean_stats.dropped_empty} "
        f"dropped_rep={clean_stats.dropped_repetitive}",
        flush=True,
    )

    combined_deduped = out_dir / "combined_deduped.jsonl"
    dedup_stats = deduplicate_corpus_stream(
        combined_cleaned,
        combined_deduped,
        config=DeduplicationConfig(enable_exact=True, enable_near=True, jaccard_threshold=0.85),
    )
    print(
        f"[dedup] seen={dedup_stats.total_seen} kept={dedup_stats.kept} "
        f"exact_dups={dedup_stats.exact_duplicates} near_dups={dedup_stats.near_duplicates}",
        flush=True,
    )

    tokenizer = BrainstineTokenizer.load(args.tokenizer_path)
    if args.rebuild_shards and shards_dir.exists():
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
        resume=not args.rebuild_shards,
        overwrite=args.rebuild_shards,
        deduplicate=True,
        ledger_path=out_dir / "shard_dedup_ledger.sqlite3",
    )

    comp_report = compute_corpus_composition_report(
        dataset_dir=shards_dir,
        tokenizer=tokenizer,
        source_register=register,
        rejected_records_by_source=rejected_by_source,
        duplicate_counts_by_source=dup_by_source,
    )
    prog_report = compute_corpus_progress_report(
        dataset_dir=shards_dir,
        source_register=register,
        acquisition_checkpoint_path=raw_fetch_dir / ".en_wikipedia_full_phase16.jsonl.checkpoint.json",
        verify_shards=True,
    )

    manifest_path = shards_dir / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(manifest_path)
    shard_sha256s = {p.name: _sha256_file(p) for p in sorted(shards_dir.glob("*.bin"))}

    p14_manifest_sha_after = _sha256_file(p14_manifest_path) if p14_manifest_path.is_file() else None
    if p14_manifest_sha_before != p14_manifest_sha_after:
        raise RuntimeError("CRITICAL: Phase 14 manifest changed during Phase 16 build!")

    elapsed_total = time.perf_counter() - t_start
    final_train_tokens = int(manifest_data.get("total_train_tokens", 0))
    final_val_tokens = int(manifest_data.get("total_val_tokens", 0))
    final_test_tokens = int(manifest_data.get("total_test_tokens", 0))
    net_new_train_tokens = final_train_tokens - p14_baseline_train_tokens

    summary: Dict[str, Any] = {
        "snapshot_id": out_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_long_term_target_tokens": AUTHORITATIVE_CORPUS_TARGET_TOKENS,
        "daily_target_train_tokens": TODAY_TARGET_TRAIN_TOKENS,
        "daily_target_reached": final_train_tokens >= TODAY_TARGET_TRAIN_TOKENS,
        "remaining_to_daily_target": max(0, TODAY_TARGET_TRAIN_TOKENS - final_train_tokens),
        "phase14_baseline_train_tokens": p14_baseline_train_tokens,
        "phase14_manifest_sha256_unchanged": p14_manifest_sha_before == p14_manifest_sha_after,
        "net_new_verified_unique_train_tokens": net_new_train_tokens,
        "final_train_tokens": final_train_tokens,
        "final_val_tokens": final_val_tokens,
        "final_test_tokens": final_test_tokens,
        "train_documents": int(manifest_data.get("train_documents", 0)),
        "val_documents": int(manifest_data.get("val_documents", 0)),
        "test_documents": int(manifest_data.get("test_documents", 0)),
        "manifest_sha256": manifest_sha,
        "shard_sha256s": shard_sha256s,
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "tokenizer_format_version": tokenizer.format_version,
        "total_bytes_downloaded": total_bytes_downloaded,
        "snapshot_total_bytes": _dir_size_bytes(out_dir),
        "shards_dir_bytes": _dir_size_bytes(shards_dir),
        "elapsed_sec": round(elapsed_total, 2),
        "train_tokens_per_sec_pipeline": round(final_train_tokens / max(0.01, elapsed_total), 1),
        "fetch_reports": fetch_reports,
        "ingest_stats": ingest_stats,
        "cleaning_summary": clean_summary,
        "dedup_stats": {
            "total_seen": dedup_stats.total_seen,
            "kept": dedup_stats.kept,
            "exact_duplicates": dedup_stats.exact_duplicates,
            "near_duplicates": dedup_stats.near_duplicates,
        },
        "shard_build_keys": sorted(shard_build.keys()) if isinstance(shard_build, dict) else [],
        "ledger_total_entries": int(ledger.count()) if hasattr(ledger, "count") else None,
    }

    (out_dir / "phase16_acquisition_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_composition_report.json").write_text(json.dumps(comp_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_composition_report.md").write_text(render_composition_report_markdown(comp_report), encoding="utf-8")
    (out_dir / "corpus_progress_report.json").write_text(json.dumps(prog_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_progress_report.md").write_text(render_progress_report_markdown(prog_report), encoding="utf-8")

    ledger.close()

    print("=== PHASE 16 SNAPSHOT COMPLETE ===", flush=True)
    print(f"  snapshot_id:       {out_dir.name}", flush=True)
    print(f"  train_tokens:      {final_train_tokens:,} (net new vs P14: +{net_new_train_tokens:,})", flush=True)
    print(f"  val_tokens:        {final_val_tokens:,}", flush=True)
    print(f"  test_tokens:       {final_test_tokens:,}", flush=True)
    print(f"  target_reached:    {summary['daily_target_reached']} (remaining: {summary['remaining_to_daily_target']:,})", flush=True)
    print(f"  manifest_sha256:   {manifest_sha}", flush=True)
    print(f"  snapshot_bytes:    {summary['snapshot_total_bytes']:,} ({summary['snapshot_total_bytes']/(1024**2):.2f} MiB)", flush=True)
    print(f"  elapsed_sec:       {elapsed_total:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
