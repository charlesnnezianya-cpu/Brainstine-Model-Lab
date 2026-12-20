#!/usr/bin/env python3
"""Brainstine Phase 18 — Broad Multi-Domain Corpus Expansion & KB Enrichment.

1. Legally fetches curated CC-BY-SA-4.0 English Wikipedia articles filling:
   - Foundational definitions missing from the retrieval KB (Plant, Animal, Fungus, etc.)
   - Underrepresented / missing Phase 18 subjects across all 6 pillars (A–F).
2. Ingests verified concise definitions idempotently into `data/brainstine_knowledge.db`
   with exact provenance & CC-BY-SA-4.0 attribution.
3. Builds the NEW immutable training snapshot `data/corpus_phase18_v1/` (strict 3-way
   train/val/test split, streaming uint16 shards, exact + near dedup) while verifying
   that `data/corpus_phase14` and `data/corpus_phase16_v1` manifests stay 100% unchanged.
4. Generates the Phase 18 domain-aware coverage report strictly separating retrieval DB
   documents from neural training corpus tokens.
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
)
from brainstine.data_pipeline import (
    DeduplicationConfig,
    build_shards_from_doc_jsonl,
    deduplicate_corpus_stream,
)
from brainstine.dedup_store import SQLiteHashLedger
from brainstine.domain_registry import (
    build_domain_coverage_report,
    render_domain_coverage_markdown,
)
from brainstine.knowledge import DuplicateDocumentError, KnowledgeDatabase
from brainstine.tokenizer import BrainstineTokenizer

# Curated multi-domain catalog (CC-BY-SA-4.0 English Wikipedia) across ALL 6 Phase 18 pillars.
PHASE18_CATALOG: List[Tuple[str, str]] = [
    # Pillar A — Fundamental sciences (including missing foundational definitions!)
    ("Plant", "botany"),
    ("Botany", "botany"),
    ("Flower", "botany"),
    ("Tree", "botany"),
    ("Seed", "botany"),
    ("Leaf", "botany"),
    ("Root", "botany"),
    ("Animal", "zoology"),
    ("Zoology", "zoology"),
    ("Mammal", "zoology"),
    ("Bird", "zoology"),
    ("Fungus", "biology"),
    ("Bacteria", "biology"),
    ("Mitosis", "biology"),
    ("Meiosis", "biology"),
    ("Enzyme", "biology"),
    ("Ecosystem", "environmental_science"),
    ("Environmental science", "environmental_science"),
    ("Carbon cycle", "environmental_science"),
    ("Nitrogen cycle", "environmental_science"),
    ("Soil", "earth_science"),
    ("Climate", "environmental_science"),
    ("Water", "everyday_science"),
    ("Atmosphere of Earth", "earth_science"),
    ("Gravity", "physics"),
    ("Friction", "physics"),
    ("Light", "physics"),
    ("Heat", "physics"),
    ("Electricity", "physics"),
    ("Magnetism", "physics"),
    ("Energy", "physics"),
    ("Atom", "chemistry"),
    ("Molecule", "chemistry"),
    ("Algebra", "mathematics"),
    ("Geometry", "mathematics"),
    ("Trigonometry", "mathematics"),
    ("Probability", "statistics"),
    ("Statistical inference", "statistics"),
    # Pillar B — Technology & engineering
    ("Software architecture", "software_engineering"),
    ("Computer security", "computer_science"),
    ("Database management system", "computer_science"),
    ("Electrical circuit", "electrical_engineering"),
    ("Renewable energy", "electrical_engineering"),
    ("Robotics", "robotics"),
    ("Automation", "robotics"),
    ("Machine learning", "machine_learning"),
    ("Deep learning", "machine_learning"),
    ("Natural language processing", "artificial_intelligence"),
    ("Mechanical engineering", "mechanical_engineering"),
    ("Civil engineering", "civil_engineering"),
    ("Bridge", "civil_engineering"),
    ("Thermodynamic cycle", "mechanical_engineering"),
    # Pillar C — Humanities & social sciences
    ("World history", "world_history"),
    ("Geography", "geography"),
    ("Psychology", "psychology"),
    ("Sociology", "sociology"),
    ("Political science", "political_science"),
    ("Constitutional law", "law_civics"),
    ("Human rights", "law_civics"),
    ("Macroeconomics", "economics"),
    ("Microeconomics", "economics"),
    # Pillar D — Practical & professional knowledge
    ("Business", "business"),
    ("Entrepreneurship", "entrepreneurship"),
    ("Accounting", "accounting"),
    ("Finance", "finance"),
    ("Financial market", "finance"),
    ("Agriculture", "agriculture"),
    ("Crop rotation", "agriculture"),
    ("Education", "education"),
    ("Communication", "communication"),
    ("Research", "research_methodology"),
    ("Experimental design", "research_methodology"),
    # Pillar E — Language & creative knowledge
    ("English language", "english_language"),
    ("Grammar", "grammar"),
    ("Syntax", "linguistics"),
    ("Semantics", "linguistics"),
    ("Literature", "literature"),
    ("Creative writing", "writing"),
    ("Visual arts", "art"),
    ("Music theory", "music_theory"),
    ("Graphic design", "design"),
    # Pillar F — Everyday knowledge
    ("Problem solving", "problem_solving"),
    ("Digital literacy", "digital_literacy"),
    ("Personal finance", "everyday_mathematics"),
    ("Nutrition", "everyday_science"),
    ("First aid", "everyday_science"),
    ("Time management", "problem_solving"),
]

# Short KB definition articles prioritized for clean grounded QA in SQLite knowledge DB.
KB_PRIORITY_TITLES: Set[str] = {
    "Plant", "Animal", "Fungus", "Bacteria", "Botany", "Zoology", "Flower", "Tree", "Seed", "Leaf", "Root",
    "Mitosis", "Meiosis", "Enzyme", "Ecosystem", "Environmental science", "Carbon cycle", "Nitrogen cycle",
    "Soil", "Climate", "Water", "Gravity", "Friction", "Light", "Heat", "Electricity", "Magnetism", "Energy",
    "Atom", "Molecule", "Algebra", "Geometry", "Trigonometry", "Probability",
    "Software architecture", "Database management system", "Electrical circuit", "Renewable energy",
    "Automation", "Deep learning", "Mechanical engineering", "Civil engineering",
    "World history", "Geography", "Psychology", "Sociology", "Political science", "Constitutional law",
    "Business", "Entrepreneurship", "Accounting", "Finance", "Financial market",
    "Agriculture", "Education", "Research", "English language", "Syntax", "Semantics",
    "Literature", "Creative writing", "Visual arts", "Music theory", "Graphic design",
    "Problem solving", "Digital literacy", "Personal finance", "Nutrition", "First aid", "Time management",
}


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
    for protected in ("corpus_phase10", "corpus_phase11", "corpus_phase12", "corpus_phase13", "corpus_phase14", "corpus_phase16_v1"):
        if f"/{protected}" in resolved or resolved.endswith(protected):
            raise ValueError(f"Refusing to mutate protected corpus snapshot: {out_dir}")


def _extract_lead_paragraphs(text: str, max_chars: int = 2400) -> str:
    """Keep crisp encyclopedic lead/definition paragraphs for SQLite KB retrieval."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip() and not p.strip().startswith("==")]
    kept: List[str] = []
    used = 0
    for p in paras:
        if len(p) < 40:
            continue
        if used + len(p) > max_chars and kept:
            break
        kept.append(p)
        used += len(p) + 2
        if len(kept) >= 4:
            break
    return "\n\n".join(kept).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Brainstine Phase 18 Corpus & KB Builder")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "corpus_phase18_v1")
    parser.add_argument("--kb-path", type=Path, default=ROOT / "data" / "brainstine_knowledge.db")
    parser.add_argument("--tokenizer-path", type=Path, default=ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json")
    parser.add_argument("--tokens-per-shard", type=int, default=131072)
    parser.add_argument("--max-buffer-tokens", type=int, default=65536)
    parser.add_argument("--request-delay", type=float, default=0.04)
    parser.add_argument("--skip-kb-update", action="store_true")
    parser.add_argument("--no-fetch", action="store_true")
    parser.add_argument("--rebuild-shards", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    _safe_out_dir_check(out_dir)

    t0 = time.perf_counter()
    raw_fetch_dir = out_dir / "fetched"
    staged_dir = out_dir / "staged"
    shards_dir = out_dir / "shards"
    for d in (raw_fetch_dir, staged_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Immutable snapshot guards
    p14_manifest = ROOT / "data" / "corpus_phase14" / "shards" / "manifest.json"
    p16_manifest = ROOT / "data" / "corpus_phase16_v1" / "shards" / "manifest.json"
    p14_sha_before = _sha256_file(p14_manifest) if p14_manifest.is_file() else None
    p16_sha_before = _sha256_file(p16_manifest) if p16_manifest.is_file() else None
    p16_baseline_train_tokens = 0
    if p16_manifest.is_file():
        p16_baseline_train_tokens = int(json.loads(p16_manifest.read_text(encoding="utf-8")).get("total_train_tokens", 0))

    register = SourceRegister.load(ROOT / "data" / "registry" / "brainstine_source_register.json")
    wiki_entry = register.get("wikipedia_en")

    fetched_jsonl = raw_fetch_dir / "en_wikipedia_phase18.jsonl"
    ledger = SQLiteHashLedger(out_dir / "dedup_ledger.sqlite3")
    fetch_report: Dict[str, Any] = {}

    if not args.no_fetch:
        print(f"[fetch] wikipedia_en phase18: {len(PHASE18_CATALOG)} curated multi-domain titles", flush=True)
        t_job = time.perf_counter()
        adapter = WikimediaAPIAdapter(
            wiki_entry,
            api_endpoint="https://en.wikipedia.org/w/api.php",
            max_total_bytes=40 * 1024 * 1024,
            request_delay_sec=args.request_delay,
            timeout_sec=20,
            max_retries=3,
            backoff_base_sec=0.5,
        )
        rep, n_bytes = adapter.fetch_catalog(
            PHASE18_CATALOG,
            output_jsonl=fetched_jsonl,
            batch_size=1,
            intro_only=False,
            resume_existing_jsonl=True,
            min_chars=300,
            dedup_ledger=ledger,
        )
        dt_job = time.perf_counter() - t_job
        fetch_report = {
            "catalog_size": len(PHASE18_CATALOG),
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
            f"[fetch] done in {dt_job:.1f}s: accepted={rep.records_accepted} "
            f"dup={rep.records_skipped_duplicate} bytes_dl={n_bytes:,} errors={len(rep.errors)}",
            flush=True,
        )

    # 2. Enrich SQLite Retrieval Knowledge Base idempotently (tracked separately from neural corpus!)
    kb_stats = {"added": 0, "skipped_duplicate": 0, "skipped_other": 0}
    if not args.skip_kb_update and fetched_jsonl.is_file():
        with KnowledgeDatabase(args.kb_path) as db:
            existing_titles = {
                str(r["title"]).strip().lower()
                for r in db._conn.execute("SELECT title FROM documents").fetchall()
            }
            with fetched_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    title = str(rec.get("title") or "").strip()
                    if not title or title.lower() in existing_titles:
                        kb_stats["skipped_duplicate"] += 1
                        continue
                    if title not in KB_PRIORITY_TITLES:
                        kb_stats["skipped_other"] += 1
                        continue
                    lead = _extract_lead_paragraphs(str(rec.get("text") or ""), max_chars=2400)
                    if len(lead) < 80:
                        kb_stats["skipped_other"] += 1
                        continue
                    domain = str(rec.get("domain") or "general")
                    url = str(rec.get("source_url") or rec.get("url") or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}")
                    try:
                        doc_obj, status = db.add_document(
                            title=title,
                            text=lead,
                            subject=domain,
                            source_name="wikipedia_en",
                            source_url=url,
                            license="CC-BY-SA-4.0",
                            attribution=f"Wikipedia contributors, '{title}', CC-BY-SA-4.0 ({url})",
                            author_publisher="Wikipedia contributors",
                            metadata={"acquired_phase": "phase18", "revision_id": rec.get("revision_id")},
                            skip_duplicates=True,
                        )
                        existing_titles.add(title.lower())
                        if status == "added" and doc_obj is not None:
                            kb_stats["added"] += 1
                        else:
                            kb_stats["skipped_duplicate"] += 1
                    except DuplicateDocumentError:
                        kb_stats["skipped_duplicate"] += 1
        print(f"[kb] Enriched {args.kb_path}: {kb_stats}", flush=True)

    # 3. Stage read-only Phase 16 deduped corpus + new Phase 18 full articles into NEW immutable snapshot
    p16_deduped = ROOT / "data" / "corpus_phase16_v1" / "combined_deduped.jsonl"
    combined_raw = out_dir / "combined_raw.jsonl"
    seen_hashes: Set[bytes] = set()
    p18_new_docs = 0

    with combined_raw.open("w", encoding="utf-8") as out_f:
        if p16_deduped.is_file():
            with p16_deduped.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    txt = str(rec.get("text") or "")
                    h = hashlib.sha256(" ".join(txt.lower().split()).encode("utf-8")).digest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if fetched_jsonl.is_file():
            staged_p18 = staged_dir / "wikipedia_en_p18.jsonl"
            local_adapter = LocalJSONLAdapter(wiki_entry)
            local_adapter.ingest_file(
                input_jsonl=fetched_jsonl,
                output_jsonl=staged_p18,
                seen_hashes=seen_hashes,
                strict_license=False,
            )
            with staged_p18.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue
                    out_f.write(line + "\n")
                    p18_new_docs += 1

    print(f"[stage] Staged Phase 16 read-only base + {p18_new_docs} new Phase 18 docs.", flush=True)

    combined_cleaned = out_dir / "combined_cleaned.jsonl"
    clean_stats, clean_summary = clean_corpus_stream_enhanced(combined_raw, combined_cleaned, min_words=10)
    combined_deduped = out_dir / "combined_deduped.jsonl"
    dedup_stats = deduplicate_corpus_stream(
        combined_cleaned,
        combined_deduped,
        config=DeduplicationConfig(enable_exact=True, enable_near=True, jaccard_threshold=0.85),
    )
    print(
        f"[dedup] seen={dedup_stats.total_seen} kept={dedup_stats.kept} "
        f"exact={dedup_stats.exact_duplicates} near={dedup_stats.near_duplicates}",
        flush=True,
    )

    tokenizer = BrainstineTokenizer.load(args.tokenizer_path)
    if args.rebuild_shards and shards_dir.exists():
        shutil.rmtree(shards_dir)

    dataset_registry = register.to_dataset_registry()
    build_shards_from_doc_jsonl(
        input_jsonl=combined_deduped,
        tokenizer=tokenizer,
        output_dir=shards_dir,
        tokens_per_shard=args.tokens_per_shard,
        val_fraction=0.10,
        test_fraction=0.05,
        seed=42,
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
    )
    prog_report = compute_corpus_progress_report(
        dataset_dir=shards_dir,
        source_register=register,
        verify_shards=True,
    )
    domain_report = build_domain_coverage_report(
        training_snapshot_dir=out_dir,
        retrieval_db_path=args.kb_path,
    )

    manifest_path = shards_dir / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(manifest_path)

    p14_sha_after = _sha256_file(p14_manifest) if p14_manifest.is_file() else None
    p16_sha_after = _sha256_file(p16_manifest) if p16_manifest.is_file() else None
    if p14_sha_before != p14_sha_after or p16_sha_before != p16_sha_after:
        raise RuntimeError("CRITICAL: Immutable Phase 14 or Phase 16 manifest was mutated!")

    final_train_tokens = int(manifest_data.get("total_train_tokens", 0))
    net_new_train_tokens = final_train_tokens - p16_baseline_train_tokens
    elapsed = time.perf_counter() - t0

    summary = {
        "snapshot_id": out_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_long_term_target_tokens": AUTHORITATIVE_CORPUS_TARGET_TOKENS,
        "phase18_long_term_ambition_note": "Target ambition: 50B-100B tokens; authoritative repo constant remains 10B.",
        "phase16_baseline_train_tokens": p16_baseline_train_tokens,
        "net_new_verified_unique_train_tokens": net_new_train_tokens,
        "final_train_tokens": final_train_tokens,
        "final_val_tokens": int(manifest_data.get("total_val_tokens", 0)),
        "final_test_tokens": int(manifest_data.get("total_test_tokens", 0)),
        "train_documents": int(manifest_data.get("train_documents", 0)),
        "val_documents": int(manifest_data.get("val_documents", 0)),
        "test_documents": int(manifest_data.get("test_documents", 0)),
        "manifest_sha256": manifest_sha,
        "phase14_manifest_unchanged": p14_sha_before == p14_sha_after,
        "phase16_manifest_unchanged": p16_sha_before == p16_sha_after,
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "snapshot_total_bytes": _dir_size_bytes(out_dir),
        "shards_dir_bytes": _dir_size_bytes(shards_dir),
        "elapsed_sec": round(elapsed, 2),
        "fetch_report": fetch_report,
        "kb_enrichment": kb_stats,
        "cleaning_summary": clean_summary,
        "dedup_stats": {
            "total_seen": dedup_stats.total_seen,
            "kept": dedup_stats.kept,
            "exact_duplicates": dedup_stats.exact_duplicates,
            "near_duplicates": dedup_stats.near_duplicates,
        },
        "domain_coverage_ratio": domain_report["neural_coverage_ratio"],
        "domain_covered_subjects": domain_report["neural_covered_subject_count"],
        "domain_total_subjects": domain_report["taxonomy_subject_count"],
        "missing_subjects": domain_report["missing_subjects"],
    }

    (out_dir / "phase18_acquisition_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_composition_report.json").write_text(json.dumps(comp_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_composition_report.md").write_text(render_composition_report_markdown(comp_report), encoding="utf-8")
    (out_dir / "corpus_progress_report.json").write_text(json.dumps(prog_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_progress_report.md").write_text(render_progress_report_markdown(prog_report), encoding="utf-8")
    (out_dir / "domain_coverage_report.json").write_text(json.dumps(domain_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "domain_coverage_report.md").write_text(render_domain_coverage_markdown(domain_report), encoding="utf-8")

    ledger.close()

    print("=== PHASE 18 SNAPSHOT COMPLETE ===", flush=True)
    print(f"  snapshot_id:       {out_dir.name}", flush=True)
    print(f"  train_tokens:      {final_train_tokens:,} (net new vs P16: +{net_new_train_tokens:,})", flush=True)
    print(f"  val_tokens:        {summary['final_val_tokens']:,}", flush=True)
    print(f"  test_tokens:       {summary['final_test_tokens']:,}", flush=True)
    print(f"  domain_coverage:   {summary['domain_covered_subjects']}/{summary['domain_total_subjects']} ({summary['domain_coverage_ratio']*100:.1f}%)", flush=True)
    print(f"  kb_added:          {kb_stats['added']} docs", flush=True)
    print(f"  manifest_sha256:   {manifest_sha}", flush=True)
    print(f"  elapsed_sec:       {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
