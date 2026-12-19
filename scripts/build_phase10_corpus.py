#!/usr/bin/env python3
"""Reproducible Phase 10 corpus engineering and shard-building pipeline.

Executes the full approved-source pipeline without starting model training:
1. Loads the machine-readable source approval register
   (``data/registry/brainstine_source_register.json``).
2. Prints and validates pre-flight resource ``DownloadPlan`` checks.
3. Optionally fetches bounded educational snapshots from approved Wikimedia
   MediaWiki APIs (Simple English Wikipedia & English Wikibooks; CC-BY-SA-4.0)
   with polite delays, hard byte limits, revision pinning, and resume support.
   Pass ``--no-fetch`` for fully offline reproduction from local snapshots.
4. Streams all approved sources through ``LocalJSONLAdapter`` using a shared
   normalized SHA-256 seen-hash ledger so zero intra- or cross-source exact
   duplicates enter the corpus.
5. Cleans text via ``clean_corpus_stream_enhanced`` (preserving math, code,
   lists, tables, headings) and deduplicates via ``deduplicate_corpus_stream``
   (exact + MinHash LSH near-duplicate removal).
6. Trains the authoritative ``BrainstineTokenizer`` v3 (``vocab_size=4096``,
   ``byte_fallback=True``) on the cleaned deduplicated corpus and saves it to
   ``data/corpus_phase10/tokenizer_v3.json``.
7. Builds binary shards + manifests (``format_version=3``, EOS boundaries,
   document-hash split isolation, SHA-256 checksums, exact provenance).
8. Runs ``validate_dataset_dir``, ``check_split_leakage``, and
   ``verify_pretraining_dataset`` (plus verifies a stale v2 manifest is rejected).
9. Builds combined Phase 10 v2 instruction splits (keeping original Phase 6
   72/30 files untouched) and verifies 20/20 category coverage, keyword
   alignment, and 3-way zero leakage (train <-> val <-> eval).
10. Emits exact JSON and Markdown reports under ``data/corpus_phase10/``.

Zero external LLMs, zero paid APIs, zero pretrained weights, zero training.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import (
    AdapterIngestReport,
    LocalJSONLAdapter,
    SourceRegister,
    WikimediaAPIAdapter,
    build_download_plan,
    clean_corpus_stream_enhanced,
    compute_corpus_composition_report,
    load_seen_hashes,
    render_composition_report_markdown,
    save_seen_hashes,
)
from brainstine.data_pipeline import (
    DeduplicationConfig,
    build_shards_from_doc_jsonl,
    deduplicate_corpus_stream,
    iter_jsonl_records,
)
from brainstine.dataset import DatasetError, validate_dataset_dir
from brainstine.engine import check_split_leakage
from brainstine.instruction import PHASE6_TASK_CATEGORIES, load_conversation_dataset
from brainstine.pretraining import verify_pretraining_dataset
from brainstine.tokenizer import BrainstineTokenizer

# Curated educational catalog for Simple English Wikipedia across all 9 domains.
SIMPLE_WIKIPEDIA_CATALOG: List[Tuple[str, str]] = [
    # Mathematics & Logic
    ("Mathematics", "mathematics"),
    ("Arithmetic", "mathematics"),
    ("Algebra", "mathematics"),
    ("Linear algebra", "mathematics"),
    ("Geometry", "mathematics"),
    ("Trigonometry", "mathematics"),
    ("Calculus", "mathematics"),
    ("Derivative", "mathematics"),
    ("Integral", "mathematics"),
    ("Differential equation", "mathematics"),
    ("Number theory", "mathematics"),
    ("Prime number", "mathematics"),
    ("Fraction", "mathematics"),
    ("Probability", "mathematics"),
    ("Statistics", "mathematics"),
    ("Set theory", "mathematics"),
    ("Graph theory", "mathematics"),
    ("Combinatorics", "mathematics"),
    ("Matrix (mathematics)", "mathematics"),
    ("Vector (mathematics)", "mathematics"),
    ("Logarithm", "mathematics"),
    ("Polynomial", "mathematics"),
    ("Quadratic equation", "mathematics"),
    ("Pythagorean theorem", "mathematics"),
    ("Pi", "mathematics"),
    ("Logic", "logic_reasoning"),
    ("Boolean algebra", "logic_reasoning"),
    ("Scientific method", "logic_reasoning"),
    ("Critical thinking", "logic_reasoning"),
    ("Logical fallacy", "logic_reasoning"),
    # Physics
    ("Physics", "physics"),
    ("Classical mechanics", "physics"),
    ("Newton's laws of motion", "physics"),
    ("Gravity", "physics"),
    ("Energy", "physics"),
    ("Kinetic energy", "physics"),
    ("Potential energy", "physics"),
    ("Momentum", "physics"),
    ("Force", "physics"),
    ("Work (physics)", "physics"),
    ("Thermodynamics", "physics"),
    ("Entropy", "physics"),
    ("Heat", "physics"),
    ("Temperature", "physics"),
    ("Wave", "physics"),
    ("Sound", "physics"),
    ("Light", "physics"),
    ("Optics", "physics"),
    ("Electricity", "physics"),
    ("Magnetism", "physics"),
    ("Electromagnetism", "physics"),
    ("Circuit", "physics"),
    ("Quantum mechanics", "physics"),
    ("General relativity", "physics"),
    ("Special relativity", "physics"),
    ("Nuclear physics", "physics"),
    ("Fluid mechanics", "physics"),
    # Chemistry
    ("Chemistry", "chemistry"),
    ("Atom", "chemistry"),
    ("Molecule", "chemistry"),
    ("Chemical element", "chemistry"),
    ("Periodic table", "chemistry"),
    ("Chemical bond", "chemistry"),
    ("Chemical reaction", "chemistry"),
    ("Acid", "chemistry"),
    ("Base (chemistry)", "chemistry"),
    ("PH", "chemistry"),
    ("Oxidation", "chemistry"),
    ("Organic chemistry", "chemistry"),
    ("Biochemistry", "chemistry"),
    ("Polymer", "chemistry"),
    ("Solution", "chemistry"),
    ("State of matter", "chemistry"),
    ("Gas", "chemistry"),
    ("Liquid", "chemistry"),
    ("Solid", "chemistry"),
    ("Carbon", "chemistry"),
    ("Oxygen", "chemistry"),
    ("Hydrogen", "chemistry"),
    ("Nitrogen", "chemistry"),
    ("Water", "chemistry"),
    # Biology & Health Education
    ("Biology", "biology"),
    ("Cell (biology)", "biology"),
    ("DNA", "biology"),
    ("RNA", "biology"),
    ("Protein", "biology"),
    ("Enzyme", "biology"),
    ("Gene", "biology"),
    ("Genetics", "biology"),
    ("Evolution", "biology"),
    ("Natural selection", "biology"),
    ("Photosynthesis", "biology"),
    ("Cellular respiration", "biology"),
    ("Ecology", "biology"),
    ("Ecosystem", "biology"),
    ("Taxonomy (biology)", "biology"),
    ("Bacteria", "biology"),
    ("Virus", "biology"),
    ("Fungus", "biology"),
    ("Plant", "biology"),
    ("Animal", "biology"),
    ("Human body", "biology"),
    ("Brain", "biology"),
    ("Heart", "biology"),
    ("Blood", "biology"),
    ("Immune system", "biology"),
    ("Vaccine", "biology"),
    ("Antibiotic", "biology"),
    ("Nutrition", "biology"),
    ("Medicine", "biology"),
    # Earth Science & Astronomy
    ("Earth", "earth_science"),
    ("Geology", "earth_science"),
    ("Plate tectonics", "earth_science"),
    ("Earthquake", "earth_science"),
    ("Volcano", "earth_science"),
    ("Rock (geology)", "earth_science"),
    ("Atmosphere of Earth", "earth_science"),
    ("Climate", "earth_science"),
    ("Climate change", "earth_science"),
    ("Weather", "earth_science"),
    ("Water cycle", "earth_science"),
    ("Ocean", "earth_science"),
    ("Soil", "earth_science"),
    ("Astronomy", "astronomy"),
    ("Solar System", "astronomy"),
    ("Sun", "astronomy"),
    ("Moon", "astronomy"),
    ("Planet", "astronomy"),
    ("Star", "astronomy"),
    ("Galaxy", "astronomy"),
    ("Milky Way", "astronomy"),
    ("Black hole", "astronomy"),
    ("Big Bang", "astronomy"),
    # Computer Science, Programming & Algorithms
    ("Computer science", "programming"),
    ("Computer", "programming"),
    ("Algorithm", "programming"),
    ("Data structure", "programming"),
    ("Array", "programming"),
    ("Linked list", "programming"),
    ("Binary tree", "programming"),
    ("Hash table", "programming"),
    ("Sorting algorithm", "programming"),
    ("Binary search", "programming"),
    ("Recursion", "programming"),
    ("Programming language", "programming"),
    ("Python (programming language)", "programming"),
    ("C (programming language)", "programming"),
    ("JavaScript", "programming"),
    ("Compiler", "programming"),
    ("Operating system", "programming"),
    ("Linux", "programming"),
    ("Database", "programming"),
    ("SQL", "programming"),
    ("Computer network", "programming"),
    ("Internet", "programming"),
    ("HTTP", "programming"),
    ("Cryptography", "programming"),
    ("Machine learning", "programming"),
    ("Artificial neural network", "programming"),
    ("Software engineering", "programming"),
    ("Version control", "programming"),
    ("Turing machine", "programming"),
    # Language, Linguistics & Writing
    ("Language", "language_writing"),
    ("Linguistics", "language_writing"),
    ("Grammar", "language_writing"),
    ("Syntax", "language_writing"),
    ("Semantics", "language_writing"),
    ("Phonetics", "language_writing"),
    ("Morphology (linguistics)", "language_writing"),
    ("Writing", "language_writing"),
    ("Rhetoric", "language_writing"),
    ("Literature", "literature_reference"),
    ("Poetry", "literature_reference"),
    ("Novel", "literature_reference"),
    ("Translation", "language_writing"),
    ("Dictionary", "literature_reference"),
    ("Encyclopedia", "literature_reference"),
    ("Philosophy", "literature_reference"),
    ("Ethics", "literature_reference"),
    ("Epistemology", "literature_reference"),
    # History, Geography, Civics & Economics
    ("History", "history"),
    ("World history", "history"),
    ("Ancient Egypt", "history"),
    ("Ancient Greece", "history"),
    ("Roman Empire", "history"),
    ("Middle Ages", "history"),
    ("Renaissance", "history"),
    ("Scientific Revolution", "history"),
    ("Industrial Revolution", "history"),
    ("Age of Enlightenment", "history"),
    ("Geography", "geography"),
    ("Continent", "geography"),
    ("Map", "geography"),
    ("Latitude", "geography"),
    ("Longitude", "geography"),
    ("Equator", "geography"),
    ("Time zone", "geography"),
    ("Mountain", "geography"),
    ("River", "geography"),
    ("Desert", "geography"),
    ("Forest", "geography"),
    ("Democracy", "history_civics"),
    ("Constitution", "history_civics"),
    ("Separation of powers", "history_civics"),
    ("United Nations", "history_civics"),
    ("Human rights", "history_civics"),
    ("Law", "history_civics"),
    ("Economics", "economics"),
    ("Supply and demand", "economics"),
    ("Inflation", "economics"),
    ("Gross domestic product", "economics"),
    ("Money", "economics"),
    ("Trade", "economics"),
    ("Tax", "economics"),
    ("Education", "general_knowledge"),
    ("Library", "general_knowledge"),
    ("Engineering", "general_knowledge"),
    ("Architecture", "general_knowledge"),
    ("Agriculture", "general_knowledge"),
    ("Renewable energy", "general_knowledge"),
]

# Curated open-textbook overview chapters from English Wikibooks (CC-BY-SA-4.0).
WIKIBOOKS_CATALOG: List[Tuple[str, str]] = [
    ("Algebra", "educational_textbooks"),
    ("Geometry", "educational_textbooks"),
    ("Trigonometry", "educational_textbooks"),
    ("Calculus", "educational_textbooks"),
    ("Linear Algebra", "educational_textbooks"),
    ("Probability", "educational_textbooks"),
    ("Statistics", "educational_textbooks"),
    ("Discrete Mathematics", "educational_textbooks"),
    ("Physics Study Guide", "educational_textbooks"),
    ("FHSST Physics", "educational_textbooks"),
    ("General Chemistry", "educational_textbooks"),
    ("Organic Chemistry", "educational_textbooks"),
    ("General Biology", "educational_textbooks"),
    ("Human Physiology", "educational_textbooks"),
    ("Structural Biochemistry", "educational_textbooks"),
    ("Historical Geology", "educational_textbooks"),
    ("General Astronomy", "educational_textbooks"),
    ("Python Programming", "programming"),
    ("Non-Programmer's Tutorial for Python 3", "programming"),
    ("Algorithm Implementation", "programming"),
    ("Data Structures", "programming"),
    ("C Programming", "programming"),
    ("JavaScript", "programming"),
    ("SQL Exercises", "programming"),
    ("Introduction to Computer Information Systems", "programming"),
    ("Rhetoric and Composition", "language_writing"),
    ("English Grammar", "language_writing"),
    ("Formal Logic", "logic_reasoning"),
    ("Principles of Microeconomics", "economics"),
    ("Principles of Macroeconomics", "economics"),
    ("World History", "history"),
    ("European History", "history"),
    ("Geography", "geography"),
    ("Basic Physics of Nuclear Medicine", "educational_textbooks"),
    ("Foundations of Education and Instructional Assessment", "general_knowledge"),
    ("Communication Theory", "language_writing"),
    ("Scientific Method", "logic_reasoning"),
    ("Introduction to Philosophy", "literature_reference"),
]


def _norm_prompt_hash(text: str) -> str:
    norm = " ".join(text.lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _build_and_audit_instruction_splits(output_report_path: Path) -> Dict[str, Any]:
    inst_dir = ROOT / "data" / "instruction"
    base_train = inst_dir / "brainstine_sft_train_cc0.jsonl"
    base_val = inst_dir / "brainstine_sft_val_cc0.jsonl"
    p10_train = inst_dir / "brainstine_sft_train_phase10_cc0.jsonl"
    p10_val = inst_dir / "brainstine_sft_val_phase10_cc0.jsonl"
    p10_eval = inst_dir / "brainstine_sft_eval_phase10_cc0.jsonl"

    out_train_v2 = inst_dir / "brainstine_sft_train_v2_cc0.jsonl"
    out_val_v2 = inst_dir / "brainstine_sft_val_v2_cc0.jsonl"

    def _combine(paths: Sequence[Path], dst: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for p in paths:
            for rec in iter_jsonl_records(p):
                rows.append(rec)
        tmp = dst.with_name(f".{dst.name}.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for rec in rows:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(dst)
        return rows

    train_rows = _combine([base_train, p10_train], out_train_v2)
    val_rows = _combine([base_val, p10_val], out_val_v2)
    eval_rows = list(iter_jsonl_records(p10_eval))

    # Validate strictly using the repository's own ConversationExample parser.
    train_objs, _ = load_conversation_dataset(out_train_v2, strict=True)
    val_objs, _ = load_conversation_dataset(out_val_v2, strict=True)
    eval_objs, _ = load_conversation_dataset(p10_eval, strict=True)

    def _prompt_hashes(rows: Sequence[Dict[str, Any]]) -> Set[str]:
        hashes: Set[str] = set()
        for rec in rows:
            msgs = rec.get("messages") or []
            user_text = " ".join(
                str(m.get("content") or "")
                for m in msgs
                if isinstance(m, dict) and m.get("role") == "user"
            )
            hashes.add(_norm_prompt_hash(user_text))
        return hashes

    def _example_ids(rows: Sequence[Dict[str, Any]]) -> Set[str]:
        return {str(r.get("example_id") or "") for r in rows}

    def _keyword_audit(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        checked = 0
        mismatches: List[Dict[str, Any]] = []
        for rec in rows:
            kws = rec.get("expected_keywords") or []
            if not kws:
                continue
            msgs = rec.get("messages") or []
            asst = "\n".join(
                str(m.get("content") or "")
                for m in msgs
                if isinstance(m, dict) and m.get("role") == "assistant"
            ).lower()
            checked += 1
            missing = [kw for kw in kws if str(kw).lower() not in asst]
            if missing:
                mismatches.append({"example_id": rec.get("example_id"), "missing_keywords": missing})
        return {"records_with_keywords": checked, "mismatches": mismatches}

    def _coverage(objs: Sequence[Any]) -> Dict[str, Any]:
        counts = Counter(o.task_category for o in objs)
        missing = [cat for cat in PHASE6_TASK_CATEGORIES if counts[cat] == 0]
        return {
            "total": len(objs),
            "categories_covered": len(PHASE6_TASK_CATEGORIES) - len(missing),
            "total_categories": len(PHASE6_TASK_CATEGORIES),
            "missing_categories": missing,
            "counts": {cat: int(counts[cat]) for cat in PHASE6_TASK_CATEGORIES},
        }

    h_train = _prompt_hashes(train_rows)
    h_val = _prompt_hashes(val_rows)
    h_eval = _prompt_hashes(eval_rows)
    id_train = _example_ids(train_rows)
    id_val = _example_ids(val_rows)
    id_eval = _example_ids(eval_rows)

    leakage = {
        "train_val_prompt_overlap": len(h_train & h_val),
        "train_eval_prompt_overlap": len(h_train & h_eval),
        "val_eval_prompt_overlap": len(h_val & h_eval),
        "train_val_id_overlap": len(id_train & id_val),
        "train_eval_id_overlap": len(id_train & id_eval),
        "val_eval_id_overlap": len(id_val & id_eval),
    }

    p10_kw_audit = {
        "train_phase10": _keyword_audit(list(iter_jsonl_records(p10_train))),
        "val_phase10": _keyword_audit(list(iter_jsonl_records(p10_val))),
        "eval_phase10": _keyword_audit(eval_rows),
    }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_untouched": {
            "train_cc0_count": sum(1 for _ in iter_jsonl_records(base_train)),
            "val_cc0_count": sum(1 for _ in iter_jsonl_records(base_val)),
        },
        "outputs": {
            "train_v2": str(out_train_v2.relative_to(ROOT)),
            "val_v2": str(out_val_v2.relative_to(ROOT)),
            "eval_phase10": str(p10_eval.relative_to(ROOT)),
        },
        "coverage": {
            "train_v2": _coverage(train_objs),
            "val_v2": _coverage(val_objs),
            "eval_phase10": _coverage(eval_objs),
        },
        "three_way_leakage": leakage,
        "all_zero_leakage": all(v == 0 for v in leakage.values()),
        "phase10_keyword_audit": p10_kw_audit,
        "all_phase10_keywords_aligned": all(
            len(v["mismatches"]) == 0 for v in p10_kw_audit.values()
        ),
    }
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["all_zero_leakage"]:
        raise RuntimeError(f"Instruction split leakage detected: {leakage}")
    if not report["all_phase10_keywords_aligned"]:
        raise RuntimeError(f"Phase 10 keyword mismatches detected: {p10_kw_audit}")
    if report["coverage"]["train_v2"]["missing_categories"]:
        raise RuntimeError(
            f"train_v2 missing categories: {report['coverage']['train_v2']['missing_categories']}"
        )
    if report["coverage"]["val_v2"]["missing_categories"]:
        raise RuntimeError(
            f"val_v2 missing categories: {report['coverage']['val_v2']['missing_categories']}"
        )
    return report


def _check_stale_v2_manifest_rejected(shards_dir: Path, tokenizer: BrainstineTokenizer) -> Dict[str, Any]:
    """Prove verify_pretraining_dataset rejects a stale v2 manifest against a v3 tokenizer."""
    with tempfile.TemporaryDirectory() as tmp:
        stale_dir = Path(tmp) / "stale_shards"
        shutil.copytree(shards_dir, stale_dir)
        manifest_path = stale_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("tokenizer", {})["format_version"] = 2
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            verify_pretraining_dataset(
                stale_dir,
                tokenizer=tokenizer,
                require_documented_permissions=False,
                check_leakage=False,
            )
            return {"rejected": False, "error": None}
        except DatasetError as exc:
            return {"rejected": True, "error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 10 Brainstine corpus and v3 shards.")
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Offline mode: skip Wikimedia API fetches and use existing local snapshots only.",
    )
    parser.add_argument(
        "--register",
        type=Path,
        default=ROOT / "data" / "registry" / "brainstine_source_register.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "corpus_phase10",
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--tokens-per-shard", type=int, default=32768)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-delay", type=float, default=0.2)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    staged_dir = out_dir / "staged"
    shards_dir = out_dir / "shards"
    staged_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load source approval register.
    register = SourceRegister.load(args.register)
    print(
        f"[register] Loaded {len(register.entries)} sources: "
        f"{len(register.list_entries('APPROVED'))} APPROVED, "
        f"{len(register.list_entries('REJECTED'))} REJECTED, "
        f"{len(register.list_entries('NEEDS_MANUAL_REVIEW'))} NEEDS_MANUAL_REVIEW."
    )

    simple_entry = register.get("simple_wikipedia_en")
    wikibooks_entry = register.get("wikibooks_en")
    wiki_entry = register.get("wikipedia_en")
    general_entry = register.get("brainstine_general_cc0")

    # 2. Pre-flight DownloadPlan resource checks.
    plans = [
        build_download_plan(
            simple_entry,
            target_dir=ROOT / "data" / "knowledge_open",
            expected_download_bytes=simple_entry.estimated_download_bytes or 1_500_000,
            expected_extracted_bytes=simple_entry.estimated_extracted_bytes or 1_000_000,
            estimated_usable_text_bytes=900_000,
            max_download_bytes=15 * 1024 * 1024,
            sampling_strategy=f"{len(SIMPLE_WIKIPEDIA_CATALOG)} curated educational articles via MediaWiki API",
        ),
        build_download_plan(
            wikibooks_entry,
            target_dir=ROOT / "data" / "knowledge_open",
            expected_download_bytes=wikibooks_entry.estimated_download_bytes or 1_200_000,
            expected_extracted_bytes=wikibooks_entry.estimated_extracted_bytes or 800_000,
            estimated_usable_text_bytes=600_000,
            max_download_bytes=15 * 1024 * 1024,
            sampling_strategy=f"{len(WIKIBOOKS_CATALOG)} curated open-textbook overview chapters via MediaWiki API",
        ),
    ]
    for plan in plans:
        print(
            f"[plan] {plan.source_id}: decision={plan.approval_decision}, "
            f"est_dl={plan.expected_download_bytes:,}B, cap={plan.max_download_bytes:,}B, "
            f"free={plan.available_disk_bytes:,}B, within_limits={plan.within_limits}"
        )
        if not plan.within_limits:
            raise RuntimeError(f"Download plan blocked for {plan.source_id}: {plan.blockers}")

    # 3. Optional polite bounded Wikimedia API fetches.
    fetch_reports: Dict[str, Any] = {}
    simple_snapshot = ROOT / "data" / "knowledge_open" / "simple_wikipedia_cc_by_sa_4.jsonl"
    wikibooks_snapshot = ROOT / "data" / "knowledge_open" / "wikibooks_cc_by_sa_4.jsonl"
    if not args.no_fetch:
        print(f"[fetch] Fetching Simple English Wikipedia ({len(SIMPLE_WIKIPEDIA_CATALOG)} titles)...")
        simple_adapter = WikimediaAPIAdapter(
            simple_entry,
            api_endpoint="https://simple.wikipedia.org/w/api.php",
            max_total_bytes=8 * 1024 * 1024,
            request_delay_sec=args.request_delay,
        )
        s_rep, s_bytes = simple_adapter.fetch_catalog(
            SIMPLE_WIKIPEDIA_CATALOG,
            output_jsonl=simple_snapshot,
            batch_size=20,
            intro_only=True,
            resume_existing_jsonl=True,
            min_chars=250,
        )
        fetch_reports["simple_wikipedia_en"] = {
            "report": s_rep.to_dict(),
            "downloaded_bytes": s_bytes,
            "snapshot": str(simple_snapshot.relative_to(ROOT)),
        }
        print(
            f"[fetch] simple_wikipedia_en: accepted={s_rep.records_accepted}, "
            f"skipped_dup={s_rep.records_skipped_duplicate}, bytes={s_bytes:,}, errors={len(s_rep.errors)}"
        )

        print(f"[fetch] Fetching English Wikibooks ({len(WIKIBOOKS_CATALOG)} titles)...")
        wb_adapter = WikimediaAPIAdapter(
            wikibooks_entry,
            api_endpoint="https://en.wikibooks.org/w/api.php",
            max_total_bytes=8 * 1024 * 1024,
            request_delay_sec=args.request_delay,
        )
        wb_rep, wb_bytes = wb_adapter.fetch_catalog(
            WIKIBOOKS_CATALOG,
            output_jsonl=wikibooks_snapshot,
            batch_size=20,
            intro_only=True,
            resume_existing_jsonl=True,
            min_chars=250,
        )
        fetch_reports["wikibooks_en"] = {
            "report": wb_rep.to_dict(),
            "downloaded_bytes": wb_bytes,
            "snapshot": str(wikibooks_snapshot.relative_to(ROOT)),
        }
        print(
            f"[fetch] wikibooks_en: accepted={wb_rep.records_accepted}, "
            f"skipped_dup={wb_rep.records_skipped_duplicate}, bytes={wb_bytes:,}, errors={len(wb_rep.errors)}"
        )
    else:
        print("[fetch] Skipped (--no-fetch offline mode).")

    # 4. Stream all approved local snapshots through LocalJSONLAdapter with shared dedup ledger.
    source_inputs = [
        (general_entry, ROOT / "data" / "pretraining" / "brainstine_general_cc0.jsonl"),
        (wiki_entry, ROOT / "data" / "knowledge_open" / "wikipedia_cc_by_sa_4.jsonl"),
    ]
    if simple_snapshot.is_file():
        source_inputs.append((simple_entry, simple_snapshot))
    if wikibooks_snapshot.is_file():
        source_inputs.append((wikibooks_entry, wikibooks_snapshot))

    seen_hashes: Set[bytes] = set()
    ingest_reports: Dict[str, AdapterIngestReport] = {}
    staged_files: List[Path] = []
    rejected_by_source: Dict[str, int] = {}
    dup_by_source: Dict[str, int] = {}

    for entry, snap_path in source_inputs:
        adapter = LocalJSONLAdapter(entry)
        staged_out = staged_dir / f"{entry.source_id}.jsonl"
        rep = adapter.ingest_file(
            input_jsonl=snap_path,
            output_jsonl=staged_out,
            seen_hashes=seen_hashes,
            strict_license=False,
        )
        ingest_reports[entry.source_id] = rep
        staged_files.append(staged_out)
        rejected_by_source[entry.source_id] = (
            rep.records_rejected_license
            + rep.records_rejected_provenance
            + rep.records_rejected_malformed
        )
        dup_by_source[entry.source_id] = rep.records_skipped_duplicate
        print(
            f"[ingest] {entry.source_id}: read={rep.records_read}, accepted={rep.records_accepted}, "
            f"dup={rep.records_skipped_duplicate}, rej_lic={rep.records_rejected_license}, "
            f"rej_prov={rep.records_rejected_provenance}, rej_bad={rep.records_rejected_malformed}"
        )

    ledger_path = out_dir / "seen_hashes.txt"
    save_seen_hashes(ledger_path, seen_hashes)

    combined_raw = out_dir / "combined_raw.jsonl"
    tmp_raw = combined_raw.with_name(f".{combined_raw.name}.tmp")
    with tmp_raw.open("w", encoding="utf-8") as out_f:
        for sf in staged_files:
            with sf.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    if line.strip():
                        out_f.write(line)
    tmp_raw.replace(combined_raw)

    # 5. Enhanced structure-preserving cleaning + MinHash deduplication.
    combined_cleaned = out_dir / "combined_cleaned.jsonl"
    clean_stats, clean_summary = clean_corpus_stream_enhanced(
        combined_raw,
        combined_cleaned,
        min_words=8,
        strip_boilerplate=True,
        convert_wiki_headings=True,
    )
    print(
        f"[clean] seen={clean_stats.total_seen}, kept={clean_stats.kept}, "
        f"boilerplate_stripped={clean_summary['boilerplate_stripped_docs']}, "
        f"nav_lines_removed={clean_summary['nav_lines_removed_total']}, "
        f"headings_normalized={clean_summary['headings_normalized_total']}"
    )

    combined_deduped = out_dir / "combined_deduped.jsonl"
    dedup_stats = deduplicate_corpus_stream(
        combined_cleaned,
        combined_deduped,
        config=DeduplicationConfig(enable_exact=True, enable_near=True, jaccard_threshold=0.85),
    )
    print(
        f"[dedup] seen={dedup_stats.total_seen}, kept={dedup_stats.kept}, "
        f"exact_dups={dedup_stats.exact_duplicates}, near_dups={dedup_stats.near_duplicates}"
    )

    # 6. Train authoritative BrainstineTokenizer v3 on the cleaned deduplicated corpus.
    print(f"[tokenizer] Training BrainstineTokenizer v3 (vocab_size={args.vocab_size}, byte_fallback=True)...")
    texts = [str(r["text"]) for r in iter_jsonl_records(combined_deduped)]
    tokenizer = BrainstineTokenizer.train(
        texts,
        vocab_size=args.vocab_size,
        byte_fallback=True,
    )
    tok_path = out_dir / "tokenizer_v3.json"
    tokenizer.save(tok_path)
    print(
        f"[tokenizer] Saved {tok_path.relative_to(ROOT)}: format_version={tokenizer.format_version}, "
        f"vocab_size={tokenizer.vocab_size}, vocab_sha256={tokenizer.vocab_sha256}"
    )

    # 7. Build verified v3 binary shards + manifests.
    if shards_dir.exists():
        shutil.rmtree(shards_dir)
    dataset_registry = register.to_dataset_registry()
    shard_build = build_shards_from_doc_jsonl(
        input_jsonl=combined_deduped,
        tokenizer=tokenizer,
        output_dir=shards_dir,
        tokens_per_shard=args.tokens_per_shard,
        val_fraction=args.val_fraction,
        seed=args.seed,
        registry=dataset_registry,
    )
    print(
        f"[shards] Built {shards_dir.relative_to(ROOT)}: "
        f"train_docs={shard_build['train_documents']}, val_docs={shard_build['val_documents']}, "
        f"overlap={shard_build['overlap_documents']}"
    )

    # 8. Verify dataset directory, leakage, pretraining verifier, and stale v2 rejection.
    model_cfg = BrainstineConfig.colab_starter(vocab_size=tokenizer.vocab_size)
    dir_validation = validate_dataset_dir(
        shards_dir,
        expected_vocab_size=model_cfg.vocab_size,
        verify_checksums=True,
        verify_token_bounds=True,
    )
    leakage_report = check_split_leakage(shards_dir, fail_on_doc_overlap=True)
    pretrain_verify = verify_pretraining_dataset(
        shards_dir,
        tokenizer=tokenizer,
        model_config=model_cfg,
        registry=dataset_registry,
        require_documented_permissions=True,
        check_leakage=True,
        require_eos_boundaries=True,
        verify_checksums=True,
    )
    stale_v2_check = _check_stale_v2_manifest_rejected(shards_dir, tokenizer)
    print(
        f"[verify] valid={dir_validation['valid']}, leakage={leakage_report['leakage_detected']}, "
        f"doc_overlap={leakage_report['doc_overlap_count']}, "
        f"pretrain_verified={pretrain_verify['verified']}, "
        f"stale_v2_rejected={stale_v2_check['rejected']}"
    )

    # 9. Build & audit combined Phase 10 v2 instruction splits (originals untouched).
    inst_report = _build_and_audit_instruction_splits(out_dir / "instruction_coverage_report.json")
    print(
        f"[instruction] train_v2={inst_report['coverage']['train_v2']['categories_covered']}/20 "
        f"({inst_report['coverage']['train_v2']['total']} examples), "
        f"val_v2={inst_report['coverage']['val_v2']['categories_covered']}/20 "
        f"({inst_report['coverage']['val_v2']['total']} examples), "
        f"eval_phase10={inst_report['coverage']['eval_phase10']['total']} examples, "
        f"zero_leakage={inst_report['all_zero_leakage']}, "
        f"keywords_ok={inst_report['all_phase10_keywords_aligned']}"
    )

    # 10. Exact composition + milestone + ingest + verification reports.
    comp_report = compute_corpus_composition_report(
        dataset_dir=shards_dir,
        tokenizer=tokenizer,
        source_register=register,
        rejected_records_by_source=rejected_by_source,
        duplicate_counts_by_source=dup_by_source,
    )
    (out_dir / "corpus_composition_report.json").write_text(
        json.dumps(comp_report, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "corpus_composition_report.md").write_text(
        render_composition_report_markdown(comp_report), encoding="utf-8"
    )

    ingest_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "offline_mode": bool(args.no_fetch),
        "download_plans": [p.to_dict() for p in plans],
        "fetch_reports": fetch_reports,
        "local_adapter_reports": {k: v.to_dict() for k, v in ingest_reports.items()},
        "cleaning_stats": {
            **clean_stats.to_dict(),
            **clean_summary,
        },
        "dedup_stats": {
            "total_seen": dedup_stats.total_seen,
            "kept": dedup_stats.kept,
            "exact_duplicates": dedup_stats.exact_duplicates,
            "near_duplicates": dedup_stats.near_duplicates,
        },
        "seen_hashes_ledger": str(ledger_path.relative_to(ROOT)),
        "seen_hashes_count": len(seen_hashes),
    }
    (out_dir / "source_ingest_report.json").write_text(
        json.dumps(ingest_payload, indent=2) + "\n", encoding="utf-8"
    )

    verify_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validate_dataset_dir": dir_validation,
        "check_split_leakage": leakage_report,
        "verify_pretraining_dataset": pretrain_verify,
        "stale_v2_manifest_rejected": stale_v2_check,
        "tokenizer_v3_path": str(tok_path.relative_to(ROOT)),
        "tokenizer_format_version": tokenizer.format_version,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "colab_starter_vocab_size": model_cfg.vocab_size,
    }
    (out_dir / "verification_report.json").write_text(
        json.dumps(verify_payload, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"[DONE] Exact train tokens: {comp_report['train_tokens_exact']:,} | "
        f"val tokens: {comp_report['val_tokens_exact']:,} | "
        f"total: {comp_report['total_tokens_exact']:,}"
    )
    print(
        f"[DONE] Milestone 100k reached: "
        f"{comp_report['milestones']['milestone_100,000_tokens']['reached']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
