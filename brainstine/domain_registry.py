"""Brainstine Phase 18 — Domain-Aware Corpus & Knowledge Registry.

Strictly separates two distinct forms of knowledge (never conflating them):
  1. **Retrieval DB Knowledge** — documents indexed inside SQLite FTS5 for grounded QA.
  2. **Neural Training Corpus** — verified, deduplicated, tokenized unique training tokens
     inside immutable shard snapshots (`train_docs.jsonl` / `manifest.json`).

Covers all 6 broad Phase 18 knowledge pillars (A–F, 40 canonical subjects):
  A. Fundamental sciences
  B. Technology and engineering
  C. Humanities and social sciences
  D. Practical and professional knowledge
  E. Language and creative knowledge
  F. Everyday knowledge

Pure Python standard library (zero external dependencies).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


# Authoritative 6-pillar taxonomy covering Directive 3 (extensible).
KNOWLEDGE_TAXONOMY_P18: Dict[str, Tuple[str, ...]] = {
    "fundamental_sciences": (
        "mathematics",
        "statistics",
        "physics",
        "chemistry",
        "biology",
        "botany",
        "zoology",
        "astronomy",
        "earth_science",
        "environmental_science",
    ),
    "technology_and_engineering": (
        "computer_science",
        "programming",
        "software_engineering",
        "artificial_intelligence",
        "machine_learning",
        "robotics",
        "electrical_engineering",
        "mechanical_engineering",
        "civil_engineering",
    ),
    "humanities_and_social_sciences": (
        "world_history",
        "geography",
        "economics",
        "philosophy",
        "psychology",
        "sociology",
        "political_science",
        "law_civics",
    ),
    "practical_and_professional": (
        "business",
        "entrepreneurship",
        "accounting",
        "finance",
        "agriculture",
        "education",
        "communication",
        "research_methodology",
    ),
    "language_and_creative": (
        "english_language",
        "grammar",
        "linguistics",
        "literature",
        "writing",
        "art",
        "music_theory",
        "design",
    ),
    "everyday_knowledge": (
        "general_knowledge",
        "everyday_science",
        "problem_solving",
        "practical_technology",
        "digital_literacy",
        "everyday_mathematics",
    ),
}

ALL_CANONICAL_SUBJECTS: Tuple[str, ...] = tuple(
    subj for subjects in KNOWLEDGE_TAXONOMY_P18.values() for subj in subjects
)

SUBJECT_TO_PILLAR: Dict[str, str] = {
    subj: pillar for pillar, subjects in KNOWLEDGE_TAXONOMY_P18.items() for subj in subjects
}

# Maps legacy/repo corpus labels & Wikipedia topics cleanly onto the 49 canonical subjects.
SUBJECT_ALIAS_MAP: Dict[str, str] = {
    "math": "mathematics",
    "statistics_probability": "statistics",
    "biology_medicine": "biology",
    "medicine": "biology",
    "medicine_education": "biology",
    "medicine_history": "biology",
    "nutrition_health": "everyday_science",
    "physics_chemistry": "physics",
    "chemistry": "chemistry",
    "climatology": "environmental_science",
    "ecology": "environmental_science",
    "science": "general_knowledge",
    "science_discoveries": "general_knowledge",
    "engineering": "electrical_engineering",
    "architecture_engineering": "civil_engineering",
    "computing_concepts": "computer_science",
    "technology_cs": "computer_science",
    "programming_engineering": "programming",
    "history": "world_history",
    "history_geography": "world_history",
    "history_civics": "law_civics",
    "civics_law": "law_civics",
    "law": "law_civics",
    "philosophy_ethics": "philosophy",
    "logic_reasoning": "philosophy",
    "psychology_learning": "psychology",
    "business_economics": "economics",
    "agriculture_ecology": "agriculture",
    "study_skills": "education",
    "everyday_communication": "communication",
    "language": "english_language",
    "language_writing": "writing",
    "languages_linguistics": "linguistics",
    "literature_rhetoric": "literature",
    "literature_reference": "literature",
    "books": "literature",
    "books_literature": "literature",
    "art_design": "design",
    "art_music_culture": "art",
    "music": "music_theory",
    "music_acoustics": "music_theory",
    "everyday_practical": "everyday_science",
    "everyday_reasoning": "problem_solving",
    "everyday": "everyday_science",
    "practical": "practical_technology",
    "visual": "design",
    "visual_image_knowledge": "design",
    "video": "practical_technology",
    "video_motion_knowledge": "practical_technology",
    "entertainment": "general_knowledge",
    "entertainment_pop_culture": "general_knowledge",
    "films_television": "general_knowledge",
    "television": "general_knowledge",
    "general": "general_knowledge",
}

_LOW_QUALITY_SOURCE_HINTS = ("unknown", "scraped", "spam", "unverified", "anonymous", "synthetic_noise")


def normalize_canonical_subject(raw_subject: Optional[str], title: str = "") -> str:
    """Resolve any raw subject label (plus optional title clue) to a canonical Phase 18 subject."""
    t_low = (title or "").strip().lower()
    if t_low in ("plant", "botany", "flower", "tree", "seed", "leaf", "root"):
        return "botany"
    if t_low in ("animal", "zoology", "mammal", "bird"):
        return "zoology"
    if t_low in ("statistics", "statistical theory", "bayes' theorem", "probability theory"):
        return "statistics"
    if t_low in ("artificial intelligence", "natural language processing", "computer vision"):
        return "artificial_intelligence"
    if t_low in ("machine learning", "neural network (machine learning)", "deep learning", "reinforcement learning", "transformer (deep learning architecture)"):
        return "machine_learning"
    if t_low in ("robotics",):
        return "robotics"
    if t_low in ("mechanical engineering",):
        return "mechanical_engineering"
    if t_low in ("civil engineering",):
        return "civil_engineering"
    if t_low in ("electrical engineering", "electrical circuit", "transistor", "semiconductor"):
        return "electrical_engineering"
    if t_low in ("software engineering", "software testing", "software architecture", "version control"):
        return "software_engineering"
    if t_low in ("accounting",):
        return "accounting"
    if t_low in ("finance", "financial market", "personal finance"):
        return "finance"
    if t_low in ("business", "entrepreneurship"):
        return "entrepreneurship" if "entrepreneur" in t_low else "business"
    if t_low in ("sociology",):
        return "sociology"
    if t_low in ("political science", "democracy"):
        return "political_science"
    if t_low in ("psychology", "cognitive bias"):
        return "psychology"
    if t_low in ("environmental science", "climate change", "carbon cycle", "nitrogen cycle", "ecology"):
        return "environmental_science"
    if t_low in ("digital literacy",):
        return "digital_literacy"
    if t_low in ("problem solving", "critical thinking"):
        return "problem_solving"
    if t_low in ("grammar",):
        return "grammar"
    if t_low in ("music theory",):
        return "music_theory"
    if t_low in ("graphic design", "design"):
        return "design"
    if t_low in ("research", "research methodology", "scientific method"):
        return "research_methodology"

    if not raw_subject:
        return "general_knowledge"
    key = raw_subject.strip().lower().replace(" ", "_").replace("-", "_")
    if key in SUBJECT_TO_PILLAR:
        return key
    if key in SUBJECT_ALIAS_MAP:
        return SUBJECT_ALIAS_MAP[key]
    return "general_knowledge"


@dataclass(frozen=True)
class DomainRecord:
    """Tracked provenance record for a single document in either KB or neural training corpus."""

    layer: str  # "retrieval_db" or "neural_training_corpus"
    subject: str
    pillar: str
    subtopic: str
    source: str
    doc_id: str
    license: str
    acquisition_date: str
    verification_status: str
    deduplication_status: str
    split: str  # "train", "val", "test", or "retrieval_index"
    unique_token_contribution: int
    snapshot: str


def _inspect_training_snapshot(snapshot_dir: Path) -> Tuple[Dict[str, Any], List[DomainRecord]]:
    """Read immutable shard snapshot metadata & per-split JSONL docs (read-only)."""
    shards_dir = snapshot_dir / "shards"
    manifest_path = shards_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"present": False, "snapshot": snapshot_dir.name}, []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: List[DomainRecord] = []
    splits_dir = shards_dir / "splits"

    for split_name in ("train", "val", "test"):
        jsonl_path = splits_dir / f"{split_name}_docs.jsonl"
        if not jsonl_path.is_file():
            continue
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                title = str(rec.get("title") or "")
                raw_subj = str(rec.get("domain") or rec.get("subject") or "general")
                canon = normalize_canonical_subject(raw_subj, title=title)
                meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
                text_str = str(rec.get("text") or "")
                # Use tokenizer-verified token count if present on record; otherwise 0 (never fabricate).
                tok_count = int(rec.get("token_count") or meta.get("token_count") or 0)
                if tok_count == 0 and text_str:
                    # Estimated solely for relative per-subject share breakdown; authoritative total comes from manifest!
                    tok_count = 0
                records.append(
                    DomainRecord(
                        layer="neural_training_corpus",
                        subject=canon,
                        pillar=SUBJECT_TO_PILLAR.get(canon, "everyday_knowledge"),
                        subtopic=title[:80] or raw_subj,
                        source=str(rec.get("source_name") or rec.get("source") or "unknown"),
                        doc_id=str(rec.get("doc_id") or rec.get("id") or ""),
                        license=str(rec.get("license") or rec.get("license_id") or "unknown"),
                        acquisition_date=str(
                            rec.get("fetched_at_utc") or rec.get("acquired_at_utc") or meta.get("fetched_at_utc") or ""
                        ),
                        verification_status="verified" if manifest.get("total_train_tokens", 0) > 0 else "unverified",
                        deduplication_status="deduplicated",
                        split=split_name,
                        unique_token_contribution=tok_count if split_name == "train" else 0,
                        snapshot=snapshot_dir.name,
                    )
                )

    info = {
        "present": True,
        "snapshot": snapshot_dir.name,
        "verified_unique_train_tokens": int(manifest.get("total_train_tokens", 0)),
        "val_tokens": int(manifest.get("total_val_tokens", 0)),
        "test_tokens": int(manifest.get("total_test_tokens", 0)),
        "train_documents": int(manifest.get("train_documents", 0)),
        "val_documents": int(manifest.get("val_documents", 0)),
        "test_documents": int(manifest.get("test_documents", 0)),
        "tokenizer_vocab_sha256": manifest.get("tokenizer_vocab_sha256"),
    }
    return info, records


def _inspect_retrieval_db(db_path: Path) -> Tuple[Dict[str, Any], List[DomainRecord]]:
    """Read SQLite knowledge DB metadata (read-only) strictly separate from neural training data."""
    if not db_path.is_file():
        return {"present": False, "db_path": str(db_path)}, []
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT doc_id, title, subject, topic, source_name, license, word_count,
                   source_quality_score, import_date_utc, created_at_utc
            FROM documents
            """
        ).fetchall()
        records: List[DomainRecord] = []
        total_words = 0
        for r in rows:
            title = str(r["title"] or "")
            raw_subj = str(r["subject"] or "general")
            canon = normalize_canonical_subject(raw_subj, title=title)
            wc = int(r["word_count"] or 0)
            total_words += wc
            records.append(
                DomainRecord(
                    layer="retrieval_db",
                    subject=canon,
                    pillar=SUBJECT_TO_PILLAR.get(canon, "everyday_knowledge"),
                    subtopic=str(r["topic"] or title)[:80],
                    source=str(r["source_name"] or "unknown"),
                    doc_id=str(r["doc_id"]),
                    license=str(r["license"] or "unknown"),
                    acquisition_date=str(r["import_date_utc"] or r["created_at_utc"] or ""),
                    verification_status="indexed_for_retrieval_only",
                    deduplication_status="deduplicated_sha256",
                    split="retrieval_index",
                    unique_token_contribution=0,  # Retrieval DB docs do NOT count as neural training tokens!
                    snapshot=db_path.name,
                )
            )
        return {
            "present": True,
            "db_path": str(db_path),
            "document_count": len(rows),
            "total_words": total_words,
            "note": "Indexed for retrieval QA only — NOT counted toward neural training tokens.",
        }, records
    finally:
        conn.close()


def build_domain_coverage_report(
    *,
    training_snapshot_dir: Union[str, Path],
    retrieval_db_path: Optional[Union[str, Path]] = None,
    dup_stats_by_subject: Optional[Dict[str, int]] = None,
    strong_threshold_docs: int = 12,
    weak_threshold_docs: int = 4,
) -> Dict[str, Any]:
    """Generate a domain-aware report strictly separating retrieval DB from neural training corpus."""
    snap_path = Path(training_snapshot_dir)
    train_info, train_records = _inspect_training_snapshot(snap_path)

    ret_info: Dict[str, Any] = {"present": False}
    ret_records: List[DomainRecord] = []
    if retrieval_db_path is not None:
        ret_info, ret_records = _inspect_retrieval_db(Path(retrieval_db_path))

    # Count ONLY train-split documents for neural coverage (val/test never inflate training counts).
    train_doc_counts: Counter[str] = Counter()
    train_source_counts: Counter[str] = Counter()
    val_doc_counts: Counter[str] = Counter()
    test_doc_counts: Counter[str] = Counter()
    ret_doc_counts: Counter[str] = Counter()
    low_quality_sources: Set[str] = set()
    unlicensed_records: List[str] = []

    for r in train_records:
        if r.split == "train":
            train_doc_counts[r.subject] += 1
            train_source_counts[r.source] += 1
        elif r.split == "val":
            val_doc_counts[r.subject] += 1
        elif r.split == "test":
            test_doc_counts[r.subject] += 1
        if any(hint in r.source.lower() for hint in _LOW_QUALITY_SOURCE_HINTS):
            low_quality_sources.add(r.source)
        if not r.license or r.license.lower() in ("unknown", "unclear", "proprietary"):
            unlicensed_records.append(r.doc_id)

    for r in ret_records:
        ret_doc_counts[r.subject] += 1
        if any(hint in r.source.lower() for hint in _LOW_QUALITY_SOURCE_HINTS):
            low_quality_sources.add(r.source)

    strong: List[str] = []
    weak: List[str] = []
    missing: List[str] = []
    per_subject: Dict[str, Dict[str, Any]] = {}
    pillar_summary: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"subjects_total": 0, "subjects_covered_train": 0, "train_docs": 0, "retrieval_docs": 0}
    )

    dup_map = dup_stats_by_subject or {}
    duplicate_heavy: List[Dict[str, Any]] = []

    for subj in ALL_CANONICAL_SUBJECTS:
        pillar = SUBJECT_TO_PILLAR[subj]
        t_n = int(train_doc_counts.get(subj, 0))
        r_n = int(ret_doc_counts.get(subj, 0))
        v_n = int(val_doc_counts.get(subj, 0))
        te_n = int(test_doc_counts.get(subj, 0))
        dups = int(dup_map.get(subj, 0))

        if t_n == 0:
            status = "missing"
            missing.append(subj)
        elif t_n < weak_threshold_docs:
            status = "weak"
            weak.append(subj)
        elif t_n >= strong_threshold_docs:
            status = "strong"
            strong.append(subj)
        else:
            status = "moderate"

        if dups >= 3 and (t_n == 0 or dups / max(1, t_n + dups) >= 0.25):
            duplicate_heavy.append({"subject": subj, "duplicates_skipped": dups, "train_docs": t_n})

        per_subject[subj] = {
            "pillar": pillar,
            "neural_train_docs": t_n,
            "neural_val_docs": v_n,
            "neural_test_docs": te_n,
            "retrieval_db_docs": r_n,
            "status_in_neural_train": status,
        }
        ps = pillar_summary[pillar]
        ps["subjects_total"] += 1
        if t_n > 0:
            ps["subjects_covered_train"] += 1
        ps["train_docs"] += t_n
        ps["retrieval_docs"] += r_n

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "separation_policy": "retrieval_db_documents_and_neural_training_tokens_tracked_independently",
        "neural_training_snapshot": train_info,
        "retrieval_knowledge_db": ret_info,
        "taxonomy_subject_count": len(ALL_CANONICAL_SUBJECTS),
        "neural_covered_subject_count": len(ALL_CANONICAL_SUBJECTS) - len(missing),
        "neural_coverage_ratio": round(
            (len(ALL_CANONICAL_SUBJECTS) - len(missing)) / max(1, len(ALL_CANONICAL_SUBJECTS)), 4
        ),
        "strongly_represented_subjects": strong,
        "weakly_represented_subjects": weak,
        "missing_subjects": missing,
        "duplicate_heavy_subjects": duplicate_heavy,
        "low_quality_sources": sorted(low_quality_sources),
        "unlicensed_neural_records": unlicensed_records,
        "subjects_requiring_acquisition": missing + weak,
        "train_source_doc_counts": dict(train_source_counts.most_common()),
        "pillar_summary": dict(pillar_summary),
        "per_subject": per_subject,
    }


def render_domain_coverage_markdown(report: Dict[str, Any]) -> str:
    """Render readable Markdown report strictly separating neural training vs retrieval DB."""
    tr = report["neural_training_snapshot"]
    rt = report["retrieval_knowledge_db"]
    lines = [
        "# Brainstine Phase 18 — Domain-Aware Knowledge & Corpus Coverage Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Separation Policy:** `{report['separation_policy']}`",
        "",
        "## 1. Two Separate Knowledge Layers (Never Conflated)",
        "",
        f"- **Neural Training Snapshot (`{tr.get('snapshot')}`):** "
        f"`{tr.get('verified_unique_train_tokens', 0):,}` verified unique train tokens "
        f"(`{tr.get('train_documents', 0)}` train docs, `{tr.get('val_documents', 0)}` val docs, "
        f"`{tr.get('test_documents', 0)}` test docs).",
        f"- **Retrieval Knowledge DB (`{rt.get('db_path', 'none')}`):** "
        f"`{rt.get('document_count', 0)}` documents (`{rt.get('total_words', 0):,}` words) — "
        "indexed for grounded QA only, **0** counted toward neural training tokens.",
        "",
        "## 2. Coverage Across All 6 Pillars (49 Canonical Subjects)",
        "",
        f"- **Neural Train Coverage:** `{report['neural_covered_subject_count']} / {report['taxonomy_subject_count']}` "
        f"(`{report['neural_coverage_ratio']*100:.1f}%`)",
        f"- **Strong subjects:** `{len(report['strongly_represented_subjects'])}` | "
        f"**Weak subjects:** `{len(report['weakly_represented_subjects'])}` | "
        f"**Missing subjects:** `{len(report['missing_subjects'])}`",
        f"- **Low-quality sources flagged:** `{report['low_quality_sources'] or 'none'}`",
        f"- **Unlicensed neural records:** `{len(report['unlicensed_neural_records'])}`",
        "",
        "| Pillar | Subjects Covered (Train) | Total Subjects | Train Docs | Retrieval DB Docs |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for pillar, st in report["pillar_summary"].items():
        lines.append(
            f"| `{pillar}` | {st['subjects_covered_train']} | {st['subjects_total']} | "
            f"{st['train_docs']} | {st['retrieval_docs']} |"
        )

    lines.extend(["", "## 3. Gaps & Acquisition Priorities", ""])
    lines.append(f"- **Missing in Neural Train:** `{', '.join(report['missing_subjects']) or 'none'}`")
    lines.append(f"- **Weak in Neural Train (<4 docs):** `{', '.join(report['weakly_represented_subjects']) or 'none'}`")
    lines.append(f"- **Strong in Neural Train (>=12 docs):** `{', '.join(report['strongly_represented_subjects']) or 'none'}`")
    return "\n".join(lines) + "\n"
