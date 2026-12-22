#!/usr/bin/env python3
"""Rebuild data/brainstine_knowledge.db from verified local open-license JSONL sources.

Uses Brainstine's real KnowledgeDatabase & provenance/license validation.
Ingests canonical English Wikipedia (CC-BY-SA-4.0) first so exact title definitions
take priority, followed by Simple English Wikipedia, Wikibooks, and Phase 14 snapshots.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brainstine.knowledge import DuplicateDocumentError, KnowledgeDatabase

DB_PATH = ROOT / "data" / "brainstine_knowledge.db"
SRC_DIR = ROOT / "data" / "knowledge_open"

INGEST_PLAN = [
    ("wikipedia_cc_by_sa_4.jsonl", "wikipedia_en"),
    ("simple_wikipedia_cc_by_sa_4.jsonl", "simple_wikipedia_en"),
    ("wikibooks_cc_by_sa_4.jsonl", "wikibooks_en"),
    ("phase14_wikimedia_snapshot.jsonl", "wikimedia_phase14"),
]


def main() -> None:
    import os
    import sqlite3

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_db_path = DB_PATH.with_suffix(".db.rebuilding")
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{tmp_db_path}{suffix}")
        if p.exists():
            p.unlink()

    added = 0
    dups = 0
    errors = 0
    per_file: Dict[str, Dict[str, int]] = {}

    seen_canonical_titles: set[str] = set()
    with KnowledgeDatabase(tmp_db_path) as db:
        for fname, default_source in INGEST_PLAN:
            fpath = SRC_DIR / fname
            if not fpath.is_file():
                continue
            f_add = f_dup = f_err = 0
            with fpath.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        title = str(rec.get("title") or "").strip()
                        text = str(rec.get("text") or "").strip()
                        if not title or not text:
                            continue
                        norm_title = title.lower()
                        if fname != "wikipedia_cc_by_sa_4.jsonl" and norm_title in seen_canonical_titles:
                            f_dup += 1
                            dups += 1
                            continue
                        src_name = str(rec.get("source_name") or rec.get("source") or default_source)
                        if fname == "wikipedia_cc_by_sa_4.jsonl":
                            src_name = "wikipedia_en"
                            seen_canonical_titles.add(norm_title)
                        doc, status = db.add_document(
                            text,
                            title=title,
                            subject=str(rec.get("subject") or rec.get("domain") or "general"),
                            category_id=rec.get("category_id") or None,
                            topic=str(rec.get("topic") or title),
                            source_name=src_name,
                            source_url=str(rec.get("source_url") or "file://local"),
                            license=str(rec.get("license") or "CC-BY-SA-4.0"),
                            attribution=str(rec.get("attribution") or f"{src_name} contributors (CC-BY-SA-4.0)"),
                            author_publisher=str(rec.get("author_publisher") or src_name),
                            publication_date=str(rec.get("publication_date") or ""),
                            language=str(rec.get("language") or "en"),
                            skip_duplicates=True,
                        )
                        if doc is None or status != "added":
                            f_dup += 1
                            dups += 1
                        else:
                            f_add += 1
                            added += 1
                    except DuplicateDocumentError:
                        f_dup += 1
                        dups += 1
                    except Exception as exc:
                        f_err += 1
                        errors += 1
                        if f_err <= 3:
                            print(f"WARN {fname}: {type(exc).__name__}: {exc}")
            per_file[fname] = {"added": f_add, "duplicates": f_dup, "errors": f_err}

        # Supplement with distinct verified open-license docs from corpus_v2_20m across all 49 subjects
        # (never colliding with canonical wikipedia_en titles).
        corpus_train = ROOT / "data" / "corpus_v2_20m" / "splits" / "train_docs.jsonl"
        if corpus_train.is_file():
            per_subj_added: Dict[str, int] = {}
            c_add = c_dup = c_err = 0
            with corpus_train.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if c_add >= 105:
                        break
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        title = str(rec.get("title") or "").strip()
                        text = str(rec.get("text") or "").strip()
                        subj = str(rec.get("canonical_subject") or rec.get("subject") or "general")
                        if not title or not text or per_subj_added.get(subj, 0) >= 3:
                            continue
                        norm_title = title.lower()
                        if norm_title in seen_canonical_titles:
                            c_dup += 1
                            dups += 1
                            continue
                        # Skip bare definition titles that collide with core wikipedia_en concepts
                        if norm_title in {"science", "law", "fertilization", "photosynthesis", "television", "episode", "artificial intelligence", "mathematics", "computer", "scientific method", "plant"}:
                            c_dup += 1
                            dups += 1
                            continue
                        src_name = str(rec.get("source") or "corpus_v2_20m")
                        raw_lic = str(rec.get("license") or "CC-BY-SA-4.0").strip()
                        norm_lic = "Public-Domain" if raw_lic.lower() == "public domain" else raw_lic
                        doc, status = db.add_document(
                            text[:3500],
                            title=title,
                            subject=subj,
                            topic=title,
                            source_name=src_name,
                            source_url=str(rec.get("source_url") or "file://local"),
                            license=norm_lic,
                            attribution=str(rec.get("attribution") or f"{src_name} contributors"),
                            language="en",
                            skip_duplicates=True,
                        )
                        if doc is None or status != "added":
                            c_dup += 1
                            dups += 1
                        else:
                            seen_canonical_titles.add(norm_title)
                            per_subj_added[subj] = per_subj_added.get(subj, 0) + 1
                            c_add += 1
                            added += 1
                    except Exception as exc:
                        c_err += 1
                        errors += 1
                        if c_err <= 3:
                            print(f"WARN corpus_v2_20m_supplement: {type(exc).__name__}: {exc}")
            per_file["corpus_v2_20m_train_supplement"] = {"added": c_add, "duplicates": c_dup, "errors": c_err}

        stats = db.get_stats()

    chk_conn = sqlite3.connect(str(tmp_db_path))
    try:
        integrity = chk_conn.execute("PRAGMA integrity_check;").fetchall()
    finally:
        chk_conn.close()
    if integrity != [("ok",)]:
        raise RuntimeError(f"Rebuilt DB failed integrity check: {integrity}")

    for suffix in ("-wal", "-shm"):
        p = Path(f"{DB_PATH}{suffix}")
        if p.exists():
            p.unlink()
    os.replace(tmp_db_path, DB_PATH)

    report = {
        "rebuilt_at_utc": datetime.now(timezone.utc).isoformat(),
        "db_path": str(DB_PATH.relative_to(ROOT)),
        "integrity_check": "ok",
        "total_added": added,
        "total_duplicates_skipped": dups,
        "total_errors": errors,
        "per_file": per_file,
        "final_stats": stats,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

