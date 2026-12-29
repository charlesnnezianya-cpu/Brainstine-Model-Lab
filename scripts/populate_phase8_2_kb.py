"""Populate LIGHTNING's persistent SQLite FTS5/BM25+TF-IDF Knowledge DB from verified open JSONLs."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

from brainstine.knowledge import KnowledgeDatabase

OPEN_KNOWLEDGE_SOURCES = [
    {
        "path": Path("data/knowledge_open/wikipedia_cc_by_sa_4.jsonl"),
        "default_source_name": "wikipedia_en",
        "default_license": "CC-BY-SA-4.0",
        "default_attribution": "Wikipedia contributors, licensed under CC BY-SA 4.0",
    },
    {
        "path": Path("data/knowledge_open/phase14_wikimedia_snapshot.jsonl"),
        "default_source_name": "wikipedia_en",
        "default_license": "CC-BY-SA-4.0",
        "default_attribution": "Wikimedia contributors, licensed under CC BY-SA 4.0",
    },
    {
        "path": Path("data/knowledge_open/simple_wikipedia_cc_by_sa_4.jsonl"),
        "default_source_name": "simple_wikipedia_en",
        "default_license": "CC-BY-SA-4.0",
        "default_attribution": "Simple English Wikipedia contributors, licensed under CC BY-SA 4.0",
    },
    {
        "path": Path("data/knowledge_open/wikibooks_cc_by_sa_4.jsonl"),
        "default_source_name": "wikibooks_en",
        "default_license": "CC-BY-SA-4.0",
        "default_attribution": "Wikibooks contributors, licensed under CC BY-SA 4.0",
    },
]

ALLOWED_LICENSES = {
    "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-3.0", "CC-BY-SA-3.0",
    "ODC-By-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
    "ISC", "Public-Domain", "User-Provided-Permitted",
}

LICENSE_NORM = {
    "public domain": "Public-Domain",
    "public-domain": "Public-Domain",
    "cc by-sa 4.0": "CC-BY-SA-4.0",
    "cc-by-sa 4.0": "CC-BY-SA-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc by-sa 3.0": "CC-BY-SA-3.0",
    "cc-by-sa-3.0": "CC-BY-SA-3.0",
    "cc by 4.0": "CC-BY-4.0",
    "cc-by-4.0": "CC-BY-4.0",
    "cc0": "CC0-1.0",
    "cc0-1.0": "CC0-1.0",
    "mit": "MIT",
    "apache 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
}


def norm_lic(raw: object) -> str | None:
    s = str(raw or "").strip()
    if s in ALLOWED_LICENSES:
        return s
    cand = LICENSE_NORM.get(s.lower())
    return cand if cand in ALLOWED_LICENSES else None


FOUNDATIONAL_PRIORITY_TITLES = {
    "plant", "botany", "photosynthesis", "animal", "fungus", "bacteria",
    "mitosis", "meiosis", "ecosystem", "gravity", "atom", "molecule",
    "energy", "electricity", "magnetism", "solar system", "mercury (planet)",
    "algebra", "geometry", "trigonometry", "probability", "algorithm",
    "software architecture", "artificial intelligence", "machine learning",
    "psychology", "accounting", "digital literacy", "education", "evolution",
}


def _ingest_open_knowledge_bundle(db: KnowledgeDatabase) -> Dict[str, int]:
    added = 0
    skipped = 0
    for src_cfg in OPEN_KNOWLEDGE_SOURCES:
        fp = src_cfg["path"]
        if not fp.is_file():
            continue
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                text = str(rec.get("text") or "").strip()
                if len(text) < 20:
                    continue
                lic = norm_lic(rec.get("license")) or src_cfg["default_license"]
                raw_source = str(rec.get("source") or "").strip()
                if raw_source in ("wikipedia_en", "simple_wikipedia_en", "wikibooks_en"):
                    source_name = raw_source
                else:
                    source_name = src_cfg["default_source_name"]
                title = str(rec.get("title") or rec.get("doc_id") or "Untitled").strip()[:180]
                subject = str(rec.get("subject") or rec.get("domain") or "").strip() or None
                category_id = str(rec.get("category_id") or "").strip() or None
                topic = str(rec.get("topic") or title[:80]).strip()
                source_url = str(rec.get("source_url") or f"file://{fp}").strip()
                attribution = str(rec.get("attribution") or src_cfg["default_attribution"]).strip()
                doc_id = str(rec.get("doc_id") or "").strip() or None
                doc, status = db.add_document(
                    text,
                    title=title,
                    source_name=source_name,
                    license=lic,
                    attribution=attribution,
                    source_url=source_url,
                    subject=subject,
                    category_id=category_id,
                    topic=topic,
                    author_publisher=str(rec.get("author_publisher") or "").strip(),
                    publication_date=str(rec.get("publication_date") or "").strip(),
                    doc_id=doc_id,
                    file_path=str(fp),
                    skip_duplicates=True,
                )
                if status == "added" and doc is not None:
                    added += 1
                else:
                    skipped += 1
    return {"added": added, "skipped": skipped}


def populate(db_path: str = "data/brainstine_knowledge.db", limit: int = 250) -> None:
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    with KnowledgeDatabase(db_path) as db:
        bundle_res = _ingest_open_knowledge_bundle(db)

        train_path = Path("data/phase8_2/dedup/train_docs.jsonl")
        train_added = 0
        if train_path.is_file() and limit > 0:
            train_docs: List[Dict[str, Any]] = []
            with train_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    raw_text = str(d.get("text") or "")
                    train_docs.append({
                        "doc_id": d.get("doc_id"),
                        "title": d.get("title"),
                        "license": d.get("license"),
                        "domains": d.get("domains"),
                        "source": d.get("source"),
                        "source_file": d.get("source_file"),
                        "source_url": d.get("source_url"),
                        "text": raw_text[:4500],
                        "_full_len": len(raw_text),
                    })
            train_docs.sort(key=lambda d: str(d.get("doc_id") or d.get("title") or ""))

            selected = []
            seen_ids = set()
            seen_titles = set()
            for d in train_docs:
                t = str(d.get("title") or "").strip()
                tl = t.lower()
                if tl in FOUNDATIONAL_PRIORITY_TITLES and tl not in seen_titles and d["_full_len"] >= 300:
                    nl = norm_lic(d.get("license"))
                    if nl:
                        selected.append((d, nl))
                        seen_ids.add(d["doc_id"])
                        seen_titles.add(tl)

            for d in train_docs:
                if len(selected) >= limit:
                    break
                if d["doc_id"] in seen_ids or d["_full_len"] < 400:
                    continue
                nl = norm_lic(d.get("license"))
                if nl:
                    selected.append((d, nl))
                    seen_ids.add(d["doc_id"])

            for d, nl in selected[:limit]:
                doms = d.get("domains") or ["general"]
                subj = doms[0] if doms else "general"
                title = (d.get("title") or d.get("doc_id") or "Untitled Document").strip()[:180]
                doc, status = db.add_document(
                    d["text"][:4500],
                    title=title,
                    source_name="lightning_verified_corpus",
                    license=nl,
                    attribution=f"{d.get('source', 'LIGHTNING Verified Local Corpus')} ({nl})",
                    source_url=d.get("source_url") or f"file://{d.get('source_file', 'data/phase8_2/dedup/train_docs.jsonl')}",
                    subject=subj,
                    topic=title[:80],
                    doc_id=str(d["doc_id"]),
                    skip_duplicates=True,
                )
                if status == "added" and doc is not None:
                    train_added += 1

    conn = sqlite3.connect(db_path)
    try:
        docs_n = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunks_n = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        fts_n = int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
        print(
            f"KB verified: open_bundle_added={bundle_res['added']}, train_added={train_added}, "
            f"docs={docs_n}, chunks={chunks_n}, chunks_fts={fts_n}, fts_in_sync={chunks_n == fts_n}"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    populate()
