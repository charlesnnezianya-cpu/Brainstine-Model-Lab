"""Populate Brainstine's persistent SQLite FTS5/BM25+TF-IDF Knowledge DB from verified Phase 8.2 docs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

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


def populate(db_path: str = "data/brainstine_knowledge.db", limit: int = 250) -> None:
    train_path = Path("data/phase8_2/dedup/train_docs.jsonl")
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing deduplicated corpus: {train_path}")
    train_docs = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    selected = []
    seen_ids = set()
    seen_titles = set()
    # 1. Include foundational encyclopedic definitions first when present in train_docs
    for d in train_docs:
        t = str(d.get("title") or "").strip()
        tl = t.lower()
        if tl in FOUNDATIONAL_PRIORITY_TITLES and tl not in seen_titles and len(d.get("text", "")) >= 300:
            nl = norm_lic(d.get("license"))
            if nl:
                selected.append((d, nl))
                seen_ids.add(d["doc_id"])
                seen_titles.add(tl)

    # 2. Include verified wiki_p8_2_* articles
    for d in train_docs:
        if str(d.get("doc_id", "")).startswith("wiki_p8_2_") and d["doc_id"] not in seen_ids:
            nl = norm_lic(d.get("license"))
            if nl:
                selected.append((d, nl))
                seen_ids.add(d["doc_id"])
                tl = str(d.get("title") or "").strip().lower()
                if tl:
                    seen_titles.add(tl)

    # 3. Fill balanced multi-domain coverage up to limit
    domain_caps = {"mathematics": 45, "programming": 45, "science": 55, "stem": 35, "instruction": 15, "general": 35}
    counts = {k: 0 for k in domain_caps}
    for d in train_docs:
        if len(selected) >= limit:
            break
        if d["doc_id"] in seen_ids or len(d.get("text", "")) < 400:
            continue
        nl = norm_lic(d.get("license"))
        if not nl:
            continue
        doms = d.get("domains") or ["general"]
        primary = next((x for x in doms if x in counts), "general")
        if counts[primary] < domain_caps[primary]:
            selected.append((d, nl))
            seen_ids.add(d["doc_id"])
            counts[primary] += 1

    rows = []
    for d, nl in selected:
        doms = d.get("domains") or ["general"]
        subj = doms[0] if doms else "general"
        title = (d.get("title") or d.get("doc_id") or "Untitled Document").strip()[:180]
        rows.append({
            "doc_id": d["doc_id"],
            "title": title,
            "subject": subj,
            "topic": title[:80],
            "license": nl,
            "attribution": f"{d.get('source', 'Brainstine Verified Local Corpus')} ({nl})",
            "source_url": d.get("source_url") or f"file://{d.get('source_file', 'data/phase8_2/dedup/train_docs.jsonl')}",
            "text": d["text"][:4500],
        })

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(rows, tf, ensure_ascii=False)
        tmp_path = tf.name
    try:
        subprocess.run(
            [
                sys.executable, "-m", "brainstine.knowledge_cli", "--db", db_path,
                "ingest", "--input", tmp_path,
                "--source-name", "brainstine_phase8_2_verified_corpus",
                "--license", "CC-BY-SA-4.0",
                "--attribution", "Brainstine Verified Open Corpus Contributors",
            ],
            check=True,
        )
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == "__main__":
    populate()
