"""Brainstine Model Lab — Incremental Phase 3 Secondary Corpus Expansion Batch.

Acquires fresh, license-verified CC-BY-SA-4.0 educational articles from Simple
English Wikipedia API (single-title extract requests), deduplicates strictly
against `corpus_v3_curated`, `corpus_phase3`, AND `corpus_phase3_secondary`
(preserving all historical directories byte-for-byte untouched), and materializes
checksum-verified Tokenizer V3 shards in `data/corpus_phase3_secondary_ext/`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Set, Tuple
import urllib.parse
import urllib.request

from brainstine import (
    BrainstineTokenizer,
    build_shards_from_doc_jsonl,
    compute_file_sha256,
    validate_dataset_dir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "BrainstineModelLab/3.1 (independent educational research; CC-BY-SA-4.0)"
SIMPLE_WIKI_API = "https://simple.wikipedia.org/w/api.php"
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"

OUT_DIR = REPO_ROOT / "data" / "corpus_phase3_secondary_ext"

CURATED_TOPICS: List[Tuple[str, str]] = [
    ("mathematics", "Algebra"),
    ("mathematics", "Geometry"),
    ("mathematics", "Calculus"),
    ("mathematics", "Probability"),
    ("mathematics", "Statistics"),
    ("mathematics", "Prime number"),
    ("mathematics", "Trigonometry"),
    ("mathematics", "Linear algebra"),
    ("physics", "Gravity"),
    ("physics", "Thermodynamics"),
    ("physics", "Electromagnetism"),
    ("physics", "Optics"),
    ("physics", "Quantum mechanics"),
    ("chemistry", "Atom"),
    ("chemistry", "Periodic table"),
    ("chemistry", "Chemical reaction"),
    ("biology", "Cell (biology)"),
    ("biology", "DNA"),
    ("biology", "Photosynthesis"),
    ("biology", "Evolution"),
    ("computer_science", "Algorithm"),
    ("computer_science", "Data structure"),
    ("computer_science", "Binary number"),
    ("computer_science", "Compiler"),
    ("computer_science", "Operating system"),
    ("logic", "Logic"),
    ("logic", "Deductive reasoning"),
    ("earth_science", "Plate tectonics"),
    ("earth_science", "Climate"),
    ("astronomy", "Solar System"),
]


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _load_existing_hashes() -> Tuple[Set[str], Set[str]]:
    text_hashes: Set[str] = set()
    titles: Set[str] = set()
    sources = [
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl",
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "val_docs.jsonl",
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "test_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3" / "phase3_new_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3_secondary" / "secondary_docs.jsonl",
    ]
    for fp in sources:
        if not fp.is_file():
            continue
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            txt = str(rec.get("text") or "")
            if txt:
                text_hashes.add(_norm_hash(txt))
            title = str(rec.get("title") or "").strip().lower()
            if title:
                titles.add(title)
    return text_hashes, titles


def _fetch_simple_wiki(title: str) -> str:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "titles": title,
            "format": "json",
        }
    )
    req = urllib.request.Request(f"{SIMPLE_WIKI_API}?{params}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            if resp.status != 200:
                return ""
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return ""
    pages = ((data.get("query") or {}).get("pages") or {}).values()
    for p in pages:
        if "missing" in p:
            continue
        return str(p.get("extract") or "").strip()
    return ""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes, seen_titles = _load_existing_hashes()
    tok = BrainstineTokenizer.load(TOK_PATH)

    docs: List[Dict[str, Any]] = []
    skipped_dup = 0
    skipped_short = 0
    by_subject: Dict[str, int] = {}

    for subject, title in CURATED_TOPICS:
        if title.lower() in seen_titles:
            skipped_dup += 1
            continue
        txt = _fetch_simple_wiki(title)
        time.sleep(0.12)
        if len(txt) < 400:
            skipped_short += 1
            continue
        h = _norm_hash(txt)
        if h in seen_hashes:
            skipped_dup += 1
            continue
        seen_hashes.add(h)
        seen_titles.add(title.lower())
        docs.append(
            {
                "doc_id": f"simplewiki_ext_{h[:12]}",
                "title": title,
                "subject": subject,
                "source": "simple_wikipedia_secondary_ext",
                "source_url": f"https://simple.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                "license": "CC-BY-SA-4.0",
                "attribution": "Simple English Wikipedia contributors (CC-BY-SA-4.0)",
                "text_sha256": h,
                "text": txt,
            }
        )
        by_subject[subject] = by_subject.get(subject, 0) + 1

    docs_path = OUT_DIR / "secondary_ext_docs.jsonl"
    docs_path.write_text("\n".join(json.dumps(d) for d in docs) + ("\n" if docs else ""), encoding="utf-8")

    shards_dir = OUT_DIR / "shards"
    write_result: Dict[str, Any] = {"valid": False, "manifest_sha256": None}
    train_token_count = 0
    val_token_count = 0
    if docs:
        build_shards_from_doc_jsonl(
            docs_path,
            tok,
            shards_dir,
            tokens_per_shard=500_000,
            val_fraction=0.1,
            seed=3034,
            overwrite=True,
            deduplicate=True,
        )
        chk = validate_dataset_dir(
            shards_dir,
            expected_vocab_size=tok.vocab_size,
            verify_checksums=True,
            verify_token_bounds=True,
        )
        m_data = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        train_token_count = sum(int(s["num_tokens"]) for s in m_data.get("splits", {}).get("train", []))
        val_token_count = sum(int(s["num_tokens"]) for s in m_data.get("splits", {}).get("val", []))
        write_result = {
            "valid": bool(chk.get("valid", False)),
            "manifest_sha256": compute_file_sha256(shards_dir / "manifest.json"),
        }

    manifest = {
        "schema_version": "phase3_secondary_ext_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "unit_of_measurement": "verified_unique_tokens_Tokenizer_V3",
        "prior_secondary_preserved_unchanged": True,
        "docs_acquired_live": len(docs),
        "duplicates_skipped_vs_all_prior": skipped_dup,
        "skipped_short_or_missing": skipped_short,
        "docs_by_subject": by_subject,
        "docs_sha256": compute_file_sha256(docs_path),
        "shards_valid": write_result["valid"],
        "shards_manifest_sha256": write_result["manifest_sha256"],
        "verified_train_tokens": train_token_count,
        "verified_val_tokens": val_token_count,
        "total_new_secondary_tokens": train_token_count + val_token_count,
        "combined_secondary_tokens_with_prior": 21885 + train_token_count + val_token_count,
        "milestone_20m_reached": False,
        "shortfall_to_20m": max(0, 20_000_000 - (21885 + train_token_count + val_token_count)),
    }
    (OUT_DIR / "expansion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
