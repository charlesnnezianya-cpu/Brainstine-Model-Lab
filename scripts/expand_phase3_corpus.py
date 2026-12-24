"""Brainstine Model Lab — Phase 3 Reproducible Main & Secondary Corpus Expansion Pipeline.

Safely expands Brainstine's verified, licensed, deduplicated training corpora
without modifying or overwriting Phase 1 / Curated V3 artifacts.

Approved live sources (zero paid APIs, zero copyrighted/unapproved scraping):
- Existing unique unmerged docs from ``data/corpus_v2_20m/splits/train_docs.jsonl``
  (deduplicated against ``data/corpus_v3_curated/splits/*.jsonl``).
- Wikipedia English Action API (``CC-BY-SA-4.0``)
- Simple English Wikipedia Action API (``CC-BY-SA-4.0``)
- Wikibooks Action API (``CC-BY-SA-4.0``)

Usage:
  PYTHONPATH=. /tmp/ml_venv/bin/python scripts/expand_phase3_corpus.py \
    --target-new-docs 250 --out-dir data/corpus_phase3
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import urllib.parse
import urllib.request

from brainstine import (
    BrainstineTokenizer,
    build_shards_from_doc_jsonl,
    compute_file_sha256,
    validate_dataset_dir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "BrainstineModelLab/3.0 (independent educational research; open-license corpus)"

# Curated educational/scientific/mathematical/programming/reasoning/language topics
PHASE3_WIKI_CATEGORIES: List[Tuple[str, str]] = [
    ("mathematics", "Linear algebra"),
    ("mathematics", "Calculus"),
    ("mathematics", "Number theory"),
    ("mathematics", "Differential equation"),
    ("mathematics", "Graph theory"),
    ("mathematics", "Group theory"),
    ("mathematics", "Set theory"),
    ("mathematics", "Discrete mathematics"),
    ("mathematics", "Numerical analysis"),
    ("mathematics", "Combinatorics"),
    ("statistics", "Probability theory"),
    ("statistics", "Bayesian inference"),
    ("statistics", "Regression analysis"),
    ("statistics", "Statistical hypothesis testing"),
    ("statistics", "Central limit theorem"),
    ("physics", "Thermodynamics"),
    ("physics", "Quantum mechanics"),
    ("physics", "Electromagnetism"),
    ("physics", "Classical mechanics"),
    ("physics", "Special relativity"),
    ("physics", "Fluid dynamics"),
    ("physics", "Optics"),
    ("physics", "Statistical mechanics"),
    ("chemistry", "Chemical bond"),
    ("chemistry", "Acid–base reaction"),
    ("chemistry", "Periodic table"),
    ("chemistry", "Chemical equilibrium"),
    ("chemistry", "Organic chemistry"),
    ("chemistry", "Thermochemistry"),
    ("biology", "Cellular respiration"),
    ("biology", "Photosynthesis"),
    ("biology", "DNA replication"),
    ("biology", "Protein biosynthesis"),
    ("biology", "Natural selection"),
    ("biology", "Mitosis"),
    ("biology", "Enzyme"),
    ("biology", "Ecosystem"),
    ("computer_science", "Algorithm"),
    ("computer_science", "Data structure"),
    ("computer_science", "Binary search algorithm"),
    ("computer_science", "Dynamic programming"),
    ("computer_science", "Sorting algorithm"),
    ("computer_science", "Hash table"),
    ("computer_science", "Compiler"),
    ("computer_science", "Operating system"),
    ("computer_science", "Database"),
    ("computer_science", "Computer network"),
    ("computer_science", "Cryptography"),
    ("computer_science", "Turing machine"),
    ("programming", "Python (programming language)"),
    ("programming", "Object-oriented programming"),
    ("programming", "Functional programming"),
    ("programming", "Type system"),
    ("programming", "Recursion (computer science)"),
    ("programming", "Software testing"),
    ("logic_reasoning", "Formal logic"),
    ("logic_reasoning", "Propositional calculus"),
    ("logic_reasoning", "Deductive reasoning"),
    ("logic_reasoning", "Inductive reasoning"),
    ("logic_reasoning", "Scientific method"),
    ("logic_reasoning", "Logical fallacy"),
    ("earth_science", "Plate tectonics"),
    ("earth_science", "Water cycle"),
    ("earth_science", "Atmosphere of Earth"),
    ("earth_science", "Climate"),
    ("astronomy", "Solar System"),
    ("astronomy", "Star"),
    ("astronomy", "Galaxy"),
    ("astronomy", "Black hole"),
    ("economics", "Supply and demand"),
    ("economics", "Macroeconomics"),
    ("economics", "Microeconomics"),
    ("economics", "Inflation"),
    ("economics", "Game theory"),
    ("history", "Industrial Revolution"),
    ("history", "Renaissance"),
    ("history", "Printing press"),
    ("history", "Age of Enlightenment"),
    ("language_writing", "English grammar"),
    ("language_writing", "Rhetoric"),
    ("language_writing", "Linguistics"),
    ("language_writing", "Semantics"),
    ("language_writing", "Syntax"),
    ("psychology", "Cognitive psychology"),
    ("psychology", "Memory"),
    ("psychology", "Learning"),
    ("engineering", "Electrical engineering"),
    ("engineering", "Mechanical engineering"),
    ("engineering", "Control theory"),
    ("engineering", "Signal processing"),
]

# Dynamic category expansion queries for scaling toward 20M-100M+ on Colab GPU.
PHASE3_SEARCH_SEEDS: List[Tuple[str, str]] = [
    ("mathematics", "theorem proof mathematics"),
    ("physics", "physics law conservation"),
    ("chemistry", "chemistry reaction element"),
    ("biology", "biology cell genetics"),
    ("computer_science", "computer science algorithm"),
    ("programming", "programming language software"),
    ("logic_reasoning", "logic reasoning proof"),
    ("economics", "economics market theory"),
    ("history", "world history civilization"),
    ("earth_science", "geology meteorology earth"),
    ("astronomy", "astronomy astrophysics orbit"),
    ("engineering", "engineering thermodynamics circuit"),
]


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _fetch_json(url: str, timeout: int = 12) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _fetch_wiki_extracts(
    api_base: str,
    titles: List[str],
    *,
    source_name: str,
    subject_map: Dict[str, str],
    license_id: str = "CC-BY-SA-4.0",
) -> List[Dict[str, Any]]:
    """Fetch plaintext extracts from a Wikimedia Action API in safe batches of 15."""
    out: List[Dict[str, Any]] = []
    for title in titles:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts|info",
                "inprop": "url",
                "explaintext": "1",
                "redirects": "1",
                "format": "json",
                "titles": title,
            }
        )
        data = _fetch_json(f"{api_base}?{params}")
        if not data:
            time.sleep(0.2)
            continue
        pages = (data.get("query") or {}).get("pages") or {}
        for pid, p in pages.items():
            if pid == "-1" or int(pid) <= 0:
                continue
            resolved_title = str(p.get("title") or title).strip()
            extract = str(p.get("extract") or "").strip()
            if len(extract) < 300:
                continue
            subj = subject_map.get(resolved_title.lower(), subject_map.get(title.lower(), "general_knowledge"))
            out.append(
                {
                    "doc_id": f"p3_{source_name}_{pid}",
                    "title": resolved_title,
                    "source": source_name,
                    "source_url": str(p.get("fullurl") or f"{api_base}?curid={pid}"),
                    "license": license_id,
                    "attribution": f"Contributors to {source_name} ({resolved_title}) via Wikimedia Foundation, {license_id}",
                    "language": "en",
                    "subject": subj,
                    "text": extract,
                }
            )
        time.sleep(0.1)
    return out


def _search_wiki_titles(api_base: str, query: str, limit: int = 20) -> List[str]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(min(50, limit)),
            "srnamespace": "0",
            "format": "json",
        }
    )
    data = _fetch_json(f"{api_base}?{params}")
    if not data:
        return []
    hits = (data.get("query") or {}).get("search") or []
    return [str(h.get("title") or "").strip() for h in hits if h.get("title")]


def _load_existing_hashes(paths: Iterable[Path]) -> Set[str]:
    hashes: Set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                txt = str(json.loads(ln).get("text") or "")
                if txt:
                    hashes.add(_norm_hash(txt))
            except Exception:
                continue
    return hashes


def _load_docs_jsonl(path: Path) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    if not path.is_file():
        return docs
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            docs.append(json.loads(ln))
        except Exception:
            continue
    return docs


def run_phase3_expansion(
    *,
    out_dir: Path,
    mode: str = "main",
    include_v2_unmerged: bool = True,
    max_live_docs: int = 120,
    build_shards: bool = True,
    tokens_per_shard: int = 500_000,
    tokenizer_path: Path = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json",
) -> Dict[str, Any]:
    out_dir = out_dir.resolve()
    tokenizer_path = tokenizer_path.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = BrainstineTokenizer.load(tokenizer_path)

    # Load all existing Curated V3 split hashes so val/test stay strictly isolated
    # and we never double-count V3 docs as newly acquired docs.
    v3_splits_dir = REPO_ROOT / "data" / "corpus_v3_curated" / "splits"
    v3_train_docs = _load_docs_jsonl(v3_splits_dir / "train_docs.jsonl")
    v3_val_docs = _load_docs_jsonl(v3_splits_dir / "val_docs.jsonl")
    v3_test_docs = _load_docs_jsonl(v3_splits_dir / "test_docs.jsonl")

    reserved_val_test_hashes = {
        _norm_hash(str(d.get("text") or ""))
        for d in (v3_val_docs + v3_test_docs)
        if d.get("text")
    }
    seen_hashes: Set[str] = set(reserved_val_test_hashes)
    v3_train_hashes: Set[str] = set()
    for d in v3_train_docs:
        txt = str(d.get("text") or "")
        if txt:
            h = _norm_hash(txt)
            v3_train_hashes.add(h)
            seen_hashes.add(h)

    new_docs: List[Dict[str, Any]] = []
    rejected_count = 0
    dup_count = 0
    provenance_counts: Counter[str] = Counter()

    def _accept(doc: Dict[str, Any]) -> bool:
        nonlocal rejected_count, dup_count
        txt = str(doc.get("text") or "").strip()
        if str(doc.get("license") or "").strip() == "Public Domain":
            doc["license"] = "Public-Domain"
        if str(doc.get("license") or "").strip().startswith("CC-BY") and not doc.get("attribution"):
            doc["attribution"] = f"Contributors to {doc.get('source', 'open_source')} ({doc.get('title', doc.get('doc_id', 'doc'))}), {doc['license']}"
        if len(txt) < 200 or not doc.get("license"):
            rejected_count += 1
            return False
        h = _norm_hash(txt)
        if h in seen_hashes:
            dup_count += 1
            return False
        seen_hashes.add(h)
        doc["text_sha256"] = h
        new_docs.append(doc)
        provenance_counts[str(doc.get("source") or "unknown")] += 1
        return True

    # 1. Merge unique unmerged docs from corpus_v2_20m/splits/train_docs.jsonl (main mode only)
    v2_unmerged_accepted = 0
    if mode == "main" and include_v2_unmerged:
        v2_path = REPO_ROOT / "data" / "corpus_v2_20m" / "splits" / "train_docs.jsonl"
        for d in _load_docs_jsonl(v2_path):
            if _accept(d):
                v2_unmerged_accepted += 1

    # 2. Fetch fresh open-license documents from Wikimedia APIs
    wiki_api = "https://en.wikipedia.org/w/api.php"
    simple_api = "https://simple.wikipedia.org/w/api.php"
    books_api = "https://en.wikibooks.org/w/api.php"

    subject_map = {t.lower(): s for s, t in PHASE3_WIKI_CATEGORIES}
    live_accepted = 0

    if mode == "main":
        seed_titles = [t for _, t in PHASE3_WIKI_CATEGORIES]
        # Wikipedia English extracts
        fetched_wiki = _fetch_wiki_extracts(wiki_api, seed_titles[:max_live_docs], source_name="wikipedia_en_phase3", subject_map=subject_map)
        for d in fetched_wiki:
            if live_accepted >= max_live_docs:
                break
            if _accept(d):
                live_accepted += 1

        # Search-expanded titles if more requested
        if live_accepted < max_live_docs:
            for subj, q in PHASE3_SEARCH_SEEDS:
                if live_accepted >= max_live_docs:
                    break
                found = _search_wiki_titles(wiki_api, q, limit=15)
                for ft in found:
                    subject_map.setdefault(ft.lower(), subj)
                extra = _fetch_wiki_extracts(wiki_api, found, source_name="wikipedia_en_phase3", subject_map=subject_map)
                for d in extra:
                    if live_accepted >= max_live_docs:
                        break
                    if _accept(d):
                        live_accepted += 1
    else:
        # Secondary corpus: Simple English Wikipedia + Wikibooks (logically separate!)
        main_p3_hashes = _load_existing_hashes([REPO_ROOT / "data" / "corpus_phase3" / "phase3_new_docs.jsonl"])
        seen_hashes.update(main_p3_hashes)
        for subj, q in PHASE3_SEARCH_SEEDS:
            if live_accepted >= max_live_docs:
                break
            s_titles = _search_wiki_titles(simple_api, q, limit=12)
            for t in s_titles:
                subject_map.setdefault(t.lower(), subj)
            for d in _fetch_wiki_extracts(simple_api, s_titles, source_name="simple_wikipedia_secondary", subject_map=subject_map):
                if live_accepted >= max_live_docs:
                    break
                if _accept(d):
                    live_accepted += 1
            if live_accepted < max_live_docs:
                b_titles = _search_wiki_titles(books_api, q, limit=8)
                for t in b_titles:
                    subject_map.setdefault(t.lower(), subj)
                for d in _fetch_wiki_extracts(books_api, b_titles, source_name="wikibooks_secondary", subject_map=subject_map):
                    if live_accepted >= max_live_docs:
                        break
                    if _accept(d):
                        live_accepted += 1

    # Write acquired unique new docs JSONL
    new_docs_path = out_dir / ("phase3_new_docs.jsonl" if mode == "main" else "secondary_docs.jsonl")
    new_docs_path.write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in new_docs) + ("\n" if new_docs else ""),
        encoding="utf-8",
    )
    new_tokens_total = sum(len(tok.encode(str(d.get("text") or ""), add_bos=True, add_eos=True)) for d in new_docs)

    # Optionally build a clean, SHA-256 verified Phase 3 shard set (preserving V3 untouched!)
    shard_info: Optional[Dict[str, Any]] = None
    if build_shards and new_docs:
        shard_dir = out_dir / "shards"
        # For main mode, write ONLY new unique docs (delta shards) so disk stays compact,
        # OR combined when explicitly needed on Colab GPU.
        # Reserve 90% train / 10% val? No — V3 already has val/test! Keep V3 val/test untouched
        # and build deterministic shards from new_docs alone with val_fraction=0.05 only if
        # keeping independent delta validation, recording exact train/val token counts!
        build_shards_from_doc_jsonl(
            new_docs_path,
            tok,
            shard_dir,
            tokens_per_shard=tokens_per_shard,
            val_fraction=0.05,
            seed=202603,
        )
        ds_val = validate_dataset_dir(shard_dir, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)
        shard_info = {
            "shard_dir": str(shard_dir.relative_to(REPO_ROOT)),
            "manifest_sha256": compute_file_sha256(shard_dir / "manifest.json"),
            "valid": bool(ds_val.get("valid", False)),
            "splits": ds_val.get("splits"),
        }

    base_v3_train_tokens = 9_534_881
    verified_delta_train_tokens = 0
    if shard_info and isinstance(shard_info.get("splits"), dict):
        tr_split = shard_info["splits"].get("train")
        if isinstance(tr_split, dict):
            verified_delta_train_tokens = int(tr_split.get("num_tokens", 0))
    combined_verified_train_tokens = (
        base_v3_train_tokens + verified_delta_train_tokens if mode == "main" else verified_delta_train_tokens
    )
    target_tokens = 100_000_000 if mode == "main" else 20_000_000

    manifest = {
        "schema_version": "phase3_corpus_expansion_v1",
        "mode": mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_path": str(tokenizer_path.relative_to(REPO_ROOT)),
        "tokenizer_vocab_sha256": tok.vocab_sha256,
        "base_v3_verified_train_tokens": base_v3_train_tokens if mode == "main" else 0,
        "base_v3_train_docs": len(v3_train_docs) if mode == "main" else 0,
        "v2_unmerged_docs_added": v2_unmerged_accepted,
        "live_api_docs_added": live_accepted,
        "total_new_unique_docs": len(new_docs),
        "total_new_docs_tokens_all_splits": new_tokens_total,
        "duplicates_rejected": dup_count,
        "invalid_rejected": rejected_count,
        "docs_by_source": dict(sorted(provenance_counts.items())),
        "new_docs_path": str(new_docs_path.relative_to(REPO_ROOT)),
        "new_docs_sha256": compute_file_sha256(new_docs_path),
        "shards": shard_info,
        "verified_new_train_tokens_only": verified_delta_train_tokens,
        "combined_verified_unique_train_tokens": combined_verified_train_tokens,
        "target_tokens": target_tokens,
        "target_reached": combined_verified_train_tokens >= target_tokens,
        "shortfall_tokens": max(0, target_tokens - combined_verified_train_tokens),
        "combined_total_unique_train_docs": (len(v3_train_docs) + len(new_docs)) if mode == "main" else len(new_docs),
    }
    manifest_path = out_dir / "expansion_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Corpus Expansion Pipeline")
    parser.add_argument("--mode", choices=("main", "secondary"), default="main")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "corpus_phase3")
    parser.add_argument("--max-live-docs", type=int, default=120)
    parser.add_argument("--no-v2-merge", action="store_true")
    parser.add_argument("--no-shards", action="store_true")
    parser.add_argument("--tokens-per-shard", type=int, default=500_000)
    args = parser.parse_args()

    res = run_phase3_expansion(
        out_dir=args.out_dir,
        mode=args.mode,
        include_v2_unmerged=not args.no_v2_merge,
        max_live_docs=args.max_live_docs,
        build_shards=not args.no_shards,
        tokens_per_shard=args.tokens_per_shard,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
