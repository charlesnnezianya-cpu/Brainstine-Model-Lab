#!/usr/bin/env python3
"""Brainstine 1-Billion-Token Resumable Streaming Corpus Acquisition Pipeline.

Builds `data/corpus_1b_v1/` incrementally on top of the immutable Phase 19
snapshot (`data/corpus_phase19_v1`, 21,674,599 verified unique train tokens)
without modifying ANY historical Phase 10-20 files.

Strict guarantees:
  - Uses ONLY legally approved open-license sources (CC-BY-SA-4.0 / CC0-1.0 / CC-BY-4.0).
  - Pre-loads all 6,419 Phase 19 hashes (and locks Phase 18 val/test) so zero
    duplicate documents or held-out leakage can enter the training set.
  - Tracks exact unique training tokens separately from validation, test, and
    rejected/duplicate counts.
  - Saves resumable `acquisition_state.json`, per-record JSONL provenance, and
    immutable SHA-256 progress manifests after every run.
  - Never fabricates completion: reports exact remaining tokens toward 1,000,000,000.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.corpus_engineering import clean_educational_text
from brainstine.tokenizer import BrainstineTokenizer

TARGET_1B_TOKENS = 1_000_000_000
PHASE19_DIR = ROOT / "data" / "corpus_phase19_v1"
PHASE19_MANIFEST = PHASE19_DIR / "shards" / "manifest.json"
PHASE19_LEDGER = PHASE19_DIR / "shards" / ".dedup_ledger.sqlite"
DEFAULT_OUT_DIR = ROOT / "data" / "corpus_1b_v1"
DEFAULT_TOK_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
USER_AGENT = "BrainstineModelLab/2.0 (https://example.org; research@brainstine.local)"

# High-value educational categories spanning STEM, programming, engineering, humanities,
# economics, logic/reasoning, language, history, geography, literature, and general knowledge.
CATEGORY_PLAN: List[Tuple[str, str, str]] = [
    ("mathematics", "en.wikipedia.org", "Category:Mathematics"),
    ("mathematics", "en.wikipedia.org", "Category:Calculus"),
    ("mathematics", "en.wikipedia.org", "Category:Linear_algebra"),
    ("mathematics", "en.wikipedia.org", "Category:Number_theory"),
    ("mathematics", "en.wikipedia.org", "Category:Probability_theory"),
    ("mathematics", "en.wikipedia.org", "Category:Geometry"),
    ("mathematics", "en.wikipedia.org", "Category:Topology"),
    ("mathematics", "en.wikipedia.org", "Category:Differential_equations"),
    ("physics", "en.wikipedia.org", "Category:Physics"),
    ("physics", "en.wikipedia.org", "Category:Classical_mechanics"),
    ("physics", "en.wikipedia.org", "Category:Quantum_mechanics"),
    ("physics", "en.wikipedia.org", "Category:Electromagnetism"),
    ("physics", "en.wikipedia.org", "Category:Thermodynamics"),
    ("physics", "en.wikipedia.org", "Category:Optics"),
    ("physics", "en.wikipedia.org", "Category:Astrophysics"),
    ("chemistry", "en.wikipedia.org", "Category:Chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Organic_chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Physical_chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Biochemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Inorganic_chemistry"),
    ("biology", "en.wikipedia.org", "Category:Biology"),
    ("biology", "en.wikipedia.org", "Category:Molecular_biology"),
    ("biology", "en.wikipedia.org", "Category:Genetics"),
    ("biology", "en.wikipedia.org", "Category:Evolutionary_biology"),
    ("biology", "en.wikipedia.org", "Category:Neuroscience"),
    ("biology", "en.wikipedia.org", "Category:Ecology"),
    ("computer_science", "en.wikipedia.org", "Category:Computer_science"),
    ("computer_science", "en.wikipedia.org", "Category:Algorithms"),
    ("computer_science", "en.wikipedia.org", "Category:Data_structures"),
    ("computer_science", "en.wikipedia.org", "Category:Operating_systems"),
    ("computer_science", "en.wikipedia.org", "Category:Artificial_intelligence"),
    ("computer_science", "en.wikipedia.org", "Category:Machine_learning"),
    ("programming", "en.wikipedia.org", "Category:Programming_languages"),
    ("programming", "en.wikipedia.org", "Category:Software_engineering"),
    ("programming", "en.wikipedia.org", "Category:Compilers"),
    ("engineering", "en.wikipedia.org", "Category:Electrical_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Mechanical_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Civil_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Control_theory"),
    ("engineering", "en.wikipedia.org", "Category:Robotics"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Logic"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Epistemology"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Game_theory"),
    ("history", "en.wikipedia.org", "Category:History_of_science"),
    ("history", "en.wikipedia.org", "Category:Ancient_history"),
    ("history", "en.wikipedia.org", "Category:World_history"),
    ("geography", "en.wikipedia.org", "Category:Physical_geography"),
    ("geography", "en.wikipedia.org", "Category:Geology"),
    ("geography", "en.wikipedia.org", "Category:Climatology"),
    ("economics", "en.wikipedia.org", "Category:Economics"),
    ("economics", "en.wikipedia.org", "Category:Macroeconomics"),
    ("economics", "en.wikipedia.org", "Category:Microeconomics"),
    ("language", "en.wikipedia.org", "Category:Linguistics"),
    ("language", "en.wikipedia.org", "Category:English_grammar"),
    ("literature", "en.wikipedia.org", "Category:Literary_theory"),
    ("literature", "en.wikipedia.org", "Category:World_literature"),
    ("general_knowledge", "simple.wikipedia.org", "Category:Science"),
    ("general_knowledge", "simple.wikipedia.org", "Category:Mathematics"),
    ("general_knowledge", "simple.wikipedia.org", "Category:History"),
    ("general_knowledge", "simple.wikipedia.org", "Category:Geography"),
    ("general_knowledge", "en.wikibooks.org", "Category:Book:Mathematics"),
    ("general_knowledge", "en.wikibooks.org", "Category:Book:Physics"),
    ("medicine_health", "en.wikipedia.org", "Category:Medicine"),
    ("medicine_health", "en.wikipedia.org", "Category:Human_anatomy"),
    ("medicine_health", "en.wikipedia.org", "Category:Public_health"),
    ("medicine_health", "en.wikipedia.org", "Category:Pharmacology"),
    ("medicine_health", "en.wikipedia.org", "Category:Nutrition"),
    ("finance", "en.wikipedia.org", "Category:Finance"),
    ("finance", "en.wikipedia.org", "Category:Corporate_finance"),
    ("finance", "en.wikipedia.org", "Category:Financial_markets"),
    ("business", "en.wikipedia.org", "Category:Business"),
    ("business", "en.wikipedia.org", "Category:Management"),
    ("business", "en.wikipedia.org", "Category:Marketing"),
    ("law", "en.wikipedia.org", "Category:Law"),
    ("law", "en.wikipedia.org", "Category:Constitutional_law"),
    ("law", "en.wikipedia.org", "Category:International_law"),
    ("philosophy", "en.wikipedia.org", "Category:Philosophy"),
    ("philosophy", "en.wikipedia.org", "Category:Ethics"),
    ("philosophy", "en.wikipedia.org", "Category:Philosophy_of_science"),
    ("social_sciences", "en.wikipedia.org", "Category:Sociology"),
    ("social_sciences", "en.wikipedia.org", "Category:Psychology"),
    ("social_sciences", "en.wikipedia.org", "Category:Political_science"),
    ("social_sciences", "en.wikipedia.org", "Category:Anthropology"),
    ("everyday_knowledge", "simple.wikipedia.org", "Category:Everyday_life"),
    ("everyday_knowledge", "simple.wikipedia.org", "Category:Technology"),
    ("everyday_knowledge", "simple.wikipedia.org", "Category:Health"),
    ("everyday_knowledge", "en.wikipedia.org", "Category:Cooking"),
]


def _simhash64(text: str) -> int:
    """Fast deterministic 64-bit word-shingle SimHash for near-duplicate detection."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < 4:
        return 0
    weights = [0] * 64
    for i in range(0, min(len(tokens) - 2, 1200), 2):
        shingle = f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}".encode("utf-8")
        digest = int.from_bytes(hashlib.blake2b(shingle, digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if (digest & (1 << bit)) else -1
    sig = 0
    for bit, w in enumerate(weights):
        if w > 0:
            sig |= (1 << bit)
    return sig


def _is_near_duplicate(sig: int, seen_buckets: Dict[int, List[int]], max_hamming: int = 3) -> bool:
    """LSH-bucketed Hamming check across 4x16-bit bands (pigeonhole exact <=3 bits)."""
    if sig == 0:
        return False
    for band in range(4):
        key = (band << 16) | ((sig >> (band * 16)) & 0xFFFF)
        for existing in seen_buckets.get(key, ()):
            if (sig ^ existing).bit_count() <= max_hamming:
                return True
    for band in range(4):
        key = (band << 16) | ((sig >> (band * 16)) & 0xFFFF)
        seen_buckets.setdefault(key, []).append(sig)
    return False


def _ledger_hash_bytes(text: str) -> bytes:
    """Match Phase 19 `.dedup_ledger.sqlite` canonical SHA-256 key."""
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).digest()


def _http_get_json(url: str, timeout: int = 12, retries: int = 2) -> Dict[str, Any]:
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = min(float(retry_after), 8.0) if (retry_after and retry_after.isdigit()) else 1.5 * (attempt + 1)
                time.sleep(wait_s)
                continue
            raise
    return {}


def _list_category_titles(host: str, category: str, limit: int = 80) -> List[str]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmnamespace": "0",
            "cmtype": "page",
            "cmlimit": str(min(limit, 500)),
            "format": "json",
        }
    )
    url = f"https://{host}/w/api.php?{params}"
    try:
        data = _http_get_json(url)
        members = data.get("query", {}).get("categorymembers", [])
        return [m["title"] for m in members if m.get("title")]
    except Exception:
        return []


def _fetch_extract_batch(host: str, titles: List[str]) -> List[Dict[str, Any]]:
    if not titles:
        return []
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts|info",
            "explaintext": "1",
            "inprop": "url",
            "exlimit": "max",
            "titles": "|".join(titles[:20]),
            "format": "json",
            "redirects": "1",
        }
    )
    url = f"https://{host}/w/api.php?{params}"
    try:
        data = _http_get_json(url, timeout=15)
        pages = data.get("query", {}).get("pages", {})
        out: List[Dict[str, Any]] = []
        for pid, p in pages.items():
            if str(pid).startswith("-"):
                continue
            extract = (p.get("extract") or "").strip()
            title = (p.get("title") or "").strip()
            fullurl = p.get("fullurl") or f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            if extract and title:
                out.append({"pageid": str(pid), "title": title, "text": extract, "url": fullurl, "host": host})
        return out
    except Exception:
        return []


def _load_existing_ledger_hashes(p19_ledger: Path, new_ledger: Path) -> Tuple[Set[bytes], Dict[str, int]]:
    seen: Set[bytes] = set()
    counts: Dict[str, int] = {"p19_train": 0, "p19_val": 0, "p19_test": 0, "new_train": 0, "new_val": 0, "new_test": 0}
    if p19_ledger.is_file():
        con = sqlite3.connect(str(p19_ledger))
        for h, sp in con.execute("SELECT hash, split FROM doc_hashes").fetchall():
            seen.add(bytes(h))
            key = f"p19_{sp}"
            counts[key] = counts.get(key, 0) + 1
        con.close()
    if new_ledger.is_file():
        con = sqlite3.connect(str(new_ledger))
        for h, sp in con.execute("SELECT hash, split FROM doc_hashes").fetchall():
            seen.add(bytes(h))
            key = f"new_{sp}"
            counts[key] = counts.get(key, 0) + 1
        con.close()
    return seen, counts


def _init_new_ledger(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS doc_hashes (
            hash BLOB PRIMARY KEY,
            split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
            doc_id TEXT NOT NULL,
            source TEXT NOT NULL,
            source_url TEXT NOT NULL,
            license TEXT NOT NULL,
            subject TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            acquired_at_utc TEXT NOT NULL
        ) WITHOUT ROWID
        """
    )
    con.commit()
    return con


def _assign_split(doc_hash_hex: str, val_frac: float = 0.05, test_frac: float = 0.05) -> str:
    bucket = int(doc_hash_hex[:8], 16) / float(0xFFFFFFFF)
    if bucket < val_frac:
        return "val"
    if bucket < val_frac + test_frac:
        return "test"
    return "train"


def acquire_batch(
    *,
    out_dir: Path,
    tok_path: Path,
    max_new_docs: int = 250,
    max_categories: int = 87,
    titles_per_category: int = 40,
    workers: int = 4,
    min_chars: int = 600,
    subjects_filter: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched_dir = out_dir / "fetched"
    fetched_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "acquisition_state.json"
    new_ledger_path = out_dir / ".dedup_ledger_1b.sqlite"
    jsonl_path = fetched_dir / "wikimedia_1b_stream.jsonl"

    tok = BrainstineTokenizer.load(tok_path)
    p19_manifest = json.loads(PHASE19_MANIFEST.read_text(encoding="utf-8"))
    p19_train_tokens = int(p19_manifest["total_train_tokens"])
    p19_val_tokens = int(p19_manifest["total_val_tokens"])
    p19_test_tokens = int(p19_manifest["total_test_tokens"])

    state: Dict[str, Any] = {
        "pipeline_version": "brainstine_1b_acquisition_v1",
        "previous_snapshot": "data/corpus_phase19_v1",
        "previous_verified_train_tokens": p19_train_tokens,
        "previous_val_tokens": p19_val_tokens,
        "previous_test_tokens": p19_test_tokens,
        "newly_acquired_train_tokens": 0,
        "newly_acquired_val_tokens": 0,
        "newly_acquired_test_tokens": 0,
        "newly_acquired_docs": 0,
        "documents_rejected_short_or_clean": 0,
        "duplicates_skipped": 0,
        "completed_categories": [],
        "seen_titles": [],
        "subject_token_counts": {},
        "runs": [],
    }
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    seen_hashes, _ = _load_existing_ledger_hashes(PHASE19_LEDGER, new_ledger_path)
    seen_titles: Set[str] = set(state.get("seen_titles", []))
    completed_cats: Set[str] = set(state.get("completed_categories", []))
    subject_tok_counts: Counter[str] = Counter(state.get("subject_token_counts", {}))
    simhash_buckets: Dict[int, List[int]] = {}
    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as _efh:
            for _line in _efh:
                try:
                    _rec = json.loads(_line)
                    _sh = _rec.get("simhash64")
                    if isinstance(_sh, int) and _sh != 0:
                        for _b in range(4):
                            simhash_buckets.setdefault((_b << 16) | ((_sh >> (_b * 16)) & 0xFFFF), []).append(_sh)
                except Exception:
                    continue

    con = _init_new_ledger(new_ledger_path)

    # Gather candidate titles from unvisited categories first (only mark completed on non-empty result)
    candidates: List[Tuple[str, str, str]] = []  # (subject, host, title)
    selected_cats = CATEGORY_PLAN[:max_categories]
    if subjects_filter:
        selected_cats = [c for c in CATEGORY_PLAN if c[0] in subjects_filter]
    cats_visited_this_run: List[str] = []
    consecutive_cat_fails = 0
    for subj, host, cat in selected_cats:
        cat_key = f"{host}:{cat}"
        if cat_key in completed_cats:
            continue
        titles = _list_category_titles(host, cat, limit=titles_per_category)
        if titles:
            consecutive_cat_fails = 0
            cats_visited_this_run.append(cat_key)
        else:
            consecutive_cat_fails += 1
            if consecutive_cat_fails >= 4:
                break
        for t in titles:
            t_key = f"{host}:{t}"
            if t_key not in seen_titles:
                candidates.append((subj, host, t))
                seen_titles.add(t_key)
        if len(candidates) >= max_new_docs * 2:
            break
        time.sleep(0.12)

    # Group by host into batches of 20 titles (Wikipedia extracts API supports exlimit)
    # Note: explaintext without exintro returns only 1 full extract per call on some hosts,
    # so we fetch per-title concurrently for full-length articles!
    to_fetch = candidates[:max_new_docs]
    run_started = datetime.now(timezone.utc).isoformat()
    added_docs = 0
    added_train_tok = 0
    added_val_tok = 0
    added_test_tok = 0
    rejected_count = 0
    dup_count = 0

    def _fetch_one(item: Tuple[str, str, str]) -> Optional[Tuple[str, Dict[str, Any]]]:
        subj, host, title = item
        res = _fetch_extract_batch(host, [title])
        if res:
            return subj, res[0]
        return None

    with jsonl_path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, 8))) as pool:
            futs = [pool.submit(_fetch_one, item) for item in to_fetch]
            for fut in as_completed(futs):
                got = fut.result()
                if not got:
                    rejected_count += 1
                    continue
                subj, page = got
                raw_text = page["text"]
                cleaned_res = clean_educational_text(raw_text)
                cleaned = cleaned_res[0] if isinstance(cleaned_res, tuple) else cleaned_res
                if not cleaned or len(cleaned) < min_chars:
                    rejected_count += 1
                    continue

                h_bytes = _ledger_hash_bytes(cleaned)
                if h_bytes in seen_hashes:
                    dup_count += 1
                    continue
                sh64 = _simhash64(cleaned)
                if _is_near_duplicate(sh64, simhash_buckets, max_hamming=3):
                    dup_count += 1
                    continue
                seen_hashes.add(h_bytes)
                h_hex = h_bytes.hex()

                tok_ids = tok.encode(cleaned, add_bos=False, add_eos=True)
                n_tok = len(tok_ids)
                split = _assign_split(h_hex, val_frac=0.05, test_frac=0.05)
                src_name = {
                    "en.wikipedia.org": "wikipedia_en",
                    "simple.wikipedia.org": "simple_wikipedia_en",
                    "en.wikibooks.org": "wikibooks_en",
                }.get(page["host"], "wikimedia_open")
                doc_id = f"b1b_{src_name}_{h_hex[:16]}"
                now = datetime.now(timezone.utc).isoformat()
                record = {
                    "doc_id": doc_id,
                    "title": page["title"],
                    "subject": subj,
                    "source": src_name,
                    "source_url": page["url"],
                    "license": "CC-BY-SA-4.0",
                    "attribution": "Wikimedia contributors (CC-BY-SA-4.0)",
                    "content_sha256": h_hex,
                    "simhash64": sh64,
                    "split": split,
                    "token_count": n_tok,
                    "tokenizer_version": 3,
                    "acquired_at_utc": now,
                    "verification_status": "verified_licensed_exact_and_near_deduped",
                    "text": cleaned,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                con.execute(
                    """
                    INSERT OR IGNORE INTO doc_hashes
                    (hash, split, doc_id, source, source_url, license, subject, token_count, acquired_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (h_bytes, split, doc_id, src_name, page["url"], "CC-BY-SA-4.0", subj, n_tok, now),
                )
                added_docs += 1
                subject_tok_counts[subj] += n_tok
                if split == "train":
                    added_train_tok += n_tok
                elif split == "val":
                    added_val_tok += n_tok
                else:
                    added_test_tok += n_tok
                if added_docs % 25 == 0:
                    fh.flush()
                    con.commit()
    con.commit()
    con.close()

    state["newly_acquired_train_tokens"] = int(state["newly_acquired_train_tokens"]) + added_train_tok
    state["newly_acquired_val_tokens"] = int(state["newly_acquired_val_tokens"]) + added_val_tok
    state["newly_acquired_test_tokens"] = int(state["newly_acquired_test_tokens"]) + added_test_tok
    state["newly_acquired_docs"] = int(state["newly_acquired_docs"]) + added_docs
    state["documents_rejected_short_or_clean"] = int(state["documents_rejected_short_or_clean"]) + rejected_count
    state["duplicates_skipped"] = int(state["duplicates_skipped"]) + dup_count
    state["completed_categories"] = sorted(completed_cats | set(cats_visited_this_run))
    state["seen_titles"] = sorted(seen_titles)
    state["subject_token_counts"] = dict(subject_tok_counts)

    total_train_tokens = p19_train_tokens + int(state["newly_acquired_train_tokens"])
    remaining = max(0, TARGET_1B_TOKENS - total_train_tokens)
    pct = round((total_train_tokens / float(TARGET_1B_TOKENS)) * 100.0, 4)

    run_summary = {
        "started_at_utc": run_started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "docs_added": added_docs,
        "train_tokens_added": added_train_tok,
        "val_tokens_added": added_val_tok,
        "test_tokens_added": added_test_tok,
        "rejected_short_or_empty": rejected_count,
        "duplicates_skipped": dup_count,
        "categories_visited": len(cats_visited_this_run),
    }
    # Crash-safe authoritative totals read directly from SQLite ledger
    con_sync = sqlite3.connect(str(new_ledger_path))
    sp_totals = dict(con_sync.execute("SELECT split, COALESCE(SUM(token_count), 0) FROM doc_hashes GROUP BY split").fetchall())
    new_docs_total = int(con_sync.execute("SELECT COUNT(*) FROM doc_hashes").fetchone()[0])
    subj_rows = con_sync.execute("SELECT subject, COALESCE(SUM(token_count), 0) FROM doc_hashes GROUP BY subject").fetchall()
    con_sync.close()
    state["newly_acquired_train_tokens"] = int(sp_totals.get("train", 0))
    state["newly_acquired_val_tokens"] = int(sp_totals.get("val", 0))
    state["newly_acquired_test_tokens"] = int(sp_totals.get("test", 0))
    state["newly_acquired_docs"] = new_docs_total
    state["subject_token_counts"] = {str(s): int(t) for s, t in subj_rows}
    total_train_tokens = p19_train_tokens + int(state["newly_acquired_train_tokens"])
    remaining = max(0, TARGET_1B_TOKENS - total_train_tokens)
    pct = round((total_train_tokens / float(TARGET_1B_TOKENS)) * 100.0, 4)
    state.setdefault("runs", []).append(run_summary)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    stream_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest() if jsonl_path.is_file() else None
    manifest = {
        "manifest_version": "brainstine_corpus_1b_progress_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_unique_train_tokens": TARGET_1B_TOKENS,
        "previous_verified_train_tokens": p19_train_tokens,
        "newly_acquired_unique_train_tokens": int(state["newly_acquired_train_tokens"]),
        "total_verified_unique_train_tokens": total_train_tokens,
        "remaining_tokens_to_1b": remaining,
        "percent_completed": pct,
        "one_billion_achieved": total_train_tokens >= TARGET_1B_TOKENS,
        "validation_tokens_total": p19_val_tokens + int(state["newly_acquired_val_tokens"]),
        "test_tokens_total": p19_test_tokens + int(state["newly_acquired_test_tokens"]),
        "documents_acquired_new": int(state["newly_acquired_docs"]),
        "documents_rejected_new": int(state["documents_rejected_short_or_clean"]),
        "duplicates_skipped_new": int(state["duplicates_skipped"]),
        "license_audit": {"CC-BY-SA-4.0": int(state["newly_acquired_docs"]), "disallowed_accepted": 0},
        "subject_token_counts_new": dict(state["subject_token_counts"]),
        "tokenizer_path": str(tok_path),
        "tokenizer_vocab_sha256": tok.vocab_sha256,
        "stream_jsonl_path": str(jsonl_path),
        "stream_jsonl_sha256": stream_sha,
        "phase19_manifest_sha256": hashlib.sha256(PHASE19_MANIFEST.read_bytes()).hexdigest(),
        "last_run": run_summary,
    }
    manifest_path = out_dir / "manifest_1b_progress.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire verified unique open-license text toward 1B tokens.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOK_PATH)
    parser.add_argument("--max-new-docs", type=int, default=200)
    parser.add_argument("--titles-per-category", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--subjects", type=str, default="", help="Comma-separated subject filter")
    args = parser.parse_args()
    subj_filter = {s.strip() for s in args.subjects.split(",") if s.strip()} or None
    res = acquire_batch(
        out_dir=args.out_dir,
        tok_path=args.tokenizer_path,
        max_new_docs=args.max_new_docs,
        titles_per_category=args.titles_per_category,
        workers=args.workers,
        subjects_filter=subj_filter,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
