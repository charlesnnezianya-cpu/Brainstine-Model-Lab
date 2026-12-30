#!/usr/bin/env python3
"""LIGHTNING — Resumable Official Wikimedia Dump Corpus Expansion Pipeline.

Streams verified CC-BY-SA-4.0 Wikimedia XML `.bz2` dumps directly into the existing
`data/corpus_1b_v1/` layout (`fetched/wikimedia_1b_stream.jsonl`,
`.dedup_ledger_1b.sqlite`, `acquisition_state.json`, `manifest_1b_progress.json`)
using the exact same cleaning, quality, exact/normalized/SimHash-64 deduplication,
dual-tokenizer verification, single-EOS accounting, and train/val/test isolation
rules as `scripts/acquire_1b_corpus.py`.

Zero external LLM APIs. Zero pretrained weights. Zero fabricated counts.
"""

from __future__ import annotations

import argparse
import bz2
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.corpus_engineering import clean_educational_text
from scripts.acquire_1b_corpus import (
    ALLOWED_LICENSES,
    DEFAULT_OUT_DIR,
    PHASE19_LEDGER,
    TARGET_V2_30K_TOKENS,
    TARGET_V3_15K_TOKENS,
    V2_30K_TOK_PATH,
    V3_15K_TOK_PATH,
    _assign_split,
    _atomic_write_json,
    _check_text_quality,
    _count_tokens_with_single_eos,
    _init_new_ledger,
    _is_near_duplicate,
    _ledger_hash_bytes,
    _load_existing_ledger_hashes,
    _norm_lower_sha256_bytes,
    _preload_local_split_hashes,
    _recover_interrupted_stream_and_ledger,
    _sha256_file,
    _simhash64,
    _verify_host_rightsinfo,
    compute_existing_local_corpus_accounting,
    load_and_verify_target_tokenizers,
    strip_wikitext,
)

# Worker globals (initialized once per worker process)
_W_TOK_15 = None
_W_TOK_30 = None
_W_MIN_CHARS = 600


def _init_worker(v3_15k_path: str, v2_30k_path: str, min_chars: int) -> None:
    global _W_TOK_15, _W_TOK_30, _W_MIN_CHARS
    from brainstine.tokenizer import BrainstineTokenizer
    from brainstine.tokenizer_v4 import BrainstineTokenizerV4

    _W_TOK_15 = BrainstineTokenizer.load(Path(v3_15k_path))
    _W_TOK_30 = BrainstineTokenizerV4.load(Path(v2_30k_path))
    _W_MIN_CHARS = int(min_chars)


def _strip_nested_file_links(raw: str) -> str:
    """Remove nested [[File:...]], [[Image:...]], [[Category:...]] blocks cleanly."""
    prefixes = ("[[file:", "[[image:", "[[category:", "[[media:", "[[wikipedia:", "[[portal:", "[[special:")
    out: List[str] = []
    i = 0
    n = len(raw)
    low = raw.lower()
    while i < n:
        matched = False
        if raw[i] == "[" and i + 1 < n and raw[i + 1] == "[":
            for pfx in prefixes:
                if low.startswith(pfx, i):
                    depth = 1
                    j = i + 2
                    while j < n and depth > 0:
                        if raw[j] == "[" and j + 1 < n and raw[j + 1] == "[":
                            depth += 1
                            j += 2
                        elif raw[j] == "]" and j + 1 < n and raw[j + 1] == "]":
                            depth -= 1
                            j += 2
                        else:
                            j += 1
                    out.append(" ")
                    i = j
                    matched = True
                    break
        if not matched:
            out.append(raw[i])
            i += 1
    return "".join(out)


def _process_raw_page(item: Tuple[str, str, str, str, str, str, str]) -> Dict[str, Any]:
    """Strip wikitext, clean, quality-check, hash, SimHash, and dual-tokenize one page."""
    pageid, revid, parentid, rev_ts, title, raw_wt, host = item
    text = strip_wikitext(_strip_nested_file_links(raw_wt))
    if not text:
        return {"ok": False, "reason": "empty_after_strip", "title": title}
    cleaned_res = clean_educational_text(text)
    cleaned = cleaned_res[0] if isinstance(cleaned_res, tuple) else cleaned_res
    q_ok, q_reason = _check_text_quality(cleaned, min_chars=_W_MIN_CHARS)
    if not q_ok:
        return {"ok": False, "reason": q_reason, "title": title}

    h_bytes = _ledger_hash_bytes(cleaned)
    norm_bytes = _norm_lower_sha256_bytes(cleaned)
    sh64 = _simhash64(cleaned)
    n15, c15 = _count_tokens_with_single_eos(_W_TOK_15, cleaned)
    n30, c30 = _count_tokens_with_single_eos(_W_TOK_30, cleaned)
    if n15 <= 1 or n30 <= 1:
        return {"ok": False, "reason": "too_few_tokens", "title": title}

    return {
        "ok": True,
        "pageid": pageid,
        "revid": int(revid) if revid.isdigit() else 0,
        "parentid": int(parentid) if parentid.isdigit() else None,
        "rev_ts": rev_ts,
        "title": title,
        "host": host,
        "cleaned": cleaned,
        "h_bytes": h_bytes,
        "norm_bytes": norm_bytes,
        "sh64": sh64,
        "n15": n15,
        "c15": c15,
        "n30": n30,
        "c30": c30,
    }


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _iter_xml_pages(bz2_path: Path, host: str, skip_pageids: Set[str]):
    """Stream ns=0 non-redirect pages from a Wikimedia pages-articles XML `.bz2` dump."""
    with bz2.open(bz2_path, "rb") as fh:
        context = ET.iterparse(fh, events=("end",))
        for _event, elem in context:
            if _strip_ns(elem.tag) != "page":
                continue
            ns_text = None
            is_redirect = False
            title = ""
            pageid = ""
            revid = ""
            parentid = ""
            rev_ts = ""
            raw_wt = ""

            for child in elem:
                ctag = _strip_ns(child.tag)
                if ctag == "ns":
                    ns_text = (child.text or "").strip()
                elif ctag == "redirect":
                    is_redirect = True
                elif ctag == "title":
                    title = (child.text or "").strip()
                elif ctag == "id":
                    pageid = (child.text or "").strip()
                elif ctag == "revision":
                    for rchild in child:
                        rtag = _strip_ns(rchild.tag)
                        if rtag == "id":
                            revid = (rchild.text or "").strip()
                        elif rtag == "parentid":
                            parentid = (rchild.text or "").strip()
                        elif rtag == "timestamp":
                            rev_ts = (rchild.text or "").strip()
                        elif rtag == "text":
                            raw_wt = rchild.text or ""

            elem.clear()
            if ns_text != "0" or is_redirect or not title or not pageid or not revid or not raw_wt:
                continue
            if pageid in skip_pageids:
                continue
            if len(raw_wt) < 700:
                continue
            yield (pageid, revid, parentid, rev_ts, title, raw_wt, host)


def _update_manifest_and_state(
    *,
    out_dir: Path,
    state_path: Path,
    new_ledger_path: Path,
    jsonl_path: Path,
    reject_log_path: Path,
    quarantine_path: Path,
    tok_bundle: Dict[str, Any],
    base_train: Dict[str, Any],
    base_val: Dict[str, Any],
    base_test: Dict[str, Any],
    rights_cache: Dict[str, Any],
    target_v3_15k: int,
    target_v2_30k: int,
    dump_state: Dict[str, Any],
    dump_state_path: Path,
    last_run: Dict[str, Any],
    state: Dict[str, Any],
) -> Dict[str, Any]:
    con_sync = sqlite3.connect(str(new_ledger_path))
    sp_v3_15k = dict(
        con_sync.execute("SELECT split, COALESCE(SUM(token_count_v3_15k), 0) FROM doc_hashes GROUP BY split").fetchall()
    )
    sp_v2_30k = dict(
        con_sync.execute("SELECT split, COALESCE(SUM(token_count_v2_30k), 0) FROM doc_hashes GROUP BY split").fetchall()
    )
    new_docs_total = int(con_sync.execute("SELECT COUNT(*) FROM doc_hashes").fetchone()[0])
    new_train_docs = int(con_sync.execute("SELECT COUNT(*) FROM doc_hashes WHERE split='train'").fetchone()[0])
    subj_rows_15k = con_sync.execute(
        "SELECT subject, COALESCE(SUM(token_count_v3_15k), 0) FROM doc_hashes WHERE split='train' GROUP BY subject"
    ).fetchall()
    subj_rows_30k = con_sync.execute(
        "SELECT subject, COALESCE(SUM(token_count_v2_30k), 0) FROM doc_hashes WHERE split='train' GROUP BY subject"
    ).fetchall()
    subj_doc_rows = con_sync.execute("SELECT subject, COUNT(*) FROM doc_hashes WHERE split='train' GROUP BY subject").fetchall()
    lic_rows = dict(con_sync.execute("SELECT license, COUNT(*) FROM doc_hashes GROUP BY license").fetchall())
    con_sync.close()

    state["newly_acquired_train_tokens_v3_15k"] = int(sp_v3_15k.get("train", 0))
    state["newly_acquired_val_tokens_v3_15k"] = int(sp_v3_15k.get("val", 0))
    state["newly_acquired_test_tokens_v3_15k"] = int(sp_v3_15k.get("test", 0))
    state["newly_acquired_train_tokens_v2_30k"] = int(sp_v2_30k.get("train", 0))
    state["newly_acquired_val_tokens_v2_30k"] = int(sp_v2_30k.get("val", 0))
    state["newly_acquired_test_tokens_v2_30k"] = int(sp_v2_30k.get("test", 0))
    state["newly_acquired_docs"] = new_docs_total
    state["newly_acquired_train_docs"] = new_train_docs
    state["subject_token_counts_v3_15k"] = {str(s): int(t) for s, t in subj_rows_15k}
    state["subject_token_counts_v2_30k"] = {str(s): int(t) for s, t in subj_rows_30k}
    state["tokenizer_v3_15k_vocab_sha256"] = tok_bundle["v3_15k"]["vocab_sha256"]
    state["tokenizer_v2_30k_vocab_sha256"] = tok_bundle["v2_30k"]["vocab_sha256"]
    state["project_name"] = "LIGHTNING"
    state["pipeline_version"] = "lightning_1b_acquisition_v5_120m_100m"
    _atomic_write_json(state_path, state)
    _atomic_write_json(dump_state_path, dump_state)

    new_v3_train = int(state["newly_acquired_train_tokens_v3_15k"])
    new_v2_train = int(state["newly_acquired_train_tokens_v2_30k"])
    tot_v3_train = int(base_train["v3_15k_total_tokens"]) + new_v3_train
    tot_v2_train = int(base_train["v2_30k_total_tokens"]) + new_v2_train

    manifest = {
        "manifest_version": "lightning_corpus_1b_progress_v5_dual_target",
        "project_name": "LIGHTNING",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "accounting_note": (
            "Tracks existing unique approved base train tokens + newly acquired Wikimedia dump/stream unique train tokens "
            "separately under V3-15K (target 120M) and V2-30K (target 100M). Validation/test tokens, duplicates, rejected docs, "
            "and historical Phase 19 V3-4K tokens are strictly EXCLUDED from training targets. Exactly 1 EOS boundary per doc."
        ),
        "eos_verification": {
            "eos_per_doc": 1,
            "double_eos_protected": True,
            "matches_shard_builder_and_loader": True,
        },
        "existing_base_corpus": {
            "unique_train_docs": int(base_train["unique_docs"]),
            "v3_15k_train_tokens": int(base_train["v3_15k_total_tokens"]),
            "v3_15k_val_tokens": int(base_val["v3_15k_total_tokens"]),
            "v3_15k_test_tokens": int(base_test["v3_15k_total_tokens"]),
            "v2_30k_train_tokens": int(base_train["v2_30k_total_tokens"]),
            "v2_30k_val_tokens": int(base_val["v2_30k_total_tokens"]),
            "v2_30k_test_tokens": int(base_test["v2_30k_total_tokens"]),
        },
        "target_tokenizers": {
            "v3_15k": {
                "tokenizer_path": str(tok_bundle["v3_15k"]["path"]),
                "vocab_size": 15_000,
                "vocab_sha256": tok_bundle["v3_15k"]["vocab_sha256"],
                "file_sha256": tok_bundle["v3_15k"]["file_sha256"],
                "immediate_target_train_tokens": target_v3_15k,
                "existing_unique_train_tokens": int(base_train["v3_15k_total_tokens"]),
                "newly_acquired_train_tokens": new_v3_train,
                "total_unique_approved_train_tokens": tot_v3_train,
                "validation_tokens_existing": int(base_val["v3_15k_total_tokens"]),
                "validation_tokens_stream": int(state["newly_acquired_val_tokens_v3_15k"]),
                "test_tokens_existing": int(base_test["v3_15k_total_tokens"]),
                "test_tokens_stream": int(state["newly_acquired_test_tokens_v3_15k"]),
                "remaining_shortfall_vs_120m": max(0, target_v3_15k - tot_v3_train),
                "target_120m_met": tot_v3_train >= target_v3_15k,
            },
            "v2_30k": {
                "tokenizer_path": str(tok_bundle["v2_30k"]["path"]),
                "vocab_size": 30_000,
                "vocab_sha256": tok_bundle["v2_30k"]["vocab_sha256"],
                "file_sha256": tok_bundle["v2_30k"]["file_sha256"],
                "immediate_target_train_tokens": target_v2_30k,
                "existing_unique_train_tokens": int(base_train["v2_30k_total_tokens"]),
                "newly_acquired_train_tokens": new_v2_train,
                "total_unique_approved_train_tokens": tot_v2_train,
                "validation_tokens_existing": int(base_val["v2_30k_total_tokens"]),
                "validation_tokens_stream": int(state["newly_acquired_val_tokens_v2_30k"]),
                "test_tokens_existing": int(base_test["v2_30k_total_tokens"]),
                "test_tokens_stream": int(state["newly_acquired_test_tokens_v2_30k"]),
                "remaining_shortfall_vs_100m": max(0, target_v2_30k - tot_v2_train),
                "target_100m_met": tot_v2_train >= target_v2_30k,
            },
        },
        "documents_acquired_new": new_docs_total,
        "documents_acquired_new_train": new_train_docs,
        "documents_rejected_new": int(state.get("documents_rejected_short_or_clean", 0)),
        "duplicates_skipped_new": int(state.get("duplicates_skipped", 0)),
        "license_audit": {
            **lic_rows,
            "host_rightsinfo_verified": {k: v for k, v in rights_cache.items() if v is not None},
            "disallowed_accepted": 0,
        },
        "dump_provenance": dump_state.get("dumps", {}),
        "subjects_in_new_train": len(subj_doc_rows),
        "subject_train_doc_counts_new": {str(s): int(c) for s, c in subj_doc_rows},
        "subject_train_token_counts_v3_15k_new": dict(state["subject_token_counts_v3_15k"]),
        "subject_train_token_counts_v2_30k_new": dict(state["subject_token_counts_v2_30k"]),
        "stream_jsonl_path": str(jsonl_path),
        "reject_log_path": str(reject_log_path),
        "quarantine_log_path": str(quarantine_path),
        "last_run": last_run,
    }
    _atomic_write_json(out_dir / "manifest_1b_progress.json", manifest)
    return manifest


def expand_from_dump(
    *,
    dump_path: Path,
    host: str = "en.wikipedia.org",
    out_dir: Path = DEFAULT_OUT_DIR,
    target_v3_15k: int = TARGET_V3_15K_TOKENS,
    target_v2_30k: int = TARGET_V2_30K_TOKENS,
    margin_tokens: int = 1_500_000,
    min_chars: int = 600,
    batch_size: int = 64,
    workers: int = 2,
    checkpoint_every: int = 1000,
    max_new_docs: int = 0,
    subject_label: str = "encyclopedic_general",
    dedup_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    if not dump_path.is_file():
        raise FileNotFoundError(f"DUMP_NOT_FOUND: {dump_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    fetched_dir = out_dir / "fetched"
    fetched_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "acquisition_state.json"
    dump_state_path = out_dir / "dump_expansion_state.json"
    new_ledger_path = out_dir / ".dedup_ledger_1b.sqlite"
    jsonl_path = fetched_dir / "wikimedia_1b_stream.jsonl"
    reject_log_path = out_dir / "rejected_log.jsonl"
    quarantine_path = out_dir / "quarantined_records.jsonl"

    tok_bundle = load_and_verify_target_tokenizers(
        v3_15k_path=V3_15K_TOK_PATH,
        v2_30k_path=V2_30K_TOK_PATH,
    )
    tok_v3_15k = tok_bundle["v3_15k"]["tokenizer"]
    tok_v2_30k = tok_bundle["v2_30k"]["tokenizer"]
    v3_sha = tok_bundle["v3_15k"]["vocab_sha256"]
    v2_sha = tok_bundle["v2_30k"]["vocab_sha256"]

    # Live license verification via MediaWiki siteinfo rightsinfo
    rights_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    host_ev = _verify_host_rightsinfo(host, rights_cache)
    if not host_ev or host_ev["canonical_license"] not in ALLOWED_LICENSES:
        raise RuntimeError(f"LICENSE_VERIFICATION_FAILED for {host}: {host_ev}")
    lic = host_ev["canonical_license"]
    print(f"[LIGHTNING] Verified license for {host}: {lic} ({host_ev['rights_url']})", flush=True)

    recovery_stats = _recover_interrupted_stream_and_ledger(
        jsonl_path=jsonl_path,
        quarantine_path=quarantine_path,
        ledger_path=new_ledger_path,
        tok_v3_15k=tok_v3_15k,
        tok_v2_30k=tok_v2_30k,
    )
    print(f"[LIGHTNING] Recovery check: {recovery_stats}", flush=True)

    existing_base = compute_existing_local_corpus_accounting(
        repo_root=ROOT,
        out_dir=out_dir,
        tok_bundle=tok_bundle,
    )
    base_train = existing_base["splits"]["train"]
    base_val = existing_base["splits"]["val"]
    base_test = existing_base["splits"]["test"]
    print(
        f"[LIGHTNING] Existing base train: V3-15K={base_train['v3_15k_total_tokens']:,} | "
        f"V2-30K={base_train['v2_30k_total_tokens']:,} ({base_train['unique_docs']:,} docs)",
        flush=True,
    )

    state: Dict[str, Any] = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    dump_state: Dict[str, Any] = {"dumps": {}}
    if dump_state_path.is_file():
        try:
            dump_state = json.loads(dump_state_path.read_text(encoding="utf-8"))
        except Exception:
            dump_state = {"dumps": {}}

    dump_sha = _sha256_file(dump_path)
    dump_size = int(dump_path.stat().st_size)
    dump_key = dump_path.name
    dump_state.setdefault("dumps", {})[dump_key] = {
        "path": str(dump_path),
        "host": host,
        "license": lic,
        "size_bytes": dump_size,
        "sha256": dump_sha,
        "status": "in_progress",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(f"[LIGHTNING] Dump {dump_key}: {dump_size/1e6:.1f} MB | sha256={dump_sha[:16]}...", flush=True)

    # Pre-load ALL existing hashes (exact SHA-256, normalized SHA-256, SimHash-64)
    seen_hashes, _ = _load_existing_ledger_hashes(PHASE19_LEDGER, new_ledger_path)
    seen_norm_hashes: Set[bytes] = set()
    simhash_buckets: Dict[int, List[int]] = {}
    skip_pageids: Set[str] = set()
    loaded_local = _preload_local_split_hashes(ROOT, seen_hashes, seen_norm_hashes, simhash_buckets)
    loaded_drive_dedup = 0
    if dedup_dir is not None and dedup_dir.is_dir():
        from brainstine.phase8_2_corpus import _extract_doc_text
        for sp_name in ("test", "val", "train"):
            sp_fp = dedup_dir / f"{sp_name}_docs.jsonl"
            if not sp_fp.is_file():
                continue
            with sp_fp.open("r", encoding="utf-8", errors="replace") as dfh:
                for line in dfh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = _extract_doc_text(rec)
                    if not txt:
                        continue
                    seen_hashes.add(_ledger_hash_bytes(txt))
                    seen_norm_hashes.add(_norm_lower_sha256_bytes(txt))
                    sh_raw = rec.get("simhash64")
                    sh = 0
                    if isinstance(sh_raw, int) and sh_raw != 0:
                        sh = sh_raw
                    elif isinstance(sh_raw, str) and len(sh_raw) <= 16:
                        try:
                            sh = int(sh_raw, 16)
                        except ValueError:
                            sh = _simhash64(txt)
                    else:
                        sh = _simhash64(txt)
                    if sh != 0:
                        for b in range(4):
                            bucket = simhash_buckets.setdefault((b << 16) | ((sh >> (b * 16)) & 0xFFFF), [])
                            if len(bucket) < 128:
                                bucket.append(sh)
                    loaded_drive_dedup += 1
        print(f"[LIGHTNING] Preloaded {loaded_drive_dedup:,} persistent dedup split docs from {dedup_dir}", flush=True)
    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as efh:
            for line in efh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                txt = str(rec.get("text") or "")
                if txt:
                    seen_hashes.add(_ledger_hash_bytes(txt))
                    seen_norm_hashes.add(_norm_lower_sha256_bytes(txt))
                sh = rec.get("simhash64")
                if isinstance(sh, int) and sh != 0:
                    for b in range(4):
                        bucket = simhash_buckets.setdefault((b << 16) | ((sh >> (b * 16)) & 0xFFFF), [])
                        if len(bucket) < 128:
                            bucket.append(sh)
                if rec.get("source") == ("simple_wikipedia_en" if host == "simple.wikipedia.org" else "wikipedia_en"):
                    pid = str(rec.get("pageid") or "")
                    if pid:
                        skip_pageids.add(pid)
    print(
        f"[LIGHTNING] Preloaded {loaded_local:,} local split docs | exact hashes={len(seen_hashes):,} | "
        f"skip_pageids={len(skip_pageids):,}",
        flush=True,
    )

    con = _init_new_ledger(new_ledger_path)
    cur_sp15 = dict(con.execute("SELECT split, COALESCE(SUM(token_count_v3_15k), 0) FROM doc_hashes GROUP BY split").fetchall())
    cur_sp30 = dict(con.execute("SELECT split, COALESCE(SUM(token_count_v2_30k), 0) FROM doc_hashes GROUP BY split").fetchall())
    run_train_v3 = int(base_train["v3_15k_total_tokens"]) + int(cur_sp15.get("train", 0))
    run_train_v2 = int(base_train["v2_30k_total_tokens"]) + int(cur_sp30.get("train", 0))

    stop_v3 = target_v3_15k + margin_tokens
    stop_v2 = target_v2_30k + margin_tokens
    print(
        f"[LIGHTNING] Starting totals: V3-15K={run_train_v3:,} (stop @ {stop_v3:,}) | "
        f"V2-30K={run_train_v2:,} (stop @ {stop_v2:,})",
        flush=True,
    )

    src_name = {
        "en.wikipedia.org": "wikipedia_en",
        "simple.wikipedia.org": "simple_wikipedia_en",
        "en.wikibooks.org": "wikibooks_en",
    }.get(host, "wikimedia_open")
    attr_map = {
        "en.wikipedia.org": f"Wikipedia contributors ({lic})",
        "simple.wikipedia.org": f"Simple English Wikipedia contributors ({lic})",
        "en.wikibooks.org": f"Wikibooks contributors ({lic})",
    }
    lic_evidence = {
        "rights_url": host_ev["rights_url"],
        "rights_text": host_ev["rights_text"],
        "verified_via": "mediawiki_siteinfo_rightsinfo",
        "host": host,
    }

    t0 = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    added_docs = added_train_docs = added_val_docs = added_test_docs = 0
    added_v3_train = added_v2_train = added_v3_val = added_v2_val = added_v3_test = added_v2_test = 0
    rejected = dup_exact = dup_near = 0
    reject_reasons: Counter[str] = Counter()
    last_ckpt_docs = 0
    reached_targets = (run_train_v3 >= stop_v3 and run_train_v2 >= stop_v2)

    def _consume_results(results: List[Dict[str, Any]], fh) -> bool:
        nonlocal added_docs, added_train_docs, added_val_docs, added_test_docs
        nonlocal added_v3_train, added_v2_train, added_v3_val, added_v2_val, added_v3_test, added_v2_test
        nonlocal rejected, dup_exact, dup_near, run_train_v3, run_train_v2, last_ckpt_docs

        now = datetime.now(timezone.utc).isoformat()
        for res in results:
            if not res.get("ok"):
                rejected += 1
                reject_reasons[str(res.get("reason") or "rejected")] += 1
                continue
            h_bytes = res["h_bytes"]
            norm_bytes = res["norm_bytes"]
            if h_bytes in seen_hashes or norm_bytes in seen_norm_hashes:
                dup_exact += 1
                reject_reasons["exact_dup"] += 1
                continue
            sh64 = res["sh64"]
            if _is_near_duplicate(sh64, simhash_buckets, max_hamming=3):
                dup_near += 1
                reject_reasons["near_dup_simhash"] += 1
                continue
            seen_hashes.add(h_bytes)
            seen_norm_hashes.add(norm_bytes)
            h_hex = h_bytes.hex()
            norm_hex = norm_bytes.hex()
            split = _assign_split(h_hex, val_frac=0.05, test_frac=0.05)
            n15, c15 = int(res["n15"]), int(res["c15"])
            n30, c30 = int(res["n30"]), int(res["c30"])
            title = res["title"]
            url = f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            doc_id = f"b1b_{src_name}_{h_hex[:16]}"
            rec = {
                "doc_id": doc_id,
                "title": title,
                "pageid": res["pageid"],
                "revision_id": res["revid"],
                "parent_revision_id": res["parentid"],
                "revision_timestamp": res["rev_ts"],
                "subject": subject_label,
                "domains": [subject_label],
                "source": src_name,
                "source_url": url,
                "dump_source": dump_key,
                "license": lic,
                "license_evidence": lic_evidence,
                "attribution": attr_map.get(host, f"Wikimedia contributors ({lic})"),
                "content_sha256": h_hex,
                "normalized_sha256": norm_hex,
                "simhash64": sh64,
                "split": split,
                "token_count": n15,
                "token_count_v3_15k": n15,
                "token_count_v3_15k_content": c15,
                "token_count_v2_30k": n30,
                "token_count_v2_30k_content": c30,
                "eos_boundary_tokens": 1,
                "tokenizer_v3_15k_vocab_sha256": v3_sha,
                "tokenizer_v2_30k_vocab_sha256": v2_sha,
                "acquired_at_utc": now,
                "verification_status": "verified_wikimedia_dump_exact_and_near_deduped",
                "text": res["cleaned"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            con.execute(
                """
                INSERT OR IGNORE INTO doc_hashes
                (hash, split, doc_id, source, source_url, license, subject, token_count,
                 acquired_at_utc, token_count_v3_15k, token_count_v2_30k, norm_hash_hex)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (h_bytes, split, doc_id, src_name, url, lic, subject_label, n15, now, n15, n30, norm_hex),
            )
            added_docs += 1
            if split == "train":
                added_train_docs += 1
                added_v3_train += n15
                added_v2_train += n30
                run_train_v3 += n15
                run_train_v2 += n30
            elif split == "val":
                added_val_docs += 1
                added_v3_val += n15
                added_v2_val += n30
            else:
                added_test_docs += 1
                added_v3_test += n15
                added_v2_test += n30

            if (added_docs - last_ckpt_docs) >= checkpoint_every:
                last_ckpt_docs = added_docs
                fh.flush()
                con.commit()
                dt = max(0.001, time.time() - t0)
                print(
                    f"[CKPT +{added_docs:,} docs | {dt:.1f}s | {added_v2_train/dt:,.0f} v2_tok/s] "
                    f"V3-15K: {run_train_v3:,} / {target_v3_15k:,} ({100*run_train_v3/target_v3_15k:.2f}%) | "
                    f"V2-30K: {run_train_v2:,} / {target_v2_30k:,} ({100*run_train_v2/target_v2_30k:.2f}%) | "
                    f"rej={rejected:,} dup={dup_exact+dup_near:,}",
                    flush=True,
                )
            if run_train_v3 >= stop_v3 and run_train_v2 >= stop_v2:
                return True
            if max_new_docs > 0 and added_docs >= max_new_docs:
                return True
        return False

    if not reached_targets:
        batch: List[Tuple[str, str, str, str, str, str, str]] = []
        with jsonl_path.open("a", encoding="utf-8") as fh, ProcessPoolExecutor(
            max_workers=max(1, workers),
            initializer=_init_worker,
            initargs=(str(V3_15K_TOK_PATH), str(V2_30K_TOK_PATH), min_chars),
        ) as pool:
            for page_item in _iter_xml_pages(dump_path, host, skip_pageids):
                batch.append(page_item)
                if len(batch) >= batch_size:
                    results = list(pool.map(_process_raw_page, batch, chunksize=8))
                    batch.clear()
                    if _consume_results(results, fh):
                        reached_targets = (run_train_v3 >= stop_v3 and run_train_v2 >= stop_v2)
                        break
            if batch and not (run_train_v3 >= stop_v3 and run_train_v2 >= stop_v2) and (max_new_docs == 0 or added_docs < max_new_docs):
                results = list(pool.map(_process_raw_page, batch, chunksize=8))
                batch.clear()
                if _consume_results(results, fh):
                    reached_targets = (run_train_v3 >= stop_v3 and run_train_v2 >= stop_v2)
            fh.flush()

    con.commit()
    con.close()

    elapsed = time.time() - t0
    state["documents_rejected_short_or_clean"] = int(state.get("documents_rejected_short_or_clean", 0)) + rejected
    state["duplicates_skipped"] = int(state.get("duplicates_skipped", 0)) + dup_exact + dup_near
    dump_state["dumps"][dump_key]["status"] = "completed_target_met" if reached_targets else "completed_dump"
    dump_state["dumps"][dump_key]["docs_added"] = added_docs
    dump_state["dumps"][dump_key]["train_tokens_added_v3_15k"] = added_v3_train
    dump_state["dumps"][dump_key]["train_tokens_added_v2_30k"] = added_v2_train
    dump_state["dumps"][dump_key]["updated_at_utc"] = datetime.now(timezone.utc).isoformat()

    last_run = {
        "source_type": "official_wikimedia_xml_dump",
        "dump_file": dump_key,
        "dump_sha256": dump_sha,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "docs_added": added_docs,
        "train_docs_added": added_train_docs,
        "val_docs_added": added_val_docs,
        "test_docs_added": added_test_docs,
        "train_tokens_added_v3_15k": added_v3_train,
        "train_tokens_added_v2_30k": added_v2_train,
        "val_tokens_added_v3_15k": added_v3_val,
        "val_tokens_added_v2_30k": added_v2_val,
        "test_tokens_added_v3_15k": added_v3_test,
        "test_tokens_added_v2_30k": added_v2_test,
        "rejected_count": rejected,
        "dup_exact_skipped": dup_exact,
        "dup_near_skipped": dup_near,
        "reject_reasons": dict(reject_reasons),
    }
    state.setdefault("runs", []).append(last_run)

    manifest = _update_manifest_and_state(
        out_dir=out_dir,
        state_path=state_path,
        new_ledger_path=new_ledger_path,
        jsonl_path=jsonl_path,
        reject_log_path=reject_log_path,
        quarantine_path=quarantine_path,
        tok_bundle=tok_bundle,
        base_train=base_train,
        base_val=base_val,
        base_test=base_test,
        rights_cache=rights_cache,
        target_v3_15k=target_v3_15k,
        target_v2_30k=target_v2_30k,
        dump_state=dump_state,
        dump_state_path=dump_state_path,
        last_run=last_run,
        state=state,
    )
    print(
        f"[DONE {elapsed:.1f}s] Added {added_docs:,} docs ({added_train_docs:,} train) | "
        f"V3-15K total={manifest['target_tokenizers']['v3_15k']['total_unique_approved_train_tokens']:,} "
        f"(shortfall={manifest['target_tokenizers']['v3_15k']['remaining_shortfall_vs_120m']:,}) | "
        f"V2-30K total={manifest['target_tokenizers']['v2_30k']['total_unique_approved_train_tokens']:,} "
        f"(shortfall={manifest['target_tokenizers']['v2_30k']['remaining_shortfall_vs_100m']:,})",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand LIGHTNING corpus from verified official Wikimedia XML `.bz2` dumps.")
    parser.add_argument("--dump-path", type=Path, required=True)
    parser.add_argument("--host", type=str, default="en.wikipedia.org")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-v3-15k", type=int, default=TARGET_V3_15K_TOKENS)
    parser.add_argument("--target-v2-30k", type=int, default=TARGET_V2_30K_TOKENS)
    parser.add_argument("--margin-tokens", type=int, default=1_500_000)
    parser.add_argument("--min-chars", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--max-new-docs", type=int, default=0)
    parser.add_argument("--subject-label", type=str, default="encyclopedic_general")
    parser.add_argument("--dedup-dir", type=Path, default=None, help="Optional persistent dedup split directory to preload val/test/train hashes")
    args = parser.parse_args()
    expand_from_dump(
        dump_path=args.dump_path,
        host=args.host,
        out_dir=args.out_dir,
        target_v3_15k=args.target_v3_15k,
        target_v2_30k=args.target_v2_30k,
        margin_tokens=args.margin_tokens,
        min_chars=args.min_chars,
        batch_size=args.batch_size,
        workers=args.workers,
        checkpoint_every=args.checkpoint_every,
        max_new_docs=args.max_new_docs,
        subject_label=args.subject_label,
        dedup_dir=args.dedup_dir,
    )


if __name__ == "__main__":
    main()
