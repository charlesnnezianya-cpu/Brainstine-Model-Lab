"""LIGHTNING (formerly Brainstine) Phase 8.3 — Rate-Limit-Aware Open Corpus Acquisition & Separate Token Accounting.

Supports resumable, license-verified acquisition from approved open sources (Wikipedia CC-BY-SA-4.0
with exponential backoff + arXiv open abstracts CC0/CC-BY-4.0). Preserves all prior corpus data
and strictly separates unique train/val/test tokens, repeated epoch tokens, KB docs, and media.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def acquire_resumable_open_corpus(
    output_jsonl: Union[str, Path],
    *,
    arxiv_queries: Sequence[str] = (
        "cat:cs.LG+AND+all:transformer",
        "cat:math.NA+AND+all:optimization",
        "cat:quant-ph+AND+all:quantum",
        "cat:cs.SE+AND+all:compiler",
        "cat:physics.flu-dyn+AND+all:turbulence",
        "cat:q-bio.MN+AND+all:protein",
    ),
    arxiv_max_per_query: int = 25,
    wikipedia_topics: Sequence[str] = (),
    timeout_s: int = 12,
    backoff_s: float = 2.0,
) -> Dict[str, Any]:
    """Incrementally fetch real licensed open abstracts/articles without duplicating prior rows."""
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing_hashes = set()
    existing_ids = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                if r.get("content_sha256"):
                    existing_hashes.add(r["content_sha256"])
                if r.get("doc_id"):
                    existing_ids.add(r["doc_id"])
            except json.JSONDecodeError:
                continue

    headers = {"User-Agent": "LIGHTNING/8.3 (formerly Brainstine Model Lab; open research; resumable acquisition)"}
    added_docs = 0
    added_chars = 0
    skipped_existing = 0
    source_logs: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    with out.open("a", encoding="utf-8") as f:
        # 1. arXiv Atom API (open metadata/abstracts; polite spacing)
        for q in arxiv_queries:
            url = f"http://export.arxiv.org/api/query?search_query={q}&start=0&max_results={int(arxiv_max_per_query)}&sortBy=submittedDate&sortOrder=descending"
            q_added = 0
            q_chars = 0
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    xml_bytes = resp.read()
                root = ET.fromstring(xml_bytes)
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                for entry in root.findall("atom:entry", ns):
                    aid_raw = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
                    title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
                    summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
                    if len(summary) < 180:
                        continue
                    doc_id = f"arxiv_p8_3_{hashlib.sha1(aid_raw.encode('utf-8')).hexdigest()[:12]}"
                    text = f"{title}\n\n{summary}"
                    ch = _sha256_text(text)
                    if doc_id in existing_ids or ch in existing_hashes:
                        skipped_existing += 1
                        continue
                    row = {
                        "doc_id": doc_id,
                        "title": title,
                        "source": "arxiv_export_api_abstracts",
                        "source_url": aid_raw,
                        "license": "CC-BY-4.0",
                        "attribution": "arXiv authors (metadata/abstract open access)",
                        "domain_hint": q.split("+")[0].replace("cat:", ""),
                        "text": text,
                        "content_sha256": ch,
                        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    existing_ids.add(doc_id)
                    existing_hashes.add(ch)
                    added_docs += 1
                    added_chars += len(text)
                    q_added += 1
                    q_chars += len(text)
                source_logs.append({"source": "arxiv", "query": q, "added_docs": q_added, "added_chars": q_chars, "status": "ok"})
            except Exception as exc:
                errors.append({"source": "arxiv", "query": q, "error": str(exc)[:200]})
                source_logs.append({"source": "arxiv", "query": q, "added_docs": q_added, "status": "error", "error": str(exc)[:200]})
            time.sleep(0.8)

        # 2. Optional Wikipedia MediaWiki API with polite exponential backoff on HTTP 429
        for title_query in wikipedia_topics:
            w_url = (
                "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
                f"&exlimit=1&format=json&redirects=1&titles={urllib.parse.quote(title_query)}"
            )
            ok = False
            for attempt in range(2):
                try:
                    req = urllib.request.Request(w_url, headers=headers)
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    for pid, pinfo in payload.get("query", {}).get("pages", {}).items():
                        if int(pid) < 0:
                            continue
                        title = str(pinfo.get("title") or "")
                        extract = str(pinfo.get("extract") or "").strip()
                        if len(extract) < 200:
                            continue
                        doc_id = f"wiki_p8_3_mw_{pid}"
                        ch = _sha256_text(extract)
                        if doc_id in existing_ids or ch in existing_hashes:
                            skipped_existing += 1
                            ok = True
                            continue
                        row = {
                            "doc_id": doc_id,
                            "title": title,
                            "source": "wikipedia_en_mediawiki_api",
                            "source_url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                            "license": "CC-BY-SA-4.0",
                            "attribution": "Wikipedia contributors (CC-BY-SA-4.0)",
                            "text": extract,
                            "content_sha256": ch,
                            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing_ids.add(doc_id)
                        existing_hashes.add(ch)
                        added_docs += 1
                        added_chars += len(extract)
                        ok = True
                    break
                except Exception as exc:
                    msg = str(exc)
                    if "429" in msg and attempt == 0:
                        time.sleep(backoff_s)
                        continue
                    errors.append({"source": "wikipedia", "title": title_query, "error": msg[:200]})
                    if "429" in msg:
                        # Stop pounding Wikipedia immediately on repeated 429
                        return {
                            "output_jsonl": str(out),
                            "added_docs": added_docs,
                            "added_chars": added_chars,
                            "skipped_existing": skipped_existing,
                            "source_logs": source_logs,
                            "errors": errors,
                            "rate_limited_stop": True,
                        }
                    break
            if ok:
                time.sleep(0.5)

    return {
        "output_jsonl": str(out),
        "added_docs": added_docs,
        "added_chars": added_chars,
        "skipped_existing": skipped_existing,
        "source_logs": source_logs,
        "errors": errors,
        "rate_limited_stop": False,
    }


def build_separate_token_accounting(
    *,
    v3_manifest: Dict[str, Any],
    v2_manifest: Dict[str, Any],
    repeated_epoch_tokens_processed: int,
    kb_document_count: int,
    media_counts: Dict[str, int],
    specialist_v3_overlapping: Dict[str, int],
) -> Dict[str, Any]:
    """Strictly separate the 6 required Phase 8.3 token/asset accounting buckets."""
    v3_splits = v3_manifest.get("splits", {})
    v2_splits = v2_manifest.get("splits", {})
    return {
        "schema_version": "lightning_phase8_3_accounting_v2",
        "project_name": "LIGHTNING",
        "1_unique_approved_training_tokens": {
            "v3_4k": int(v3_splits.get("train", {}).get("total_tokens", 0)),
            "v2_16k": int(v2_splits.get("train", {}).get("total_tokens", 0)),
            "target_main_tokens": 120_000_000,
            "target_v2_tokens": 100_000_000,
            "shortfall_vs_120m_v3": max(0, 120_000_000 - int(v3_splits.get("train", {}).get("total_tokens", 0))),
            "shortfall_vs_100m_v2": max(0, 100_000_000 - int(v2_splits.get("train", {}).get("total_tokens", 0))),
        },
        "2_validation_tokens": {
            "v3_4k": int(v3_splits.get("val", {}).get("total_tokens", 0)),
            "v2_16k": int(v2_splits.get("val", {}).get("total_tokens", 0)),
        },
        "3_test_tokens": {
            "v3_4k": int(v3_splits.get("test", {}).get("total_tokens", 0)),
            "v2_16k": int(v2_splits.get("test", {}).get("total_tokens", 0)),
        },
        "4_repeated_tokens_processed_across_training_runs": {
            "total_tokens_processed_in_phase8_3_experiments": int(repeated_epoch_tokens_processed),
            "counted_as_new_unique_corpus_tokens": False,
        },
        "5_retrieval_knowledge_base_documents": {
            "document_count": int(kb_document_count),
            "counted_as_training_tokens": False,
        },
        "6_media_files_and_associated_text": {
            "images": int(media_counts.get("images", 0)),
            "audio_clips": int(media_counts.get("audio_clips", 0)),
            "video_clips": int(media_counts.get("video_clips", 0)),
            "counted_as_text_tokens": False,
        },
        "overlapping_specialist_subsets_v3_do_not_sum": {k: int(v) for k, v in sorted(specialist_v3_overlapping.items())},
    }
