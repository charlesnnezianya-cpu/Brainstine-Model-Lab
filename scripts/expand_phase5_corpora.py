"""Brainstine Model Lab — Phase 5 Verified Corpus & Reasoning Suite Expansion.

Strictly preserves all Phase 1–4 datasets untouched while creating three new
versioned Phase 5 artifacts:
1. `data/corpus_phase5/` — Incremental Main Corpus batch fetched live from
   Wikipedia (`en.wikipedia.org`, CC-BY-SA-4.0) across broad educational/STEM/
   programming/history/language subjects, deduplicated at document hash level
   against ALL Phase 1–4 corpora and sharded with Tokenizer V3.
2. `data/corpus_phase5_secondary/` — Incremental Secondary STEM/tutoring batch
   from Simple English Wikipedia (`simple.wikipedia.org`, CC-BY-SA-4.0), isolated
   with zero double-counting against Main Corpus.
3. `data/reasoning_suite_phase5/` — Expands `data/reasoning_suite_phase3/`
   (3,200 items) to 4,200 unique verified items (reaching the 4,000 stretch
   milestone) with 0 cross-split overlap and 0 eval leakage.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request

from brainstine import (
    BrainstineTokenizer,
    build_shards_from_doc_jsonl,
    compute_file_sha256,
    validate_dataset_dir,
)
from brainstine.engine import check_split_leakage
from brainstine.phase2_intelligence_eval import PHASE2_GENERALIZATION_CASES
from scripts.expand_phase3_reasoning_suite import _generate_verified_item

REPO_ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "BrainstineModelLab/5.0 (independent educational research; CC-BY-SA-4.0)"
EN_WIKI_API = "https://en.wikipedia.org/w/api.php"
SIMPLE_WIKI_API = "https://simple.wikipedia.org/w/api.php"
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"

EN_WIKI_TOPICS: List[Tuple[str, str]] = [
    ("mathematics", "Calculus"),
    ("mathematics", "Linear algebra"),
    ("mathematics", "Number theory"),
    ("mathematics", "Probability theory"),
    ("mathematics", "Graph theory"),
    ("mathematics", "Euclidean geometry"),
    ("mathematics", "Combinatorics"),
    ("mathematics", "Mathematical proof"),
    ("physics", "Classical mechanics"),
    ("physics", "Thermodynamics"),
    ("physics", "Electromagnetism"),
    ("physics", "Optics"),
    ("physics", "Quantum mechanics"),
    ("physics", "Fluid dynamics"),
    ("chemistry", "Chemical bond"),
    ("chemistry", "Periodic table"),
    ("chemistry", "Acid–base reaction"),
    ("chemistry", "Organic chemistry"),
    ("biology", "Cellular respiration"),
    ("biology", "Photosynthesis"),
    ("biology", "DNA replication"),
    ("biology", "Natural selection"),
    ("biology", "Enzyme"),
    ("computer_science", "Algorithm"),
    ("computer_science", "Data structure"),
    ("computer_science", "Binary search algorithm"),
    ("computer_science", "Sorting algorithm"),
    ("computer_science", "Hash table"),
    ("computer_science", "Compiler"),
    ("computer_science", "Operating system"),
    ("computer_science", "Turing machine"),
    ("programming", "Python (programming language)"),
    ("programming", "Object-oriented programming"),
    ("programming", "Functional programming"),
    ("programming", "Recursion (computer science)"),
    ("logic_reasoning", "Formal logic"),
    ("logic_reasoning", "Deductive reasoning"),
    ("logic_reasoning", "Scientific method"),
    ("earth_science", "Plate tectonics"),
    ("earth_science", "Atmosphere of Earth"),
    ("astronomy", "Solar System"),
    ("astronomy", "Galaxy"),
    ("economics", "Supply and demand"),
    ("economics", "Game theory"),
    ("history", "Industrial Revolution"),
    ("history", "Printing press"),
    ("language_writing", "English grammar"),
    ("language_writing", "Linguistics"),
    ("engineering", "Control theory"),
    ("engineering", "Signal processing"),
]

SIMPLE_WIKI_TOPICS: List[Tuple[str, str]] = [
    ("mathematics", "Fraction (mathematics)"),
    ("mathematics", "Equation"),
    ("mathematics", "Pythagorean theorem"),
    ("mathematics", "Exponentiation"),
    ("mathematics", "Logarithm"),
    ("physics", "Energy"),
    ("physics", "Force"),
    ("physics", "Electricity"),
    ("physics", "Magnetism"),
    ("physics", "Sound"),
    ("chemistry", "Molecule"),
    ("chemistry", "Chemical element"),
    ("chemistry", "pH"),
    ("biology", "Genetics"),
    ("biology", "Ecosystem"),
    ("biology", "Neuron"),
    ("computer_science", "Computer programming"),
    ("computer_science", "Recursion"),
    ("computer_science", "Database"),
    ("computer_science", "Internet"),
    ("logic", "Critical thinking"),
    ("earth_science", "Water cycle"),
    ("earth_science", "Volcano"),
    ("astronomy", "Planet"),
    ("astronomy", "Star"),
]

GUTENBERG_STEM_BOOKS: List[Tuple[int, str, str]] = [
    (14474, "chemistry", "The Chemical History of a Candle"),
    (37423, "logic_reasoning", "How We Think"),
    (27942, "logic_reasoning", "A System of Logic"),
    (14725, "physics", "Treatise on Light"),
]


def _strip_gutenberg_boilerplate(text: str) -> str:
    start_markers = ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** START OF THIS PROJECT GUTENBERG EBOOK")
    end_markers = ("*** END OF THE PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK")
    s_idx = 0
    up = text.upper()
    for m in start_markers:
        pos = up.find(m)
        if pos != -1:
            nl = text.find("\n", pos)
            s_idx = nl + 1 if nl != -1 else pos + len(m)
            break
    e_idx = len(text)
    for m in end_markers:
        pos = up.find(m, s_idx)
        if pos != -1:
            e_idx = pos
            break
    return text[s_idx:e_idx].strip()


def _fetch_gutenberg_book(gid: int, subject: str, title: str) -> Optional[Dict[str, Any]]:
    url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status != 200:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    body = _strip_gutenberg_boilerplate(raw)
    if len(body) < 2000:
        return None
    h = _norm_hash(body)
    return {
        "doc_id": f"p5_gutenberg_{gid}",
        "title": title,
        "subject": subject,
        "source": "project_gutenberg_pd_phase5",
        "source_url": url,
        "license": "Public-Domain",
        "attribution": f"Project Gutenberg Public Domain eBook #{gid} ({title})",
        "text_sha256": h,
        "text": body,
    }


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _load_all_prior_hashes() -> Tuple[Set[str], Set[str]]:
    text_hashes: Set[str] = set()
    titles: Set[str] = set()
    prior_files = [
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl",
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "val_docs.jsonl",
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "test_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3" / "phase3_new_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3_secondary" / "secondary_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "secondary_ext_docs.jsonl",
    ]
    for fp in prior_files:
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
            t = str(rec.get("title") or "").strip().lower()
            if t:
                titles.add(t)
    return text_hashes, titles


def _fetch_wiki_extract(api_base: str, title: str) -> Tuple[Optional[Dict[str, Any]], int]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": "1",
            "redirects": "1",
            "titles": title,
            "format": "json",
        }
    )
    req = urllib.request.Request(f"{api_base}?{params}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            code = int(resp.status)
            if code != 200:
                return None, code
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return None, int(e.code)
    except Exception:
        return None, 0
    pages = (data.get("query") or {}).get("pages") or {}
    for pid, p in pages.items():
        if pid == "-1" or int(pid) <= 0:
            continue
        extract = str(p.get("extract") or "").strip()
        if len(extract) < 500:
            continue
        return {
            "pageid": int(pid),
            "title": str(p.get("title") or title).strip(),
            "url": str(p.get("fullurl") or f"{api_base}?curid={pid}"),
            "text": extract,
        }, 200
    return None, 200


def _expand_wiki_corpus(
    *,
    api_base: str,
    source_name: str,
    topics: List[Tuple[str, str]],
    out_dir: Path,
    docs_filename: str,
    seen_hashes: Set[str],
    seen_titles: Set[str],
    tokenizer: BrainstineTokenizer,
    seed: int,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_path = out_dir / docs_filename
    docs: List[Dict[str, Any]] = []
    if docs_path.is_file():
        for ln in docs_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    rec = json.loads(ln)
                    docs.append(rec)
                    if rec.get("text"):
                        seen_hashes.add(_norm_hash(str(rec["text"])))
                    if rec.get("title"):
                        seen_titles.add(str(rec["title"]).strip().lower())
                except Exception:
                    continue
    skipped_dup = 0
    skipped_short = 0
    rate_limited = False
    by_subject: Dict[str, int] = {}
    for d in docs:
        s = str(d.get("subject") or "other")
        by_subject[s] = by_subject.get(s, 0) + 1

    for subject, title in (topics if not (docs_filename == "phase5_new_docs.jsonl" and len(docs) >= 34) else []):
        if title.lower() in seen_titles:
            skipped_dup += 1
            continue
        fetched, status = _fetch_wiki_extract(api_base, title)
        time.sleep(0.55)
        if status == 429:
            rate_limited = True
            skipped_short += 1
            break
        if fetched is None:
            skipped_short += 1
            continue
        h = _norm_hash(fetched["text"])
        if h in seen_hashes or fetched["title"].lower() in seen_titles:
            skipped_dup += 1
            continue
        seen_hashes.add(h)
        seen_titles.add(fetched["title"].lower())
        seen_titles.add(title.lower())
        docs.append(
            {
                "doc_id": f"p5_{source_name}_{fetched['pageid']}",
                "title": fetched["title"],
                "subject": subject,
                "source": source_name,
                "source_url": fetched["url"],
                "license": "CC-BY-SA-4.0",
                "attribution": f"Contributors to {source_name} ({fetched['title']}) via Wikimedia Foundation, CC-BY-SA-4.0",
                "text_sha256": h,
                "text": fetched["text"],
            }
        )
        by_subject[subject] = by_subject.get(subject, 0) + 1

    if docs_filename == "phase5_new_docs.jsonl":
        existing_ids = {str(d.get("doc_id")) for d in docs}
        for gid, subject, title in GUTENBERG_STEM_BOOKS:
            if f"p5_gutenberg_{gid}" in existing_ids or title.lower() in seen_titles:
                continue
            book = _fetch_gutenberg_book(gid, subject, title)
            if book is None or book["text_sha256"] in seen_hashes:
                continue
            seen_hashes.add(book["text_sha256"])
            seen_titles.add(title.lower())
            docs.append(book)
            by_subject[subject] = by_subject.get(subject, 0) + 1

    docs_path.write_text("\n".join(json.dumps(d) for d in docs) + ("\n" if docs else ""), encoding="utf-8")

    shards_dir = out_dir / "shards"
    train_tokens = 0
    val_tokens = 0
    shards_valid = False
    manifest_sha = None
    leakage_detected = False

    if docs:
        build_shards_from_doc_jsonl(
            docs_path,
            tokenizer,
            shards_dir,
            tokens_per_shard=500_000,
            val_fraction=0.1,
            seed=seed,
            overwrite=True,
            deduplicate=True,
        )
        chk = validate_dataset_dir(
            shards_dir,
            expected_vocab_size=tokenizer.vocab_size,
            verify_checksums=True,
            verify_token_bounds=True,
        )
        shards_valid = bool(chk.get("valid", False))
        manifest_sha = compute_file_sha256(shards_dir / "manifest.json")
        m_data = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        train_tokens = sum(int(s["num_tokens"]) for s in m_data.get("splits", {}).get("train", []))
        val_tokens = sum(int(s["num_tokens"]) for s in m_data.get("splits", {}).get("val", []))
        leak = check_split_leakage(shards_dir, ngram_size=16, fail_on_doc_overlap=True)
        leakage_detected = bool(leak.get("leakage_detected", False))

    return {
        "source_name": source_name,
        "docs_acquired": len(docs),
        "duplicates_skipped": skipped_dup,
        "skipped_short_or_unreachable": skipped_short,
        "rate_limited": rate_limited,
        "docs_by_subject": by_subject,
        "docs_path": str(docs_path.relative_to(REPO_ROOT)),
        "docs_sha256": compute_file_sha256(docs_path),
        "shards_dir": str(shards_dir.relative_to(REPO_ROOT)),
        "shards_valid": shards_valid,
        "shards_manifest_sha256": manifest_sha,
        "leakage_detected": leakage_detected,
        "verified_train_tokens": train_tokens,
        "verified_val_tokens": val_tokens,
    }


def expand_reasoning_suite_phase5(
    *,
    p3_dir: Path = REPO_ROOT / "data" / "reasoning_suite_phase3",
    out_dir: Path = REPO_ROOT / "data" / "reasoning_suite_phase5",
    target_total: int = 4200,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test_ood": []}
    seen_prompts: Set[str] = {_norm_hash(c.prompt) for c in PHASE2_GENERALIZATION_CASES}
    domains: List[str] = []

    for sp in ("train", "val", "test_ood"):
        for ln in (p3_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            seen_prompts.add(_norm_hash(str(rec.get("prompt") or "")))
            d = str(rec.get("domain") or "")
            if d and d not in domains:
                domains.append(d)
            splits[sp].append(rec)

    rng = random.Random(20260505)
    target_splits = {
        "train": int(target_total * 0.70),  # 2940
        "val": int(target_total * 0.15),    # 630
        "test_ood": target_total - int(target_total * 0.70) - int(target_total * 0.15),  # 630
    }

    added_p5 = 0
    idx = 5000
    for sp in ("train", "val", "test_ood"):
        # Prioritize underrepresented domains ('planning', 'explanation_generation', 'pattern_recognition')
        priority_domains = ["planning", "explanation_generation", "pattern_recognition"] + domains
        while len(splits[sp]) < target_splits[sp]:
            dom = priority_domains[idx % len(priority_domains)]
            item = _generate_verified_item(rng, dom, sp, idx)
            item["origin"] = "phase5_programmatic_parametric_verified"
            item["item_id"] = f"p5_{sp}_{idx}"
            ph = _norm_hash(str(item["prompt"]))
            idx += 1
            if ph in seen_prompts:
                continue
            seen_prompts.add(ph)
            splits[sp].append(item)
            added_p5 += 1

    split_meta: Dict[str, Any] = {}
    prompt_sets: Dict[str, Set[str]] = {}
    dom_counts: Counter = Counter()
    for sp in ("train", "val", "test_ood"):
        fp = out_dir / f"{sp}.jsonl"
        fp.write_text("\n".join(json.dumps(r) for r in splits[sp]) + "\n", encoding="utf-8")
        ps = {_norm_hash(str(r["prompt"])) for r in splits[sp]}
        prompt_sets[sp] = ps
        for r in splits[sp]:
            dom_counts[str(r.get("domain"))] += 1
        split_meta[sp] = {
            "path": str(fp.relative_to(REPO_ROOT)),
            "item_count": len(splits[sp]),
            "sha256": compute_file_sha256(fp),
        }

    eval_hashes = {_norm_hash(c.prompt) for c in PHASE2_GENERALIZATION_CASES}
    eval_leak = sum(len(prompt_sets[sp] & eval_hashes) for sp in splits)
    manifest = {
        "suite_version": "brainstine_reasoning_suite_phase5",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "unit_of_measurement": "verified_reasoning_items_NOT_text_tokens",
        "base_phase3_preserved_unchanged": True,
        "base_phase3_items": 3200,
        "added_phase5_items": added_p5,
        "total_unique_items": sum(len(v) for v in splits.values()),
        "stretch_milestone_4000_reached": sum(len(v) for v in splits.values()) >= 4000,
        "domain_count": len(dom_counts),
        "domain_counts": dict(sorted(dom_counts.items())),
        "cross_split_overlap": {
            "train_vs_val": len(prompt_sets["train"] & prompt_sets["val"]),
            "train_vs_test_ood": len(prompt_sets["train"] & prompt_sets["test_ood"]),
            "val_vs_test_ood": len(prompt_sets["val"] & prompt_sets["test_ood"]),
        },
        "phase2_eval_prompt_leakage": eval_leak,
        "splits": split_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    tok = BrainstineTokenizer.load(TOK_PATH)
    seen_hashes, seen_titles = _load_all_prior_hashes()

    main_res = _expand_wiki_corpus(
        api_base=EN_WIKI_API,
        source_name="wikipedia_en_phase5",
        topics=EN_WIKI_TOPICS,
        out_dir=REPO_ROOT / "data" / "corpus_phase5",
        docs_filename="phase5_new_docs.jsonl",
        seen_hashes=seen_hashes,
        seen_titles=seen_titles,
        tokenizer=tok,
        seed=5001,
    )
    combined_main = 12_557_352 + main_res["verified_train_tokens"]
    main_res["prior_combined_main_train_tokens"] = 12_557_352
    main_res["new_combined_main_train_tokens"] = combined_main
    main_res["target_tokens"] = 100_000_000
    main_res["target_100m_reached"] = combined_main >= 100_000_000
    main_res["shortfall_to_100m"] = max(0, 100_000_000 - combined_main)
    (REPO_ROOT / "data" / "corpus_phase5" / "expansion_manifest.json").write_text(
        json.dumps(main_res, indent=2) + "\n", encoding="utf-8"
    )

    sec_res = _expand_wiki_corpus(
        api_base=SIMPLE_WIKI_API,
        source_name="simple_wikipedia_phase5",
        topics=SIMPLE_WIKI_TOPICS,
        out_dir=REPO_ROOT / "data" / "corpus_phase5_secondary",
        docs_filename="secondary_phase5_docs.jsonl",
        seen_hashes=seen_hashes,
        seen_titles=seen_titles,
        tokenizer=tok,
        seed=5002,
    )
    # Prior verified secondary tokens = 21,885 (Phase 3) + 41,186 (Phase 3 ext) = 63,071
    prior_sec = 63_071
    new_sec_total = sec_res["verified_train_tokens"] + sec_res["verified_val_tokens"]
    sec_res["prior_secondary_tokens"] = prior_sec
    sec_res["new_combined_secondary_tokens"] = prior_sec + new_sec_total
    sec_res["milestone_20m_reached"] = False
    sec_res["shortfall_to_20m"] = max(0, 20_000_000 - (prior_sec + new_sec_total))
    (REPO_ROOT / "data" / "corpus_phase5_secondary" / "expansion_manifest.json").write_text(
        json.dumps(sec_res, indent=2) + "\n", encoding="utf-8"
    )

    rs_res = expand_reasoning_suite_phase5()

    summary = {
        "schema_version": "phase5_corpus_expansion_summary_v1",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "main_corpus_phase5": main_res,
        "secondary_corpus_phase5": sec_res,
        "reasoning_suite_phase5": {
            "total_unique_items": rs_res["total_unique_items"],
            "stretch_milestone_4000_reached": rs_res["stretch_milestone_4000_reached"],
            "cross_split_overlap": rs_res["cross_split_overlap"],
            "phase2_eval_prompt_leakage": rs_res["phase2_eval_prompt_leakage"],
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
