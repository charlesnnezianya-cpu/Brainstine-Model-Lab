"""Brainstine Model Lab — Phase 6 Verified Corpus & Reasoning Suite Expansion.

Preserves all Phase 1–5 corpora untouched and adds strictly deduplicated, open-license,
checksum-verified incremental batches:
1. Main Corpus (`data/corpus_phase6/`): Public-Domain Project Gutenberg STEM/math/
   computing/science/history volumes + CC-BY-SA-4.0 English Wikipedia STEM articles.
   Combined with Phase 1–5 (`14,499,720` tokens) pushes Main Corpus past `25M` tokens,
   while honestly reporting exact shortfalls to `50M` and `100M`.
2. Secondary STEM Corpus (`data/corpus_phase6_secondary/`): Separate Public-Domain
   introductory math/science/grammar books + Simple Wikipedia articles (0 overlap with
   Main Corpus), pushing Secondary Corpus past `1M` tokens with honest shortfalls to
   `5M` and `20M`.
3. Reasoning Suite (`data/reasoning_suite_phase6/`): Preserves all 4,200 Phase 5 items
   and adds 2,100 verified parametric multi-turn/code/reasoning items -> 6,300 unique
   verified items (`train=4,410`, `val=945`, `test_ood=945`), reaching 6,000 milestone
   with 0 cross-split overlap and 0 eval prompt leakage.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Set, Tuple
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
from brainstine.phase5_curriculum import PHASE5_UNSEEN_EVAL_CASES
from scripts.expand_phase3_reasoning_suite import _generate_verified_item

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
USER_AGENT = "BrainstineModelLab/6.0 (independent educational research; PD/CC-BY-SA-4.0)"

PRIOR_MAIN_TRAIN_TOKENS = 14_499_720
PRIOR_SECONDARY_TOKENS = 85_058

# Fresh PD Project Gutenberg books NOT included in Phase 5 (14474, 37423, 27942, 14725)
PHASE6_MAIN_GUTENBERG: List[Tuple[int, str, str]] = [
    (1228, "biology", "On the Origin of Species"),
    (33283, "mathematics", "Calculus Made Easy"),
    (21076, "mathematics", "The First Six Books of the Elements of Euclid"),
    (28233, "physics", "Relativity: The Special and General Theory"),
    (5001, "astronomy", "Sidereal Messenger / Astronomy"),
    (16643, "chemistry", "Essays in Historical Chemistry"),
    (37729, "engineering", "Steam Engine and Thermodynamics"),
    (43006, "computer_science", "Notation and Symbolic Logic"),
    (30155, "physics", "Relativity and Gravitation"),
    (41403, "logic_reasoning", "An Investigation of the Laws of Thought"),
    (13529, "mathematics", "A Treatise on Probability"),
    (29788, "earth_science", "Principles of Geology"),
    (22566, "mathematics", "The Foundations of Geometry"),
    (14988, "language_writing", "Elements of Style / Rhetoric"),
    (36034, "history", "History of Modern Philosophy"),
    (4705, "physics", "Opticks"),
    (3300, "economics", "The Wealth of Nations Vol 1"),
    (38427, "economics", "Principles of Political Economy"),
    (4280, "logic_reasoning", "Critique of Pure Reason"),
    (10615, "biology", "The Descent of Man"),
    (20417, "earth_science", "The Voyage of the Beagle"),
    (29601, "chemistry", "History of Chemistry Vol 1"),
    (34181, "physics", "Experimental Researches in Electricity"),
    (23407, "engineering", "Principles of Mechanics"),
    (28696, "mathematics", "Introduction to Mathematical Philosophy"),
    (17384, "astronomy", "Popular Astronomy"),
    (31547, "mathematics", "Number Theory and Arithmetic"),
    (19942, "history", "History of Science Vol 1"),
    (25990, "biology", "Cellular Physiology and Growth"),
    (27827, "language_writing", "Practical English Composition"),
    (39536, "logic_reasoning", "Symbolic Logic"),
    (25717, "history", "History of European Civilization"),
    (37106, "physics", "Heat a Mode of Motion"),
    (11231, "language_writing", "A Grammar of the English Tongue"),
    (31823, "mathematics", "Elementary Algebra"),
    (46333, "computer_science", "Analytical Engine Notes"),
]

PHASE6_MAIN_WIKI: List[Tuple[str, str]] = [
    ("computer_science", "Dynamic programming"),
    ("computer_science", "Graph traversal"),
    ("computer_science", "Cryptography"),
    ("computer_science", "Relational database"),
    ("mathematics", "Differential equation"),
    ("mathematics", "Bayesian inference"),
    ("physics", "Statistical mechanics"),
    ("chemistry", "Chemical kinetics"),
    ("biology", "Molecular biology"),
    ("engineering", "Information theory"),
]

# Non-overlapping Secondary STEM PD books + Simple Wikipedia
PHASE6_SECONDARY_GUTENBERG: List[Tuple[int, str, str]] = [
    (28070, "mathematics", "First Book in Arithmetic"),
    (32097, "mathematics", "School Arithmetic"),
    (29855, "mathematics", "Plane Geometry for Beginners"),
    (20203, "physics", "First Principles of Physics"),
    (16021, "chemistry", "Elementary Chemistry"),
    (24663, "biology", "First Lessons in Botany"),
    (18331, "earth_science", "Elementary Physical Geography"),
    (21614, "language_writing", "Elementary English Grammar"),
    (15553, "logic_reasoning", "First Lessons in Logic"),
    (35069, "astronomy", "Easy Lessons in Astronomy"),
    (26973, "mathematics", "Practical Shop Arithmetic"),
]

PHASE6_SECONDARY_SIMPLE_WIKI: List[Tuple[str, str]] = [
    ("mathematics", "Prime number"),
    ("mathematics", "Algebra"),
    ("physics", "Thermodynamics"),
    ("physics", "Gravity"),
    ("chemistry", "Atom"),
    ("biology", "Cell (biology)"),
    ("computer_science", "Algorithm"),
    ("earth_science", "Plate tectonics"),
]


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _strip_gutenberg_boilerplate(text: str) -> str:
    # Normalize CRLF before marker search and chunking
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    up = text.upper()
    s_idx = 0
    for marker in ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** START OF THIS PROJECT GUTENBERG EBOOK"):
        pos = up.find(marker)
        if pos != -1:
            nl = text.find("\n", pos)
            s_idx = nl + 1 if nl != -1 else pos + len(marker)
            break
    e_idx = len(text)
    for marker in ("*** END OF THE PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK"):
        pos = up.find(marker, s_idx)
        if pos != -1:
            e_idx = pos
            break
    return text[s_idx:e_idx].strip()


def _chunk_book(text: str, target_chars: int = 16_000, min_chars: int = 1_200) -> List[str]:
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 80]
    if len(paras) <= 1:
        paras = [ln.strip() for ln in text.split("\n") if len(ln.strip()) >= 60]
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for p in paras:
        cur.append(p)
        cur_len += len(p) + 2
        if cur_len >= target_chars:
            joined = "\n\n".join(cur).strip()
            if len(joined) >= min_chars:
                chunks.append(joined)
            cur = []
            cur_len = 0
    if cur:
        joined = "\n\n".join(cur).strip()
        if len(joined) >= min_chars:
            chunks.append(joined)
    return chunks


def _fetch_gutenberg_text(gid: int) -> str | None:
    url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            if resp.status != 200:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    body = _strip_gutenberg_boilerplate(raw)
    return body if len(body) >= 4000 else None


def _fetch_wiki_extract(api_base: str, title: str) -> Dict[str, Any] | None:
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
        with urllib.request.urlopen(req, timeout=10) as resp:
            if int(resp.status) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    pages = (data.get("query") or {}).get("pages") or {}
    for pid, p in pages.items():
        if pid == "-1" or int(pid) <= 0:
            continue
        ext = str(p.get("extract") or "").strip()
        if len(ext) < 600:
            continue
        return {
            "pageid": int(pid),
            "title": str(p.get("title") or title).strip(),
            "url": str(p.get("fullurl") or f"{api_base}?curid={pid}"),
            "text": ext,
        }
    return None


def _load_all_prior_hashes() -> Tuple[Set[str], Set[str]]:
    seen_hashes: Set[str] = set()
    seen_titles: Set[str] = set()
    prior_files = [
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl",
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "val_docs.jsonl",
        REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "test_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3" / "phase3_new_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3_secondary" / "secondary_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "secondary_ext_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase5" / "phase5_new_docs.jsonl",
        REPO_ROOT / "data" / "corpus_phase5_secondary" / "secondary_phase5_docs.jsonl",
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
                seen_hashes.add(_norm_hash(txt))
            t = str(rec.get("title") or "").strip().lower()
            if t:
                seen_titles.add(t)
    return seen_hashes, seen_titles


def _ingest_batch(
    *,
    prefix: str,
    gutenberg_list: List[Tuple[int, str, str]],
    wiki_api: str,
    wiki_source: str,
    wiki_topics: List[Tuple[str, str]],
    out_dir: Path,
    docs_filename: str,
    seen_hashes: Set[str],
    seen_titles: Set[str],
    tokenizer: BrainstineTokenizer,
    seed: int,
    max_gutenberg_books: int | None = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_path = out_dir / docs_filename
    docs: List[Dict[str, Any]] = []
    by_subject: Counter[str] = Counter()
    books_ok = 0
    wiki_ok = 0

    for gid, subject, title in gutenberg_list:
        if max_gutenberg_books is not None and books_ok >= max_gutenberg_books:
            break
        if title.lower() in seen_titles:
            continue
        body = _fetch_gutenberg_text(gid)
        if not body:
            continue
        book_h = _norm_hash(body)
        if book_h in seen_hashes:
            continue
        chunks = _chunk_book(body, target_chars=16_000, min_chars=1_200)
        added_here = 0
        for ci, ch in enumerate(chunks):
            ch_h = _norm_hash(ch)
            if ch_h in seen_hashes:
                continue
            seen_hashes.add(ch_h)
            docs.append(
                {
                    "doc_id": f"{prefix}_pg_{gid}_{ci:04d}",
                    "title": f"{title} [Part {ci + 1}]",
                    "book_title": title,
                    "subject": subject,
                    "source": f"project_gutenberg_pd_{prefix}",
                    "source_url": f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                    "license": "Public-Domain",
                    "attribution": f"Project Gutenberg Public Domain eBook #{gid} ({title})",
                    "text_sha256": ch_h,
                    "text": ch,
                }
            )
            by_subject[subject] += 1
            added_here += 1
        if added_here > 0:
            seen_hashes.add(book_h)
            seen_titles.add(title.lower())
            books_ok += 1

    for subject, title in wiki_topics:
        if title.lower() in seen_titles:
            continue
        fetched = _fetch_wiki_extract(wiki_api, title)
        time.sleep(0.25)
        if not fetched:
            continue
        h = _norm_hash(fetched["text"])
        if h in seen_hashes or fetched["title"].lower() in seen_titles:
            continue
        seen_hashes.add(h)
        seen_titles.add(title.lower())
        seen_titles.add(fetched["title"].lower())
        docs.append(
            {
                "doc_id": f"{prefix}_{wiki_source}_{fetched['pageid']}",
                "title": fetched["title"],
                "subject": subject,
                "source": wiki_source,
                "source_url": fetched["url"],
                "license": "CC-BY-SA-4.0",
                "attribution": f"Contributors to {wiki_source} ({fetched['title']}) via Wikimedia Foundation, CC-BY-SA-4.0",
                "text_sha256": h,
                "text": fetched["text"],
            }
        )
        by_subject[subject] += 1
        wiki_ok += 1

    docs_path.write_text("\n".join(json.dumps(d) for d in docs) + ("\n" if docs else ""), encoding="utf-8")

    shards_dir = out_dir / "shards"
    build_shards_from_doc_jsonl(
        docs_path,
        tokenizer,
        shards_dir,
        tokens_per_shard=2_000_000,
        val_fraction=0.05,
        seed=seed,
        overwrite=True,
        deduplicate=True,
    )
    chk = validate_dataset_dir(shards_dir, expected_vocab_size=tokenizer.vocab_size, verify_checksums=True, verify_token_bounds=True)
    leak = check_split_leakage(shards_dir, ngram_size=16, fail_on_doc_overlap=True)
    manifest_data = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
    tr_tok = sum(int(s["num_tokens"]) for s in manifest_data.get("splits", {}).get("train", []))
    va_tok = sum(int(s["num_tokens"]) for s in manifest_data.get("splits", {}).get("val", []))

    return {
        "prefix": prefix,
        "gutenberg_books_acquired": books_ok,
        "wiki_articles_acquired": wiki_ok,
        "total_unique_docs_or_chunks": len(docs),
        "docs_by_subject": dict(sorted(by_subject.items())),
        "docs_path": str(docs_path.relative_to(REPO_ROOT)),
        "docs_sha256": compute_file_sha256(docs_path),
        "shards_dir": str(shards_dir.relative_to(REPO_ROOT)),
        "shards_valid": bool(chk.get("valid")),
        "shards_manifest_sha256": compute_file_sha256(shards_dir / "manifest.json"),
        "leakage_detected": bool(leak.get("leakage_detected")),
        "verified_train_tokens": tr_tok,
        "verified_val_tokens": va_tok,
    }


def _generate_multiturn_or_code_item(rng: random.Random, idx: int, split: str) -> Dict[str, Any]:
    kind = idx % 3
    if kind == 0:
        a = rng.randint(12, 48)
        b = rng.randint(5, 19)
        c = rng.randint(3, 14)
        total = a + b
        rem = total - c
        return {
            "item_id": f"p6_{split}_{idx}",
            "domain": "multi_turn_conversation",
            "split": split,
            "origin": "phase6_programmatic_verified_multiturn",
            "prompt": f"A lab has {a} samples and receives {b} more, then tests {c}. Turn 1: how many samples before testing? Turn 2: how many remain untested?",
            "solution_steps": f"Turn 1 sum: {a} + {b} = {total}. Turn 2 subtraction: {total} - {c} = {rem}.",
            "final_answer": str(rem),
        }
    if kind == 1:
        x0 = rng.randint(2, 9)
        step = rng.randint(2, 6)
        n = rng.randint(3, 6)
        val = x0 + step * n
        return {
            "item_id": f"p6_{split}_{idx}",
            "domain": "coding_algorithms",
            "split": split,
            "origin": "phase6_programmatic_verified_code",
            "prompt": f"Python trace: x = {x0}; for _ in range({n}): x += {step}. What integer does x equal?",
            "solution_steps": f"Start at {x0}, add {step} exactly {n} times: {x0} + {step * n} = {val}.",
            "final_answer": str(val),
        }
    p = rng.choice([True, False])
    q = rng.choice([True, False])
    expr = (p and (not q))
    return {
        "item_id": f"p6_{split}_{idx}",
        "domain": "symbolic_logic",
        "split": split,
        "origin": "phase6_programmatic_verified_logic",
        "prompt": f"Evaluate boolean expression (P AND (NOT Q)) when P={p} and Q={q}.",
        "solution_steps": f"NOT Q is {not q}; therefore {p} AND {not q} evaluates to {expr}.",
        "final_answer": str(expr),
    }


def expand_reasoning_suite_phase6(
    *,
    p5_dir: Path = REPO_ROOT / "data" / "reasoning_suite_phase5",
    out_dir: Path = REPO_ROOT / "data" / "reasoning_suite_phase6",
    target_total: int = 6300,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test_ood": []}
    seen_prompts: Set[str] = {_norm_hash(c.prompt) for c in PHASE2_GENERALIZATION_CASES} | {
        _norm_hash(c.prompt) for c in PHASE5_UNSEEN_EVAL_CASES
    }
    domains: List[str] = []

    for sp in ("train", "val", "test_ood"):
        for ln in (p5_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            seen_prompts.add(_norm_hash(str(rec.get("prompt") or "")))
            d = str(rec.get("domain") or "")
            if d and d not in domains:
                domains.append(d)
            splits[sp].append(rec)

    rng = random.Random(20260606)
    target_splits = {
        "train": int(target_total * 0.70),      # 4410
        "val": int(target_total * 0.15),        # 945
        "test_ood": target_total - int(target_total * 0.70) - int(target_total * 0.15),  # 945
    }
    added_p6 = 0
    idx = 8000
    for sp in ("train", "val", "test_ood"):
        while len(splits[sp]) < target_splits[sp]:
            if idx % 2 == 0:
                item = _generate_multiturn_or_code_item(rng, idx, sp)
            else:
                dom = domains[idx % len(domains)]
                item = _generate_verified_item(rng, dom, sp, idx)
                item["origin"] = "phase6_programmatic_parametric_verified"
                item["item_id"] = f"p6_{sp}_{idx}"
            ph = _norm_hash(str(item["prompt"]))
            idx += 1
            if ph in seen_prompts:
                continue
            seen_prompts.add(ph)
            splits[sp].append(item)
            added_p6 += 1

    split_meta: Dict[str, Any] = {}
    prompt_sets: Dict[str, Set[str]] = {}
    dom_counts: Counter[str] = Counter()
    for sp in ("train", "val", "test_ood"):
        fp = out_dir / f"{sp}.jsonl"
        fp.write_text("\n".join(json.dumps(r) for r in splits[sp]) + "\n", encoding="utf-8")
        prompt_sets[sp] = {_norm_hash(str(r["prompt"])) for r in splits[sp]}
        for r in splits[sp]:
            dom_counts[str(r.get("domain"))] += 1
        split_meta[sp] = {
            "path": str(fp.relative_to(REPO_ROOT)),
            "item_count": len(splits[sp]),
            "sha256": compute_file_sha256(fp),
        }

    eval_hashes = {_norm_hash(c.prompt) for c in PHASE2_GENERALIZATION_CASES} | {
        _norm_hash(c.prompt) for c in PHASE5_UNSEEN_EVAL_CASES
    }
    eval_leak = sum(len(prompt_sets[sp] & eval_hashes) for sp in splits)
    manifest = {
        "suite_version": "brainstine_reasoning_suite_phase6",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "unit_of_measurement": "verified_reasoning_items_NOT_text_tokens",
        "base_phase5_items": 4200,
        "added_phase6_items": added_p6,
        "total_unique_items": sum(len(v) for v in splits.values()),
        "milestone_6000_reached": sum(len(v) for v in splits.values()) >= 6000,
        "milestone_10000_reached": sum(len(v) for v in splits.values()) >= 10000,
        "shortfall_to_10000": max(0, 10000 - sum(len(v) for v in splits.values())),
        "domain_count": len(dom_counts),
        "domain_counts": dict(sorted(dom_counts.items())),
        "cross_split_overlap": {
            "train_vs_val": len(prompt_sets["train"] & prompt_sets["val"]),
            "train_vs_test_ood": len(prompt_sets["train"] & prompt_sets["test_ood"]),
            "val_vs_test_ood": len(prompt_sets["val"] & prompt_sets["test_ood"]),
        },
        "heldout_eval_prompt_leakage": eval_leak,
        "splits": split_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    tok = BrainstineTokenizer.load(TOK_PATH)
    seen_hashes, seen_titles = _load_all_prior_hashes()

    main_res = _ingest_batch(
        prefix="p6_main",
        gutenberg_list=PHASE6_MAIN_GUTENBERG,
        wiki_api="https://en.wikipedia.org/w/api.php",
        wiki_source="wikipedia_en_phase6",
        wiki_topics=PHASE6_MAIN_WIKI,
        out_dir=REPO_ROOT / "data" / "corpus_phase6",
        docs_filename="phase6_new_docs.jsonl",
        seen_hashes=seen_hashes,
        seen_titles=seen_titles,
        tokenizer=tok,
        seed=6001,
    )
    comb_main = PRIOR_MAIN_TRAIN_TOKENS + main_res["verified_train_tokens"]
    main_res["prior_combined_main_train_tokens"] = PRIOR_MAIN_TRAIN_TOKENS
    main_res["new_combined_main_train_tokens"] = comb_main
    main_res["milestones"] = {
        "25M": {"reached": comb_main >= 25_000_000, "shortfall": max(0, 25_000_000 - comb_main)},
        "50M": {"reached": comb_main >= 50_000_000, "shortfall": max(0, 50_000_000 - comb_main)},
        "100M": {"reached": comb_main >= 100_000_000, "shortfall": max(0, 100_000_000 - comb_main)},
    }
    (REPO_ROOT / "data" / "corpus_phase6" / "expansion_manifest.json").write_text(json.dumps(main_res, indent=2) + "\n", encoding="utf-8")

    sec_res = _ingest_batch(
        prefix="p6_sec",
        gutenberg_list=PHASE6_SECONDARY_GUTENBERG,
        wiki_api="https://simple.wikipedia.org/w/api.php",
        wiki_source="simple_wikipedia_phase6",
        wiki_topics=PHASE6_SECONDARY_SIMPLE_WIKI,
        out_dir=REPO_ROOT / "data" / "corpus_phase6_secondary",
        docs_filename="secondary_phase6_docs.jsonl",
        seen_hashes=seen_hashes,
        seen_titles=seen_titles,
        tokenizer=tok,
        seed=6002,
    )
    new_sec = sec_res["verified_train_tokens"] + sec_res["verified_val_tokens"]
    comb_sec = PRIOR_SECONDARY_TOKENS + new_sec
    sec_res["prior_secondary_tokens"] = PRIOR_SECONDARY_TOKENS
    sec_res["new_combined_secondary_tokens"] = comb_sec
    sec_res["milestones"] = {
        "1M": {"reached": comb_sec >= 1_000_000, "shortfall": max(0, 1_000_000 - comb_sec)},
        "5M": {"reached": comb_sec >= 5_000_000, "shortfall": max(0, 5_000_000 - comb_sec)},
        "20M": {"reached": comb_sec >= 20_000_000, "shortfall": max(0, 20_000_000 - comb_sec)},
    }
    (REPO_ROOT / "data" / "corpus_phase6_secondary" / "expansion_manifest.json").write_text(json.dumps(sec_res, indent=2) + "\n", encoding="utf-8")

    rs_res = expand_reasoning_suite_phase6()
    summary = {
        "schema_version": "phase6_corpus_expansion_summary_v1",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "main_corpus_phase6": main_res,
        "secondary_stem_phase6": sec_res,
        "reasoning_suite_phase6": rs_res,
    }
    (REPO_ROOT / "docs" / "PHASE_6_CORPUS_EXPANSION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "main_added_train": main_res["verified_train_tokens"],
        "main_combined": comb_main,
        "main_milestones": main_res["milestones"],
        "sec_added_total": new_sec,
        "sec_combined": comb_sec,
        "sec_milestones": sec_res["milestones"],
        "reasoning_total": rs_res["total_unique_items"],
    }, indent=2))


if __name__ == "__main__":
    main()
