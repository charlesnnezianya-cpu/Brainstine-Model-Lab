#!/usr/bin/env python3
"""Non-destructive curated corpus builder for Brainstine (data/corpus_v3_curated).

Reads existing verified source splits from ``data/corpus_v2_20m/splits/`` strictly
read-only (never modifying ``data/corpus_v2_20m/``) and creates a cleaner, better-balanced
educational pretraining corpus under ``data/corpus_v3_curated/``:

1. Normalizes Project Gutenberg decorative centering / excessive horizontal spacing
   and internal multi-space runs across prose while preserving ``\\n\\n`` paragraphs,
   headings, lists, tables, math formulas, and indented/fenced code blocks.
2. Filters noisy, excessively whitespace-heavy, duplicate, or under-length documents.
3. Rebalances source domain concentration in ``train`` (capping Project Gutenberg
   token share while keeping non-fiction encyclopedic, arXiv STEM, SimpleWiki, and
   Wikibooks documents without synthetic duplication).
4. Enforces strict 3-way split isolation (``train``, ``val``, ``test``) and full
   per-document provenance and license metadata.
5. Emits an exact Tokenizer V3 before-vs-after audit report (whitespace token ID 264
   share, Gutenberg token share, multi-space anomalies, split isolation, and subject mix)
   and optionally writes ``BSTNSHD1`` uint16 binary shards (``--build-shards``).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.corpus_engineering import clean_educational_text, normalize_prose_whitespace  # noqa: E402
from brainstine.data_pipeline import iter_jsonl_records  # noqa: E402
from brainstine.dataset import prepare_sharded_dataset_from_splits  # noqa: E402
from brainstine.tokenizer import BrainstineTokenizer  # noqa: E402

DEFAULT_SOURCE_SPLITS_DIR = REPO_ROOT / "data" / "corpus_v2_20m" / "splits"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "corpus_v3_curated"
DEFAULT_TOKENIZER_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"

_MULTI_SPACE_RE = re.compile(r" {2,}")
_LINE_INDENT_SPACE_RE = re.compile(r"(?:^|\n) {2,}\S")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalized_doc_digest(text: str) -> str:
    norm = " ".join(text.lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _exact_text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _score_document_quality(text: str, source: str) -> Tuple[bool, Optional[str], float]:
    """Filter noisy/boilerplate-heavy docs and score informational prose density."""
    if not text or len(text.strip()) < 200:
        return False, "too_short_chars", 0.0
    words = _WORD_RE.findall(text)
    if len(words) < 40:
        return False, "too_few_words", 0.0

    # Excess standalone whitespace characters after normalization indicates tabular dump/noise.
    ws_chars = sum(1 for ch in text if ch in (" ", "\t"))
    ws_ratio = ws_chars / float(max(1, len(text)))
    if ws_ratio > 0.35:
        return False, "excessive_whitespace_ratio", 0.0

    # Excess uppercase lines / play scripts / catalog tables clutter early LM training.
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 12:
        short_lines = sum(1 for ln in lines if len(ln) < 25)
        if (short_lines / float(len(lines))) > 0.80:
            return False, "excessive_short_fragment_lines", 0.0

    # Score quality: prefer medium/long educational prose with rich lexical variety.
    sample_words = [w.lower() for w in words[:400]]
    lexical_div = len(set(sample_words)) / float(max(1, len(sample_words)))
    is_pg = "gutenberg" in source.lower()
    base_bonus = 0.0 if is_pg else 1.0
    score = base_bonus + lexical_div + min(len(words), 4000) / 8000.0
    return True, None, score


def _curate_split_records(
    split_name: str,
    records: Iterable[Dict[str, Any]],
    tokenizer: BrainstineTokenizer,
    min_words: int,
    drop_noisy: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Clean & normalize records while strictly preserving provenance & license fields."""
    kept: List[Dict[str, Any]] = []
    stats: Counter[str] = Counter()
    seen_hashes: Set[str] = set()
    ts = _utc_now()

    for raw in records:
        stats["read"] += 1
        src = str(raw.get("source") or "")
        text = str(raw.get("text") or "")

        cleaned, _notes = clean_educational_text(
            text,
            strip_boilerplate=True,
            convert_wiki_headings=True,
            normalize_prose=True,
            source=src,
            min_words=min_words,
        )
        if cleaned is None:
            # Fallback to direct normalization if eval split has shorter records
            norm_text, _ = normalize_prose_whitespace(text, source=src)
            if not drop_noisy and len(norm_text.strip()) >= 80:
                cleaned = norm_text
            else:
                stats["dropped_cleaning"] += 1
                continue

        if drop_noisy:
            ok, reason, qscore = _score_document_quality(cleaned, src)
            if not ok:
                stats[f"dropped_{reason}"] += 1
                continue
        else:
            qscore = 1.0

        digest = _normalized_doc_digest(cleaned)
        if digest in seen_hashes:
            stats["dropped_intra_split_dup"] += 1
            continue
        seen_hashes.add(digest)

        tok_count = len(tokenizer.encode(cleaned, add_bos=True, add_eos=True))
        history = list(raw.get("processing_history") or [])
        history.append(
            {
                "stage": "corpus_v3_curated",
                "timestamp_utc": ts,
                "source_aware_whitespace_norm": True,
            }
        )
        out_rec = {
            **raw,
            "text": cleaned,
            "content_sha256": _exact_text_digest(cleaned),
            "normalized_sha256": digest,
            "token_count_v3": tok_count,
            "quality_score": round(qscore, 4),
            "processing_history": history,
        }
        kept.append(out_rec)
        stats["kept"] += 1

    return kept, dict(stats)


def _rebalance_train_records(
    train_records: List[Dict[str, Any]],
    max_gutenberg_token_share: float = 0.18,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Reduce Gutenberg concentration in ``train`` to target token cap without duplicating any docs."""
    pg_docs = [r for r in train_records if "gutenberg" in str(r.get("source") or "").lower()]
    non_pg_docs = [r for r in train_records if "gutenberg" not in str(r.get("source") or "").lower()]

    non_pg_tokens = sum(int(r.get("token_count_v3", 0)) for r in non_pg_docs)
    pg_tokens_before = sum(int(r.get("token_count_v3", 0)) for r in pg_docs)

    if non_pg_tokens == 0 or not pg_docs or max_gutenberg_token_share >= 1.0:
        return list(train_records), {
            "gutenberg_docs_before": len(pg_docs),
            "gutenberg_docs_after": len(pg_docs),
            "gutenberg_docs_dropped_for_balance": 0,
            "gutenberg_token_budget": pg_tokens_before,
        }

    # target_pg / (non_pg + target_pg) <= max_share  =>  target_pg <= non_pg * share / (1 - share)
    max_pg_tokens = int(non_pg_tokens * (max_gutenberg_token_share / (1.0 - max_gutenberg_token_share)))

    # Spread Gutenberg selection across subjects proportionally, preferring higher quality_score docs.
    by_subject: Dict[str, List[Dict[str, Any]]] = {}
    for rec in pg_docs:
        subj = str(rec.get("subject") or rec.get("domain") or "literature")
        by_subject.setdefault(subj, []).append(rec)

    rng = random.Random(seed)
    for subj, items in by_subject.items():
        # Deterministic sort: quality descending, slight tie-break stability by doc_id
        items.sort(key=lambda r: (-float(r.get("quality_score", 0.0)), str(r.get("doc_id") or "")))

    # Round-robin across subjects so every literary/historical subject keeps coverage within budget.
    selected_pg: List[Dict[str, Any]] = []
    pg_tokens_selected = 0
    subject_keys = sorted(by_subject.keys())
    rng.shuffle(subject_keys)
    cursors = {s: 0 for s in subject_keys}

    while True:
        made_progress = False
        for s in subject_keys:
            idx = cursors[s]
            bucket = by_subject[s]
            if idx >= len(bucket):
                continue
            cand = bucket[idx]
            cursors[s] += 1
            cand_tok = int(cand.get("token_count_v3", 0))
            if pg_tokens_selected + cand_tok <= max_pg_tokens or not selected_pg:
                selected_pg.append(cand)
                pg_tokens_selected += cand_tok
                made_progress = True
            if pg_tokens_selected >= max_pg_tokens:
                break
        if not made_progress or pg_tokens_selected >= max_pg_tokens:
            break

    combined = non_pg_docs + selected_pg
    # Deterministic interleaving shuffle so batches see mixed sources throughout an epoch.
    rng_shuffle = random.Random(seed)
    rng_shuffle.shuffle(combined)

    return combined, {
        "gutenberg_docs_before": len(pg_docs),
        "gutenberg_docs_after": len(selected_pg),
        "gutenberg_docs_dropped_for_balance": len(pg_docs) - len(selected_pg),
        "gutenberg_tokens_before": pg_tokens_before,
        "gutenberg_tokens_after": pg_tokens_selected,
        "gutenberg_token_budget": max_pg_tokens,
    }


def _enforce_three_way_isolation(
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    test_recs: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Drop any train record whose normalized hash matches val/test and verify 0 overlap."""
    held_hashes: Set[str] = set()
    val_hashes: Set[str] = set()
    test_hashes: Set[str] = set()
    for r in val_recs:
        h = r.get("normalized_sha256") or _normalized_doc_digest(str(r.get("text") or ""))
        val_hashes.add(h)
        held_hashes.add(h)
    for r in test_recs:
        h = r.get("normalized_sha256") or _normalized_doc_digest(str(r.get("text") or ""))
        test_hashes.add(h)
        held_hashes.add(h)

    clean_train: List[Dict[str, Any]] = []
    removed_overlap = 0
    for r in train_recs:
        h = r.get("normalized_sha256") or _normalized_doc_digest(str(r.get("text") or ""))
        if h in held_hashes:
            removed_overlap += 1
            continue
        clean_train.append(r)

    train_hashes = {
        r.get("normalized_sha256") or _normalized_doc_digest(str(r.get("text") or ""))
        for r in clean_train
    }
    return clean_train, {
        "train_removed_heldout_overlap": removed_overlap,
        "train_val": len(train_hashes & val_hashes),
        "train_test": len(train_hashes & test_hashes),
        "val_test": len(val_hashes & test_hashes),
    }


def _audit_split_with_tokenizer(
    records: Iterable[Dict[str, Any]],
    tokenizer: BrainstineTokenizer,
) -> Dict[str, Any]:
    """Compute exact Tokenizer V3 statistics, space-token share, and source breakdown."""
    space_id = tokenizer.id_from_token(" ")
    newline_id = tokenizer.id_from_token("\n")
    ws_ids = {
        tid
        for tok, tid in tokenizer.token_to_id.items()
        if tok and tok not in tokenizer.special_tokens and not tok.startswith("<0x") and tok.isspace()
    }

    doc_count = 0
    total_chars = 0
    total_tokens = 0
    space_tokens = 0
    newline_tokens = 0
    all_ws_tokens = 0
    multispace_docs = 0
    indented_docs = 0
    by_source_tokens: Counter[str] = Counter()
    by_source_docs: Counter[str] = Counter()
    by_subject_docs: Counter[str] = Counter()
    missing_license = 0
    missing_attr = 0

    for rec in records:
        doc_count += 1
        text = str(rec.get("text") or "")
        src = str(rec.get("source") or "unspecified")
        subj = str(rec.get("subject") or rec.get("domain") or "unspecified")
        if not str(rec.get("license") or "").strip():
            missing_license += 1
        if not str(rec.get("attribution") or "").strip():
            missing_attr += 1

        total_chars += len(text)
        if _MULTI_SPACE_RE.search(text):
            multispace_docs += 1
        if _LINE_INDENT_SPACE_RE.search(text):
            indented_docs += 1

        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        n_tok = len(ids)
        total_tokens += n_tok
        by_source_docs[src] += 1
        by_source_tokens[src] += n_tok
        by_subject_docs[subj] += 1

        for tid in ids:
            if tid == space_id:
                space_tokens += 1
            if tid == newline_id:
                newline_tokens += 1
            if tid in ws_ids:
                all_ws_tokens += 1

    def _pct(a: int, b: int) -> float:
        return round((a / float(b)) * 100.0, 2) if b > 0 else 0.0

    source_summary = {
        src: {
            "documents": by_source_docs[src],
            "doc_percent": _pct(by_source_docs[src], doc_count),
            "tokens": by_source_tokens[src],
            "token_percent": _pct(by_source_tokens[src], total_tokens),
        }
        for src in sorted(by_source_docs.keys())
    }

    return {
        "documents": doc_count,
        "total_chars": total_chars,
        "total_tokens_v3": total_tokens,
        "space_token_id": space_id,
        "single_space_tokens": space_tokens,
        "single_space_percent": _pct(space_tokens, total_tokens),
        "newline_tokens": newline_tokens,
        "all_whitespace_tokens": all_ws_tokens,
        "all_whitespace_percent": _pct(all_ws_tokens, total_tokens),
        "multispace_docs": multispace_docs,
        "indented_docs": indented_docs,
        "missing_license_docs": missing_license,
        "missing_attribution_docs": missing_attr,
        "unique_subjects": len(by_subject_docs),
        "sources": source_summary,
    }


def _write_jsonl_atomic(path: Path, records: Sequence[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def _render_report_markdown(report: Dict[str, Any]) -> str:
    b_tr = report["before_v2"]["train"]
    a_tr = report["after_v3"]["train"]
    ov = report["three_way_overlap"]
    lines = [
        "# Brainstine Curated Corpus V3 Quality & Rebalancing Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Source (read-only):** `{report['source_splits_dir']}`",
        f"- **Curated Output:** `{report['output_dir']}`",
        f"- **Tokenizer V3 SHA-256:** `{report['tokenizer_vocab_sha256']}`",
        f"- **3-Way Cross-Split Overlap:** `{ov}`",
        "",
        "## Training Split Comparison (Corpus V2 vs Curated Corpus V3)",
        "",
        "| Metric | Before (V2) | After (V3 Curated) |",
        "| --- | ---: | ---: |",
        f"| Documents | {b_tr['documents']:,} | {a_tr['documents']:,} |",
        f"| Exact V3 Tokens | {b_tr['total_tokens_v3']:,} | {a_tr['total_tokens_v3']:,} |",
        f"| Single-Space Token Share (`id=264`) | {b_tr['single_space_percent']:.2f}% | {a_tr['single_space_percent']:.2f}% |",
        f"| All Whitespace Token Share | {b_tr['all_whitespace_percent']:.2f}% | {a_tr['all_whitespace_percent']:.2f}% |",
        f"| Multi-Space Anomaly Docs (`'  +'`) | {b_tr['multispace_docs']:,} | {a_tr['multispace_docs']:,} |",
        f"| Indented Prose Docs (`'^  +\\S'`) | {b_tr['indented_docs']:,} | {a_tr['indented_docs']:,} |",
        "",
        "### Source Mix (Training Split Tokens)",
        "",
        "| Source | Before Docs / % Tok | After Docs / % Tok |",
        "| --- | --- | --- |",
    ]
    all_srcs = sorted(set(b_tr["sources"].keys()) | set(a_tr["sources"].keys()))
    for src in all_srcs:
        bs = b_tr["sources"].get(src, {"documents": 0, "token_percent": 0.0})
        as_ = a_tr["sources"].get(src, {"documents": 0, "token_percent": 0.0})
        lines.append(
            f"| `{src}` | {bs['documents']:,} docs ({bs['token_percent']:.2f}%) | "
            f"{as_['documents']:,} docs ({as_['token_percent']:.2f}%) |"
        )
    lines.append("")
    return "\n".join(lines)


def build_curated_corpus_v3(
    source_splits_dir: Path = DEFAULT_SOURCE_SPLITS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    max_gutenberg_share: float = 0.18,
    build_shards: bool = False,
    tokens_per_shard: int = 500_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build non-destructive curated corpus under ``output_dir`` from ``source_splits_dir``."""
    source_splits_dir = Path(source_splits_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == source_splits_dir.parent:
        raise ValueError("Refusing to overwrite source corpus directory.")

    tokenizer = BrainstineTokenizer.load(tokenizer_path)

    raw_train = list(iter_jsonl_records(source_splits_dir / "train_docs.jsonl"))
    raw_val = list(iter_jsonl_records(source_splits_dir / "val_docs.jsonl"))
    raw_test = list(iter_jsonl_records(source_splits_dir / "test_docs.jsonl"))

    before_audit = {
        "train": _audit_split_with_tokenizer(raw_train, tokenizer),
        "val": _audit_split_with_tokenizer(raw_val, tokenizer),
        "test": _audit_split_with_tokenizer(raw_test, tokenizer),
    }

    cur_train_all, train_clean_stats = _curate_split_records("train", raw_train, tokenizer, min_words=40, drop_noisy=True)
    cur_val, val_clean_stats = _curate_split_records("val", raw_val, tokenizer, min_words=20, drop_noisy=False)
    cur_test, test_clean_stats = _curate_split_records("test", raw_test, tokenizer, min_words=20, drop_noisy=False)

    rebalanced_train, rebalance_stats = _rebalance_train_records(
        cur_train_all,
        max_gutenberg_token_share=max_gutenberg_share,
        seed=seed,
    )
    final_train, overlap_stats = _enforce_three_way_isolation(rebalanced_train, cur_val, cur_test)

    if any(overlap_stats[k] > 0 for k in ("train_val", "train_test", "val_test")):
        raise RuntimeError(f"Cross-split leakage remains after curation: {overlap_stats}")

    splits_out = output_dir / "splits"
    _write_jsonl_atomic(splits_out / "train_docs.jsonl", final_train)
    _write_jsonl_atomic(splits_out / "val_docs.jsonl", cur_val)
    _write_jsonl_atomic(splits_out / "test_docs.jsonl", cur_test)

    after_audit = {
        "train": _audit_split_with_tokenizer(final_train, tokenizer),
        "val": _audit_split_with_tokenizer(cur_val, tokenizer),
        "test": _audit_split_with_tokenizer(cur_test, tokenizer),
    }

    shards_manifest_path: Optional[str] = None
    if build_shards:
        shards_dir = output_dir / "shards"
        manifest_path = prepare_sharded_dataset_from_splits(
            train_texts=final_train,
            val_texts=cur_val,
            test_texts=cur_test,
            tokenizer=tokenizer,
            output_dir=shards_dir,
            tokens_per_shard=tokens_per_shard,
            overwrite=True,
            deduplicate=True,
            dataset_metadata={
                "name": "corpus_v3_curated",
                "derived_from": str(source_splits_dir),
                "max_gutenberg_token_share": max_gutenberg_share,
            },
        )
        shards_manifest_path = str(manifest_path)

    report = {
        "generated_at_utc": _utc_now(),
        "source_splits_dir": str(source_splits_dir),
        "output_dir": str(output_dir),
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "curation_config": {
            "max_gutenberg_token_share": max_gutenberg_share,
            "seed": seed,
            "build_shards": build_shards,
            "tokens_per_shard": tokens_per_shard,
        },
        "cleaning_stats": {
            "train": train_clean_stats,
            "val": val_clean_stats,
            "test": test_clean_stats,
        },
        "rebalance_stats": rebalance_stats,
        "three_way_overlap": overlap_stats,
        "before_v2": before_audit,
        "after_v3": after_audit,
        "shards_manifest_path": shards_manifest_path,
    }

    _write_json_atomic(output_dir / "corpus_quality_report.json", report)
    (output_dir / "corpus_quality_report.md").write_text(
        _render_report_markdown(report), encoding="utf-8"
    )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build non-destructive curated corpus_v3_curated.")
    parser.add_argument("--source-splits-dir", type=Path, default=DEFAULT_SOURCE_SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--max-gutenberg-share", type=float, default=0.18)
    parser.add_argument("--build-shards", action="store_true")
    parser.add_argument("--tokens-per-shard", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    rep = build_curated_corpus_v3(
        source_splits_dir=args.source_splits_dir,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer_path,
        max_gutenberg_share=args.max_gutenberg_share,
        build_shards=args.build_shards,
        tokens_per_shard=args.tokens_per_shard,
        seed=args.seed,
    )
    b = rep["before_v2"]["train"]
    a = rep["after_v3"]["train"]
    print(f"[CURATED V3 OK] output={rep['output_dir']}")
    print(
        f"  Train docs : {b['documents']:,} -> {a['documents']:,} | "
        f"V3 tokens: {b['total_tokens_v3']:,} -> {a['total_tokens_v3']:,}"
    )
    print(
        f"  Space ID264: {b['single_space_percent']:.2f}% -> {a['single_space_percent']:.2f}% | "
        f"Multispace docs: {b['multispace_docs']} -> {a['multispace_docs']} | "
        f"Indented docs: {b['indented_docs']} -> {a['indented_docs']}"
    )
    print(
        f"  Gutenberg %: {b['sources'].get('project_gutenberg_pd', {}).get('token_percent', 0.0):.2f}% -> "
        f"{a['sources'].get('project_gutenberg_pd', {}).get('token_percent', 0.0):.2f}% | "
        f"Overlap={rep['three_way_overlap']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
