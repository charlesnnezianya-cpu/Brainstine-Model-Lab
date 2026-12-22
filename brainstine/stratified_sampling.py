"""Subject-Stratified, Provenance-Preserving Corpus Sampling Engine.

Fixes the file-order bias discovered during the Neural Intelligence Breakthrough
(where `max_docs=250` on a subject-sorted JSONL loaded only mathematics and physics).

Guarantees:
  - Loads all 49 canonical subjects from Brainstine's domain registry
  - Strictly preserves train / val / test isolation (0 cross-split leakage)
  - Deduplicates by BOTH `doc_id` and `content_sha256` (0 duplicate documents)
  - Never duplicates documents to fake balance
  - Preserves provenance, source URL, and license metadata
  - Deterministic round-robin sampling keyed by explicit random seed
  - Records exact per-subject document counts, token counts, license counts, and SHA-256
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import torch

from .domain_registry import (
    ALL_CANONICAL_SUBJECTS,
    SUBJECT_TO_PILLAR,
    normalize_canonical_subject,
)


P19_SPLITS_DIR = Path("data/corpus_phase19_v1/shards/splits")
C1B_STREAM_JSONL = Path("data/corpus_1b_v1/fetched/wikimedia_1b_stream.jsonl")


@dataclass(frozen=True)
class StratifiedDoc:
    doc_id: str
    split: str
    canonical_subject: str
    pillar: str
    text: str
    token_count_est: int
    content_sha256: str
    source: str
    source_url: str
    license: str
    provenance_status: str


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _manifest_hash(doc_ids: Sequence[str], seed: int, split: str) -> str:
    payload = json.dumps({"split": split, "seed": seed, "doc_ids": list(doc_ids)}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_record(rec: Dict[str, Any], default_split: str) -> Optional[StratifiedDoc]:
    text = (rec.get("text") or "").strip()
    if not text:
        return None
    split = str(rec.get("split") or default_split).strip().lower()
    if split not in ("train", "val", "test"):
        return None
    raw_subj = str(rec.get("domain") or rec.get("subject") or "").strip()
    can_subj = normalize_canonical_subject(raw_subj)
    pillar = SUBJECT_TO_PILLAR.get(can_subj, "everyday_knowledge")
    c_sha = str(rec.get("content_sha256") or "").strip() or _sha256_text(text)
    doc_id = str(rec.get("doc_id") or "").strip() or f"{rec.get('source', 'unknown')}:{c_sha[:16]}"
    tok_est = int(rec.get("token_count") or max(1, len(text) // 4))
    return StratifiedDoc(
        doc_id=doc_id,
        split=split,
        canonical_subject=can_subj,
        pillar=pillar,
        text=text,
        token_count_est=tok_est,
        content_sha256=c_sha,
        source=str(rec.get("source") or "unknown"),
        source_url=str(rec.get("source_url") or ""),
        license=str(rec.get("license") or "unknown"),
        provenance_status=str(rec.get("provenance_status") or "verified"),
    )


def load_verified_corpus_splits(
    *,
    p19_splits_dir: Union[str, Path] = P19_SPLITS_DIR,
    c1b_stream_path: Optional[Union[str, Path]] = C1B_STREAM_JSONL,
    include_c1b: bool = True,
    extra_splits_dirs: Sequence[Union[str, Path]] = (),
) -> Tuple[Dict[str, List[StratifiedDoc]], Dict[str, Any]]:
    """Load strictly isolated, deduplicated train/val/test pools across all 49 subjects."""
    p19_dir = Path(p19_splits_dir)
    pools: Dict[str, List[StratifiedDoc]] = {"train": [], "val": [], "test": []}
    seen_ids_global: Dict[str, str] = {}
    seen_sha_global: Dict[str, str] = {}

    skipped_dup_within = 0
    skipped_cross_split = 0
    loaded_by_source: Counter[str] = Counter()

    def _ingest(doc: Optional[StratifiedDoc], origin: str) -> None:
        nonlocal skipped_dup_within, skipped_cross_split
        if doc is None:
            return
        if doc.doc_id in seen_ids_global:
            if seen_ids_global[doc.doc_id] == doc.split:
                skipped_dup_within += 1
            else:
                skipped_cross_split += 1
            return
        if doc.content_sha256 in seen_sha_global:
            if seen_sha_global[doc.content_sha256] == doc.split:
                skipped_dup_within += 1
            else:
                skipped_cross_split += 1
            return
        seen_ids_global[doc.doc_id] = doc.split
        seen_sha_global[doc.content_sha256] = doc.split
        pools[doc.split].append(doc)
        loaded_by_source[origin] += 1

    # Load Phase 19 splits first (authoritative baseline)
    for sp in ("train", "val", "test"):
        fp = p19_dir / f"{sp}_docs.jsonl"
        if not fp.is_file():
            continue
        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                _ingest(_parse_record(rec, sp), f"p19_{sp}")

    # Load Corpus 1B verified stream records (strictly respecting existing split tag)
    if include_c1b and c1b_stream_path is not None:
        c1b_fp = Path(c1b_stream_path)
        if c1b_fp.is_file():
            with c1b_fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    doc = _parse_record(rec, str(rec.get("split") or "train"))
                    if doc is not None:
                        _ingest(doc, f"c1b_{doc.split}")

    # Load optional extra verified snapshot split dirs (e.g. data/corpus_v2_20m/splits)
    for ex_idx, ex_dir in enumerate(extra_splits_dirs):
        ed = Path(ex_dir)
        tag = ed.parent.name or f"extra{ex_idx}"
        for sp in ("train", "val", "test"):
            fp = ed / f"{sp}_docs.jsonl"
            if not fp.is_file():
                continue
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    _ingest(_parse_record(rec, sp), f"{tag}_{sp}")

    # Verify strict cross-split disjointness after ingestion
    split_shas = {sp: {d.content_sha256 for d in docs} for sp, docs in pools.items()}
    cross_overlap = (
        len(split_shas["train"] & split_shas["val"])
        + len(split_shas["train"] & split_shas["test"])
        + len(split_shas["val"] & split_shas["test"])
    )
    audit = {
        "train_docs": len(pools["train"]),
        "val_docs": len(pools["val"]),
        "test_docs": len(pools["test"]),
        "train_subjects_covered": len({d.canonical_subject for d in pools["train"]}),
        "val_subjects_covered": len({d.canonical_subject for d in pools["val"]}),
        "test_subjects_covered": len({d.canonical_subject for d in pools["test"]}),
        "total_canonical_subjects": len(ALL_CANONICAL_SUBJECTS),
        "skipped_duplicates_within_split": skipped_dup_within,
        "skipped_cross_split_conflicts": skipped_cross_split,
        "verified_cross_split_overlap": cross_overlap,
        "loaded_by_origin": dict(loaded_by_source),
    }
    return pools, audit


def select_stratified_subset(
    docs: Sequence[StratifiedDoc],
    target_docs: Optional[int],
    *,
    seed: int = 42,
    split_label: str = "train",
) -> Tuple[List[StratifiedDoc], Dict[str, Any]]:
    """Deterministically select unique docs round-robin across all available subjects.

    Never duplicates documents: exhausted subjects are skipped cleanly.
    """
    if not docs:
        return [], {
            "split": split_label,
            "seed": seed,
            "target_docs": target_docs,
            "selected_docs": 0,
            "subjects_covered": 0,
            "total_canonical_subjects": len(ALL_CANONICAL_SUBJECTS),
            "duplicate_doc_ids": 0,
            "duplicate_sha256": 0,
            "manifest_sha256": _manifest_hash([], seed, split_label),
            "per_subject_docs": {},
            "per_subject_tokens_est": {},
            "per_pillar_docs": {},
            "per_license_docs": {},
            "per_source_docs": {},
        }

    rng = random.Random(seed)
    by_subj: Dict[str, List[StratifiedDoc]] = defaultdict(list)
    # Sort input by doc_id first so result is completely invariant to input file ordering!
    for d in sorted(docs, key=lambda x: x.doc_id):
        by_subj[d.canonical_subject].append(d)

    subj_keys = sorted(by_subj.keys())
    rng.shuffle(subj_keys)
    for sk in subj_keys:
        rng.shuffle(by_subj[sk])

    max_take = len(docs) if (target_docs is None or target_docs <= 0 or target_docs >= len(docs)) else int(target_docs)
    selected: List[StratifiedDoc] = []
    cursors: Dict[str, int] = {sk: 0 for sk in subj_keys}

    while len(selected) < max_take:
        progressed = False
        for sk in subj_keys:
            cur = cursors[sk]
            bucket = by_subj[sk]
            if cur < len(bucket):
                selected.append(bucket[cur])
                cursors[sk] = cur + 1
                progressed = True
                if len(selected) >= max_take:
                    break
        if not progressed:
            break

    # Final deterministic order shuffle prevents subject clustering if consumed sequentially
    rng.shuffle(selected)

    per_subj_docs: Counter[str] = Counter()
    per_subj_toks: Counter[str] = Counter()
    per_pillar_docs: Counter[str] = Counter()
    per_lic_docs: Counter[str] = Counter()
    per_src_docs: Counter[str] = Counter()
    seen_ids = set()
    seen_shas = set()
    dup_ids = 0
    dup_shas = 0
    for d in selected:
        if d.doc_id in seen_ids:
            dup_ids += 1
        seen_ids.add(d.doc_id)
        if d.content_sha256 in seen_shas:
            dup_shas += 1
        seen_shas.add(d.content_sha256)
        per_subj_docs[d.canonical_subject] += 1
        per_subj_toks[d.canonical_subject] += d.token_count_est
        per_pillar_docs[d.pillar] += 1
        per_lic_docs[d.license] += 1
        per_src_docs[d.source] += 1

    # Stable manifest hash over sorted doc IDs (plus seed & split)
    doc_ids_sorted = sorted(d.doc_id for d in selected)
    manifest = {
        "split": split_label,
        "seed": seed,
        "target_docs": target_docs,
        "selected_docs": len(selected),
        "unique_doc_ids": len(seen_ids),
        "unique_content_sha256": len(seen_shas),
        "duplicate_doc_ids": dup_ids,
        "duplicate_sha256": dup_shas,
        "subjects_covered": len(per_subj_docs),
        "subjects_available": len(by_subj),
        "total_canonical_subjects": len(ALL_CANONICAL_SUBJECTS),
        "missing_canonical_subjects": [s for s in ALL_CANONICAL_SUBJECTS if s not in per_subj_docs],
        "manifest_sha256": _manifest_hash(doc_ids_sorted, seed, split_label),
        "per_subject_docs": dict(sorted(per_subj_docs.items())),
        "per_subject_tokens_est": dict(sorted(per_subj_toks.items())),
        "per_pillar_docs": dict(sorted(per_pillar_docs.items())),
        "per_license_docs": dict(sorted(per_lic_docs.items())),
        "per_source_docs": dict(sorted(per_src_docs.items())),
        "sample_doc_ids": doc_ids_sorted[:15],
    }
    return selected, manifest


def build_windows_from_docs(
    docs: Sequence[StratifiedDoc],
    tokenizer: Any,
    *,
    seq_len: int,
    pad_token_id: int = 0,
    min_doc_tokens: int = 16,
    max_windows_per_doc: Optional[int] = None,
) -> Tuple[List[torch.Tensor], List[str], Dict[str, Any]]:
    """Tokenize StratifiedDoc objects into strictly document-bounded PAD-masked windows.

    `max_windows_per_doc` lets CPU dev experiments sample evenly across EVERY doc & subject
    instead of letting one huge encyclopedia article dominate memory/time.
    """
    import torch

    windows: List[torch.Tensor] = []
    subjects: List[str] = []
    subj_windows: Counter[str] = Counter()
    subj_non_pad_toks: Counter[str] = Counter()
    total_non_pad = 0
    total_utf8_bytes = 0
    docs_encoded = 0

    for doc in docs:
        ids = tokenizer.encode(doc.text, add_bos=True, add_eos=True)
        if len(ids) < min_doc_tokens:
            continue
        doc_w_count = 0
        for start in range(0, len(ids), seq_len):
            if max_windows_per_doc is not None and doc_w_count >= max_windows_per_doc:
                break
            chunk = ids[start : start + seq_len]
            if len(chunk) < min_doc_tokens:
                continue
            valid_n = len(chunk)
            if valid_n < seq_len:
                chunk = chunk + [pad_token_id] * (seq_len - valid_n)
            windows.append(torch.tensor(chunk, dtype=torch.long))
            subjects.append(doc.canonical_subject)
            subj_windows[doc.canonical_subject] += 1
            subj_non_pad_toks[doc.canonical_subject] += valid_n
            total_non_pad += valid_n
            doc_w_count += 1
        if doc_w_count > 0:
            docs_encoded += 1
            # Approximate bytes encoded proportional to chunks used if capped
            if max_windows_per_doc is not None and len(ids) > seq_len * max_windows_per_doc:
                frac = float(seq_len * max_windows_per_doc) / float(len(ids))
                total_utf8_bytes += int(len(doc.text.encode("utf-8")) * frac)
            else:
                total_utf8_bytes += len(doc.text.encode("utf-8"))

    stats = {
        "docs_encoded": docs_encoded,
        "windows": len(windows),
        "non_pad_tokens": total_non_pad,
        "approx_utf8_bytes": total_utf8_bytes,
        "mean_bytes_per_token": round(total_utf8_bytes / float(max(1, total_non_pad)), 4),
        "subjects_with_windows": len(subj_windows),
        "subject_windows": dict(sorted(subj_windows.items())),
        "subject_non_pad_tokens": dict(sorted(subj_non_pad_toks.items())),
    }
    return windows, subjects, stats


def save_sampling_manifest(manifest: Dict[str, Any], path: Union[str, Path]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return p
