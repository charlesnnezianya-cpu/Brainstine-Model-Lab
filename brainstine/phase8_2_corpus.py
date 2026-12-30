"""LIGHTNING (formerly Brainstine) Phase 8.2 — Corpus Recovery, Dedup, SimHash, Open Acquisition & Binary Shards."""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence, Set, Tuple, Union
import urllib.parse
import urllib.request

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

ALLOWED_OPEN_LICENSES: Set[str] = {
    "CC-BY-SA-4.0",
    "CC-BY-4.0",
    "CC0-1.0",
    "Public Domain",
    "Public-Domain",
    "CC-BY-SA-4.0 / Public-Domain",
    "Public-Domain / CC-BY-SA-4.0",
}

TARGETS_PHASE8_2: Dict[str, int] = {
    "main_language_unique_tokens": 120_000_000,
    "v3_15k_tokens": 120_000_000,
    "v2_30k_tokens": 100_000_000,
    "stem_tokens": 10_000_000,
    "reasoning_items": 20_000,
    "programming_tokens": 2_000_000,
    "mathematics_tokens": 3_000_000,
    "science_tokens": 3_000_000,
    "instruction_tokens": 3_000_000,
}

LOCAL_APPROVED_SOURCES: Tuple[Dict[str, str], ...] = (
    # Held-out TEST first (anti-leakage)
    {"path": "data/corpus_v3_curated/splits/test_docs.jsonl", "role": "main", "split_hint": "test", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/corpus_v2_20m/splits/test_docs.jsonl", "role": "main", "split_hint": "test", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/instruction/brainstine_sft_eval_phase10_cc0.jsonl", "role": "instruction", "split_hint": "test", "default_license": "CC0-1.0"},
    {"path": "data/intelligence/brainstine_eval_cc0.jsonl", "role": "instruction", "split_hint": "test", "default_license": "CC0-1.0"},
    # Held-out VAL second
    {"path": "data/corpus_v3_curated/splits/val_docs.jsonl", "role": "main", "split_hint": "val", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/corpus_v2_20m/splits/val_docs.jsonl", "role": "main", "split_hint": "val", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/instruction/brainstine_sft_val_v2_cc0.jsonl", "role": "instruction", "split_hint": "val", "default_license": "CC0-1.0"},
    {"path": "data/instruction/brainstine_sft_val_cc0.jsonl", "role": "instruction", "split_hint": "val", "default_license": "CC0-1.0"},
    {"path": "data/instruction/brainstine_sft_val_phase10_cc0.jsonl", "role": "instruction", "split_hint": "val", "default_license": "CC0-1.0"},
    # Main TRAIN
    {"path": "data/corpus_v3_curated/splits/train_docs.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/corpus_v2_20m/splits/train_docs.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/corpus_phase6/phase6_new_docs.jsonl", "role": "main", "split_hint": "train", "default_license": "Public-Domain / CC-BY-SA-4.0"},
    {"path": "data/corpus_phase5/phase5_new_docs.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/corpus_phase3/phase3_new_docs.jsonl", "role": "main", "split_hint": "train", "default_license": "Public-Domain / CC-BY-SA-4.0"},
    {"path": "data/phase8_2/acquired/open_corpus_phase8_2.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0 / Public-Domain"},
    {"path": "data/corpus_1b_v1/fetched/wikimedia_1b_stream.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0", "only_record_split": "train"},
    {"path": "data/knowledge_open/wikipedia_cc_by_sa_4.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0"},
    {"path": "data/knowledge_open/simple_wikipedia_cc_by_sa_4.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0"},
    {"path": "data/knowledge_open/wikibooks_cc_by_sa_4.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0"},
    {"path": "data/knowledge_open/phase14_wikimedia_snapshot.jsonl", "role": "main", "split_hint": "train", "default_license": "CC-BY-SA-4.0"},
    {"path": "data/pretraining/brainstine_general_cc0.jsonl", "role": "main", "split_hint": "train", "default_license": "CC0-1.0"},
    {"path": "data/pilot/brainstine_edu_pilot_cc0.jsonl", "role": "main", "split_hint": "train", "default_license": "CC0-1.0"},
    # Secondary STEM
    {"path": "data/corpus_phase6_secondary/secondary_phase6_docs.jsonl", "role": "stem_secondary", "split_hint": "train", "default_license": "Public-Domain / CC-BY-SA-4.0"},
    {"path": "data/corpus_phase5_secondary/secondary_phase5_docs.jsonl", "role": "stem_secondary", "split_hint": "train", "default_license": "Public-Domain / CC-BY-SA-4.0"},
    {"path": "data/corpus_phase3_secondary_ext/secondary_ext_docs.jsonl", "role": "stem_secondary", "split_hint": "train", "default_license": "Public-Domain / CC-BY-SA-4.0"},
    {"path": "data/corpus_phase3_secondary/secondary_docs.jsonl", "role": "stem_secondary", "split_hint": "train", "default_license": "Public-Domain / CC-BY-SA-4.0"},
    # Instruction & multi-turn
    {"path": "data/instruction/brainstine_sft_train_v2_cc0.jsonl", "role": "instruction", "split_hint": "train", "default_license": "CC0-1.0"},
    {"path": "data/instruction/brainstine_sft_train_cc0.jsonl", "role": "instruction", "split_hint": "train", "default_license": "CC0-1.0"},
    {"path": "data/instruction/brainstine_sft_train_phase10_cc0.jsonl", "role": "instruction", "split_hint": "train", "default_license": "CC0-1.0"},
    {"path": "data/intelligence/brainstine_instruction_cc0.jsonl", "role": "instruction", "split_hint": "train", "default_license": "CC0-1.0"},
    {"path": "data/corpus_phase6_curriculum/multiturn_train.jsonl", "role": "instruction", "split_hint": "train", "default_license": "CC0-1.0"},
)

REASONING_SUITE_DIRS: Tuple[Tuple[str, str], ...] = (
    ("phase6", "data/reasoning_suite_phase6"),
    ("phase5", "data/reasoning_suite_phase5"),
    ("phase3", "data/reasoning_suite_phase3"),
    ("v1", "data/reasoning_suite_v1"),
)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_MATH_KW = re.compile(r"\b(theorem|lemma|equation|integral|derivative|matrix|vector|algebra|calculus|geometry|probability|polynomial|prime|arithmetic|proof|trigonometry)\b", re.I)
_SCI_KW = re.compile(r"\b(physics|chemistry|biology|quantum|molecule|atom|electron|gravity|thermodynamics|evolution|photosynthesis|cell|protein|galaxy|relativity|energy|enzyme)\b", re.I)
_PROG_KW = re.compile(r"\b(def\s+\w+|class\s+\w+|function\s+\w+|import\s+\w+|algorithm|compiler|database|python|javascript|recursion|binary tree|sql|api|syntax|debugging)\b", re.I)


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_simhash64(text: str) -> int:
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return 0
    if len(tokens) > 400:
        stride = max(1, len(tokens) // 400)
        tokens = tokens[::stride][:400]
    counts = Counter(tokens)
    acc = [0] * 64
    for tok, weight in counts.items():
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            acc[bit] += weight if (h >> bit) & 1 else -weight
    out = 0
    for bit in range(64):
        if acc[bit] > 0:
            out |= 1 << bit
    return out


def hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class SimHashLSHIndex:
    def __init__(self, max_distance: int = 3) -> None:
        self.max_distance = int(max_distance)
        self.bands: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(4)]

    @staticmethod
    def _band_keys(h: int) -> Tuple[int, int, int, int]:
        return (h & 0xFFFF, (h >> 16) & 0xFFFF, (h >> 32) & 0xFFFF, (h >> 48) & 0xFFFF)

    def has_near_duplicate(self, h: int) -> bool:
        keys = self._band_keys(h)
        seen: Set[int] = set()
        for bi, key in enumerate(keys):
            for cand in self.bands[bi].get(key, ()):
                if cand in seen:
                    continue
                seen.add(cand)
                if hamming_distance64(h, cand) <= self.max_distance:
                    return True
        return False

    def add(self, h: int) -> None:
        for bi, key in enumerate(self._band_keys(h)):
            bucket = self.bands[bi][key]
            if len(bucket) < 128:
                bucket.append(h)


def _extract_doc_text(rec: Dict[str, Any]) -> str:
    if isinstance(rec.get("text"), str) and rec["text"].strip():
        return rec["text"]
    if isinstance(rec.get("messages"), list):
        parts = [f"[{str(m.get('role','user')).upper()}] {str(m.get('content','')).strip()}" for m in rec["messages"] if isinstance(m, dict) and str(m.get("content","")).strip()]
        return "\n".join(parts)
    if "prompt" in rec and "response" in rec:
        return f"[USER] {str(rec['prompt']).strip()}\n[ASSISTANT] {str(rec['response']).strip()}"
    if "instruction" in rec and "output" in rec:
        inp = str(rec.get("input", "")).strip()
        prefix = f"{rec['instruction']}\n{inp}".strip() if inp else str(rec["instruction"]).strip()
        return f"[USER] {prefix}\n[ASSISTANT] {str(rec['output']).strip()}"
    return ""


def _classify_domains(rec: Dict[str, Any], text: str, role: str) -> Set[str]:
    tags: Set[str] = set()
    meta_blob = " ".join(str(rec.get(k, "")) for k in ("subject", "canonical_subject", "pillar", "domain", "title", "source")).lower()
    sample = text[:6000]
    if role == "instruction" or "instruction" in meta_blob or "sft" in meta_blob or "multiturn" in meta_blob:
        tags.add("instruction")
    if role == "stem_secondary" or any(k in meta_blob for k in ("stem", "science", "math", "physics")):
        tags.add("stem")
    if any(k in meta_blob for k in ("math", "algebra", "calculus", "geometry")) or len(_MATH_KW.findall(sample)) >= 3:
        tags.update(("mathematics", "stem"))
    if any(k in meta_blob for k in ("physics", "chem", "bio", "astron", "geolog", "science", "earth")) or len(_SCI_KW.findall(sample)) >= 3:
        tags.update(("science", "stem"))
    if any(k in meta_blob for k in ("code", "program", "computer", "software", "algorithm", "python")) or len(_PROG_KW.findall(sample)) >= 3:
        tags.update(("programming", "stem"))
    return tags


def count_unique_reasoning_items(repo_root: Path) -> Dict[str, Any]:
    seen_hashes: Set[str] = set()
    per_suite: Dict[str, Any] = {}
    unique_by_split: Counter[str] = Counter()
    for name, rel in REASONING_SUITE_DIRS:
        base = repo_root / rel
        if not base.is_dir():
            continue
        raw_total = 0
        new_unique = 0
        split_counts: Dict[str, int] = {}
        for split in ("train", "val", "test_ood"):
            fp = base / f"{split}.jsonl"
            if not fp.is_file():
                continue
            n = 0
            with fp.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    n += 1
                    raw_total += 1
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key_txt = normalize_text(f"{obj.get('question', obj.get('prompt', ''))}||{obj.get('answer', obj.get('label', ''))}")
                    h = sha256_text(key_txt)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        new_unique += 1
                        unique_by_split[split] += 1
            split_counts[split] = n
        per_suite[name] = {"path": rel, "raw_items": raw_total, "newly_added_unique_items": new_unique, "splits": split_counts}
    return {
        "total_unique_reasoning_items": len(seen_hashes),
        "unique_by_split": dict(unique_by_split),
        "per_suite": per_suite,
        "target": TARGETS_PHASE8_2["reasoning_items"],
        "shortfall": max(0, TARGETS_PHASE8_2["reasoning_items"] - len(seen_hashes)),
    }


def collect_and_deduplicate_local_corpus(
    repo_root: Path,
    *,
    near_dup_hamming: int = 3,
    min_chars: int = 40,
    stream_jsonl_override: Union[str, Path, None] = None,
    locked_split_dir: Union[str, Path, None] = None,
) -> Dict[str, Any]:
    exact_seen: Dict[str, str] = {}
    norm_seen: Dict[str, str] = {}
    lsh_by_split = {s: SimHashLSHIndex(near_dup_hamming) for s in ("test", "val", "train")}
    docs_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    source_stats: List[Dict[str, Any]] = []
    dedup_stats = Counter()
    license_counts = Counter()

    # Load existing locked held-out splits FIRST (anti-leakage & split stability across runs)
    if locked_split_dir is not None:
        ld = Path(locked_split_dir)
        for held_split in ("test", "val"):
            lfp = ld / f"{held_split}_docs.jsonl"
            if not lfp.is_file():
                continue
            raw_rows = kept = skipped_exact = skipped_norm = skipped_near = 0
            with lfp.open("r", encoding="utf-8", errors="replace") as lf:
                for line in lf:
                    line = line.strip()
                    if not line:
                        continue
                    raw_rows += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        dedup_stats["malformed_json"] += 1
                        continue
                    text = _extract_doc_text(rec)
                    if len(text) < min_chars:
                        dedup_stats["too_short"] += 1
                        continue
                    exact_h = sha256_text(text)
                    if exact_h in exact_seen:
                        skipped_exact += 1
                        dedup_stats["exact_duplicate"] += 1
                        continue
                    norm_h = sha256_text(normalize_text(text))
                    if norm_h in norm_seen:
                        skipped_norm += 1
                        dedup_stats["normalized_duplicate"] += 1
                        continue
                    sh = compute_simhash64(text)
                    near_hit = any(lsh_by_split[cs].has_near_duplicate(sh) for cs in ("test", "val"))
                    if near_hit:
                        skipped_near += 1
                        dedup_stats["near_duplicate_simhash"] += 1
                        continue
                    exact_seen[exact_h] = held_split
                    norm_seen[norm_h] = held_split
                    lsh_by_split[held_split].add(sh)
                    lic = str(rec.get("license") or "CC-BY-SA-4.0 / Public-Domain")
                    license_counts[lic] += 1
                    doc_entry = dict(rec)
                    doc_entry["split"] = held_split
                    doc_entry["content_sha256"] = exact_h
                    doc_entry["normalized_sha256"] = norm_h
                    doc_entry["simhash64"] = f"{sh:016x}"
                    doc_entry["char_count"] = len(text)
                    doc_entry["text"] = text
                    docs_by_split[held_split].append(doc_entry)
                    kept += 1
            source_stats.append({
                "path": str(lfp), "exists": True, "split_hint": held_split, "role": "locked_held_out",
                "file_bytes": int(lfp.stat().st_size), "raw_rows": raw_rows, "kept_unique": kept,
                "skipped_short": 0, "skipped_exact_dup": skipped_exact,
                "skipped_norm_dup": skipped_norm, "skipped_near_dup": skipped_near,
            })

    stream_override_path = Path(stream_jsonl_override) if stream_jsonl_override is not None else None

    for spec in LOCAL_APPROVED_SOURCES:
        if spec["path"].endswith("wikimedia_1b_stream.jsonl") and stream_override_path is not None:
            fp = stream_override_path
            display_path = str(stream_override_path)
        else:
            fp = repo_root / spec["path"]
            display_path = spec["path"]
        if not fp.is_file():
            source_stats.append({"path": display_path, "exists": False, "raw_rows": 0, "kept_unique": 0})
            continue
        raw_rows = kept = skipped_short = skipped_exact = skipped_norm = skipped_near = 0
        split_hint = spec["split_hint"]
        role = spec["role"]
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_rows += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    dedup_stats["malformed_json"] += 1
                    continue
                req_rec_split = spec.get("only_record_split")
                if req_rec_split and rec.get("split") and rec.get("split") != req_rec_split:
                    continue
                if spec["path"].endswith("wikimedia_1b_stream.jsonl"):
                    rec_lic = str(rec.get("license") or "").strip()
                else:
                    rec_lic = str(rec.get("license") or spec["default_license"]).strip()
                if not rec_lic or rec_lic not in ALLOWED_OPEN_LICENSES:
                    dedup_stats["rejected_disallowed_license"] += 1
                    continue
                text = _extract_doc_text(rec)
                if len(text) < min_chars:
                    skipped_short += 1
                    dedup_stats["too_short"] += 1
                    continue
                exact_h = sha256_text(text)
                if exact_h in exact_seen:
                    skipped_exact += 1
                    dedup_stats["exact_duplicate"] += 1
                    if exact_seen[exact_h] in ("val", "test") and split_hint == "train":
                        dedup_stats["prevented_train_leakage_exact"] += 1
                    continue
                norm_h = sha256_text(normalize_text(text))
                if norm_h in norm_seen:
                    skipped_norm += 1
                    dedup_stats["normalized_duplicate"] += 1
                    if norm_seen[norm_h] in ("val", "test") and split_hint == "train":
                        dedup_stats["prevented_train_leakage_norm"] += 1
                    continue
                sh = compute_simhash64(text)
                near_hit = False
                for cs in ("test", "val", "train"):
                    if lsh_by_split[cs].has_near_duplicate(sh):
                        near_hit = True
                        if cs in ("val", "test") and split_hint == "train":
                            dedup_stats["prevented_train_leakage_near"] += 1
                        break
                if near_hit:
                    skipped_near += 1
                    dedup_stats["near_duplicate_simhash"] += 1
                    continue
                exact_seen[exact_h] = split_hint
                norm_seen[norm_h] = split_hint
                lsh_by_split[split_hint].add(sh)
                lic = str(rec.get("license") or spec["default_license"])
                license_counts[lic] += 1
                doc_entry: Dict[str, Any] = {
                    "doc_id": str(rec.get("doc_id") or f"p8_2_{split_hint}_{len(docs_by_split[split_hint]):06d}"),
                    "title": str(rec.get("title") or "")[:200],
                    "source": str(rec.get("source") or spec["path"]),
                    "source_file": spec["path"],
                    "source_url": str(rec.get("source_url") or ""),
                    "license": lic,
                    "role": role,
                    "domains": sorted(_classify_domains(rec, text, role)),
                    "split": split_hint,
                    "content_sha256": exact_h,
                    "normalized_sha256": norm_h,
                    "simhash64": f"{sh:016x}",
                    "char_count": len(text),
                    "text": text,
                }
                for opt_k in ("revision_id", "parent_revision_id", "revision_timestamp", "attribution", "license_evidence"):
                    if opt_k in rec and rec[opt_k] is not None:
                        doc_entry[opt_k] = rec[opt_k]
                docs_by_split[split_hint].append(doc_entry)
                kept += 1
        source_stats.append({
            "path": spec["path"], "exists": True, "split_hint": split_hint, "role": role,
            "file_bytes": int(fp.stat().st_size), "raw_rows": raw_rows, "kept_unique": kept,
            "skipped_short": skipped_short, "skipped_exact_dup": skipped_exact,
            "skipped_norm_dup": skipped_norm, "skipped_near_dup": skipped_near,
        })

    split_exact = {s: {d["content_sha256"] for d in docs} for s, docs in docs_by_split.items()}
    split_norm = {s: {d["normalized_sha256"] for d in docs} for s, docs in docs_by_split.items()}
    contamination = {
        "train_val_exact_overlap": len(split_exact["train"] & split_exact["val"]),
        "train_test_exact_overlap": len(split_exact["train"] & split_exact["test"]),
        "val_test_exact_overlap": len(split_exact["val"] & split_exact["test"]),
        "train_val_norm_overlap": len(split_norm["train"] & split_norm["val"]),
        "train_test_norm_overlap": len(split_norm["train"] & split_norm["test"]),
        "val_test_norm_overlap": len(split_norm["val"] & split_norm["test"]),
    }
    contamination["leakage_detected"] = any(v > 0 for v in contamination.values())
    return {
        "docs_by_split": docs_by_split, "source_stats": source_stats,
        "dedup_stats": dict(dedup_stats), "license_counts": dict(license_counts),
        "contamination": contamination,
    }


_MP_TOKENIZER: Any = None
_MP_EOS_ID: int = 3


def _pack_u16_bytes(toks: List[int]) -> bytes:
    if np is not None:
        return np.asarray(toks, dtype=np.uint16).tobytes()
    arr = array("H", toks)
    return arr.tobytes()


def _mp_encode_batch(items: List[Tuple[int, str]]) -> List[Tuple[int, int, bytes]]:
    tok = _MP_TOKENIZER
    eos_id = _MP_EOS_ID
    out: List[Tuple[int, int, bytes]] = []
    for idx, text in items:
        toks = tok.encode(text, add_bos=False, add_eos=False)
        if not toks or toks[-1] != eos_id:
            toks.append(eos_id)
        raw = _pack_u16_bytes(toks)
        out.append((idx, len(toks), raw))
    return out


def materialize_binary_shards(
    docs_by_split: Dict[str, List[Dict[str, Any]]],
    tokenizer: Any,
    output_dir: Union[str, Path],
    *,
    tokenizer_label: str,
    shard_size_tokens: int = 2_000_000,
    compute_specialist_counts: bool = True,
    deterministic_sort: bool = True,
) -> Dict[str, Any]:
    global _MP_TOKENIZER, _MP_EOS_ID
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import os

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab_size = int(tokenizer.vocab_size)
    if vocab_size > 65535:
        raise ValueError(f"uint16 shard format requires vocab_size <= 65535, got {vocab_size}")
    eos_id = int(tokenizer.eos_token_id)

    split_manifests: Dict[str, Any] = {}
    specialist_train_tokens: Counter[str] = Counter()
    specialist_train_docs: Counter[str] = Counter()
    max_byte_buf = int(shard_size_tokens) * 2
    n_workers = min(2, max(1, os.cpu_count() or 1))

    for split in ("train", "val", "test"):
        split_dir = out / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for old in list(split_dir.glob("*.bin")) + list(split_dir.glob("*.sha256")):
            old.unlink()
        docs = list(docs_by_split.get(split, []))
        if deterministic_sort:
            docs.sort(key=lambda d: (str(d.get("doc_id") or ""), str(d.get("content_sha256") or "")))
        byte_buf = bytearray()
        shard_idx = 0
        shard_entries: List[Dict[str, Any]] = []
        total_tokens = 0
        total_eos_tokens = 0

        def _flush(buf: bytearray) -> None:
            nonlocal shard_idx
            if not buf:
                return
            shard_name = f"shard_{shard_idx:04d}.bin"
            shard_path = split_dir / shard_name
            tmp_shard = shard_path.with_name(shard_name + ".tmp")
            tmp_shard.write_bytes(buf)
            os.replace(tmp_shard, shard_path)
            digest = sha256_file(shard_path)
            size_bytes = len(buf)
            sidecar_path = shard_path.with_name(shard_name + ".sha256")
            tmp_sc = sidecar_path.with_name(sidecar_path.name + ".tmp")
            tmp_sc.write_text(f"{digest}  {shard_name}\n", encoding="utf-8")
            os.replace(tmp_sc, sidecar_path)
            shard_entries.append({
                "filename": shard_name, "path": str(shard_path),
                "num_tokens": int(size_bytes // 2), "size_bytes": int(size_bytes),
                "sha256": digest, "dtype": "uint16",
            })
            shard_idx += 1
            buf.clear()

        use_mp = (n_workers > 1 and len(docs) >= 1500 and hasattr(mp, "get_context") and "fork" in mp.get_all_start_methods())
        if use_mp:
            _MP_TOKENIZER = tokenizer
            _MP_EOS_ID = eos_id
            chunk_docs = 250
            batches: List[List[Tuple[int, str]]] = [
                [(i, docs[i]["text"]) for i in range(start, min(len(docs), start + chunk_docs))]
                for start in range(0, len(docs), chunk_docs)
            ]
            ctx = mp.get_context("fork")
            try:
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                    done_docs = 0
                    for batch_res in pool.map(_mp_encode_batch, batches):
                        for idx, doc_len, raw_u16 in batch_res:
                            total_tokens += doc_len
                            total_eos_tokens += 1
                            if split == "train" and compute_specialist_counts:
                                for dom in docs[idx].get("domains", ()):
                                    specialist_train_tokens[dom] += doc_len
                                    specialist_train_docs[dom] += 1
                            byte_buf.extend(raw_u16)
                            if len(byte_buf) >= max_byte_buf:
                                _flush(byte_buf)
                            done_docs += 1
                        if done_docs % 2500 == 0 or done_docs == len(docs):
                            print(f"  [shard {tokenizer_label}/{split}] {done_docs}/{len(docs)} docs -> {total_tokens:,} tokens", flush=True)
            finally:
                _MP_TOKENIZER = None
        else:
            for doc in docs:
                toks = tokenizer.encode(doc["text"], add_bos=False, add_eos=False)
                if not toks or toks[-1] != eos_id:
                    toks.append(eos_id)
                doc_len = len(toks)
                total_tokens += doc_len
                total_eos_tokens += 1
                if split == "train" and compute_specialist_counts:
                    for dom in doc.get("domains", ()):
                        specialist_train_tokens[dom] += doc_len
                        specialist_train_docs[dom] += 1
                byte_buf.extend(_pack_u16_bytes(toks))
                if len(byte_buf) >= max_byte_buf:
                    _flush(byte_buf)
        _flush(byte_buf)

        manifest = {
            "schema_version": "brainstine_phase8_2_shard_manifest_v1",
            "tokenizer_label": tokenizer_label,
            "tokenizer_vocab_size": vocab_size,
            "tokenizer_vocab_sha256": str(getattr(tokenizer, "vocab_sha256", "")),
            "tokenizer_format_version": int(getattr(tokenizer, "format_version", 0)),
            "deterministic_sort": deterministic_sort,
            "double_eos_protected": True,
            "split": split, "num_documents": len(docs),
            "total_tokens": int(total_tokens),
            "eos_boundary_tokens": int(total_eos_tokens),
            "content_tokens_excl_eos": int(total_tokens - total_eos_tokens),
            "shards": shard_entries,
        }
        m_path = split_dir / "manifest.json"
        m_tmp = m_path.with_name(m_path.name + ".tmp")
        m_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(m_tmp, m_path)
        split_manifests[split] = {
            "manifest_path": str(m_path), "manifest_sha256": sha256_file(m_path),
            "num_documents": len(docs), "total_tokens": int(total_tokens),
            "double_eos_protected": True,
            "num_shards": len(shard_entries), "shards": shard_entries,
        }

    top_manifest = {
        "schema_version": "brainstine_phase8_2_dataset_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_label": tokenizer_label, "tokenizer_vocab_size": vocab_size,
        "tokenizer_vocab_sha256": str(getattr(tokenizer, "vocab_sha256", "")),
        "deterministic_sort": deterministic_sort,
        "splits": split_manifests,
        "specialist_train_tokens_overlapping_with_main": {k: int(v) for k, v in sorted(specialist_train_tokens.items())},
        "specialist_train_docs_overlapping_with_main": {k: int(v) for k, v in sorted(specialist_train_docs.items())},
        "accounting_note": "Specialist domain counts are SUBSETS of deduplicated main train corpus and MUST NEVER be summed with main_train_tokens.",
    }
    top_path = out / "dataset_manifest.json"
    top_tmp = top_path.with_name(top_path.name + ".tmp")
    top_tmp.write_text(json.dumps(top_manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(top_tmp, top_path)
    top_manifest["dataset_manifest_sha256"] = sha256_file(top_path)
    return top_manifest


def acquire_open_wikipedia_articles(
    output_jsonl: Union[str, Path],
    topics: Sequence[str],
    *,
    timeout_s: int = 10,
) -> Dict[str, Any]:
    """Fetch REAL full plain-text CC-BY-SA-4.0 Wikipedia articles via MediaWiki API."""
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "LIGHTNING/8.2 (formerly Brainstine Model Lab; independent open-source research; CC-BY-SA-4.0)"}
    fetched = 0
    total_chars = 0
    errors: List[Dict[str, str]] = []
    # MediaWiki prop=extracts&explaintext=1 defaults to exlimit=1, so query one title per request
    with out.open("a", encoding="utf-8") as f:
        for title_query in topics:
            encoded = urllib.parse.quote(title_query)
            url = (
                "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
                f"&exlimit=1&format=json&redirects=1&titles={encoded}"
            )
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                pages = payload.get("query", {}).get("pages", {})
                for pid, pinfo in pages.items():
                    if int(pid) < 0:
                        continue
                    title = str(pinfo.get("title") or "")
                    extract = str(pinfo.get("extract") or "").strip()
                    if len(extract) < 200:
                        continue
                    row = {
                        "doc_id": f"wiki_p8_2_mw_{pid}",
                        "title": title,
                        "source": "wikipedia_en_mediawiki_api",
                        "source_url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                        "license": "CC-BY-SA-4.0",
                        "attribution": "Wikipedia contributors (CC-BY-SA-4.0)",
                        "text": extract,
                        "content_sha256": sha256_text(extract),
                        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fetched += 1
                    total_chars += len(extract)
            except Exception as exc:
                errors.append({"title": title_query, "error": str(exc)})
    return {
        "output_jsonl": str(out),
        "fetched_docs": fetched,
        "total_chars": total_chars,
        "attempted_topics": len(topics),
        "errors": errors,
        "network_blocked": fetched == 0 and len(errors) > 0,
    }


def write_dedup_split_jsonl(docs_by_split: Dict[str, List[Dict[str, Any]]], output_dir: Union[str, Path]) -> Dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    for split, docs in docs_by_split.items():
        fp = out / f"{split}_docs.jsonl"
        tmp = fp.with_name(fp.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        os.replace(tmp, fp)
        written[split] = str(fp)
    return written
