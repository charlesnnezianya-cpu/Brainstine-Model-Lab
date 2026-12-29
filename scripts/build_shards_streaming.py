#!/usr/bin/env python3
"""LIGHTNING — True-Streaming Low-Memory Resumable Binary Shard Builder.

Builds uint16 binary shards (`shard_XXXX.bin` + `.sha256` sidecars) and exact
`brainstine_phase8_2_dataset_manifest_v1` / `brainstine_phase8_2_shard_manifest_v1`
manifests directly by streaming `{train,val,test}_docs.jsonl` line-by-line.

Supports `--max-docs` resumable execution via `.stream_build_state.json` so huge
100M–200M token corpora finish reliably inside short session timeouts and well
under ~150 MB RAM (zero full-corpus load, zero ProcessPoolExecutor IPC bloat).
"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

SPECIALIST_DOMAIN_MAP = {
    "instruction": {"instruction", "chat", "qa", "dialogue"},
    "mathematics": {"math", "mathematics", "algebra", "calculus", "geometry", "statistics", "number_theory"},
    "programming": {"programming", "code", "coding", "software", "software_engineering", "computer_science", "algorithms"},
    "science": {"science", "physics", "chemistry", "biology", "astronomy", "earth_science", "medicine_health", "botany", "zoology"},
    "stem": {"stem", "engineering", "robotics", "electronics", "mathematics", "math", "physics", "chemistry", "biology", "computer_science", "programming"},
}

TOKENIZER_SPECS: Dict[str, Tuple[str, str, int, str]] = {
    "v3_4k": ("v3", "data/corpus_phase10/tokenizer_v3.json", 4096, "data/phase8_2/shards_v3_4k"),
    "v2_16k": ("v4", "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json", 16384, "data/phase8_2/shards_v2_16k"),
    "v3_15k": ("v3", "data/phase8_3/tokenizers/tokenizer_v3_15k.json", 15000, "data/phase8_3/shards_v3_15k"),
    "v2_30k": ("v4", "data/phase8_3/tokenizers/tokenizer_v2_30k.json", 30000, "data/phase8_3/shards_v2_30k"),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def build_shards_streaming(
    label: str,
    *,
    dedup_dir: Path,
    shard_size_tokens: int = 4_000_000,
    max_docs_per_call: int = 0,
    reset: bool = False,
) -> Dict[str, Any]:
    if label not in TOKENIZER_SPECS:
        raise ValueError(f"Unknown shard label: {label}")
    kind, tok_rel, expected_vocab, default_out_rel = TOKENIZER_SPECS[label]
    tok_path = REPO_ROOT / tok_rel
    out_dir = REPO_ROOT / default_out_rel
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = BrainstineTokenizer.load(tok_path) if kind == "v3" else BrainstineTokenizerV4.load(tok_path)
    vocab_size = int(tok.vocab_size)
    if vocab_size != expected_vocab:
        raise ValueError(f"VOCAB_SIZE_MISMATCH for {label}: {vocab_size} != {expected_vocab}")
    if vocab_size > 65535:
        raise ValueError(f"uint16 shard format requires vocab_size <= 65535, got {vocab_size}")
    vocab_sha = str(tok.vocab_sha256)
    eos_id = int(tok.eos_token_id)
    tok_fmt_ver = 3 if kind == "v3" else 4

    meta_path = tok_path.with_suffix(".meta.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("vocab_sha256") and vocab_sha != str(meta["vocab_sha256"]):
            raise ValueError(f"META_VOCAB_SHA_MISMATCH for {label}: {vocab_sha} != {meta['vocab_sha256']}")

    state_path = out_dir / ".stream_build_state.json"
    train_jsonl = dedup_dir / "train_docs.jsonl"
    train_sig = f"{train_jsonl.stat().st_size}:{int(train_jsonl.stat().st_mtime)}"

    if reset or not state_path.is_file():
        state: Dict[str, Any] = {
            "label": label,
            "vocab_sha256": vocab_sha,
            "train_sig": train_sig,
            "split_idx": 0,
            "byte_offset": 0,
            "shard_idx": 0,
            "num_docs": 0,
            "total_tokens": 0,
            "eos_boundary_tokens": 0,
            "prev_was_eos": False,
            "shard_entries": [],
            "spec_tok_counts": {},
            "spec_doc_counts": {},
            "split_manifests": {},
            "completed": False,
        }
        for sp in ("train", "val", "test"):
            sp_dir = out_dir / sp
            sp_dir.mkdir(parents=True, exist_ok=True)
            for old in list(sp_dir.glob("*.bin")) + list(sp_dir.glob("*.sha256")) + list(sp_dir.glob("*.tmp")):
                old.unlink()
        _atomic_write_json(state_path, state)
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("train_sig") != train_sig or state.get("vocab_sha256") != vocab_sha:
            raise RuntimeError(
                f"RESUME_STATE_MISMATCH for {label}: input changed. Pass --reset to rebuild cleanly."
            )
        if state.get("completed"):
            print(f"[SHARD] {label} already completed (train={state['split_manifests']['train']['total_tokens']:,}).", flush=True)
            return json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))

    splits = ("train", "val", "test")
    max_buf_bytes = int(shard_size_tokens) * 2
    docs_this_call = 0
    t0 = time.time()
    spec_tok_counts: Counter[str] = Counter({k: int(v) for k, v in state.get("spec_tok_counts", {}).items()})
    spec_doc_counts: Counter[str] = Counter({k: int(v) for k, v in state.get("spec_doc_counts", {}).items()})

    while state["split_idx"] < len(splits):
        split = splits[state["split_idx"]]
        split_jsonl = dedup_dir / f"{split}_docs.jsonl"
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        byte_buf = bytearray()
        shard_idx = int(state["shard_idx"])
        shard_entries = list(state["shard_entries"])
        num_docs = int(state["num_docs"])
        total_tokens = int(state["total_tokens"])
        eos_boundary_tokens = int(state["eos_boundary_tokens"])
        prev_was_eos = bool(state["prev_was_eos"])
        cur_offset = int(state["byte_offset"])

        def _flush() -> None:
            nonlocal shard_idx
            if not byte_buf:
                return
            shard_name = f"shard_{shard_idx:04d}.bin"
            shard_path = split_dir / shard_name
            tmp_path = shard_path.with_name(shard_name + ".tmp")
            tmp_path.write_bytes(byte_buf)
            os.replace(tmp_path, shard_path)
            digest = _sha256_file(shard_path)
            sidecar = shard_path.with_name(shard_name + ".sha256")
            tmp_sc = sidecar.with_name(sidecar.name + ".tmp")
            tmp_sc.write_text(f"{digest}  {shard_name}\n", encoding="utf-8")
            os.replace(tmp_sc, sidecar)
            shard_entries.append({
                "filename": shard_name,
                "path": str(shard_path),
                "num_tokens": int(len(byte_buf) // 2),
                "size_bytes": int(len(byte_buf)),
                "sha256": digest,
                "dtype": "uint16",
            })
            byte_buf.clear()
            shard_idx += 1

        reached_eof = True
        with split_jsonl.open("rb") as fh:
            fh.seek(cur_offset)
            while True:
                raw_line = fh.readline()
                if not raw_line:
                    cur_offset = fh.tell()
                    break
                cur_offset = fh.tell()
                s = raw_line.decode("utf-8", errors="replace").strip()
                if not s:
                    continue
                rec = json.loads(s)
                text = str(rec.get("text") or "")
                if not text:
                    continue
                ids = tok.encode(text, add_bos=False, add_eos=False)
                cleaned_ids = []
                for tid in ids:
                    itid = int(tid)
                    if itid < 0 or itid >= vocab_size:
                        raise ValueError(f"TOKEN_OUT_OF_RANGE in {label}/{split}: {itid} >= {vocab_size}")
                    if itid == eos_id and (prev_was_eos or (cleaned_ids and cleaned_ids[-1] == eos_id)):
                        continue
                    cleaned_ids.append(itid)
                    prev_was_eos = (itid == eos_id)
                if not cleaned_ids or cleaned_ids[-1] != eos_id:
                    cleaned_ids.append(eos_id)
                    prev_was_eos = True
                eos_boundary_tokens += 1

                arr = array("H", cleaned_ids)
                if sys.byteorder != "little":
                    arr.byteswap()
                byte_buf.extend(arr.tobytes())
                doc_n = len(cleaned_ids)
                total_tokens += doc_n
                num_docs += 1
                docs_this_call += 1

                if split == "train":
                    doms = rec.get("domains") or ([rec["domain"]] if isinstance(rec.get("domain"), str) else [])
                    dom_set = {str(d).lower().strip() for d in doms if d}
                    for sp_name, kw_set in SPECIALIST_DOMAIN_MAP.items():
                        if dom_set & kw_set:
                            spec_tok_counts[sp_name] += doc_n
                            spec_doc_counts[sp_name] += 1

                if len(byte_buf) >= max_buf_bytes:
                    _flush()

                if docs_this_call % 2500 == 0:
                    dt = max(0.001, time.time() - t0)
                    print(
                        f"  [{label}/{split}] +{docs_this_call:,} docs | total_docs={num_docs:,} | total_toks={total_tokens:,} | shards={shard_idx} | {dt:.1f}s",
                        flush=True,
                    )

                if max_docs_per_call > 0 and docs_this_call >= max_docs_per_call:
                    reached_eof = False
                    break

        _flush()
        state["shard_idx"] = shard_idx
        state["shard_entries"] = shard_entries
        state["num_docs"] = num_docs
        state["total_tokens"] = total_tokens
        state["eos_boundary_tokens"] = eos_boundary_tokens
        state["prev_was_eos"] = prev_was_eos
        state["byte_offset"] = cur_offset
        state["spec_tok_counts"] = dict(spec_tok_counts)
        state["spec_doc_counts"] = dict(spec_doc_counts)

        if not reached_eof:
            _atomic_write_json(state_path, state)
            print(
                f"[SHARD PAUSED] {label}/{split} saved checkpoint | docs={num_docs:,} | tokens={total_tokens:,} | shards={shard_idx} | {time.time()-t0:.1f}s",
                flush=True,
            )
            return {"status": "in_progress", "label": label, "split": split, "docs": num_docs, "tokens": total_tokens}

        content_tokens = total_tokens - eos_boundary_tokens
        split_manifest = {
            "schema_version": "brainstine_phase8_2_shard_manifest_v1",
            "tokenizer_label": label,
            "tokenizer_vocab_size": vocab_size,
            "tokenizer_vocab_sha256": vocab_sha,
            "tokenizer_format_version": tok_fmt_ver,
            "deterministic_sort": False,
            "streaming_builder": "scripts/build_shards_streaming.py",
            "double_eos_protected": True,
            "split": split,
            "num_documents": num_docs,
            "total_tokens": total_tokens,
            "eos_boundary_tokens": eos_boundary_tokens,
            "content_tokens_excl_eos": content_tokens,
            "shards": shard_entries,
        }
        m_path = split_dir / "manifest.json"
        m_sha = _atomic_write_json(m_path, split_manifest)
        state["split_manifests"][split] = {
            "manifest_path": str(m_path),
            "manifest_sha256": m_sha,
            "num_documents": num_docs,
            "total_tokens": total_tokens,
            "double_eos_protected": True,
            "num_shards": len(shard_entries),
            "shards": shard_entries,
        }
        print(
            f"  [{label}/{split} COMPLETE] docs={num_docs:,} | tokens={total_tokens:,} | shards={len(shard_entries)}",
            flush=True,
        )
        state["split_idx"] += 1
        state["byte_offset"] = 0
        state["shard_idx"] = 0
        state["num_docs"] = 0
        state["total_tokens"] = 0
        state["eos_boundary_tokens"] = 0
        state["prev_was_eos"] = False
        state["shard_entries"] = []
        _atomic_write_json(state_path, state)

    ds_manifest = {
        "schema_version": "brainstine_phase8_2_dataset_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_label": label,
        "tokenizer_vocab_size": vocab_size,
        "tokenizer_vocab_sha256": vocab_sha,
        "deterministic_sort": False,
        "streaming_builder": "scripts/build_shards_streaming.py",
        "splits": state["split_manifests"],
        "specialist_train_tokens_overlapping_with_main": dict(sorted(spec_tok_counts.items())),
        "specialist_train_docs_overlapping_with_main": dict(sorted(spec_doc_counts.items())),
        "accounting_note": "Specialist domain counts are SUBSETS of deduplicated main train corpus and MUST NEVER be summed with main_train_tokens.",
    }
    _atomic_write_json(out_dir / "dataset_manifest.json", ds_manifest)
    state["completed"] = True
    _atomic_write_json(state_path, state)
    print(
        f"[SHARD ALL DONE] {label} | train={state['split_manifests']['train']['total_tokens']:,} | "
        f"val={state['split_manifests']['val']['total_tokens']:,} | test={state['split_manifests']['test']['total_tokens']:,}",
        flush=True,
    )
    return ds_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable low-memory streaming uint16 binary shard builder.")
    parser.add_argument("--shard-set", choices=("v3_15k", "v2_30k", "v3_4k", "v2_16k"), required=True)
    parser.add_argument("--dedup-dir", type=Path, default=REPO_ROOT / "data/phase8_2/dedup")
    parser.add_argument("--shard-size-tokens", type=int, default=4_000_000)
    parser.add_argument("--max-docs", type=int, default=0)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    build_shards_streaming(
        args.shard_set,
        dedup_dir=args.dedup_dir,
        shard_size_tokens=args.shard_size_tokens,
        max_docs_per_call=args.max_docs,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()
