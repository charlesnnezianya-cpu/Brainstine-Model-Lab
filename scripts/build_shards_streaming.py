#!/usr/bin/env python3
"""LIGHTNING — True-Streaming Low-Memory Resumable Binary Shard Builder.

Builds uint16 binary shards (`shard_XXXX.bin` + `.sha256` sidecars) and exact
`brainstine_phase8_2_dataset_manifest_v1` / `brainstine_phase8_2_shard_manifest_v1`
manifests directly by streaming `{train,val,test}_docs.jsonl` line-by-line.

Features:
- Constant-memory (~100-150 MB RAM) byte-offset-resumable execution via `.stream_build_state.json`.
- Supports `--out-dir` (e.g. persistent Google Drive path `/content/drive/MyDrive/LIGHTNING/...`).
- Supports `--staging-dir` + `--promote`: builds into staging, independently verifies EVERY
  shard (SHA-256, sidecars, even byte size, vocab hash, token bounds, zero double-EOS across
  AND within shards, exact EOS==docs, optional `--min-train-tokens`), rewrites manifest paths
  to the promoted target, backs up the prior live directory, and atomically swaps in place.
- Refuses to blindly wipe an existing non-empty shard directory on `--reset` unless
  `--staging-dir` or `--allow-direct-overwrite` is explicitly supplied.
- Supports `--verify-existing` read-only independent verification mode.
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
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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


def _compute_input_sig(dedup_dir: Path, vocab_sha: str, shard_size_tokens: int) -> str:
    parts = [f"vocab={vocab_sha}", f"shard_sz={int(shard_size_tokens)}"]
    for sp in ("train", "val", "test"):
        fp = dedup_dir / f"{sp}_docs.jsonl"
        if not fp.is_file():
            raise FileNotFoundError(f"DEDUP_SPLIT_MISSING: {fp}")
        st = fp.stat()
        parts.append(f"{sp}={st.st_size}:{int(st.st_mtime)}")
    return "|".join(parts)


def _load_tokenizer(label: str, tokenizer_path: Optional[Path] = None) -> Tuple[Any, int, str, int, int]:
    if label not in TOKENIZER_SPECS:
        raise ValueError(f"Unknown shard label: {label}")
    kind, tok_rel, expected_vocab, _ = TOKENIZER_SPECS[label]
    tok_path = tokenizer_path if tokenizer_path is not None else (REPO_ROOT / tok_rel)
    if not tok_path.is_file():
        raise FileNotFoundError(f"TOKENIZER_NOT_FOUND: {tok_path}")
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
    return tok, vocab_size, vocab_sha, eos_id, tok_fmt_ver


def verify_shard_dir(
    shard_dir: Path,
    *,
    expected_vocab_size: int,
    expected_vocab_sha256: str,
    eos_id: int = 3,
    min_train_tokens: int = 0,
) -> Dict[str, Any]:
    """Independently verify every split, binary shard, sidecar, manifest, bounds, and EOS invariant."""
    errors: List[str] = []
    splits_report: Dict[str, Any] = {}
    if not shard_dir.is_dir():
        return {"ok": False, "shard_dir": str(shard_dir), "errors": ["SHARD_DIR_MISSING"], "splits": {}}

    ds_manifest_path = shard_dir / "dataset_manifest.json"
    ds_manifest: Optional[Dict[str, Any]] = None
    if ds_manifest_path.is_file():
        try:
            ds_manifest = json.loads(ds_manifest_path.read_text(encoding="utf-8"))
            if ds_manifest.get("tokenizer_vocab_sha256") != expected_vocab_sha256:
                errors.append("DATASET_MANIFEST_VOCAB_SHA_MISMATCH")
        except Exception as exc:
            errors.append(f"DATASET_MANIFEST_INVALID:{exc}")
    else:
        errors.append("DATASET_MANIFEST_MISSING")

    for split in ("train", "val", "test"):
        sp_dir = shard_dir / split
        m_path = sp_dir / "manifest.json"
        if not sp_dir.is_dir() or not m_path.is_file():
            errors.append(f"{split}:MANIFEST_MISSING")
            splits_report[split] = {"ok": False, "total_tokens": 0, "num_shards": 0}
            continue
        try:
            m = json.loads(m_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{split}:MANIFEST_INVALID:{exc}")
            splits_report[split] = {"ok": False, "total_tokens": 0, "num_shards": 0}
            continue

        if m.get("tokenizer_vocab_sha256") != expected_vocab_sha256:
            errors.append(f"{split}:VOCAB_SHA_MISMATCH")
        expected_shards = list(m.get("shards") or [])
        if not expected_shards:
            errors.append(f"{split}:NO_SHARDS_IN_MANIFEST")

        actual_bins = {p.name for p in sp_dir.glob("*.bin")}
        actual_scs = {p.name for p in sp_dir.glob("*.bin.sha256")}
        expected_names = set()
        for sc in actual_scs:
            base = sc[:-len(".sha256")]
            if base not in actual_bins:
                errors.append(f"{split}:ORPHANED_SIDECAR:{sc}")

        prev_was_eos = False
        total_tokens = 0
        total_eos = 0
        double_eos = 0
        oor_count = 0

        for entry in expected_shards:
            fname = str(entry.get("filename") or "")
            expected_names.add(fname)
            bp = sp_dir / fname
            if not bp.is_file():
                errors.append(f"{split}:MISSING_SHARD:{fname}")
                continue
            bsize = int(bp.stat().st_size)
            if bsize <= 0 or (bsize % 2) != 0:
                errors.append(f"{split}:INVALID_BYTE_SIZE:{fname}:{bsize}")
                continue
            if int(entry.get("size_bytes", -1)) != bsize:
                errors.append(f"{split}:SIZE_MISMATCH:{fname}")
            ntoks = bsize // 2
            if int(entry.get("num_tokens", -1)) != ntoks:
                errors.append(f"{split}:TOKEN_COUNT_MISMATCH:{fname}")
            digest = _sha256_file(bp)
            if str(entry.get("sha256") or "") != digest:
                errors.append(f"{split}:MANIFEST_SHA_MISMATCH:{fname}")
            sc = bp.with_name(fname + ".sha256")
            if not sc.is_file():
                errors.append(f"{split}:MISSING_SIDECAR:{fname}.sha256")
            else:
                sc_toks = sc.read_text(encoding="utf-8", errors="replace").strip().split()
                if not sc_toks or sc_toks[0] != digest:
                    errors.append(f"{split}:SIDECAR_SHA_MISMATCH:{fname}.sha256")

            with bp.open("rb") as fh:
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    vals = array("H")
                    vals.frombytes(chunk)
                    if sys.byteorder != "little":
                        vals.byteswap()
                    if vals and max(vals) >= expected_vocab_size:
                        oor_count += sum(1 for v in vals if v >= expected_vocab_size)
                    for v in vals:
                        is_eos = (v == eos_id)
                        if is_eos:
                            total_eos += 1
                            if prev_was_eos:
                                double_eos += 1
                        prev_was_eos = is_eos
            total_tokens += ntoks

        extra_bins = actual_bins - expected_names
        for eb in sorted(extra_bins):
            errors.append(f"{split}:UNLISTED_EXTRA_SHARD:{eb}")

        if oor_count > 0:
            errors.append(f"{split}:TOKEN_ID_OUT_OF_RANGE:{oor_count}")
        if double_eos > 0:
            errors.append(f"{split}:DOUBLE_EOS_DETECTED:{double_eos}")
        if int(m.get("total_tokens", -1)) != total_tokens:
            errors.append(f"{split}:TOTAL_TOKENS_MISMATCH:{total_tokens}!={m.get('total_tokens')}")
        num_docs = int(m.get("num_documents", -1))
        if num_docs >= 0 and total_eos != num_docs:
            errors.append(f"{split}:EOS_COUNT_MISMATCH:{total_eos}!={num_docs}")
        if num_docs >= 0 and int(m.get("eos_boundary_tokens", -1)) != num_docs:
            errors.append(f"{split}:MANIFEST_EOS_MISMATCH:{m.get('eos_boundary_tokens')}!={num_docs}")

        if ds_manifest is not None:
            ds_sp = (ds_manifest.get("splits") or {}).get(split) or {}
            if ds_sp.get("manifest_sha256") != _sha256_file(m_path):
                errors.append(f"{split}:DATASET_MANIFEST_SPLIT_SHA_MISMATCH")

        if split == "train" and min_train_tokens > 0 and total_tokens < min_train_tokens:
            errors.append(f"train:BELOW_MIN_TRAIN_TOKENS:{total_tokens}<{min_train_tokens}")

        splits_report[split] = {
            "ok": not any(e.startswith(f"{split}:") for e in errors),
            "num_shards": len(expected_shards),
            "num_documents": num_docs,
            "total_tokens": total_tokens,
            "eos_tokens": total_eos,
            "double_eos": double_eos,
            "out_of_range": oor_count,
        }

    return {
        "ok": len(errors) == 0,
        "shard_dir": str(shard_dir),
        "errors": errors,
        "splits": splits_report,
    }


def _rewrite_manifest_paths_for_target(staging_dir: Path, target_dir: Path) -> None:
    """Update shard paths & dataset_manifest split references from staging_dir -> target_dir."""
    ds_path = staging_dir / "dataset_manifest.json"
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        sp_dir = staging_dir / split
        m_path = sp_dir / "manifest.json"
        m = json.loads(m_path.read_text(encoding="utf-8"))
        target_sp = target_dir / split
        for entry in m.get("shards", []):
            entry["path"] = str(target_sp / str(entry["filename"]))
        m_sha = _atomic_write_json(m_path, m)
        if split in ds.get("splits", {}):
            ds["splits"][split]["manifest_path"] = str(target_sp / "manifest.json")
            ds["splits"][split]["manifest_sha256"] = m_sha
            for entry in ds["splits"][split].get("shards", []):
                entry["path"] = str(target_sp / str(entry["filename"]))
    _atomic_write_json(ds_path, ds)


def promote_staging_dir(
    staging_dir: Path,
    target_dir: Path,
    *,
    expected_vocab_size: int,
    expected_vocab_sha256: str,
    eos_id: int = 3,
    min_train_tokens: int = 0,
) -> Dict[str, Any]:
    """Verify staging_dir strictly, rewrite manifest paths to target_dir, and atomically swap."""
    pre = verify_shard_dir(
        staging_dir,
        expected_vocab_size=expected_vocab_size,
        expected_vocab_sha256=expected_vocab_sha256,
        eos_id=eos_id,
        min_train_tokens=min_train_tokens,
    )
    if not pre["ok"]:
        raise RuntimeError(f"PROMOTION_BLOCKED_STAGING_INVALID: {pre['errors']}")

    _rewrite_manifest_paths_for_target(staging_dir, target_dir)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Optional[Path] = None
    if target_dir.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = target_dir.with_name(f"{target_dir.name}.prev_{ts}")
        idx = 1
        while backup_dir.exists():
            backup_dir = target_dir.with_name(f"{target_dir.name}.prev_{ts}_{idx}")
            idx += 1
        os.rename(target_dir, backup_dir)

    try:
        try:
            os.rename(staging_dir, target_dir)
        except OSError:
            shutil.copytree(staging_dir, target_dir)
            shutil.rmtree(staging_dir)
        post = verify_shard_dir(
            target_dir,
            expected_vocab_size=expected_vocab_size,
            expected_vocab_sha256=expected_vocab_sha256,
            eos_id=eos_id,
            min_train_tokens=min_train_tokens,
        )
        if not post["ok"]:
            raise RuntimeError(f"PROMOTION_POST_VERIFY_FAILED: {post['errors']}")
    except Exception:
        if target_dir.exists():
            failed_dir = target_dir.with_name(f"{target_dir.name}.failed_{os.getpid()}")
            if failed_dir.exists():
                shutil.rmtree(failed_dir)
            os.rename(target_dir, failed_dir)
        if backup_dir is not None and backup_dir.exists():
            os.rename(backup_dir, target_dir)
        raise

    return {
        "promoted": True,
        "target_dir": str(target_dir),
        "backup_dir": str(backup_dir) if backup_dir else None,
        "verification": post,
    }


def _has_existing_bins(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(directory.rglob("*.bin"))


def build_shards_streaming(
    label: str,
    *,
    dedup_dir: Path,
    out_dir: Optional[Path] = None,
    staging_dir: Optional[Path] = None,
    promote: bool = False,
    min_train_tokens: int = 0,
    tokenizer_path: Optional[Path] = None,
    shard_size_tokens: int = 4_000_000,
    max_docs_per_call: int = 0,
    reset: bool = False,
    allow_direct_overwrite: bool = False,
) -> Dict[str, Any]:
    if label not in TOKENIZER_SPECS:
        raise ValueError(f"Unknown shard label: {label}")
    _, _, _, default_out_rel = TOKENIZER_SPECS[label]
    target_dir = out_dir if out_dir is not None else (REPO_ROOT / default_out_rel)
    work_dir = staging_dir if staging_dir is not None else target_dir

    if promote and staging_dir is None:
        raise ValueError("--promote requires --staging-dir")

    tok, vocab_size, vocab_sha, eos_id, tok_fmt_ver = _load_tokenizer(label, tokenizer_path=tokenizer_path)

    # Protect live non-empty shard directories from accidental direct wipe
    if staging_dir is None and reset and _has_existing_bins(target_dir) and not allow_direct_overwrite:
        raise RuntimeError(
            f"DIRECT_OVERWRITE_BLOCKED: {target_dir} already contains .bin shards. "
            f"Use --staging-dir <dir> --promote for safe verified replacement (or --allow-direct-overwrite)."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / ".stream_build_state.json"
    input_sig = _compute_input_sig(dedup_dir, vocab_sha, shard_size_tokens)

    if reset or not state_path.is_file():
        if staging_dir is None and _has_existing_bins(target_dir) and not allow_direct_overwrite:
            raise RuntimeError(
                f"DIRECT_OVERWRITE_BLOCKED: {target_dir} contains .bin shards without .stream_build_state.json. "
                f"Use --staging-dir <dir> --promote for safe verified replacement."
            )
        state: Dict[str, Any] = {
            "label": label,
            "vocab_sha256": vocab_sha,
            "input_sig": input_sig,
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
            sp_dir = work_dir / sp
            sp_dir.mkdir(parents=True, exist_ok=True)
            for old in list(sp_dir.glob("*.bin")) + list(sp_dir.glob("*.sha256")) + list(sp_dir.glob("*.tmp")):
                old.unlink()
        _atomic_write_json(state_path, state)
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        saved_sig = state.get("input_sig") or state.get("train_sig")
        if saved_sig != input_sig or state.get("vocab_sha256") != vocab_sha:
            raise RuntimeError(
                f"RESUME_STATE_MISMATCH for {label}: input changed. Pass --reset (with --staging-dir --promote) to rebuild cleanly."
            )
        if state.get("completed"):
            if promote and staging_dir is not None:
                promo = promote_staging_dir(
                    staging_dir,
                    target_dir,
                    expected_vocab_size=vocab_size,
                    expected_vocab_sha256=vocab_sha,
                    eos_id=eos_id,
                    min_train_tokens=min_train_tokens,
                )
                print(f"[SHARD PROMOTED] {label} -> {target_dir}", flush=True)
                return promo
            print(f"[SHARD] {label} already completed at {work_dir} (train={state['split_manifests']['train']['total_tokens']:,}).", flush=True)
            return json.loads((work_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        # Clean interrupted .tmp artifacts without touching committed .bin shards
        for sp in ("train", "val", "test"):
            sp_dir = work_dir / sp
            if sp_dir.is_dir():
                for tmp_f in sp_dir.glob("*.tmp"):
                    tmp_f.unlink()

    splits = ("train", "val", "test")
    max_buf_bytes = int(shard_size_tokens) * 2
    docs_this_call = 0
    t0 = time.time()
    spec_tok_counts: Counter[str] = Counter({k: int(v) for k, v in state.get("spec_tok_counts", {}).items()})
    spec_doc_counts: Counter[str] = Counter({k: int(v) for k, v in state.get("spec_doc_counts", {}).items()})

    while state["split_idx"] < len(splits):
        split = splits[state["split_idx"]]
        split_jsonl = dedup_dir / f"{split}_docs.jsonl"
        split_dir = work_dir / split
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
                cleaned_ids: List[int] = []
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
    _atomic_write_json(work_dir / "dataset_manifest.json", ds_manifest)
    state["completed"] = True
    _atomic_write_json(state_path, state)
    print(
        f"[SHARD ALL DONE] {label} | train={state['split_manifests']['train']['total_tokens']:,} | "
        f"val={state['split_manifests']['val']['total_tokens']:,} | test={state['split_manifests']['test']['total_tokens']:,}",
        flush=True,
    )

    if promote and staging_dir is not None:
        promo = promote_staging_dir(
            staging_dir,
            target_dir,
            expected_vocab_size=vocab_size,
            expected_vocab_sha256=vocab_sha,
            eos_id=eos_id,
            min_train_tokens=min_train_tokens,
        )
        print(
            f"[SHARD PROMOTED] {label} -> {target_dir} | backup={promo['backup_dir']}",
            flush=True,
        )
        return promo

    return ds_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable low-memory streaming uint16 binary shard builder with staging & atomic promotion.")
    parser.add_argument("--shard-set", choices=("v3_15k", "v2_30k", "v3_4k", "v2_16k"), required=True)
    parser.add_argument("--dedup-dir", type=Path, default=REPO_ROOT / "data/phase8_2/dedup")
    parser.add_argument("--out-dir", type=Path, default=None, help="Target live shard directory (e.g. persistent Drive path)")
    parser.add_argument("--staging-dir", type=Path, default=None, help="Optional staging directory built before verification/promotion")
    parser.add_argument("--promote", action="store_true", help="Verify staging directory and atomically promote into --out-dir")
    parser.add_argument("--verify-existing", action="store_true", help="Read-only independent verification of --out-dir")
    parser.add_argument("--min-train-tokens", type=int, default=0, help="Require at least this many train tokens before promotion/verification passes")
    parser.add_argument("--tokenizer-path", type=Path, default=None, help="Optional override tokenizer JSON path")
    parser.add_argument("--shard-size-tokens", type=int, default=4_000_000)
    parser.add_argument("--max-docs", type=int, default=0)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--allow-direct-overwrite", action="store_true", help="Explicitly permit --reset directly inside a non-empty live directory")
    args = parser.parse_args()

    if args.verify_existing:
        _, _, _, default_out_rel = TOKENIZER_SPECS[args.shard_set]
        check_dir = args.out_dir if args.out_dir is not None else (REPO_ROOT / default_out_rel)
        _, vocab_size, vocab_sha, eos_id, _ = _load_tokenizer(args.shard_set, tokenizer_path=args.tokenizer_path)
        res = verify_shard_dir(
            check_dir,
            expected_vocab_size=vocab_size,
            expected_vocab_sha256=vocab_sha,
            eos_id=eos_id,
            min_train_tokens=args.min_train_tokens,
        )
        print(json.dumps(res, indent=2))
        if not res["ok"]:
            sys.exit(1)
        return

    build_shards_streaming(
        args.shard_set,
        dedup_dir=args.dedup_dir,
        out_dir=args.out_dir,
        staging_dir=args.staging_dir,
        promote=args.promote,
        min_train_tokens=args.min_train_tokens,
        tokenizer_path=args.tokenizer_path,
        shard_size_tokens=args.shard_size_tokens,
        max_docs_per_call=args.max_docs,
        reset=args.reset,
        allow_direct_overwrite=args.allow_direct_overwrite,
    )


if __name__ == "__main__":
    main()
