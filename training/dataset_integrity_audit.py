#!/usr/bin/env python3
"""Brainstine Dataset, Tokenizer, Checkpoint Recovery & Multimodal Integrity Audit.

Strictly preserves existing files and never invents metrics, checkpoints, or token counts.
Separates:
1. Original Phase 1/5/7 recovery audit vs Phase 8.2/8.3 local checkpoints
2. Unique deduplicated corpus documents & SHA-256 verification
3. Tokenizer vocabulary & shard token counts (V3-4K, V2-16K, V3-15K, V2-30K)
4. Train / val / test leakage isolation checks
5. Real multimodal files on disk vs targets (50/50/50 immediate, 10k/1k/100 long-term)
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.tokenizer import BrainstineTokenizer  # noqa: E402
from brainstine.tokenizer_v4 import BrainstineTokenizerV4  # noqa: E402


HISTORICAL_RECOVERY_CANDIDATES = (
    "/content/drive/MyDrive/BrainstineLM/Phase1",
    "checkpoints/phase1_lm",
    "checkpoints/phase5_lm",
    "checkpoints/phase7_lm",
    "checkpoints/phase7_lm/step_2650.pt",
    "checkpoints/phase7_lm/best_val.pt",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


EXPECTED_TOKENIZER_VOCAB_SHA256: Dict[str, str] = {
    "v3_15k": "ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553",
    "v2_30k": "ba8c9425647e3e464ea0be1e23741444cb28963749793bc327e1b1842209ccf5",
}


def _read_jsonl_docs(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {
            "exists": False, "path": str(path), "docs": 0, "chars": 0,
            "licenses": {}, "domains": {}, "ids": set(), "text_hashes": set(), "simhashes": [],
        }
    licenses: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    ids: Set[str] = set()
    text_hashes: Set[str] = set()
    simhashes: List[int] = []
    docs = 0
    chars = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            docs += 1
            txt = str(obj.get("text") or "")
            chars += len(txt)
            did = str(obj.get("doc_id") or obj.get("id") or f"row_{docs}")
            ids.add(did)
            norm = " ".join(txt.lower().split())
            if norm:
                text_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            sh_raw = obj.get("simhash64")
            if isinstance(sh_raw, int) and sh_raw != 0:
                simhashes.append(sh_raw)
            elif isinstance(sh_raw, str) and sh_raw:
                try:
                    sh_val = int(sh_raw, 16)
                    if sh_val != 0:
                        simhashes.append(sh_val)
                except ValueError:
                    pass
            licenses[str(obj.get("license") or "unknown")] += 1
            dom_val = obj.get("domains")
            if isinstance(dom_val, (list, tuple)) and dom_val:
                for d_item in dom_val:
                    domains[str(d_item or "general")] += 1
            else:
                domains[str(obj.get("domain") or obj.get("subject") or "general")] += 1
    return {
        "exists": True,
        "path": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        "sha256": _sha256_file(path),
        "bytes": int(path.stat().st_size),
        "docs": docs,
        "chars": chars,
        "licenses": dict(licenses),
        "domains": dict(domains),
        "ids": ids,
        "text_hashes": text_hashes,
        "simhashes": simhashes,
    }


def _count_simhash_near_overlap(src: List[int], ref: List[int], max_hamming: int = 3) -> int:
    if not src or not ref:
        return 0
    buckets: Dict[int, List[int]] = {}
    for h in ref:
        for band in range(4):
            key = (band << 16) | ((h >> (band * 16)) & 0xFFFF)
            b = buckets.setdefault(key, [])
            if len(b) < 128:
                b.append(h)
    hits = 0
    for h in src:
        matched = False
        for band in range(4):
            key = (band << 16) | ((h >> (band * 16)) & 0xFFFF)
            for cand in buckets.get(key, ()):
                if (h ^ cand).bit_count() <= max_hamming:
                    matched = True
                    break
            if matched:
                break
        if matched:
            hits += 1
    return hits


def _check_u16_bounds(
    bp: Path,
    vocab_size: int,
    eos_token_id: int = 3,
    *,
    prev_last_was_eos: bool = False,
) -> Tuple[int, int, int, int, bool]:
    """Return (max_token_id, out_of_range_count, eos_count, double_eos_count, end_was_eos) in one pass."""
    try:
        import numpy as np  # type: ignore
        arr = np.memmap(bp, dtype=np.uint16, mode="r")
        if arr.size == 0:
            return -1, 0, 0, 0, prev_last_was_eos
        eos_mask = (arr == eos_token_id)
        eos_count = int(eos_mask.sum())
        double_eos = int((eos_mask[:-1] & eos_mask[1:]).sum()) if arr.size >= 2 else 0
        if prev_last_was_eos and bool(eos_mask[0]):
            double_eos += 1
        return int(arr.max()), int((arr >= vocab_size).sum()), eos_count, double_eos, bool(eos_mask[-1])
    except ImportError:
        from array import array
        max_id = -1
        oor = 0
        eos_count = 0
        double_eos = 0
        prev_was_eos = prev_last_was_eos
        with bp.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                even = len(chunk) - (len(chunk) % 2)
                if even <= 0:
                    continue
                vals = array("H")
                vals.frombytes(chunk[:even])
                if sys.byteorder != "little":
                    vals.byteswap()
                cmax = max(vals)
                if cmax > max_id:
                    max_id = cmax
                if cmax >= vocab_size:
                    oor += sum(1 for v in vals if v >= vocab_size)
                c_eos = vals.count(eos_token_id)
                if c_eos:
                    eos_count += c_eos
                    for v in vals:
                        cur = (v == eos_token_id)
                        if cur and prev_was_eos:
                            double_eos += 1
                        prev_was_eos = cur
                else:
                    prev_was_eos = False
        return max_id, oor, eos_count, double_eos, prev_was_eos


def _audit_shards_dir(
    shards_dir: Path,
    *,
    vocab_size: Optional[int] = None,
    expected_vocab_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    if not shards_dir.is_dir():
        return {
            "exists": False,
            "path": str(shards_dir.relative_to(REPO_ROOT)) if shards_dir.is_relative_to(REPO_ROOT) else str(shards_dir),
            "splits": {},
        }

    splits: Dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        split_dir = shards_dir / split_name
        bins = sorted(split_dir.glob("*.bin")) if split_dir.is_dir() else []
        if not bins:
            flat = shards_dir / f"{split_name}.bin"
            if flat.is_file():
                bins = [flat]
        manifest_path = split_dir / "manifest.json"
        manifest_tokens = None
        manifest_tok_sha = None
        manifest_hashes: Dict[str, str] = {}
        manifest_expected_files: List[str] = []
        manifest_docs = None
        manifest_eos = None
        if manifest_path.is_file():
            try:
                m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_tokens = int(m_obj.get("total_tokens", 0))
                manifest_docs = int(m_obj.get("num_documents", 0)) if "num_documents" in m_obj else None
                manifest_eos = int(m_obj.get("eos_boundary_tokens", 0)) if "eos_boundary_tokens" in m_obj else None
                manifest_tok_sha = m_obj.get("tokenizer_vocab_sha256")
                for s_entry in m_obj.get("splits", {}).get(split_name, {}).get("shards", m_obj.get("shards", [])):
                    fname = Path(str(s_entry.get("filename") or s_entry.get("path") or "")).name
                    if fname:
                        manifest_expected_files.append(fname)
                        manifest_hashes[fname] = str(s_entry.get("sha256") or "")
            except Exception:
                pass
        present_names = {bp.name for bp in bins}
        missing_shards = sum(1 for fn in manifest_expected_files if fn not in present_names)
        orphaned_sidecars = (
            [sc.name for sc in sorted(split_dir.glob("*.bin.sha256")) if sc.name[:-len(".sha256")] not in present_names]
            if split_dir.is_dir()
            else []
        )

        total_tokens = 0
        total_bytes = 0
        out_of_range = 0
        eos_tokens_counted = 0
        double_eos_count = 0
        prev_last_was_eos = False
        max_token_id = -1
        hash_mismatches = 0
        sidecar_mismatches = 0
        missing_sidecars = 0
        odd_byte_files = 0
        files_info = []
        for bp in bins:
            bsize = int(bp.stat().st_size)
            with bp.open("rb") as f:
                head = f.read(16)
            if head[:4] == b"BSTK" and len(head) >= 16:
                header_tokens = int(struct.unpack("<Q", head[8:16])[0])
            else:
                if (bsize % 2) != 0:
                    odd_byte_files += 1
                header_tokens = bsize // 2
                if vocab_size is not None and bsize >= 2:
                    local_max, local_oor, local_eos, local_double_eos, prev_last_was_eos = _check_u16_bounds(
                        bp, vocab_size, prev_last_was_eos=prev_last_was_eos
                    )
                    if local_max > max_token_id:
                        max_token_id = local_max
                    out_of_range += local_oor
                    eos_tokens_counted += local_eos
                    double_eos_count += local_double_eos
            f_sha = _sha256_file(bp)
            exp_sha = manifest_hashes.get(bp.name)
            if exp_sha and exp_sha != f_sha:
                hash_mismatches += 1
            sidecar_p = bp.with_name(bp.name + ".sha256")
            if sidecar_p.is_file():
                sc_token = sidecar_p.read_text(encoding="utf-8", errors="replace").strip().split()
                if not sc_token or sc_token[0] != f_sha:
                    sidecar_mismatches += 1
            else:
                missing_sidecars += 1
            total_tokens += header_tokens
            total_bytes += bsize
            files_info.append({
                "file": str(bp.relative_to(REPO_ROOT)) if bp.is_relative_to(REPO_ROOT) else str(bp),
                "bytes": bsize,
                "tokens": header_tokens,
                "sha256": f_sha,
            })

        tok_hash_match = (
            (manifest_tok_sha == expected_vocab_sha256)
            if (manifest_tok_sha and expected_vocab_sha256)
            else None
        )
        eos_matches_docs = (
            (eos_tokens_counted == manifest_docs and (manifest_eos is None or manifest_eos == manifest_docs) and double_eos_count == 0)
            if (manifest_docs is not None and len(bins) > 0 and max_token_id >= 0)
            else None
        )
        splits[split_name] = {
            "num_shards": len(bins),
            "missing_shards": missing_shards,
            "orphaned_sidecars": len(orphaned_sidecars),
            "orphaned_sidecar_names": orphaned_sidecars,
            "total_tokens": total_tokens,
            "total_bytes": total_bytes,
            "odd_byte_files": odd_byte_files,
            "eos_tokens_counted": eos_tokens_counted,
            "double_eos_count": double_eos_count,
            "manifest_docs": manifest_docs,
            "manifest_eos_boundary_tokens": manifest_eos,
            "eos_matches_one_per_doc": eos_matches_docs,
            "manifest_present": manifest_path.is_file(),
            "manifest_tokens_match": (manifest_tokens == total_tokens and missing_shards == 0 and len(bins) > 0 and odd_byte_files == 0) if manifest_tokens is not None else (len(bins) > 0 and odd_byte_files == 0),
            "manifest_tokenizer_vocab_sha256": manifest_tok_sha,
            "manifest_tokenizer_hash_match": tok_hash_match,
            "hash_mismatches": hash_mismatches,
            "sidecar_mismatches": sidecar_mismatches,
            "missing_sidecars": missing_sidecars,
            "max_token_id": max_token_id if max_token_id >= 0 else None,
            "out_of_range_token_ids": out_of_range,
            "shards": files_info,
        }
    return {
        "exists": True,
        "path": str(shards_dir.relative_to(REPO_ROOT)) if shards_dir.is_relative_to(REPO_ROOT) else str(shards_dir),
        "splits": splits,
    }


def _audit_tokenizer(name: str, kind: str, tok_path: Path, shards_dir: Path, immediate_target: int) -> Dict[str, Any]:
    expected_vocab_sha = EXPECTED_TOKENIZER_VOCAB_SHA256.get(name)
    if not tok_path.is_file():
        shards = _audit_shards_dir(shards_dir, expected_vocab_sha256=expected_vocab_sha)
        return {
            "tokenizer_id": name,
            "exists": False,
            "path": str(tok_path.relative_to(REPO_ROOT)) if tok_path.is_relative_to(REPO_ROOT) else str(tok_path),
            "expected_vocab_sha256": expected_vocab_sha,
            "expected_vocab_sha256_match": False,
            "shards": shards,
            "immediate_train_target": immediate_target,
            "actual_train_tokens": shards.get("splits", {}).get("train", {}).get("total_tokens", 0),
            "target_met": False,
            "shortfall_vs_immediate_target": immediate_target,
            "all_shard_token_ids_in_range": False,
            "all_shard_manifests_match": False,
        }
    payload = json.loads(tok_path.read_text(encoding="utf-8"))
    if kind == "v4" or payload.get("format_version") == 4 or payload.get("tokenizer_class") == "BrainstineTokenizerV4":
        tok = BrainstineTokenizerV4.load(tok_path)
    else:
        tok = BrainstineTokenizer.load(tok_path)
    shards = _audit_shards_dir(shards_dir, vocab_size=int(tok.vocab_size), expected_vocab_sha256=tok.vocab_sha256)

    sample = "Photosynthesis converts light energy into chemical energy! 2 + 2 = 4. αβγ"
    enc = tok.encode(sample, add_bos=True, add_eos=True)
    dec = tok.decode(enc, skip_special_tokens=True)
    roundtrip_ok = dec == sample

    split_map = shards.get("splits", {})
    train_tokens = int(split_map.get("train", {}).get("total_tokens", 0))
    val_tokens = int(split_map.get("val", {}).get("total_tokens", 0))
    test_tokens = int(split_map.get("test", {}).get("total_tokens", 0))
    has_real_shards = bool(split_map) and all(
        s.get("num_shards", 0) > 0 and s.get("missing_shards", 0) == 0
        for s in split_map.values()
    )
    vocab_sha_ok = (tok.vocab_sha256 == expected_vocab_sha) if expected_vocab_sha else True

    return {
        "tokenizer_id": name,
        "exists": True,
        "path": str(tok_path.relative_to(REPO_ROOT)) if tok_path.is_relative_to(REPO_ROOT) else str(tok_path),
        "file_sha256": _sha256_file(tok_path),
        "vocab_size": int(tok.vocab_size),
        "vocab_sha256": tok.vocab_sha256,
        "expected_vocab_sha256": expected_vocab_sha,
        "expected_vocab_sha256_match": vocab_sha_ok,
        "special_tokens": tok.special_tokens,
        "roundtrip_ok": roundtrip_ok,
        "shards": shards,
        "actual_train_tokens": train_tokens,
        "actual_val_tokens": val_tokens,
        "actual_test_tokens": test_tokens,
        "immediate_train_target": immediate_target,
        "target_met": bool(has_real_shards and train_tokens >= immediate_target),
        "shortfall_vs_immediate_target": max(0, immediate_target - train_tokens),
        "shortfall_vs_1b_target": max(0, 1_000_000_000 - train_tokens),
        "shortfall_vs_50b_target": max(0, 50_000_000_000 - train_tokens),
        "all_shard_token_ids_in_range": bool(
            has_real_shards and all(s.get("out_of_range_token_ids", 0) == 0 for s in split_map.values())
        ),
        "all_shard_manifests_match": bool(
            has_real_shards
            and all(
                s.get("manifest_tokens_match") is True
                and s.get("hash_mismatches", 0) == 0
                and s.get("sidecar_mismatches", 0) == 0
                and s.get("missing_sidecars", 0) == 0
                and s.get("odd_byte_files", 0) == 0
                and (s.get("manifest_tokenizer_hash_match") is not False)
                for s in split_map.values()
            )
        ),
    }


def audit_historical_and_local_checkpoints() -> Dict[str, Any]:
    recovery = {}
    for cand in HISTORICAL_RECOVERY_CANDIDATES:
        p = Path(cand)
        if not p.is_absolute():
            p = REPO_ROOT / cand
        recovery[cand] = {
            "exists": p.exists(),
            "status": "FOUND" if p.exists() else "MISSING",
        }

    ckpt_dir = REPO_ROOT / "checkpoints"
    found_pts: List[Dict[str, Any]] = []
    if ckpt_dir.is_dir():
        for pt in sorted(ckpt_dir.rglob("*.pt")):
            found_pts.append({
                "path": str(pt.relative_to(REPO_ROOT)),
                "bytes": int(pt.stat().st_size),
                "sha256": _sha256_file(pt),
            })

    return {
        "historical_recovery_candidates": recovery,
        "authentic_phase1_5_7_recovered": False,
        "actual_checkpoints_on_disk_count": len(found_pts),
        "actual_checkpoints_on_disk": found_pts,
    }


def _probe_media_metadata(mod_key: str, abs_path: str) -> Dict[str, Any]:
    p = Path(abs_path)
    meta: Dict[str, Any] = {}
    if mod_key == "images":
        try:
            from PIL import Image
            with Image.open(p) as im:
                w, h = im.size
                meta = {"width": int(w), "height": int(h), "format": str(im.format or p.suffix.lstrip(".")), "mode": str(im.mode)}
        except Exception:
            pass
    elif mod_key == "audio":
        if p.suffix.lower() == ".wav":
            try:
                import wave
                with wave.open(str(p), "rb") as wf:
                    sr = int(wf.getframerate())
                    nf = int(wf.getnframes())
                    ch = int(wf.getnchannels())
                    meta = {
                        "duration_seconds": round(nf / float(max(1, sr)), 3),
                        "sample_rate_hz": sr,
                        "channels": ch,
                    }
                    return meta
            except Exception:
                pass
        try:
            import subprocess
            raw = subprocess.check_output(
                ["/usr/bin/ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(p)],
                timeout=12,
            )
            pr = json.loads(raw.decode("utf-8", errors="replace"))
            astreams = [s for s in pr.get("streams", []) if s.get("codec_type") == "audio"]
            dur = float((pr.get("format") or {}).get("duration") or 0.0)
            if astreams:
                meta = {
                    "duration_seconds": round(dur, 3),
                    "sample_rate_hz": int(astreams[0].get("sample_rate") or 0),
                    "channels": int(astreams[0].get("channels") or 1),
                }
        except Exception:
            pass
    elif mod_key == "videos":
        try:
            import subprocess
            raw = subprocess.check_output(
                ["/usr/bin/ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(p)],
                timeout=12,
            )
            pr = json.loads(raw.decode("utf-8", errors="replace"))
            vstreams = [s for s in pr.get("streams", []) if s.get("codec_type") == "video"]
            astreams = [s for s in pr.get("streams", []) if s.get("codec_type") == "audio"]
            dur = float((pr.get("format") or {}).get("duration") or 0.0)
            if vstreams:
                r_fps = str(vstreams[0].get("r_frame_rate") or "0/1")
                try:
                    num, den = r_fps.split("/")
                    fps = round(float(num) / max(1.0, float(den)), 2)
                except Exception:
                    fps = 0.0
                meta = {
                    "width": int(vstreams[0].get("width") or 0),
                    "height": int(vstreams[0].get("height") or 0),
                    "fps": fps,
                    "duration_seconds": round(dur, 3),
                    "has_audio_track": len(astreams) > 0,
                }
        except Exception:
            pass
    return meta


def audit_multimodal_corpus(write_manifest: bool = False) -> Dict[str, Any]:
    try:
        from brainstine.phase8_2_multimodal import (
            decode_audio_pcm,
            decode_image_tensor,
            decode_video_frames,
            scan_real_media_on_disk,
        )
    except ImportError as exc:
        return {
            "status": "NOT_AUDITED_MISSING_DEPENDENCY",
            "reason": str(exc),
            "counted_as_text_tokens": False,
        }
    scan = scan_real_media_on_disk(REPO_ROOT)
    # Build split + decodability verification
    records_meta: Dict[str, Dict[str, Any]] = {}
    mm_root = REPO_ROOT / "data/multimodal_datasets_v1"
    for jf in sorted(mm_root.rglob("*.jsonl")):
        for line in jf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            fp = str(obj.get("local_path") or obj.get("file_path") or obj.get("clip_path") or obj.get("path") or "")
            sha = str(obj.get("content_sha256") or obj.get("sha256") or "")
            if sha:
                records_meta[sha] = obj
            if fp:
                p_obj = Path(fp)
                records_meta[p_obj.name] = obj
                if p_obj.parent.name.startswith("vid_"):
                    records_meta[f"{p_obj.parent.name}/{p_obj.name}"] = obj

    verified_entries: Dict[str, List[Dict[str, Any]]] = {"images": [], "audio": [], "videos": []}
    split_hashes: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    decode_failures = 0
    for mod_key, decoder_fn in (
        ("images", lambda p: decode_image_tensor(p, size=32)),
        ("audio", lambda p: decode_audio_pcm(p, max_samples=4000)),
        ("videos", lambda p: decode_video_frames(p, num_frames=2, size=24)),
    ):
        for item in scan[mod_key]:
            p_abs = Path(item["abs_path"])
            meta = (
                records_meta.get(item["sha256"])
                or records_meta.get(f"{p_abs.parent.name}/{p_abs.name}")
                or records_meta.get(p_abs.name, {})
            )
            split = str(meta.get("split") or "train")
            if split not in split_hashes:
                split = "train"
            split_hashes[split].add(item["sha256"])
            lic = str(meta.get("license") or item["license"])
            t = decoder_fn(item["abs_path"])
            dec_ok = t is not None
            if not dec_ok:
                decode_failures += 1
            stream_meta = _probe_media_metadata(mod_key, item["abs_path"])
            verified_entries[mod_key].append({
                "path": item["path"],
                "sha256": item["sha256"],
                "bytes": item["bytes"],
                "license": lic,
                "split": split,
                "decodable": dec_ok,
                "stream_metadata": stream_meta,
                "caption": str(meta.get("caption_or_transcript") or meta.get("caption") or meta.get("transcript_or_description") or item["caption_or_text"])[:160],
            })

    tv_mm_overlap = len(split_hashes["train"] & split_hashes["val"])
    tt_mm_overlap = len(split_hashes["train"] & split_hashes["test"])
    vt_mm_overlap = len(split_hashes["val"] & split_hashes["test"])

    targets_50 = {"images": 50, "audio": 50, "videos": 50}
    summary = {
        "images": len(verified_entries["images"]),
        "audio": len(verified_entries["audio"]),
        "videos": len(verified_entries["videos"]),
        "total_unique_media_samples": sum(len(v) for v in verified_entries.values()),
        "decode_failures": decode_failures,
        "split_isolation": {
            "train_unique_hashes": len(split_hashes["train"]),
            "val_unique_hashes": len(split_hashes["val"]),
            "test_unique_hashes": len(split_hashes["test"]),
            "cross_split_hash_overlap": tv_mm_overlap + tt_mm_overlap + vt_mm_overlap,
            "leakage_free": (tv_mm_overlap + tt_mm_overlap + vt_mm_overlap) == 0,
        },
        "targets_phase_consolidation": targets_50,
        "shortfalls_vs_50_50_50": {
            "images": max(0, 50 - len(verified_entries["images"])),
            "audio": max(0, 50 - len(verified_entries["audio"])),
            "videos": max(0, 50 - len(verified_entries["videos"])),
        },
        "counted_as_text_tokens": False,
        "entries": verified_entries,
    }

    if write_manifest:
        def _mod_block(items: List[Dict[str, Any]]) -> Dict[str, Any]:
            splits = Counter(i["split"] for i in items)
            lics = Counter(i["license"] for i in items)
            return {
                "unique_samples": len(items),
                "splits": {"train": splits.get("train", 0), "val": splits.get("val", 0), "test": splits.get("test", 0)},
                "licenses": dict(lics),
                "storage_bytes": sum(i["bytes"] for i in items),
                "decodable_count": sum(1 for i in items if i["decodable"]),
                "counted_as_text_tokens": False,
            }

        manifest = {
            "manifest_version": "brainstine_multimodal_data_v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "text_token_accounting_isolated": True,
            "total_unique_media_samples": summary["total_unique_media_samples"],
            "total_media_storage_bytes": sum(i["bytes"] for v in verified_entries.values() for i in v),
            "decode_failures": decode_failures,
            "split_isolation": summary["split_isolation"],
            "targets_50_50_50": targets_50,
            "shortfalls_vs_50_50_50": summary["shortfalls_vs_50_50_50"],
            "modalities": {
                "images": _mod_block(verified_entries["images"]),
                "image_text_pairs": _mod_block(verified_entries["images"]),
                "audio": _mod_block(verified_entries["audio"]),
                "speech_transcripts": _mod_block(verified_entries["audio"]),
                "video": _mod_block(verified_entries["videos"]),
                "video_captions": _mod_block(verified_entries["videos"]),
            },
        }
        (mm_root / "multimodal_dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    return summary


def run_dataset_integrity_audit(
    *,
    write_mm_manifest: bool = False,
    dedup_dir: Optional[Path] = None,
    shards_v3_15k: Optional[Path] = None,
    shards_v2_30k: Optional[Path] = None,
    shards_v3_4k: Optional[Path] = None,
    shards_v2_16k: Optional[Path] = None,
    kb_db: Optional[Path] = None,
) -> Dict[str, Any]:
    dedup_root = dedup_dir if dedup_dir is not None else (REPO_ROOT / "data/phase8_2/dedup")
    train_info = _read_jsonl_docs(dedup_root / "train_docs.jsonl")
    val_info = _read_jsonl_docs(dedup_root / "val_docs.jsonl")
    test_info = _read_jsonl_docs(dedup_root / "test_docs.jsonl")

    tv_id_overlap = len(train_info["ids"] & val_info["ids"])
    tt_id_overlap = len(train_info["ids"] & test_info["ids"])
    vt_id_overlap = len(val_info["ids"] & test_info["ids"])

    tv_hash_overlap = len(train_info["text_hashes"] & val_info["text_hashes"])
    tt_hash_overlap = len(train_info["text_hashes"] & test_info["text_hashes"])
    vt_hash_overlap = len(val_info["text_hashes"] & test_info["text_hashes"])

    tv_simhash_overlap = _count_simhash_near_overlap(train_info["simhashes"], val_info["simhashes"])
    tt_simhash_overlap = _count_simhash_near_overlap(train_info["simhashes"], test_info["simhashes"])
    vt_simhash_overlap = _count_simhash_near_overlap(val_info["simhashes"], test_info["simhashes"])

    all_splits_present = bool(train_info["docs"] > 0 and val_info["docs"] > 0 and test_info["docs"] > 0)
    leakage_free = bool(
        all_splits_present
        and (
            tv_id_overlap + tt_id_overlap + vt_id_overlap
            + tv_hash_overlap + tt_hash_overlap + vt_hash_overlap
            + tv_simhash_overlap + tt_simhash_overlap + vt_simhash_overlap
        ) == 0
    )

    def _strip_sets(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("ids", "text_hashes", "simhashes")}

    tokenizers = {
        "v3_4k": _audit_tokenizer(
            "v3_4k", "v3",
            REPO_ROOT / "data/corpus_phase10/tokenizer_v3.json",
            shards_v3_4k if shards_v3_4k is not None else (REPO_ROOT / "data/phase8_2/shards_v3_4k"),
            120_000_000,
        ),
        "v2_16k": _audit_tokenizer(
            "v2_16k", "v4",
            REPO_ROOT / "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json",
            shards_v2_16k if shards_v2_16k is not None else (REPO_ROOT / "data/phase8_2/shards_v2_16k"),
            100_000_000,
        ),
        "v3_15k": _audit_tokenizer(
            "v3_15k", "v3",
            REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json",
            shards_v3_15k if shards_v3_15k is not None else (REPO_ROOT / "data/phase8_3/shards_v3_15k"),
            120_000_000,
        ),
        "v2_30k": _audit_tokenizer(
            "v2_30k", "v4",
            REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v2_30k.json",
            shards_v2_30k if shards_v2_30k is not None else (REPO_ROOT / "data/phase8_3/shards_v2_30k"),
            100_000_000,
        ),
    }

    kb_path = kb_db if kb_db is not None else (REPO_ROOT / "data/brainstine_knowledge.db")
    kb_stats = {"exists": kb_path.is_file(), "bytes": int(kb_path.stat().st_size) if kb_path.is_file() else 0}
    if kb_path.is_file():
        import sqlite3
        conn = sqlite3.connect(kb_path)
        try:
            kb_stats["documents"] = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            kb_stats["chunks"] = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            kb_stats["chunks_fts"] = int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
            kb_stats["fts_in_sync"] = kb_stats["chunks"] == kb_stats["chunks_fts"]
            kb_stats["counted_as_neural_training_tokens"] = False
        finally:
            conn.close()

    t15 = tokenizers["v3_15k"]
    t30 = tokenizers["v2_30k"]
    both_tok_hashes_ok = bool(t15.get("expected_vocab_sha256_match") and t30.get("expected_vocab_sha256_match"))
    both_shards_ok = bool(
        t15.get("all_shard_manifests_match") and t15.get("all_shard_token_ids_in_range")
        and t30.get("all_shard_manifests_match") and t30.get("all_shard_token_ids_in_range")
    )
    double_eos_detected = any(
        int(s.get("double_eos_count", 0)) > 0
        for tok_d in (t15, t30)
        for s in tok_d.get("shards", {}).get("splits", {}).values()
    )
    v3_15k_met = bool(t15.get("target_met"))
    v2_30k_met = bool(t30.get("target_met"))
    corpus_recovery_gate = {
        "dedup_dir": str(dedup_root),
        "shards_v3_15k_dir": str(shards_v3_15k if shards_v3_15k is not None else (REPO_ROOT / "data/phase8_3/shards_v3_15k")),
        "shards_v2_30k_dir": str(shards_v2_30k if shards_v2_30k is not None else (REPO_ROOT / "data/phase8_3/shards_v2_30k")),
        "v3_15k_target_tokens": 120_000_000,
        "v3_15k_verified_train_tokens": int(t15.get("actual_train_tokens", 0)),
        "v3_15k_val_tokens": int(t15.get("actual_val_tokens", 0)),
        "v3_15k_test_tokens": int(t15.get("actual_test_tokens", 0)),
        "v3_15k_shortfall": int(t15.get("shortfall_vs_immediate_target", 120_000_000)),
        "v3_15k_target_met": v3_15k_met,
        "v2_30k_target_tokens": 100_000_000,
        "v2_30k_verified_train_tokens": int(t30.get("actual_train_tokens", 0)),
        "v2_30k_val_tokens": int(t30.get("actual_val_tokens", 0)),
        "v2_30k_test_tokens": int(t30.get("actual_test_tokens", 0)),
        "v2_30k_shortfall": int(t30.get("shortfall_vs_immediate_target", 100_000_000)),
        "v2_30k_target_met": v2_30k_met,
        "both_targets_met": bool(v3_15k_met and v2_30k_met),
        "all_splits_present": all_splits_present,
        "leakage_free": leakage_free,
        "both_tokenizer_hashes_verified": both_tok_hashes_ok,
        "both_shard_sets_verified": both_shards_ok,
        "double_eos_detected": double_eos_detected,
        "recovery_complete": bool(
            v3_15k_met and v2_30k_met and all_splits_present and leakage_free
            and both_tok_hashes_ok and both_shards_ok and (not double_eos_detected)
        ),
    }

    return {
        "schema_version": "brainstine_dataset_integrity_audit_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_recovery": audit_historical_and_local_checkpoints(),
        "corpus_recovery_gate": corpus_recovery_gate,
        "text_corpus_splits": {
            "train": _strip_sets(train_info),
            "val": _strip_sets(val_info),
            "test": _strip_sets(test_info),
            "all_splits_present": all_splits_present,
            "total_unique_docs": train_info["docs"] + val_info["docs"] + test_info["docs"],
            "total_unique_chars": train_info["chars"] + val_info["chars"] + test_info["chars"],
            "leakage_checks": {
                "all_splits_present": all_splits_present,
                "train_val_id_overlap": tv_id_overlap,
                "train_test_id_overlap": tt_id_overlap,
                "val_test_id_overlap": vt_id_overlap,
                "train_val_exact_text_hash_overlap": tv_hash_overlap,
                "train_test_exact_text_hash_overlap": tt_hash_overlap,
                "val_test_exact_text_hash_overlap": vt_hash_overlap,
                "train_val_simhash_near_overlap": tv_simhash_overlap,
                "train_test_simhash_near_overlap": tt_simhash_overlap,
                "val_test_simhash_near_overlap": vt_simhash_overlap,
                "leakage_free": leakage_free,
            },
        },
        "tokenizers_and_shards": tokenizers,
        "knowledge_base": kb_stats,
        "multimodal": audit_multimodal_corpus(write_manifest=write_mm_manifest),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LIGHTNING Dataset, Tokenizer & Checkpoint Integrity Audit")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    parser.add_argument("--write-mm-manifest", action="store_true", help="Refresh multimodal_dataset_manifest.json from actual disk media")
    parser.add_argument("--dedup-dir", type=Path, default=None, help="Override dedup split directory (e.g. Drive path)")
    parser.add_argument("--shards-v3-15k", type=Path, default=None, help="Override V3-15K shard directory")
    parser.add_argument("--shards-v2-30k", type=Path, default=None, help="Override V2-30K shard directory")
    parser.add_argument("--shards-v3-4k", type=Path, default=None, help="Override V3-4K shard directory")
    parser.add_argument("--shards-v2-16k", type=Path, default=None, help="Override V2-16K shard directory")
    parser.add_argument("--kb-db", type=Path, default=None, help="Override knowledge base SQLite path")
    args = parser.parse_args()

    res = run_dataset_integrity_audit(
        write_mm_manifest=args.write_mm_manifest,
        dedup_dir=args.dedup_dir,
        shards_v3_15k=args.shards_v3_15k,
        shards_v2_30k=args.shards_v2_30k,
        shards_v3_4k=args.shards_v3_4k,
        shards_v2_16k=args.shards_v2_16k,
        kb_db=args.kb_db,
    )
    if args.out:
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = REPO_ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
