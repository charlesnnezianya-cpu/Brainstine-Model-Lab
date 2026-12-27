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

from brainstine.phase8_2_multimodal import (  # noqa: E402
    decode_audio_pcm,
    decode_image_tensor,
    decode_video_frames,
    scan_real_media_on_disk,
)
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


def _read_jsonl_docs(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "path": str(path), "docs": 0, "chars": 0, "licenses": {}, "domains": {}, "ids": set(), "text_hashes": set()}
    licenses: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    ids: Set[str] = set()
    text_hashes: Set[str] = set()
    docs = 0
    chars = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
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
    }


def _audit_shards_dir(shards_dir: Path, *, vocab_size: Optional[int] = None) -> Dict[str, Any]:
    if not shards_dir.is_dir():
        return {"exists": False, "path": str(shards_dir.relative_to(REPO_ROOT)) if shards_dir.is_relative_to(REPO_ROOT) else str(shards_dir), "splits": {}}
    import numpy as np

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
        if manifest_path.is_file():
            try:
                m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_tokens = int(m_obj.get("total_tokens", 0))
                manifest_tok_sha = m_obj.get("tokenizer_vocab_sha256")
                for s_entry in m_obj.get("splits", {}).get(split_name, {}).get("shards", m_obj.get("shards", [])):
                    manifest_hashes[Path(s_entry["path"]).name] = str(s_entry.get("sha256") or "")
            except Exception:
                pass
        total_tokens = 0
        total_bytes = 0
        out_of_range = 0
        max_token_id = -1
        hash_mismatches = 0
        files_info = []
        for bp in bins:
            bsize = int(bp.stat().st_size)
            with bp.open("rb") as f:
                head = f.read(16)
            if head[:4] == b"BSTK" and len(head) >= 16:
                header_tokens = int(struct.unpack("<Q", head[8:16])[0])
            else:
                header_tokens = bsize // 2
                if vocab_size is not None and bsize >= 2:
                    arr = np.memmap(bp, dtype=np.uint16, mode="r")
                    if arr.size > 0:
                        local_max = int(arr.max())
                        max_token_id = max(max_token_id, local_max)
                        if local_max >= vocab_size:
                            out_of_range += int((arr >= vocab_size).sum())
            f_sha = _sha256_file(bp)
            exp_sha = manifest_hashes.get(bp.name)
            if exp_sha and exp_sha != f_sha:
                hash_mismatches += 1
            total_tokens += header_tokens
            total_bytes += bsize
            files_info.append({
                "file": str(bp.relative_to(REPO_ROOT)),
                "bytes": bsize,
                "tokens": header_tokens,
                "sha256": f_sha,
            })
        splits[split_name] = {
            "num_shards": len(bins),
            "total_tokens": total_tokens,
            "total_bytes": total_bytes,
            "manifest_present": manifest_path.is_file(),
            "manifest_tokens_match": (manifest_tokens == total_tokens) if manifest_tokens is not None else None,
            "manifest_tokenizer_vocab_sha256": manifest_tok_sha,
            "hash_mismatches": hash_mismatches,
            "max_token_id": max_token_id if max_token_id >= 0 else None,
            "out_of_range_token_ids": out_of_range,
            "shards": files_info,
        }
    return {
        "exists": True,
        "path": str(shards_dir.relative_to(REPO_ROOT)),
        "splits": splits,
    }


def _audit_tokenizer(name: str, kind: str, tok_path: Path, shards_dir: Path, immediate_target: int) -> Dict[str, Any]:
    if not tok_path.is_file():
        shards = _audit_shards_dir(shards_dir)
        return {
            "tokenizer_id": name,
            "exists": False,
            "path": str(tok_path.relative_to(REPO_ROOT)) if tok_path.is_relative_to(REPO_ROOT) else str(tok_path),
            "shards": shards,
            "immediate_train_target": immediate_target,
            "actual_train_tokens": shards.get("splits", {}).get("train", {}).get("total_tokens", 0),
            "shortfall_vs_immediate_target": immediate_target,
        }
    if kind == "v4":
        tok = BrainstineTokenizerV4.load(tok_path)
    else:
        tok = BrainstineTokenizer.load(tok_path)
    shards = _audit_shards_dir(shards_dir, vocab_size=int(tok.vocab_size))

    sample = "Photosynthesis converts light energy into chemical energy! 2 + 2 = 4. αβγ"
    enc = tok.encode(sample, add_bos=True, add_eos=True)
    dec = tok.decode(enc, skip_special_tokens=True)
    roundtrip_ok = dec == sample

    train_tokens = int(shards.get("splits", {}).get("train", {}).get("total_tokens", 0))
    val_tokens = int(shards.get("splits", {}).get("val", {}).get("total_tokens", 0))
    test_tokens = int(shards.get("splits", {}).get("test", {}).get("total_tokens", 0))

    return {
        "tokenizer_id": name,
        "exists": True,
        "path": str(tok_path.relative_to(REPO_ROOT)),
        "file_sha256": _sha256_file(tok_path),
        "vocab_size": int(tok.vocab_size),
        "vocab_sha256": tok.vocab_sha256,
        "special_tokens": tok.special_tokens,
        "roundtrip_ok": roundtrip_ok,
        "shards": shards,
        "actual_train_tokens": train_tokens,
        "actual_val_tokens": val_tokens,
        "actual_test_tokens": test_tokens,
        "immediate_train_target": immediate_target,
        "shortfall_vs_immediate_target": max(0, immediate_target - train_tokens),
        "shortfall_vs_1b_target": max(0, 1_000_000_000 - train_tokens),
        "shortfall_vs_50b_target": max(0, 50_000_000_000 - train_tokens),
        "all_shard_token_ids_in_range": all(
            s.get("out_of_range_token_ids", 0) == 0 for s in shards.get("splits", {}).values()
        ),
        "all_shard_manifests_match": all(
            (s.get("manifest_tokens_match") is not False) and s.get("hash_mismatches", 0) == 0
            for s in shards.get("splits", {}).values()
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


def run_dataset_integrity_audit(*, write_mm_manifest: bool = False) -> Dict[str, Any]:
    train_info = _read_jsonl_docs(REPO_ROOT / "data/phase8_2/dedup/train_docs.jsonl")
    val_info = _read_jsonl_docs(REPO_ROOT / "data/phase8_2/dedup/val_docs.jsonl")
    test_info = _read_jsonl_docs(REPO_ROOT / "data/phase8_2/dedup/test_docs.jsonl")

    tv_id_overlap = len(train_info["ids"] & val_info["ids"])
    tt_id_overlap = len(train_info["ids"] & test_info["ids"])
    vt_id_overlap = len(val_info["ids"] & test_info["ids"])

    tv_hash_overlap = len(train_info["text_hashes"] & val_info["text_hashes"])
    tt_hash_overlap = len(train_info["text_hashes"] & test_info["text_hashes"])
    vt_hash_overlap = len(val_info["text_hashes"] & test_info["text_hashes"])

    def _strip_sets(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("ids", "text_hashes")}

    tokenizers = {
        "v3_4k": _audit_tokenizer(
            "v3_4k", "v3",
            REPO_ROOT / "data/corpus_phase10/tokenizer_v3.json",
            REPO_ROOT / "data/phase8_2/shards_v3_4k",
            80_000_000,
        ),
        "v2_16k": _audit_tokenizer(
            "v2_16k", "v4",
            REPO_ROOT / "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json",
            REPO_ROOT / "data/phase8_2/shards_v2_16k",
            80_000_000,
        ),
        "v3_15k": _audit_tokenizer(
            "v3_15k", "v3",
            REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json",
            REPO_ROOT / "data/phase8_3/shards_v3_15k",
            60_000_000,
        ),
        "v2_30k": _audit_tokenizer(
            "v2_30k", "v4",
            REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v2_30k.json",
            REPO_ROOT / "data/phase8_3/shards_v2_30k",
            40_000_000,
        ),
    }

    kb_db = REPO_ROOT / "data/brainstine_knowledge.db"
    kb_stats = {"exists": kb_db.is_file(), "bytes": int(kb_db.stat().st_size) if kb_db.is_file() else 0}
    if kb_db.is_file():
        import sqlite3
        conn = sqlite3.connect(kb_db)
        try:
            kb_stats["documents"] = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            kb_stats["chunks"] = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            kb_stats["chunks_fts"] = int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
            kb_stats["fts_in_sync"] = kb_stats["chunks"] == kb_stats["chunks_fts"]
            kb_stats["counted_as_neural_training_tokens"] = False
        finally:
            conn.close()

    return {
        "schema_version": "brainstine_dataset_integrity_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_recovery": audit_historical_and_local_checkpoints(),
        "text_corpus_splits": {
            "train": _strip_sets(train_info),
            "val": _strip_sets(val_info),
            "test": _strip_sets(test_info),
            "total_unique_docs": train_info["docs"] + val_info["docs"] + test_info["docs"],
            "total_unique_chars": train_info["chars"] + val_info["chars"] + test_info["chars"],
            "leakage_checks": {
                "train_val_id_overlap": tv_id_overlap,
                "train_test_id_overlap": tt_id_overlap,
                "val_test_id_overlap": vt_id_overlap,
                "train_val_exact_text_hash_overlap": tv_hash_overlap,
                "train_test_exact_text_hash_overlap": tt_hash_overlap,
                "val_test_exact_text_hash_overlap": vt_hash_overlap,
                "leakage_free": (tv_id_overlap + tt_id_overlap + vt_id_overlap + tv_hash_overlap + tt_hash_overlap + vt_hash_overlap) == 0,
            },
        },
        "tokenizers_and_shards": tokenizers,
        "knowledge_base": kb_stats,
        "multimodal": audit_multimodal_corpus(write_manifest=write_mm_manifest),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Brainstine Dataset, Tokenizer & Checkpoint Integrity Audit")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    parser.add_argument("--write-mm-manifest", action="store_true", help="Refresh multimodal_dataset_manifest.json from actual disk media")
    args = parser.parse_args()

    res = run_dataset_integrity_audit(write_mm_manifest=args.write_mm_manifest)
    if args.out:
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = REPO_ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
