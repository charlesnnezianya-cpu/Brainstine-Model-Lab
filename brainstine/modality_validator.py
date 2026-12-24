"""Brainstine Model Lab — Phase 2 Modality Dataset Validation Tools.

Extends ``brainstine.multimodal_data.MultimodalDatasetRegistry`` with pure-Python
integrity, header, SHA-256, license, duration/resolution, deduplication, and
cross-split leakage validation for image, audio, and video datasets.

Zero heavy external dependencies (uses stdlib ``wave``, ``struct``, ``hashlib``).
Strictly preserves ``counted_as_text_tokens == False`` for all non-text media.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple, Union
import wave

from .multimodal_data import (
    ALL_MULTIMODAL_DATASET_TYPES,
    ALLOWED_MEDIA_LICENSES,
    MultimodalDatasetRegistry,
    MultimodalSampleRecord,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".ppm"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi"}


@dataclass
class MediaInspectionResult:
    valid: bool
    format_detected: str
    size_bytes: int
    sha256: str
    resolution_wh: Optional[Tuple[int, int]] = None
    duration_seconds: Optional[float] = None
    sample_rate_hz: Optional[int] = None
    channels: Optional[int] = None
    error: Optional[str] = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_image_file(path: Union[str, Path]) -> MediaInspectionResult:
    """Pure-Python header and magic-byte validation for PNG, JPEG, WebP, and PPM images."""
    p = Path(path)
    if not p.is_file():
        return MediaInspectionResult(False, "missing", 0, "", error=f"File not found: {p}")
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    size = len(data)
    if size < 12:
        return MediaInspectionResult(False, "unknown", size, sha, error="File too small to be a valid image.")

    # PNG: 8-byte signature + IHDR width/height
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24 and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        if w > 0 and h > 0:
            return MediaInspectionResult(True, "png", size, sha, resolution_wh=(w, h))
        return MediaInspectionResult(False, "png", size, sha, error="Invalid PNG dimensions.")

    # JPEG: SOI marker 0xFFD8 + SOF0/SOF2 scan
    if data[:2] == b"\xff\xd8":
        idx = 2
        while idx + 9 < len(data):
            if data[idx] != 0xFF:
                idx += 1
                continue
            marker = data[idx + 1]
            idx += 2
            if marker in (0xD8, 0xD9):
                continue
            if idx + 2 > len(data):
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2) and idx + 7 <= len(data):
                h, w = struct.unpack(">HH", data[idx + 3 : idx + 7])
                if w > 0 and h > 0:
                    return MediaInspectionResult(True, "jpeg", size, sha, resolution_wh=(w, h))
            idx += seg_len
        return MediaInspectionResult(False, "jpeg", size, sha, error="JPEG SOF header not found.")

    # WebP: RIFF....WEBP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return MediaInspectionResult(True, "webp", size, sha)

    # PPM P6/P3 header
    if data[:2] in (b"P6", b"P3"):
        tokens: List[bytes] = []
        pos = 2
        while len(tokens) < 3 and pos < len(data):
            while pos < len(data) and data[pos : pos + 1] in (b" ", b"\t", b"\r", b"\n"):
                pos += 1
            if pos < len(data) and data[pos : pos + 1] == b"#":
                while pos < len(data) and data[pos : pos + 1] != b"\n":
                    pos += 1
                continue
            start = pos
            while pos < len(data) and data[pos : pos + 1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
                pos += 1
            if pos > start:
                tokens.append(data[start:pos])
        if len(tokens) >= 2:
            try:
                w, h = int(tokens[0]), int(tokens[1])
                if w > 0 and h > 0:
                    return MediaInspectionResult(True, "ppm", size, sha, resolution_wh=(w, h))
            except ValueError:
                pass
        return MediaInspectionResult(False, "ppm", size, sha, error="Malformed PPM header.")

    return MediaInspectionResult(False, "unknown", size, sha, error="Unrecognized image magic bytes.")


def inspect_audio_file(path: Union[str, Path]) -> MediaInspectionResult:
    """Pure-Python audio validation (full header check for WAV; magic bytes for FLAC/OGG/MP3)."""
    p = Path(path)
    if not p.is_file():
        return MediaInspectionResult(False, "missing", 0, "", error=f"File not found: {p}")
    sha = _sha256_file(p)
    size = p.stat().st_size
    if size < 12:
        return MediaInspectionResult(False, "unknown", size, sha, error="Audio file too small.")

    head = p.read_bytes()[:12]
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        try:
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                nf = wf.getnframes()
                if sr <= 0 or ch <= 0 or nf <= 0:
                    return MediaInspectionResult(False, "wav", size, sha, error="WAV has zero rate/channels/frames.")
                return MediaInspectionResult(
                    True,
                    "wav",
                    size,
                    sha,
                    duration_seconds=round(nf / float(sr), 4),
                    sample_rate_hz=int(sr),
                    channels=int(ch),
                )
        except Exception as exc:
            return MediaInspectionResult(False, "wav", size, sha, error=f"Corrupt WAV header: {exc}")
    if head[:4] == b"fLaC":
        return MediaInspectionResult(True, "flac", size, sha)
    if head[:4] == b"OggS":
        return MediaInspectionResult(True, "ogg", size, sha)
    if head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return MediaInspectionResult(True, "mp3", size, sha)
    return MediaInspectionResult(False, "unknown", size, sha, error="Unrecognized audio magic bytes.")


def inspect_video_file(path: Union[str, Path]) -> MediaInspectionResult:
    """Pure-Python video container magic-byte validation (MP4/MOV, WebM/MKV, AVI)."""
    p = Path(path)
    if not p.is_file():
        return MediaInspectionResult(False, "missing", 0, "", error=f"File not found: {p}")
    sha = _sha256_file(p)
    size = p.stat().st_size
    if size < 12:
        return MediaInspectionResult(False, "unknown", size, sha, error="Video file too small.")

    head = p.read_bytes()[:12]
    if head[4:8] == b"ftyp":
        return MediaInspectionResult(True, "mp4_or_mov", size, sha)
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return MediaInspectionResult(True, "webm_or_mkv", size, sha)
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return MediaInspectionResult(True, "avi", size, sha)
    return MediaInspectionResult(False, "unknown", size, sha, error="Unrecognized video container header.")


def validate_media_manifest_records(
    records: List[Dict[str, Any]],
    *,
    base_dir: Optional[Union[str, Path]] = None,
    verify_files_if_present: bool = True,
    min_caption_chars: int = 8,
    min_resolution_px: int = 16,
    registry_out_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate a list of multimodal sample records for license, integrity, dedup, and split isolation."""
    errors: List[Dict[str, Any]] = []
    warnings: List[str] = []
    duplicates_skipped = 0
    accepted = 0
    files_verified = 0
    reg = MultimodalDatasetRegistry(registry_out_dir or Path("/tmp/brainstine_mm_validate"))

    base = Path(base_dir) if base_dir is not None else None
    for idx, raw in enumerate(records):
        sid = str(raw.get("sample_id") or f"row_{idx}")
        mod = str(raw.get("modality_type") or "")
        lic = str(raw.get("license") or "")
        if mod not in ALL_MULTIMODAL_DATASET_TYPES:
            errors.append({"sample_id": sid, "error": f"Invalid modality_type: {mod!r}"})
            continue
        if lic not in ALLOWED_MEDIA_LICENSES:
            errors.append({"sample_id": sid, "error": f"Disallowed license: {lic!r}"})
            continue

        sha = str(raw.get("content_sha256") or "")
        res_raw = raw.get("resolution_wh")
        res_wh = tuple(res_raw) if isinstance(res_raw, (list, tuple)) and len(res_raw) == 2 else None
        dur = raw.get("duration_seconds")
        sr = raw.get("sample_rate_hz")
        caption = raw.get("caption_or_transcript")

        if mod in ("image_text_pairs", "video_captions", "speech_transcripts"):
            if not caption or len(str(caption).strip()) < min_caption_chars:
                errors.append({"sample_id": sid, "error": f"Caption/transcript shorter than {min_caption_chars} chars."})
                continue

        rel_path = raw.get("file_path")
        if verify_files_if_present and rel_path and base is not None:
            fp = Path(rel_path) if Path(rel_path).is_absolute() else base / rel_path
            if fp.is_file():
                files_verified += 1
                if mod in ("images", "image_text_pairs"):
                    insp = inspect_image_file(fp)
                elif mod in ("audio", "speech_transcripts", "music"):
                    insp = inspect_audio_file(fp)
                else:
                    insp = inspect_video_file(fp)
                if not insp.valid:
                    errors.append({"sample_id": sid, "error": f"Corrupt/invalid media: {insp.error}"})
                    continue
                if sha and insp.sha256 != sha:
                    errors.append({"sample_id": sid, "error": f"SHA-256 mismatch: manifest={sha[:12]} disk={insp.sha256[:12]}"})
                    continue
                sha = insp.sha256
                if res_wh is None:
                    res_wh = insp.resolution_wh
                if dur is None:
                    dur = insp.duration_seconds
                if sr is None:
                    sr = insp.sample_rate_hz

        if res_wh is not None and (res_wh[0] < min_resolution_px or res_wh[1] < min_resolution_px):
            errors.append({"sample_id": sid, "error": f"Resolution below minimum {min_resolution_px}px: {res_wh}"})
            continue
        if dur is not None and float(dur) <= 0.0:
            errors.append({"sample_id": sid, "error": f"Non-positive duration_seconds: {dur}"})
            continue

        try:
            rec = MultimodalSampleRecord(
                sample_id=sid,
                modality_type=mod,  # type: ignore[arg-type]
                source_name=str(raw.get("source_name") or ""),
                source_url=str(raw.get("source_url") or ""),
                license=lic,
                content_sha256=sha,
                split=str(raw.get("split") or ""),  # type: ignore[arg-type]
                storage_bytes=int(raw.get("storage_bytes") or 0),
                resolution_wh=(int(res_wh[0]), int(res_wh[1])) if res_wh is not None else None,
                duration_seconds=float(dur) if dur is not None else None,
                sample_rate_hz=int(sr) if sr is not None else None,
                caption_or_transcript=str(caption) if caption is not None else None,
            )
            added = reg.add_sample(rec)
            if added:
                accepted += 1
            else:
                duplicates_skipped += 1
        except Exception as exc:
            errors.append({"sample_id": sid, "error": str(exc)})

    summary = reg.summary()
    return {
        "schema_version": "phase2_modality_validation_v1",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid": len(errors) == 0,
        "input_records": len(records),
        "accepted_unique_records": accepted,
        "duplicates_skipped": duplicates_skipped,
        "files_verified_on_disk": files_verified,
        "error_count": len(errors),
        "errors": errors,
        "warnings": warnings,
        "text_token_accounting_isolated": bool(summary.get("text_token_accounting_isolated", True)),
        "registry_summary": summary,
    }


def scan_workspace_media_inventory(root_dir: Union[str, Path] = ".") -> Dict[str, Any]:
    """Scan workspace honestly for actual image, audio, and video files (excluding venv/git/node_modules)."""
    root = Path(root_dir)
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "ml_venv", "dist"}
    found: Dict[str, List[str]] = {"images": [], "audio": [], "video": []}
    total_bytes: Dict[str, int] = {"images": 0, "audio": 0, "video": 0}

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in skip_dirs for part in p.parts):
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            found["images"].append(str(p))
            total_bytes["images"] += p.stat().st_size
        elif ext in AUDIO_EXTS:
            found["audio"].append(str(p))
            total_bytes["audio"] += p.stat().st_size
        elif ext in VIDEO_EXTS:
            found["video"].append(str(p))
            total_bytes["video"] += p.stat().st_size

    return {
        "scanned_root": str(root.resolve()),
        "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {k: len(v) for k, v in found.items()},
        "total_bytes": total_bytes,
        "total_media_files": sum(len(v) for v in found.values()),
        "sample_paths": {k: v[:10] for k, v in found.items()},
    }
