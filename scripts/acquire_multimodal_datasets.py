#!/usr/bin/env python3
"""Stage 6: Polite, Open-Licensed Multimodal Dataset Acquisition (Images, Audio, Video).

Acquires genuine Creative Commons / Public Domain media from Wikimedia Commons:
  - Images + captions (`images`, `image_text_pairs`)
  - Audio + speech transcripts + music (`audio`, `speech_transcripts`, `music`)
  - Video + video captions + audio-video pairs (`video`, `video_captions`, `audio_video_pairs`)

Strict guarantees:
  - Polite single-worker pacing + HTTP 429 Retry-After / exponential backoff
  - Strict license allowlist (CC0 / CC-BY / CC-BY-SA / Public Domain; rejects NC/ND/missing)
  - Real media decoding (`PIL`, `ffmpeg`, `ffprobe`) + perceptual `dhash64` & SHA-256 deduplication
  - Non-static motion check on videos & non-silent RMS check on audio
  - Strict train / val / test isolation (zero cross-split hash overlap)
  - Strictly isolated from text training tokens (`counted_as_text_tokens = False`)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request
import wave

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.multimodal_data import (
    ALLOWED_MEDIA_LICENSES,
    MultimodalDatasetRegistry,
    MultimodalSampleRecord,
)

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "BrainstineModelLab/2.2 (https://github.com/charlesnnezianya-cpu/Brainstine-Model-Lab; research@brainstine.local)"
DEFAULT_DATA_DIR = ROOT / "data" / "multimodal_datasets_v1"

IMAGE_CATEGORIES = [
    ("Category:Astronomy_images", "astronomy"),
    ("Category:Diagrams_of_physics", "physics"),
    ("Category:Diagrams_of_chemistry", "chemistry"),
    ("Category:Biological_diagrams", "biology"),
    ("Category:Botanical_illustrations", "botany"),
    ("Category:Geological_diagrams", "earth_science"),
    ("Category:Mathematical_diagrams", "mathematics"),
    ("Category:Architecture_diagrams", "design"),
    ("Category:Computer_science_diagrams", "computer_science"),
]

AUDIO_CATEGORIES = [
    ("Category:Audio_files_in_English", "speech_transcripts"),
    ("Category:British_English_pronunciation", "speech_transcripts"),
    ("Category:Sound_effects", "audio"),
    ("Category:Audio_files_of_classical_music", "music"),
    ("Category:Musical_instrument_audio_files", "music"),
    ("Category:Nature_sounds", "audio"),
]

VIDEO_CATEGORIES = [
    ("Category:Videos_of_science", "research_methodology"),
    ("Category:Videos_of_astronomy", "astronomy"),
    ("Category:WebM_videos", "everyday_science"),
    ("Category:Time-lapse_videos", "everyday_science"),
    ("Category:Animations_of_physics", "physics"),
    ("Category:Animations_of_biology", "biology"),
    ("Category:NASA_videos", "astronomy"),
    ("Category:Videos_of_nature", "biology"),
    ("Category:Videos_of_chemistry", "chemistry"),
]

_LAST_REQ_TS = 0.0


def _polite_sleep(min_gap: float = 0.45) -> None:
    global _LAST_REQ_TS
    now = time.monotonic()
    wait = min_gap - (now - _LAST_REQ_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_REQ_TS = time.monotonic()


def _http_get_bytes(url: str, *, timeout: int = 25, retries: int = 4, max_bytes: int = 6_000_000) -> bytes:
    for attempt in range(retries + 1):
        _polite_sleep(0.45)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                cl = resp.headers.get("Content-Length")
                if cl and int(cl) > max_bytes:
                    raise ValueError(f"Content-Length {cl} exceeds cap {max_bytes}")
                data = resp.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError(f"Payload exceeds cap {max_bytes}")
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < retries:
                ra = exc.headers.get("Retry-After")
                wait_s = float(ra) if (ra and ra.isdigit()) else (3.0 * (2 ** attempt))
                wait_s = min(30.0, max(2.0, wait_s))
                print(f"[MM-Acquire] HTTP {exc.code} backoff {wait_s:.1f}s ({url[:70]})", flush=True)
                time.sleep(wait_s)
                continue
            raise
        except Exception:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    return b""


def _api_json(params: Dict[str, str]) -> Dict[str, Any]:
    q = dict(params)
    q["format"] = "json"
    url = COMMONS_API + "?" + urllib.parse.urlencode(q)
    raw = _http_get_bytes(url, timeout=25, retries=4, max_bytes=4_000_000)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _normalize_license(raw_short: str, raw_usage: str = "") -> Optional[str]:
    txt = f"{raw_short} {raw_usage}".strip()
    low = txt.lower()
    if not txt or "non-commercial" in low or "nc" in low or "-nd" in low or "no derivatives" in low or "fair use" in low or "copyrighted" in low:
        return None
    if "cc0" in low or "cc-zero" in low:
        return "CC0-1.0"
    if "public domain" in low or re.search(r"\bpd\b", low):
        return "Public Domain"
    if "cc-by-sa-4" in low or "cc by-sa 4" in low:
        return "CC-BY-SA-4.0"
    if "cc-by-sa-3" in low or "cc by-sa 3" in low:
        return "CC-BY-SA-3.0"
    if "cc-by-4" in low or "cc by 4" in low:
        return "CC-BY-4.0"
    if "cc-by-3" in low or "cc by 3" in low:
        return "CC-BY-3.0"
    if "cc-by-sa" in low or "cc by-sa" in low:
        return "CC-BY-SA-4.0"
    if "cc-by" in low or "cc by" in low:
        return "CC-BY-4.0"
    return None


def _clean_html_text(raw: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", html.unescape(raw or ""))
    return " ".join(no_tags.split())[:420]


def _assign_media_split(sha_hex: str) -> str:
    v = int(sha_hex[:8], 16) % 100
    if v < 12:
        return "val"
    if v < 24:
        return "test"
    return "train"


def _dhash64(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    bit = 0
    for r in range(8):
        for c in range(8):
            if diff[r, c]:
                val |= 1 << bit
            bit += 1
    return val


def _is_dhash_near_dup(dh: int, seen_dhashes: List[int], max_hamming: int = 3) -> bool:
    for prev in seen_dhashes:
        if (dh ^ prev).bit_count() <= max_hamming:
            return True
    return False


def _list_commons_files(category: str, limit: int = 40) -> List[str]:
    titles: List[str] = []
    cmcontinue: Optional[str] = None
    while len(titles) < limit:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmnamespace": "6",  # File:
            "cmtype": "file",
            "cmlimit": str(min(50, limit - len(titles))),
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        try:
            data = _api_json(params)
        except Exception:
            break
        for item in data.get("query", {}).get("categorymembers", []):
            t = str(item.get("title") or "")
            if t.startswith("File:"):
                titles.append(t)
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
    return titles[:limit]


def _query_fileinfo_batch(titles: List[str], *, thumb_width: Optional[int] = None) -> List[Dict[str, Any]]:
    if not titles:
        return []
    params = {
        "action": "query",
        "prop": "imageinfo",
        "titles": "|".join(titles[:10]),
        "iiprop": "url|size|mime|mediatype|extmetadata",
    }
    if thumb_width is not None:
        params["iiurlwidth"] = str(thumb_width)
    try:
        data = _api_json(params)
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for _pid, page in (data.get("query", {}).get("pages", {}) or {}).items():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        ext = ii.get("extmetadata") or {}
        lic_short = str((ext.get("LicenseShortName") or {}).get("value") or "")
        lic_usage = str((ext.get("UsageTerms") or {}).get("value") or "")
        norm_lic = _normalize_license(lic_short, lic_usage)
        if norm_lic not in ALLOWED_MEDIA_LICENSES:
            continue
        title = str(page.get("title") or "")
        desc = _clean_html_text(str((ext.get("ImageDescription") or {}).get("value") or ""))
        if not desc:
            desc = title.replace("File:", "").rsplit(".", 1)[0].replace("_", " ")
        out.append({
            "title": title,
            "url": str(ii.get("thumburl") or ii.get("url") or ""),
            "orig_url": str(ii.get("url") or ""),
            "description_url": str(ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(title)}"),
            "size": int(ii.get("size") or 0),
            "width": int(ii.get("width") or 0),
            "height": int(ii.get("height") or 0),
            "mime": str(ii.get("mime") or ""),
            "mediatype": str(ii.get("mediatype") or ""),
            "license": norm_lic,
            "caption": desc,
        })
    return out


def acquire_multimodal_datasets(
    out_dir: Path = DEFAULT_DATA_DIR,
    *,
    target_images: int = 36,
    target_audio: int = 18,
    target_videos: int = 8,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    aud_dir = out_dir / "audio"
    vid_dir = out_dir / "video"
    splits_dir = out_dir / "splits"
    for d in (img_dir, aud_dir, vid_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    reg = MultimodalDatasetRegistry(out_dir)
    jsonl_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_img_dhash: List[int] = []
    seen_file_sha: Set[str] = set()
    rejected = 0

    # Pre-seed already existing media on disk so acquisition never duplicates existing assets
    for prev_jf in sorted(out_dir.rglob("*.jsonl")):
        for line in prev_jf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                prev_obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            psha = str(prev_obj.get("sha256") or prev_obj.get("content_sha256") or "")
            if psha:
                seen_file_sha.add(psha)
            pdh = prev_obj.get("dhash64")
            if isinstance(pdh, int):
                seen_img_dhash.append(pdh)
    for existing_p in sorted(out_dir.rglob("*")):
        if not existing_p.is_file() or "frames" in existing_p.parts or existing_p.name.startswith("tmp_"):
            continue
        if existing_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".wav", ".ogg", ".mp3", ".flac", ".mp4", ".webm", ".ogv"):
            seen_file_sha.add(hashlib.sha256(existing_p.read_bytes()).hexdigest())
            if existing_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                try:
                    with Image.open(existing_p) as ex_im:
                        seen_img_dhash.append(_dhash64(ex_im.convert("RGB")))
                except Exception:
                    pass
    if (splits_dir).is_dir():
        for sj in sorted(splits_dir.glob("*.jsonl")):
            for line in sj.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    jsonl_records[sj.stem].append(row)
                except json.JSONDecodeError:
                    continue

    existing_img_ids: Set[str] = set()
    existing_aud_ids: Set[str] = set()
    existing_vid_ids: Set[str] = set()
    for split_key, rows in jsonl_records.items():
        for row in rows:
            sp = str(row.get("split") or split_key.rsplit("_", 1)[-1] or "train")
            lic = str(row.get("license") or "")
            src_url = str(row.get("source_url") or "")
            if lic not in ALLOWED_MEDIA_LICENSES:
                continue
            if split_key.startswith("images_"):
                lp = Path(str(row.get("local_path") or ""))
                if not lp.is_file():
                    lp = img_dir / lp.name
                if not lp.is_file():
                    continue
                raw_sha = str(row.get("sha256") or "")
                caption = str(row.get("caption") or "")
                w, h = int(row.get("width") or 256), int(row.get("height") or 256)
                rec_img = MultimodalSampleRecord(
                    sample_id=str(row.get("sample_id") or f"img_{raw_sha[:16]}"),
                    modality_type="images", source_name="wikimedia_commons", source_url=src_url,
                    license=lic, content_sha256=raw_sha, split=sp, storage_bytes=lp.stat().st_size,
                    resolution_wh=(w, h), caption_or_transcript=caption,
                )
                rec_pair = MultimodalSampleRecord(
                    sample_id=f"imgtxt_{raw_sha[:16]}", modality_type="image_text_pairs",
                    source_name="wikimedia_commons", source_url=src_url, license=lic,
                    content_sha256=raw_sha, split=sp, storage_bytes=lp.stat().st_size,
                    resolution_wh=(w, h), caption_or_transcript=caption,
                )
                if reg.add_sample(rec_img):
                    existing_img_ids.add(rec_img.sample_id)
                reg.add_sample(rec_pair)
            elif split_key.startswith("audio_"):
                lp = Path(str(row.get("local_path") or ""))
                if not lp.is_file():
                    lp = aud_dir / lp.name
                if not lp.is_file():
                    continue
                wav_sha = str(row.get("sha256") or "")
                caption = str(row.get("transcript_or_description") or "")
                dur = float(row.get("duration_seconds") or 1.0)
                sub_mod = str(row.get("audio_kind") or "audio")
                rec_aud = MultimodalSampleRecord(
                    sample_id=str(row.get("sample_id") or f"aud_{wav_sha[:16]}"),
                    modality_type="audio", source_name="wikimedia_commons", source_url=src_url,
                    license=lic, content_sha256=wav_sha, split=sp, storage_bytes=lp.stat().st_size,
                    duration_seconds=dur, sample_rate_hz=16000, caption_or_transcript=caption,
                )
                if reg.add_sample(rec_aud):
                    existing_aud_ids.add(rec_aud.sample_id)
                if sub_mod in ("speech_transcripts", "music"):
                    reg.add_sample(MultimodalSampleRecord(
                        sample_id=f"{sub_mod}_{wav_sha[:16]}", modality_type=sub_mod,  # type: ignore[arg-type]
                        source_name="wikimedia_commons", source_url=src_url, license=lic,
                        content_sha256=wav_sha, split=sp, storage_bytes=lp.stat().st_size,
                        duration_seconds=dur, sample_rate_hz=16000, caption_or_transcript=caption,
                    ))
            elif split_key.startswith("video_"):
                cp = Path(str(row.get("clip_path") or ""))
                if not cp.is_file():
                    cp = vid_dir / cp.parent.name / cp.name
                if not cp.is_file():
                    continue
                orig_sha = str(row.get("sha256") or "")
                caption = str(row.get("caption") or "")
                dur = float(row.get("duration_seconds") or 2.0)
                rec_vid = MultimodalSampleRecord(
                    sample_id=str(row.get("sample_id") or f"vid_{orig_sha[:16]}"),
                    modality_type="video", source_name="wikimedia_commons", source_url=src_url,
                    license=lic, content_sha256=orig_sha, split=sp, storage_bytes=cp.stat().st_size,
                    resolution_wh=(96, 96), duration_seconds=dur, caption_or_transcript=caption,
                )
                if reg.add_sample(rec_vid):
                    existing_vid_ids.add(rec_vid.sample_id)
                reg.add_sample(MultimodalSampleRecord(
                    sample_id=f"vcap_{orig_sha[:16]}", modality_type="video_captions",
                    source_name="wikimedia_commons", source_url=src_url, license=lic,
                    content_sha256=orig_sha, split=sp, storage_bytes=cp.stat().st_size,
                    resolution_wh=(96, 96), duration_seconds=dur, caption_or_transcript=caption,
                ))
                av_p = row.get("audio_wav_path")
                if av_p and (Path(str(av_p)).is_file() or (cp.parent / "audio.wav").is_file()):
                    reg.add_sample(MultimodalSampleRecord(
                        sample_id=f"av_{orig_sha[:16]}", modality_type="audio_video_pairs",
                        source_name="wikimedia_commons", source_url=src_url, license=lic,
                        content_sha256=orig_sha, split=sp, storage_bytes=cp.stat().st_size,
                        resolution_wh=(96, 96), duration_seconds=dur, sample_rate_hz=16000, caption_or_transcript=caption,
                    ))

    # =========================================================================
    # 1. IMAGES + IMAGE-TEXT PAIRS
    # =========================================================================
    img_count = len(existing_img_ids)
    for cat, domain in IMAGE_CATEGORIES:
        if img_count >= target_images:
            break
        files = _list_commons_files(cat, limit=30)
        for off in range(0, len(files), 10):
            if img_count >= target_images:
                break
            infos = _query_fileinfo_batch(files[off : off + 10], thumb_width=256)
            for info in infos:
                if img_count >= target_images:
                    break
                mime = info["mime"].lower()
                if not any(x in mime for x in ("jpeg", "jpg", "png")):
                    continue
                dl_url = info["url"]
                if not dl_url.startswith("https://"):
                    continue
                try:
                    raw = _http_get_bytes(dl_url, max_bytes=2_500_000)
                except Exception:
                    rejected += 1
                    continue
                sha_hex = hashlib.sha256(raw).hexdigest()
                if sha_hex in seen_file_sha:
                    continue
                tmp_path = img_dir / f"tmp_{sha_hex[:12]}.img"
                tmp_path.write_bytes(raw)
                try:
                    with Image.open(tmp_path) as im:
                        im_rgb = im.convert("RGB")
                        w, h = im_rgb.size
                        if min(w, h) < 48:
                            tmp_path.unlink(missing_ok=True)
                            rejected += 1
                            continue
                        dh = _dhash64(im_rgb)
                        if _is_dhash_near_dup(dh, seen_img_dhash, max_hamming=3):
                            tmp_path.unlink(missing_ok=True)
                            rejected += 1
                            continue
                        # Save clean standardized PNG (preserving real image content)
                        sp = _assign_media_split(sha_hex)
                        clean_name = f"img_{domain}_{sha_hex[:16]}.png"
                        final_path = img_dir / clean_name
                        im_rgb.save(final_path, format="PNG")
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    rejected += 1
                    continue
                tmp_path.unlink(missing_ok=True)
                seen_file_sha.add(sha_hex)
                seen_img_dhash.append(dh)
                raw_sha = hashlib.sha256(final_path.read_bytes()).hexdigest()
                caption = f"[{domain}] {info['caption']}".strip()

                rec_img = MultimodalSampleRecord(
                    sample_id=f"img_{raw_sha[:16]}",
                    modality_type="images",
                    source_name="wikimedia_commons",
                    source_url=info["description_url"],
                    license=info["license"],
                    content_sha256=raw_sha,
                    split=sp,
                    storage_bytes=final_path.stat().st_size,
                    resolution_wh=(w, h),
                    caption_or_transcript=caption,
                )
                rec_pair = MultimodalSampleRecord(
                    sample_id=f"imgtxt_{raw_sha[:16]}",
                    modality_type="image_text_pairs",
                    source_name="wikimedia_commons",
                    source_url=info["description_url"],
                    license=info["license"],
                    content_sha256=raw_sha,
                    split=sp,
                    storage_bytes=final_path.stat().st_size,
                    resolution_wh=(w, h),
                    caption_or_transcript=caption,
                )
                if reg.add_sample(rec_img) and reg.add_sample(rec_pair):
                    img_count += 1
                    jsonl_records[f"images_{sp}"].append({
                        "sample_id": rec_img.sample_id,
                        "domain": domain,
                        "split": sp,
                        "local_path": str(final_path),
                        "caption": caption,
                        "license": info["license"],
                        "source_url": info["description_url"],
                        "sha256": raw_sha,
                        "dhash64": dh,
                        "width": w,
                        "height": h,
                    })
                    print(f"[MM-Image {img_count}/{target_images}] {sp} | {domain} | {final_path.name} ({w}x{h})", flush=True)

    # =========================================================================
    # 2. AUDIO + SPEECH TRANSCRIPTS + MUSIC
    # =========================================================================
    aud_count = len(existing_aud_ids)
    for cat, sub_mod in AUDIO_CATEGORIES:
        if aud_count >= target_audio:
            break
        files = _list_commons_files(cat, limit=70)
        for off in range(0, len(files), 10):
            if aud_count >= target_audio:
                break
            infos = _query_fileinfo_batch(files[off : off + 10])
            for info in infos:
                if aud_count >= target_audio:
                    break
                if info["size"] > 5_000_000 or not info["orig_url"].startswith("https://"):
                    continue
                mime = info["mime"].lower()
                if not any(x in mime for x in ("ogg", "audio", "flac", "wav", "mpeg", "mp3", "opus")):
                    continue
                try:
                    raw = _http_get_bytes(info["orig_url"], max_bytes=5_000_000)
                except Exception:
                    rejected += 1
                    continue
                orig_sha = hashlib.sha256(raw).hexdigest()
                if orig_sha in seen_file_sha:
                    continue
                tmp_in = aud_dir / f"tmp_{orig_sha[:12]}.bin"
                tmp_in.write_bytes(raw)
                sp = _assign_media_split(orig_sha)
                wav_path = aud_dir / f"aud_{sub_mod}_{orig_sha[:16]}.wav"
                try:
                    subprocess.run(
                        [
                            "/usr/bin/ffmpeg", "-y", "-loglevel", "error",
                            "-i", str(tmp_in), "-t", "6", "-ar", "16000", "-ac", "1",
                            "-c:a", "pcm_s16le", str(wav_path),
                        ],
                        check=True, timeout=20,
                    )
                    with wave.open(str(wav_path), "rb") as wf:
                        sr = wf.getframerate()
                        nframes = wf.getnframes()
                        pcm = np.frombuffer(wf.readframes(nframes), dtype=np.int16).astype(np.float32) / 32768.0
                    dur = float(nframes) / float(max(1, sr))
                    rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) > 0 else 0.0
                    if dur < 0.35 or rms < 1e-4:
                        wav_path.unlink(missing_ok=True)
                        tmp_in.unlink(missing_ok=True)
                        rejected += 1
                        continue
                except Exception:
                    wav_path.unlink(missing_ok=True)
                    tmp_in.unlink(missing_ok=True)
                    rejected += 1
                    continue
                tmp_in.unlink(missing_ok=True)
                seen_file_sha.add(orig_sha)
                wav_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
                caption = info["caption"]

                rec_aud = MultimodalSampleRecord(
                    sample_id=f"aud_{wav_sha[:16]}",
                    modality_type="audio",
                    source_name="wikimedia_commons",
                    source_url=info["description_url"],
                    license=info["license"],
                    content_sha256=wav_sha,
                    split=sp,
                    storage_bytes=wav_path.stat().st_size,
                    duration_seconds=round(dur, 3),
                    sample_rate_hz=16000,
                    caption_or_transcript=caption,
                )
                if not reg.add_sample(rec_aud):
                    continue
                if sub_mod in ("speech_transcripts", "music"):
                    rec_sub = MultimodalSampleRecord(
                        sample_id=f"{sub_mod}_{wav_sha[:16]}",
                        modality_type=sub_mod,  # type: ignore[arg-type]
                        source_name="wikimedia_commons",
                        source_url=info["description_url"],
                        license=info["license"],
                        content_sha256=wav_sha,
                        split=sp,
                        storage_bytes=wav_path.stat().st_size,
                        duration_seconds=round(dur, 3),
                        sample_rate_hz=16000,
                        caption_or_transcript=caption,
                    )
                    reg.add_sample(rec_sub)
                aud_count += 1
                jsonl_records[f"audio_{sp}"].append({
                    "sample_id": rec_aud.sample_id,
                    "audio_kind": sub_mod,
                    "split": sp,
                    "local_path": str(wav_path),
                    "transcript_or_description": caption,
                    "duration_seconds": round(dur, 3),
                    "sample_rate_hz": 16000,
                    "rms": round(rms, 5),
                    "license": info["license"],
                    "source_url": info["description_url"],
                    "sha256": wav_sha,
                })
                print(f"[MM-Audio {aud_count}/{target_audio}] {sp} | {sub_mod} | {wav_path.name} ({dur:.1f}s)", flush=True)

    # =========================================================================
    # 3. VIDEO + VIDEO CAPTIONS + AUDIO-VIDEO PAIRS
    # =========================================================================
    vid_count = len(existing_vid_ids)
    for cat, domain in VIDEO_CATEGORIES:
        if vid_count >= target_videos:
            break
        files = _list_commons_files(cat, limit=70)
        for off in range(0, len(files), 10):
            if vid_count >= target_videos:
                break
            infos = _query_fileinfo_batch(files[off : off + 10])
            for info in infos:
                if vid_count >= target_videos:
                    break
                if info["size"] > 8_500_000 or not info["orig_url"].startswith("https://"):
                    continue
                mime = info["mime"].lower()
                if not any(x in mime for x in ("video", "webm", "ogg", "mp4")):
                    continue
                try:
                    raw = _http_get_bytes(info["orig_url"], max_bytes=8_500_000)
                except Exception:
                    rejected += 1
                    continue
                orig_sha = hashlib.sha256(raw).hexdigest()
                if orig_sha in seen_file_sha:
                    continue
                ext = ".webm" if "webm" in mime else (".ogv" if "ogg" in mime else ".mp4")
                sp = _assign_media_split(orig_sha)
                clip_dir = vid_dir / f"vid_{domain}_{orig_sha[:16]}"
                clip_dir.mkdir(parents=True, exist_ok=True)
                clip_path = clip_dir / f"clip{ext}"
                clip_path.write_bytes(raw)
                try:
                    probe_raw = subprocess.check_output(
                        ["/usr/bin/ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(clip_path)],
                        timeout=15,
                    )
                    probe = json.loads(probe_raw.decode("utf-8", errors="replace"))
                    vstreams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
                    astreams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
                    if not vstreams:
                        raise ValueError("No video stream")
                    dur = float((probe.get("format") or {}).get("duration") or 2.0)
                    # Extract 8 evenly spaced 96x96 RGB frames across up to first 6 seconds
                    frames_dir = clip_dir / "frames"
                    frames_dir.mkdir(exist_ok=True)
                    fps_extract = max(1.0, 8.0 / min(6.0, max(1.5, dur)))
                    subprocess.run(
                        [
                            "/usr/bin/ffmpeg", "-y", "-loglevel", "error",
                            "-i", str(clip_path), "-t", "6",
                            "-vf", f"fps={fps_extract:.2f},scale=96:96:flags=bilinear",
                            "-vframes", "8", str(frames_dir / "f_%02d.png"),
                        ],
                        check=True, timeout=25,
                    )
                    frame_files = sorted(frames_dir.glob("f_*.png"))
                    if len(frame_files) < 4:
                        raise ValueError("Insufficient extracted frames")
                    frame_arrs = [np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0 for fp in frame_files]
                    mean_delta = float(np.mean([np.abs(frame_arrs[i + 1] - frame_arrs[i]).mean() for i in range(len(frame_arrs) - 1)]))
                    if mean_delta < 0.004:
                        raise ValueError(f"Static video rejected (delta={mean_delta:.5f})")

                    aud_wav: Optional[Path] = None
                    if astreams:
                        cand_wav = clip_dir / "audio.wav"
                        subprocess.run(
                            ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-i", str(clip_path), "-t", "6", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(cand_wav)],
                            check=False, timeout=15,
                        )
                        if cand_wav.is_file() and cand_wav.stat().st_size > 1000:
                            aud_wav = cand_wav
                except Exception:
                    for p_del in sorted(clip_dir.rglob("*"), reverse=True):
                        if p_del.is_file():
                            p_del.unlink()
                        elif p_del.is_dir():
                            p_del.rmdir()
                    clip_dir.rmdir()
                    rejected += 1
                    continue

                seen_file_sha.add(orig_sha)
                caption = f"[{domain}] {info['caption']}".strip()
                vw = int(vstreams[0].get("width") or 96)
                vh = int(vstreams[0].get("height") or 96)

                rec_vid = MultimodalSampleRecord(
                    sample_id=f"vid_{orig_sha[:16]}",
                    modality_type="video",
                    source_name="wikimedia_commons",
                    source_url=info["description_url"],
                    license=info["license"],
                    content_sha256=orig_sha,
                    split=sp,
                    storage_bytes=clip_path.stat().st_size,
                    resolution_wh=(vw, vh),
                    duration_seconds=round(min(6.0, dur), 3),
                    caption_or_transcript=caption,
                )
                rec_vcap = MultimodalSampleRecord(
                    sample_id=f"vcap_{orig_sha[:16]}",
                    modality_type="video_captions",
                    source_name="wikimedia_commons",
                    source_url=info["description_url"],
                    license=info["license"],
                    content_sha256=orig_sha,
                    split=sp,
                    storage_bytes=clip_path.stat().st_size,
                    resolution_wh=(vw, vh),
                    duration_seconds=round(min(6.0, dur), 3),
                    caption_or_transcript=caption,
                )
                reg.add_sample(rec_vid)
                reg.add_sample(rec_vcap)
                if aud_wav is not None:
                    rec_av = MultimodalSampleRecord(
                        sample_id=f"av_{orig_sha[:16]}",
                        modality_type="audio_video_pairs",
                        source_name="wikimedia_commons",
                        source_url=info["description_url"],
                        license=info["license"],
                        content_sha256=orig_sha,
                        split=sp,
                        storage_bytes=clip_path.stat().st_size + aud_wav.stat().st_size,
                        resolution_wh=(vw, vh),
                        duration_seconds=round(min(6.0, dur), 3),
                        sample_rate_hz=16000,
                        caption_or_transcript=caption,
                    )
                    reg.add_sample(rec_av)

                vid_count += 1
                jsonl_records[f"video_{sp}"].append({
                    "sample_id": rec_vid.sample_id,
                    "domain": domain,
                    "split": sp,
                    "clip_path": str(clip_path),
                    "frames_dir": str(frames_dir),
                    "frame_paths": [str(fp) for fp in frame_files],
                    "audio_wav_path": str(aud_wav) if aud_wav else None,
                    "mean_frame_delta": round(mean_delta, 5),
                    "caption": caption,
                    "duration_seconds": round(min(6.0, dur), 3),
                    "license": info["license"],
                    "source_url": info["description_url"],
                    "sha256": orig_sha,
                })
                print(f"[MM-Video {vid_count}/{target_videos}] {sp} | {domain} | frames={len(frame_files)} delta={mean_delta:.4f} av={aud_wav is not None}", flush=True)

    for key, rows in jsonl_records.items():
        (splits_dir / f"{key}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    man_path, man_sha = reg.save_manifest()
    summary = reg.summary()
    summary["manifest_path"] = str(man_path)
    summary["manifest_sha256"] = man_sha
    summary["rejected_or_dup_candidates"] = rejected
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire open-licensed multimodal datasets into data/multimodal_datasets_v1.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--images", type=int, default=36)
    parser.add_argument("--audio", type=int, default=18)
    parser.add_argument("--videos", type=int, default=8)
    args = parser.parse_args()
    acquire_multimodal_datasets(args.out_dir, target_images=args.images, target_audio=args.audio, target_videos=args.videos)


if __name__ == "__main__":
    main()
