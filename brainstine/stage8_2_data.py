"""Brainstine Stage 8.2 — Multimodal Dataset Ingestion, Provenance, Dedup & Augmentation.

Supports genuine real-world Vision and Audio benchmarks with full SHA-256 provenance,
byte-level duplicate detection, strict cross-split/speaker leakage prevention,
and rich CPU-fast preprocessing + data augmentation:

Vision Datasets:
  - Oxford-IIIT Pet (37 breeds, CC BY-SA 4.0) via Stage 8.1 fixed discovery
  - Imagenette2-160 (10 ImageNet classes, Apache-2.0 fastai release)
  - Combined Multi-Domain Vision (`pet::<breed>` + `img::<class>` -> 47 classes)

Audio Datasets:
  - Free Spoken Digit Dataset (FSDD, 10 digits, 6 speakers, CC BY-SA 4.0)
  - Google Mini Speech Commands (8 spoken words, speaker-isolated `_nohash_`, CC BY 4.0)

Preprocessing & Augmentation:
  - Vision: ImageNet RGB normalization + train-only RandomResizedCrop, HorizontalFlip,
    ColorJitter, and gentle RandomErasing; deterministic CenterCrop+Bicubic eval.
  - Audio: RMS/peak normalization + pre-emphasis + 64-mel log spectrogram + delta &
    delta-delta (3*n_mels features) + per-utterance CMVN + train-only time shift, gain,
    and SpecAugment (freq/time masking), plus deterministic SNR eval corruption sweep.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import wave

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

from .stage8_1 import (
    IGNORED_IMAGE_PARENT_DIRS,
    SUPPORTED_IMAGE_EXTENSIONS,
    AudioRecord,
    ImageRecord,
    discover_audio_dataset,
    discover_oxford_pet_dataset,
    sha256_file,
    validate_image_file,
    verify_audio_split_isolation,
    verify_vision_split_isolation,
)


class Stage82DatasetError(ValueError):
    """Raised when Stage 8.2 dataset ingestion, dedup, provenance, or splits fail validation."""


IMAGENETTE_SYNSET_NAMES: Dict[str, str] = {
    "n01440764": "tench",
    "n02102040": "english_springer",
    "n02979186": "cassette_player",
    "n03000684": "chain_saw",
    "n03028079": "church",
    "n03394916": "french_horn",
    "n03417042": "garbage_truck",
    "n03425413": "gas_pump",
    "n03445777": "golf_ball",
    "n03888257": "parachute",
}

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class ProvenanceRecord:
    dataset_name: str
    modality: str
    source_url: str
    license_name: str
    raw_total_files: int
    valid_unique_files: int
    duplicates_removed: int
    corrupt_or_invalid_skipped: int
    train_count: int
    val_count: int
    test_count: int
    num_classes: int
    cross_split_sha256_overlap: int
    cross_split_id_or_speaker_overlap: int
    manifest_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _deduplicate_and_audit_splits(
    splits: Dict[str, List[Any]],
    *,
    key_attr: str,
) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    """Compute SHA-256 for every record, remove cross/within-split duplicates cleanly."""
    seen_hashes: Dict[str, str] = {}
    duplicates_removed = 0
    deduped: Dict[str, List[Any]] = {"train": [], "val": [], "test": []}
    split_hashes: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    # Process test -> val -> train priority or train -> val -> test; never let test leak into train
    for split_name in ("train", "val", "test"):
        for rec in splits[split_name]:
            h = sha256_file(rec.path)
            if h in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes[h] = split_name
            split_hashes[split_name].add(h)
            setattr(rec, "_sha256", h)
            deduped[split_name].append(rec)

    overlap = (
        len(split_hashes["train"] & split_hashes["val"])
        + len(split_hashes["train"] & split_hashes["test"])
        + len(split_hashes["val"] & split_hashes["test"])
    )
    if overlap != 0:
        raise Stage82DatasetError(f"Cross-split SHA-256 content leakage detected ({overlap}).")

    manifest_rows = [
        {
            "split": sp,
            "id": getattr(r, key_attr),
            "class_id": int(r.class_id),
            "path": r.path,
            "sha256": getattr(r, "_sha256"),
        }
        for sp in ("train", "val", "test")
        for r in deduped[sp]
    ]
    manifest_digest = hashlib.sha256(
        json.dumps(manifest_rows, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return deduped, {
        "duplicates_removed": duplicates_removed,
        "cross_split_sha256_overlap": overlap,
        "manifest_sha256": manifest_digest,
        "sample_hashes": manifest_rows[:12],
    }


def _cap_stratified(items: Sequence[Any], cap: Optional[int], seed: int) -> List[Any]:
    if cap is None or cap >= len(items):
        return list(items)
    if cap <= 0:
        raise Stage82DatasetError(f"Sample cap must be positive when specified, got {cap}.")
    buckets: Dict[int, List[Any]] = defaultdict(list)
    for item in items:
        buckets[int(item.class_id)].append(item)
    rng = random.Random(seed)
    cids = sorted(buckets.keys())
    for cid in cids:
        rng.shuffle(buckets[cid])
    selected: List[Any] = []
    pos_map = {cid: 0 for cid in cids}
    while len(selected) < cap:
        progressed = False
        for cid in cids:
            p = pos_map[cid]
            if p < len(buckets[cid]):
                selected.append(buckets[cid][p])
                pos_map[cid] = p + 1
                progressed = True
                if len(selected) >= cap:
                    break
        if not progressed:
            break
    return selected


def discover_oxford_pet_with_provenance(
    pet_root: Union[str, Path],
    *,
    seed: int = 42,
    val_fraction: float = 0.15,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_test: Optional[int] = None,
) -> Dict[str, Any]:
    ds = discover_oxford_pet_dataset(pet_root, seed=seed, val_fraction=val_fraction)
    deduped, audit = _deduplicate_and_audit_splits(ds["splits"], key_attr="image_id")
    deduped["train"] = _cap_stratified(deduped["train"], max_train, seed)
    deduped["val"] = _cap_stratified(deduped["val"], max_val, seed + 1)
    deduped["test"] = _cap_stratified(deduped["test"], max_test, seed + 2)
    verify_vision_split_isolation(deduped["train"], deduped["val"], deduped["test"])

    prov = ProvenanceRecord(
        dataset_name="oxford_iiit_pet",
        modality="vision",
        source_url="https://www.robots.ox.ac.uk/~vgg/data/pets/data/{images,annotations}.tar.gz",
        license_name="CC BY-SA 4.0",
        raw_total_files=(
            ds["stats"]["train_count"]
            + ds["stats"]["val_count"]
            + ds["stats"]["test_count"]
            + ds["stats"]["unreadable_count"]
        ),
        valid_unique_files=len(deduped["train"]) + len(deduped["val"]) + len(deduped["test"]),
        duplicates_removed=audit["duplicates_removed"],
        corrupt_or_invalid_skipped=ds["stats"]["unreadable_count"],
        train_count=len(deduped["train"]),
        val_count=len(deduped["val"]),
        test_count=len(deduped["test"]),
        num_classes=ds["num_classes"],
        cross_split_sha256_overlap=audit["cross_split_sha256_overlap"],
        cross_split_id_or_speaker_overlap=0,
        manifest_sha256=audit["manifest_sha256"],
    )
    return {
        "dataset_name": "oxford_iiit_pet",
        "splits": deduped,
        "class_to_idx": ds["class_to_idx"],
        "idx_to_class": ds["idx_to_class"],
        "num_classes": ds["num_classes"],
        "provenance": prov.to_dict(),
        "audit": audit,
    }


def discover_imagenette_dataset(
    root: Union[str, Path],
    *,
    seed: int = 42,
    val_fraction: float = 0.15,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_test: Optional[int] = None,
) -> Dict[str, Any]:
    """Ingest Imagenette2-160 (`train/<synset>/*.JPEG` and `val/<synset>/*.JPEG` as held-out test)."""
    base = Path(root)
    if (base / "imagenette2-160").is_dir():
        base = base / "imagenette2-160"
    tr_dir = base / "train"
    te_dir = base / "val"
    if not tr_dir.is_dir() or not te_dir.is_dir():
        raise FileNotFoundError(f"Expected Imagenette `train/` and `val/` folders under {root}")

    synsets = sorted(d.name for d in tr_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not synsets:
        raise Stage82DatasetError(f"No class folders found under {tr_dir}")
    class_to_idx = {IMAGENETTE_SYNSET_NAMES.get(s, s): i for i, s in enumerate(synsets)}
    idx_to_class = {str(i): IMAGENETTE_SYNSET_NAMES.get(s, s) for i, s in enumerate(synsets)}
    syn_to_idx = {s: i for i, s in enumerate(synsets)}

    raw_trainval: List[ImageRecord] = []
    raw_test: List[ImageRecord] = []
    unreadable = 0

    for syn in synsets:
        cid = syn_to_idx[syn]
        cname = idx_to_class[str(cid)]
        for folder, dest, split_tag in ((tr_dir / syn, raw_trainval, "trainval"), (te_dir / syn, raw_test, "test")):
            if not folder.is_dir():
                continue
            for img_p in sorted(folder.iterdir()):
                if img_p.name.startswith("._") or img_p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                if any(part.lower() in IGNORED_IMAGE_PARENT_DIRS for part in img_p.parts):
                    continue
                ok, _, dims = validate_image_file(img_p, min_dim=16)
                if not ok:
                    unreadable += 1
                    continue
                dest.append(
                    ImageRecord(
                        image_id=f"img::{split_tag}::{img_p.stem}",
                        path=str(img_p),
                        raw_class_id=cid,
                        class_id=cid,
                        class_name=cname,
                        split=split_tag,
                        width=dims[0],
                        height=dims[1],
                    )
                )

    by_cls: Dict[int, List[ImageRecord]] = defaultdict(list)
    for rec in raw_trainval:
        by_cls[rec.class_id].append(rec)

    rng = random.Random(seed)
    train_recs: List[ImageRecord] = []
    val_recs: List[ImageRecord] = []
    for cid in sorted(by_cls):
        grp = list(by_cls[cid])
        rng.shuffle(grp)
        n_val = max(1, min(len(grp) - 1, int(round(len(grp) * val_fraction))))
        for r in grp[:n_val]:
            val_recs.append(ImageRecord(**{**r.to_dict(), "split": "val"}))
        for r in grp[n_val:]:
            train_recs.append(ImageRecord(**{**r.to_dict(), "split": "train"}))

    splits = {"train": train_recs, "val": val_recs, "test": raw_test}
    deduped, audit = _deduplicate_and_audit_splits(splits, key_attr="image_id")
    deduped["train"] = _cap_stratified(deduped["train"], max_train, seed)
    deduped["val"] = _cap_stratified(deduped["val"], max_val, seed + 1)
    deduped["test"] = _cap_stratified(deduped["test"], max_test, seed + 2)
    verify_vision_split_isolation(deduped["train"], deduped["val"], deduped["test"])

    prov = ProvenanceRecord(
        dataset_name="imagenette2_160",
        modality="vision",
        source_url="https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
        license_name="Apache-2.0 (fastai ImageNet 10-class benchmark subset)",
        raw_total_files=len(raw_trainval) + len(raw_test) + unreadable,
        valid_unique_files=len(deduped["train"]) + len(deduped["val"]) + len(deduped["test"]),
        duplicates_removed=audit["duplicates_removed"],
        corrupt_or_invalid_skipped=unreadable,
        train_count=len(deduped["train"]),
        val_count=len(deduped["val"]),
        test_count=len(deduped["test"]),
        num_classes=len(class_to_idx),
        cross_split_sha256_overlap=audit["cross_split_sha256_overlap"],
        cross_split_id_or_speaker_overlap=0,
        manifest_sha256=audit["manifest_sha256"],
    )
    return {
        "dataset_name": "imagenette2_160",
        "splits": deduped,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "num_classes": len(class_to_idx),
        "provenance": prov.to_dict(),
        "audit": audit,
    }


def discover_combined_vision_dataset(
    pet_root: Union[str, Path],
    imagenette_root: Union[str, Path],
    *,
    seed: int = 42,
    max_pet_train: Optional[int] = None,
    max_img_train: Optional[int] = None,
    max_val_per_ds: Optional[int] = None,
    max_test_per_ds: Optional[int] = None,
) -> Dict[str, Any]:
    """Combine Oxford-IIIT Pet (37 classes) + Imagenette2-160 (10 classes) -> 47-class multi-domain benchmark."""
    pet = discover_oxford_pet_with_provenance(
        pet_root, seed=seed, max_train=max_pet_train, max_val=max_val_per_ds, max_test=max_test_per_ds
    )
    img = discover_imagenette_dataset(
        imagenette_root, seed=seed, max_train=max_img_train, max_val=max_val_per_ds, max_test=max_test_per_ds
    )

    class_to_idx: Dict[str, int] = {}
    idx_to_class: Dict[str, str] = {}
    offset = pet["num_classes"]
    for idx_str, cname in pet["idx_to_class"].items():
        idx = int(idx_str)
        name = f"pet::{cname}"
        class_to_idx[name] = idx
        idx_to_class[str(idx)] = name
    for idx_str, cname in img["idx_to_class"].items():
        idx = offset + int(idx_str)
        name = f"imagenette::{cname}"
        class_to_idx[name] = idx
        idx_to_class[str(idx)] = name

    combined_splits: Dict[str, List[ImageRecord]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        for r in pet["splits"][sp]:
            combined_splits[sp].append(
                ImageRecord(**{**r.to_dict(), "image_id": f"pet::{r.image_id}", "class_name": f"pet::{r.class_name}"})
            )
        for r in img["splits"][sp]:
            new_cid = offset + r.class_id
            combined_splits[sp].append(
                ImageRecord(
                    **{
                        **r.to_dict(),
                        "class_id": new_cid,
                        "class_name": f"imagenette::{r.class_name}",
                    }
                )
            )
        random.Random(seed).shuffle(combined_splits[sp])

    verify_vision_split_isolation(combined_splits["train"], combined_splits["val"], combined_splits["test"])
    deduped, audit = _deduplicate_and_audit_splits(combined_splits, key_attr="image_id")
    return {
        "dataset_name": "combined_oxford_pet_plus_imagenette160",
        "splits": deduped,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "num_classes": len(class_to_idx),
        "components": [pet["provenance"], img["provenance"]],
        "audit": audit,
    }


def discover_audio_with_provenance(
    audio_root: Union[str, Path],
    *,
    dataset_name: str,
    source_url: str,
    license_name: str,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_test: Optional[int] = None,
) -> Dict[str, Any]:
    ds = discover_audio_dataset(
        audio_root,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    deduped, audit = _deduplicate_and_audit_splits(ds["splits"], key_attr="clip_id")
    deduped["train"] = _cap_stratified(deduped["train"], max_train, seed)
    deduped["val"] = _cap_stratified(deduped["val"], max_val, seed + 1)
    deduped["test"] = _cap_stratified(deduped["test"], max_test, seed + 2)
    verify_audio_split_isolation(deduped["train"], deduped["val"], deduped["test"])

    prov = ProvenanceRecord(
        dataset_name=dataset_name,
        modality="audio",
        source_url=source_url,
        license_name=license_name,
        raw_total_files=(
            ds["stats"]["train_count"]
            + ds["stats"]["val_count"]
            + ds["stats"]["test_count"]
            + ds["stats"]["invalid_wav_count"]
        ),
        valid_unique_files=len(deduped["train"]) + len(deduped["val"]) + len(deduped["test"]),
        duplicates_removed=audit["duplicates_removed"],
        corrupt_or_invalid_skipped=ds["stats"]["invalid_wav_count"],
        train_count=len(deduped["train"]),
        val_count=len(deduped["val"]),
        test_count=len(deduped["test"]),
        num_classes=ds["num_classes"],
        cross_split_sha256_overlap=audit["cross_split_sha256_overlap"],
        cross_split_id_or_speaker_overlap=0,
        manifest_sha256=audit["manifest_sha256"],
    )
    return {
        "dataset_name": dataset_name,
        "splits": deduped,
        "class_to_idx": ds["class_to_idx"],
        "idx_to_class": ds["idx_to_class"],
        "num_classes": ds["num_classes"],
        "stats": ds["stats"],
        "provenance": prov.to_dict(),
        "audit": audit,
    }


# =============================================================================
# Vision Preprocessing & Augmentations
# =============================================================================


class Stage82VisionDataset(Dataset):
    """High-signal RGB dataset with train-time spatial/photometric augmentation."""

    def __init__(
        self,
        records: Sequence[ImageRecord],
        *,
        image_size: int = 96,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        if not records:
            raise Stage82DatasetError("Cannot construct Stage82VisionDataset from empty records.")
        self.records = list(records)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self._call_counter = 0

    def __len__(self) -> int:
        return len(self.records)

    def _transform_pil(self, img: Image.Image, rng: random.Random) -> Image.Image:
        w, h = img.size
        target = self.image_size
        if self.augment:
            # RandomResizedCrop: scale 0.68..1.0, aspect 0.85..1.18
            scale = rng.uniform(0.68, 1.0)
            ratio = rng.uniform(0.85, 1.18)
            area = w * h * scale
            cw = max(8, min(w, int(round(math.sqrt(area * ratio)))))
            ch = max(8, min(h, int(round(math.sqrt(area / ratio)))))
            left = rng.randint(0, max(0, w - cw))
            top = rng.randint(0, max(0, h - ch))
            img = img.crop((left, top, left + cw, top + ch))
            img = img.resize((target, target), Image.Resampling.BILINEAR)
            if rng.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            # Mild color jitter
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.82, 1.18))
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.82, 1.18))
            img = ImageEnhance.Color(img).enhance(rng.uniform(0.82, 1.18))
        else:
            # Deterministic CenterCrop preserving aspect ratio (~87.5% framing)
            crop_edge = max(8, int(round(min(w, h) * 0.90)))
            left = max(0, (w - crop_edge) // 2)
            top = max(0, (h - crop_edge) // 2)
            img = img.crop((left, top, left + crop_edge, top + crop_edge))
            img = img.resize((target, target), Image.Resampling.BICUBIC)
        return img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        self._call_counter += 1
        rng = random.Random(self.seed + idx * 1009 + self._call_counter * 17)
        with Image.open(rec.path) as raw:
            rgb = raw.convert("RGB")
            proc = self._transform_pil(rgb, rng)
            arr = np.asarray(proc, dtype=np.float32) / 255.0  # (H, W, 3)

        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
        normed = (arr - mean) / std
        tensor = torch.from_numpy(np.ascontiguousarray(normed.transpose(2, 0, 1)))  # (3, H, W)

        if self.augment and rng.random() < 0.15:
            # RandomErasing / Cutout rectangle
            eh = max(4, int(self.image_size * rng.uniform(0.12, 0.24)))
            ew = max(4, int(self.image_size * rng.uniform(0.12, 0.24)))
            y0 = rng.randint(0, max(0, self.image_size - eh))
            x0 = rng.randint(0, max(0, self.image_size - ew))
            tensor[:, y0 : y0 + eh, x0 : x0 + ew] = 0.0

        return tensor, torch.tensor(int(rec.class_id), dtype=torch.long)


# =============================================================================
# Audio Signal Processing, Mel+Delta+CMVN & SpecAugment
# =============================================================================


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


_MEL_BANK_CACHE: Dict[Tuple[int, int, int, float, float], np.ndarray] = {}


def get_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 40.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    fmax_val = float(fmax if fmax is not None else min(7600.0, sample_rate * 0.48))
    key = (int(sample_rate), int(n_fft), int(n_mels), float(fmin), fmax_val)
    cached = _MEL_BANK_CACHE.get(key)
    if cached is not None:
        return cached
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=np.float32)
    mel_pts = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax_val)), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(1, n_mels + 1):
        fl, fc, fr = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        up = (fft_freqs - fl) / max(fc - fl, 1e-6)
        down = (fr - fft_freqs) / max(fr - fc, 1e-6)
        fb[:, m - 1] = np.maximum(0.0, np.minimum(up, down))
    # Slaney-style area normalization for balanced spectral energy
    enorm = 2.0 / np.maximum(hz_pts[2 : n_mels + 2] - hz_pts[:n_mels], 1e-6)
    fb *= enorm.reshape(1, -1)
    _MEL_BANK_CACHE[key] = fb
    return fb


def load_wav_mono_float32(path: Union[str, Path], target_sr: int = 16_000) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw = wf.readframes(nf)

    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise Stage82DatasetError(f"Unsupported WAV sample width {sw} for {path}")

    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if arr.size == 0:
        return np.zeros((target_sr // 4,), dtype=np.float32), target_sr

    if sr != target_sr:
        out_len = max(1, int(round(arr.shape[0] * (float(target_sr) / float(sr)))))
        x_old = np.linspace(0.0, 1.0, num=arr.shape[0], dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=out_len, dtype=np.float64)
        arr = np.interp(x_new, x_old, arr.astype(np.float64)).astype(np.float32)
    return arr, target_sr


def _compute_delta(feat_tf: np.ndarray, width: int = 2) -> np.ndarray:
    """Standard delta regression over time axis (T, F)."""
    t_len, f_dim = feat_tf.shape
    padded = np.pad(feat_tf, ((width, width), (0, 0)), mode="edge")
    num = np.zeros((t_len, f_dim), dtype=np.float32)
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    for n in range(1, width + 1):
        num += n * (padded[width + n : width + n + t_len] - padded[width - n : width - n + t_len])
    return num / max(denom, 1e-6)


def compute_log_mel_features(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16_000,
    n_mels: int = 64,
    max_samples: int = 16_000,
    max_frames: int = 96,
    use_deltas: bool = True,
    apply_cmvn: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute vectorized log-mel (+ delta + delta-delta) and valid frame mask."""
    wav = np.asarray(waveform, dtype=np.float32)
    # Trim leading/trailing exact zeros while keeping speech envelope, then RMS/peak normalize
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = wav / peak
    # Pre-emphasis
    if wav.shape[0] > 1:
        wav = np.concatenate([wav[:1], wav[1:] - 0.97 * wav[:-1]])

    if wav.shape[0] > max_samples:
        wav = wav[:max_samples]
        valid_samples = max_samples
    else:
        valid_samples = int(wav.shape[0])
        if valid_samples < max_samples:
            wav = np.pad(wav, (0, max_samples - valid_samples))

    n_fft = 512 if sample_rate >= 12_000 else 256
    win_len = min(n_fft, int(0.025 * sample_rate))
    hop = max(1, (max_samples - win_len) // max(1, max_frames - 1))

    # Build strided frames vectorized
    n_frames = min(max_frames, 1 + max(0, (max_samples - win_len) // hop))
    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = wav[idx] * np.hanning(win_len).astype(np.float32)[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    fb = get_mel_filterbank(sample_rate, n_fft, n_mels)
    log_mel = np.log(np.maximum(power @ fb, 1e-6)).astype(np.float32)  # (T, M)

    if use_deltas:
        d1 = _compute_delta(log_mel, width=2)
        d2 = _compute_delta(d1, width=2)
        feats = np.concatenate([log_mel, d1, d2], axis=-1)
    else:
        feats = log_mel

    # Pad frames if needed to exact max_frames
    valid_frames = max(1, min(n_frames, 1 + max(0, (valid_samples - win_len) // hop)))
    if apply_cmvn:
        active = feats[:valid_frames]
        mean = active.mean(axis=0, keepdims=True)
        std = active.std(axis=0, keepdims=True) + 1e-5
        feats = (feats - mean) / std

    if feats.shape[0] < max_frames:
        pad_rows = max_frames - feats.shape[0]
        feats = np.pad(feats, ((0, pad_rows), (0, 0)), mode="constant")

    mask = np.zeros((max_frames,), dtype=np.float32)
    mask[:valid_frames] = 1.0
    return feats.astype(np.float32), mask


def apply_spec_augment(
    feats_tf: np.ndarray,
    *,
    rng: random.Random,
    n_freq_masks: int = 2,
    freq_mask_param: int = 8,
    n_time_masks: int = 2,
    time_mask_param: int = 10,
) -> np.ndarray:
    out = feats_tf.copy()
    t_len, f_dim = out.shape
    for _ in range(n_freq_masks):
        w = rng.randint(0, min(freq_mask_param, f_dim))
        if w > 0:
            f0 = rng.randint(0, f_dim - w)
            out[:, f0 : f0 + w] = 0.0
    for _ in range(n_time_masks):
        w = rng.randint(0, min(time_mask_param, t_len))
        if w > 0:
            t0 = rng.randint(0, t_len - w)
            out[t0 : t0 + w, :] = 0.0
    return out


def inject_snr_noise(waveform: np.ndarray, snr_db: float, rng_np: np.random.Generator) -> np.ndarray:
    sig_power = float(np.mean(waveform ** 2)) + 1e-9
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng_np.normal(0.0, math.sqrt(noise_power), size=waveform.shape).astype(np.float32)
    return waveform + noise


class Stage82AudioDataset(Dataset):
    """Cached waveform loader computing CMVN log-mel+delta features with optional train SpecAugment or eval SNR noise."""

    def __init__(
        self,
        records: Sequence[AudioRecord],
        *,
        sample_rate: int = 16_000,
        n_mels: int = 64,
        max_samples: int = 16_000,
        max_frames: int = 96,
        use_deltas: bool = True,
        augment: bool = False,
        eval_snr_db: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        if not records:
            raise Stage82DatasetError("Cannot construct Stage82AudioDataset from empty records.")
        self.records = list(records)
        self.sample_rate = int(sample_rate)
        self.n_mels = int(n_mels)
        self.max_samples = int(max_samples)
        self.max_frames = int(max_frames)
        self.use_deltas = bool(use_deltas)
        self.augment = bool(augment)
        self.eval_snr_db = eval_snr_db
        self.seed = int(seed)
        self._call_counter = 0
        # Cache raw mono waveforms in memory (FSDD + MiniSC ~few KB each -> ultra-fast epochs!)
        self._waveforms: List[np.ndarray] = [
            load_wav_mono_float32(r.path, target_sr=self.sample_rate)[0] for r in self.records
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        wav = self._waveforms[idx].copy()
        self._call_counter += 1
        py_rng = random.Random(self.seed + idx * 1009 + self._call_counter * 31)
        np_rng = np.random.default_rng(self.seed + idx * 1009 + self._call_counter * 31)

        if self.eval_snr_db is not None:
            # Deterministic per-sample noise corruption for robustness evaluation
            eval_rng = np.random.default_rng(self.seed + idx * 7919)
            wav = inject_snr_noise(wav, float(self.eval_snr_db), eval_rng)
        elif self.augment:
            # Time shift +-8%
            shift = int(round(py_rng.uniform(-0.08, 0.08) * len(wav)))
            if shift != 0:
                wav = np.roll(wav, shift)
            # Gain jitter +-3.5 dB
            gain = 10.0 ** (py_rng.uniform(-3.5, 3.5) / 20.0)
            wav = wav * float(gain)
            # Occasional mild background noise (SNR 18..28 dB)
            if py_rng.random() < 0.4:
                wav = inject_snr_noise(wav, py_rng.uniform(18.0, 28.0), np_rng)

        feats, mask = compute_log_mel_features(
            wav,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
            max_samples=self.max_samples,
            max_frames=self.max_frames,
            use_deltas=self.use_deltas,
            apply_cmvn=True,
        )
        if self.augment and self.eval_snr_db is None:
            feats = apply_spec_augment(feats, rng=py_rng)

        return (
            torch.from_numpy(feats),
            torch.from_numpy(mask),
            torch.tensor(int(rec.class_id), dtype=torch.long),
        )
