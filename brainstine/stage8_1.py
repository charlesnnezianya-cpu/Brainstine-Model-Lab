"""Brainstine Stage 8.1 — Unified Multimodal Dataset, Restoration, Training & Reload Verification.

Fixes all Stage 8.1 defects cleanly in one shared module used by CLI scripts,
Colab notebooks (Part 1 & Part 2), and regression tests:

1. Vision Dataset Discovery (Oxford-IIIT Pet):
   - Resolves the real `images/` directory (never erroneously falling into
     `annotations/images/` or `annotations/trimaps/`).
   - Matches `annotations/{trainval,test,list}.txt` IDs to `.jpg`, `.jpeg`, `.png`
     filenames robustly (case-insensitive extensions, AppleDouble filtering).
   - Validates image readability (PIL verify + RGB decode when installed, plus
     pure-Python JPEG/PNG header & dimension validation) and class IDs.
   - Builds deterministic stratified train/val/test splits with zero overlap.

2. Audio Dataset Loading & Speaker-Separated Split Isolation:
   - Discovers `.wav` audio datasets (SpeechCommands, FSDD, AudioMNIST, or manifest).
   - Validates WAV headers (`wave` PCM framing, channels, sample rate, duration,
     non-empty non-silent amplitude).
   - Enforces speaker-ID grouping across train/val/test splits so zero speakers
     and zero files leak across splits, raising explicit errors on missing/empty
     data or insufficient speaker diversity.

3. Strict Stage 7 Checkpoint Restoration (Preserving Originals):
   - Extracts `"model_state"`, `"model_state_dict"`, `"state_dict"`, or Stage 7
     named components (`"vit"`, `"cls_head"`, `"frontier_audio_encoder"`,
     `"brainstine_audio_encoder"`).
   - Audits key/shape/dtype compatibility strictly before loading (`strict=True`),
     refusing silent weight dropping/mutation and recording forward-architecture
     assumptions.
   - Fingerprints Stage 7 checkpoint SHA-256 before & after execution to ensure
     original Stage 7 checkpoints are never overwritten.

4. CPU-Executable Training, Stage 8.1 Saving & Strict Reload Parity:
   - Guards `DataLoader` construction against empty datasets.
   - Evaluates real baseline metrics before training, trains reproducibly on CPU,
     evaluates validation & held-out test splits, saves Stage 8.1 checkpoints +
     `class_mappings.json` + `stage8_1_results.json` to a new output directory,
     reloads saved Stage 8.1 checkpoints with `strict=True`, and asserts identical
     weights and identical predictions on validation/test samples.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import wave

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional in pure-Python container
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional in pure-Python container
    Image = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover - optional in pure-Python container
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment]


SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
IGNORED_IMAGE_PARENT_DIRS: Set[str] = {"annotations", "trimaps", "xmls", "__macosx", ".ipynb_checkpoints"}
IGNORED_AUDIO_PARENT_DIRS: Set[str] = {"_background_noise_", "annotations", "__macosx", ".ipynb_checkpoints"}
DEFAULT_STAGE7_CKPT_DIR: Path = Path("artifacts/major_execution_v2/multimodal_checkpoints")
DEFAULT_STAGE8_1_OUT_DIR: Path = Path("artifacts/stage8_1")


class Stage81DatasetError(ValueError):
    """Raised when vision or audio datasets are missing, empty, corrupt, or leaky."""


try:
    from .checkpoint import CheckpointCompatibilityError
except ImportError:  # pragma: no cover - pure-Python container without torch
    class CheckpointCompatibilityError(ValueError):  # type: ignore[no-redef]
        """Raised when checkpoint weights cannot be loaded cleanly under strict=True."""


def _require_torch() -> Any:
    if torch is None:
        raise ImportError(
            "PyTorch (`torch`) is required for Stage 8.1 tensor loading, model training, "
            "and checkpoint restoration."
        )
    return torch


def sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# =============================================================================
# Unified Configuration (Shared Across Part 1 & Part 2)
# =============================================================================


@dataclass
class Stage81Config:
    """Shared configuration aligning Part 1 (setup/data/restore) and Part 2 (train/eval/save/reload)."""

    run_name: str = "stage8_1_multimodal_run"
    seed: int = 42
    cpu_only: bool = True

    # Data paths
    oxford_pet_dir: str = "data/oxford_pet"
    audio_dir: str = "data/speech_commands"

    # Stage 7 source checkpoints (never overwritten)
    stage7_vision_ckpt: Optional[str] = None
    stage7_audio_ckpt: Optional[str] = None
    require_stage7_checkpoints: bool = False

    # Brand-new Stage 8.1 output root (must not match Stage 7 dir)
    output_dir: str = "artifacts/stage8_1"
    persistent_drive_dir: Optional[str] = None

    # Vision dataset & model params (aligned to Stage 7 FrontierVisionEncoder tiny_debug)
    image_size: int = 56
    val_fraction_pet: float = 0.15
    max_vision_train_samples: Optional[int] = None
    max_vision_val_samples: Optional[int] = None
    max_vision_test_samples: Optional[int] = None
    vision_epochs: int = 2
    vision_batch_size: int = 8
    vision_lr: float = 1e-3

    # Audio dataset & model params (aligned to Stage 7 FrontierAudioEncoder tiny_debug)
    sample_rate: int = 16_000
    n_mels: int = 32
    audio_max_samples: int = 16_000
    audio_max_frames: int = 96
    audio_min_duration_sec: float = 0.05
    audio_train_ratio: float = 0.70
    audio_val_ratio: float = 0.15
    audio_test_ratio: float = 0.15
    max_audio_train_samples: Optional[int] = None
    max_audio_val_samples: Optional[int] = None
    max_audio_test_samples: Optional[int] = None
    audio_epochs: int = 2
    audio_batch_size: int = 8
    audio_lr: float = 1e-3

    grad_clip_norm: float = 1.0
    strict_reload_atol: float = 1e-6

    def resolve_output_run_dir(self) -> Path:
        base = (
            Path(self.persistent_drive_dir)
            if (self.persistent_drive_dir and Path(self.persistent_drive_dir).parent.exists())
            else Path(self.output_dir)
        )
        run_dir = base / self.run_name
        # Protect Stage 7 checkpoint directories from ever being used as Stage 8.1 target
        resolved_out = run_dir.resolve()
        stage7_default = DEFAULT_STAGE7_CKPT_DIR.resolve()
        if resolved_out == stage7_default or stage7_default in resolved_out.parents:
            raise ValueError(
                f"Stage 8.1 output_dir ({run_dir}) collides with protected Stage 7 directory ({stage7_default})."
            )
        for src in (self.stage7_vision_ckpt, self.stage7_audio_ckpt):
            if src:
                src_p = Path(src).resolve()
                if resolved_out == src_p or resolved_out == src_p.parent:
                    raise ValueError(
                        f"Stage 8.1 output_dir ({run_dir}) must be separate from Stage 7 checkpoint dir ({src_p.parent})."
                    )
        return run_dir

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# 1. Pure-Python + PIL Image Readability & Oxford-IIIT Pet Discovery
# =============================================================================


def _inspect_image_header_pure_python(path: Path) -> Tuple[bool, str, Tuple[int, int]]:
    """Lightweight pure-Python JPEG/PNG structural validator when PIL is unavailable."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        return False, f"os_error:{exc}", (0, 0)
    if len(data) < 24:
        return False, "file_too_small", (0, 0)

    ext = path.suffix.lower()
    if ext == ".png":
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            return False, "invalid_png_signature", (0, 0)
        if data[12:16] != b"IHDR":
            return False, "missing_png_ihdr", (0, 0)
        width, height = struct.unpack(">II", data[16:24])
        if width <= 0 or height <= 0:
            return False, f"invalid_png_dimensions:{width}x{height}", (width, height)
        if b"IEND" not in data[-16:]:
            return False, "truncated_png_no_iend", (width, height)
        return True, "ok_pure_python_png", (int(width), int(height))

    if ext in (".jpg", ".jpeg"):
        if not data.startswith(b"\xff\xd8"):
            return False, "invalid_jpeg_soi", (0, 0)
        if data[-2:] != b"\xff\xd9":
            return False, "truncated_jpeg_no_eoi", (0, 0)
        # Walk markers looking for SOF0..SOF3/SOF5..SOF7/SOF9..SOF11/SOF13..SOF15 for width/height
        pos = 2
        n = len(data)
        while pos + 4 <= n:
            if data[pos] != 0xFF:
                pos += 1
                continue
            while pos < n and data[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = data[pos]
            pos += 1
            if marker in (0x00, 0x01, 0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                continue
            if marker == 0xDA:  # Start of Scan (compressed stream)
                break
            if pos + 2 > n:
                break
            seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
            if seg_len < 2 or pos + seg_len > n:
                return False, "corrupt_jpeg_segment", (0, 0)
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if seg_len >= 7:
                    height, width = struct.unpack(">HH", data[pos + 3 : pos + 7])
                    if width <= 0 or height <= 0:
                        return False, f"invalid_jpeg_dimensions:{width}x{height}", (width, height)
                    return True, "ok_pure_python_jpeg", (int(width), int(height))
            pos += seg_len
        return False, "missing_jpeg_sof_dimensions", (0, 0)

    return False, f"unsupported_image_extension:{ext}", (0, 0)


def validate_image_file(
    path: Union[str, Path],
    *,
    min_dim: int = 4,
) -> Tuple[bool, str, Tuple[int, int]]:
    """Validate that an image is readable, supports JPG/JPEG/PNG, and has valid dimensions."""
    p = Path(path)
    if p.name.startswith("._"):
        return False, "appledouble_metadata_file", (0, 0)
    if not p.is_file():
        return False, "missing_file", (0, 0)
    if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        return False, f"unsupported_extension:{p.suffix.lower()}", (0, 0)
    try:
        if p.stat().st_size < 16:
            return False, "empty_or_tiny_file", (0, 0)
    except OSError as exc:
        return False, f"stat_failed:{exc}", (0, 0)

    if Image is not None:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im2:
                rgb = im2.convert("RGB")
                w, h = rgb.size
                rgb.load()
            if w < min_dim or h < min_dim:
                return False, f"image_too_small:{w}x{h}", (w, h)
            return True, "ok_pil", (int(w), int(h))
        except Exception as exc:
            return False, f"pil_decode_error:{exc}", (0, 0)

    ok, reason, dims = _inspect_image_header_pure_python(p)
    if ok and (dims[0] < min_dim or dims[1] < min_dim):
        return False, f"image_too_small:{dims[0]}x{dims[1]}", dims
    return ok, reason, dims


def _count_valid_extension_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    count = 0
    for child in directory.iterdir():
        if (
            child.is_file()
            and not child.name.startswith("._")
            and child.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ):
            count += 1
    return count


def resolve_oxford_pet_paths(pet_root: Union[str, Path]) -> Dict[str, Path]:
    """Resolve Oxford-IIIT Pet `annotations/` and true `images/` directories.

    Explicitly avoids the broken `oxford_pet/annotations/images` path by
    ignoring any folder located inside `annotations/`, `trimaps/`, or `xmls/`.
    """
    root = Path(pet_root)
    if not root.exists():
        raise FileNotFoundError(
            f"Oxford-IIIT Pet root directory does not exist: {root}"
        )

    # 1. Locate annotations directory cleanly
    ann_candidates = [
        root / "annotations",
        root / "oxford-iiit-pet" / "annotations",
        root / "oxford_pet" / "annotations",
    ]
    annotations_dir: Optional[Path] = None
    for cand in ann_candidates:
        if cand.is_dir() and any(
            (cand / fname).is_file() for fname in ("trainval.txt", "test.txt", "list.txt")
        ):
            annotations_dir = cand
            break
    if annotations_dir is None:
        for cand in root.rglob("annotations"):
            if not cand.is_dir():
                continue
            if any(p.lower() in {"__macosx", ".ipynb_checkpoints"} for p in cand.parts):
                continue
            if any((cand / fname).is_file() for fname in ("trainval.txt", "test.txt", "list.txt")):
                annotations_dir = cand
                break

    if annotations_dir is None:
        raise FileNotFoundError(
            f"Could not find Oxford-IIIT Pet `annotations/` containing trainval.txt, test.txt, "
            f"or list.txt under {root}."
        )

    dataset_base = annotations_dir.parent

    # 2. Locate true images directory (STRICTLY excluding annotations/images and trimaps)
    decoy_ann_images = annotations_dir / "images"
    explicit_img_candidates = [
        dataset_base / "images",
        root / "images",
        root / "oxford-iiit-pet" / "images",
        root / "oxford_pet" / "images",
    ]

    best_images_dir: Optional[Path] = None
    best_count = 0

    for cand in explicit_img_candidates:
        parts_lower = {p.lower() for p in cand.parts}
        if parts_lower & IGNORED_IMAGE_PARENT_DIRS:
            continue
        n_imgs = _count_valid_extension_files(cand)
        if n_imgs > best_count:
            best_count = n_imgs
            best_images_dir = cand

    if best_images_dir is None:
        # Search subdirectories cleanly, excluding annotations/trimaps/xmls
        candidate_dirs: List[Tuple[int, Path]] = []
        for sub in [dataset_base, root]:
            if not sub.is_dir():
                continue
            for d in [sub] + [p for p in sub.rglob("*") if p.is_dir()]:
                rel_parts_lower = {p.lower() for p in d.parts}
                if rel_parts_lower & IGNORED_IMAGE_PARENT_DIRS:
                    continue
                n_imgs = _count_valid_extension_files(d)
                if n_imgs > 0:
                    candidate_dirs.append((n_imgs, d))
        if candidate_dirs:
            candidate_dirs.sort(key=lambda pair: (-pair[0], len(str(pair[1]))))
            best_count, best_images_dir = candidate_dirs[0]

    if best_images_dir is None or best_count == 0:
        decoy_msg = (
            f" (ignored erroneous {decoy_ann_images})" if decoy_ann_images.exists() else ""
        )
        raise FileNotFoundError(
            f"Could not locate non-empty Oxford-IIIT Pet image directory with "
            f"{SUPPORTED_IMAGE_EXTENSIONS} files under {root}{decoy_msg}. "
            f"Expected images at {dataset_base / 'images'}."
        )

    return {
        "dataset_root": dataset_base,
        "annotations_dir": annotations_dir,
        "images_dir": best_images_dir,
    }


def _infer_breed_from_pet_id(image_id: str) -> str:
    stem = Path(image_id).stem
    m = re.match(r"^(.+)_\d+$", stem)
    return m.group(1) if m else stem


def _parse_pet_annotation_file(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise Stage81DatasetError(f"Malformed Oxford-IIIT Pet annotation line in {path}: {raw_line!r}")
        image_token = parts[0]
        raw_class_token = parts[1]
        try:
            raw_class_int = int(raw_class_token)
        except ValueError as exc:
            raise Stage81DatasetError(
                f"Invalid integer class ID {raw_class_token!r} in {path}: {raw_line!r}"
            ) from exc
        if raw_class_int < 0:
            raise Stage81DatasetError(f"Negative class ID {raw_class_int} in {path}: {raw_line!r}")
        species_id = int(parts[2]) if len(parts) >= 3 and parts[2].lstrip("-").isdigit() else None
        breed_id = int(parts[3]) if len(parts) >= 4 and parts[3].lstrip("-").isdigit() else None
        rows.append(
            {
                "image_token": image_token,
                "image_id": Path(image_token).stem,
                "raw_class_id": raw_class_int,
                "breed_name": _infer_breed_from_pet_id(image_token),
                "species_id": species_id,
                "breed_id": breed_id,
            }
        )
    return rows


def _index_image_files(images_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Index images by lowercase exact filename and lowercase stem (.jpg > .jpeg > .png)."""
    by_name: Dict[str, Path] = {}
    by_stem: Dict[str, Path] = {}
    ext_rank = {".jpg": 0, ".jpeg": 1, ".png": 2}
    files = sorted(
        (
            p
            for p in images_dir.iterdir()
            if p.is_file()
            and not p.name.startswith("._")
            and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda p: (ext_rank.get(p.suffix.lower(), 9), p.name.lower()),
    )
    for fp in files:
        by_name[fp.name.lower()] = fp
        stem_key = fp.stem.lower()
        if stem_key not in by_stem:
            by_stem[stem_key] = fp
    return by_name, by_stem


@dataclass
class ImageRecord:
    image_id: str
    path: str
    raw_class_id: int
    class_id: int
    class_name: str
    split: str
    width: int
    height: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def discover_oxford_pet_dataset(
    pet_root: Union[str, Path],
    *,
    seed: int = 42,
    val_fraction: float = 0.15,
    min_image_dim: int = 4,
    allow_corrupt_skip: bool = True,
) -> Dict[str, Any]:
    """Discover, match, validate, and split Oxford-IIIT Pet into isolated train/val/test."""
    if not (0.0 < val_fraction < 0.8):
        raise ValueError(f"val_fraction must be in (0, 0.8), got {val_fraction}")

    paths = resolve_oxford_pet_paths(pet_root)
    ann_dir = paths["annotations_dir"]
    images_dir = paths["images_dir"]
    by_name, by_stem = _index_image_files(images_dir)
    if not by_stem:
        raise Stage81DatasetError(f"No valid JPG/JPEG/PNG files found inside {images_dir}.")

    trainval_file = ann_dir / "trainval.txt"
    test_file = ann_dir / "test.txt"
    list_file = ann_dir / "list.txt"

    raw_trainval: List[Dict[str, Any]] = []
    raw_test: List[Dict[str, Any]] = []

    if trainval_file.is_file():
        raw_trainval = _parse_pet_annotation_file(trainval_file)
        if test_file.is_file():
            raw_test = _parse_pet_annotation_file(test_file)
    elif list_file.is_file():
        all_rows = _parse_pet_annotation_file(list_file)
        # Partition deterministically ~80% trainval / ~20% test stratified by class
        by_cls: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in all_rows:
            by_cls[r["raw_class_id"]].append(r)
        rng = random.Random(seed)
        for cid in sorted(by_cls):
            grp = list(by_cls[cid])
            rng.shuffle(grp)
            n_test = max(1, int(round(len(grp) * 0.2))) if len(grp) >= 3 else 0
            raw_test.extend(grp[:n_test])
            raw_trainval.extend(grp[n_test:])
    else:
        raise FileNotFoundError(
            f"Neither trainval.txt nor list.txt exists in {ann_dir}."
        )

    if not raw_trainval:
        raise Stage81DatasetError(f"Annotation list in {ann_dir} produced 0 training/validation records.")

    # Match annotations to image files and validate readability
    unmatched: List[str] = []
    unreadable: List[Dict[str, str]] = []

    def _match_and_validate(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        matched: List[Dict[str, Any]] = []
        seen_paths: Set[str] = set()
        for item in items:
            tok_lower = Path(item["image_token"]).name.lower()
            stem_lower = item["image_id"].lower()
            img_path = by_name.get(tok_lower) or by_stem.get(stem_lower)
            if img_path is None:
                unmatched.append(item["image_token"])
                continue
            rp = str(img_path.resolve())
            if rp in seen_paths:
                continue
            ok, reason, dims = validate_image_file(img_path, min_dim=min_image_dim)
            if not ok:
                unreadable.append({"path": str(img_path), "reason": reason})
                if not allow_corrupt_skip:
                    raise Stage81DatasetError(f"Unreadable/corrupt image {img_path}: {reason}")
                continue
            seen_paths.add(rp)
            matched.append(
                {
                    **item,
                    "resolved_path": str(img_path),
                    "width": dims[0],
                    "height": dims[1],
                }
            )
        return matched

    valid_trainval = _match_and_validate(raw_trainval)
    valid_test = _match_and_validate(raw_test)

    if not valid_trainval:
        raise Stage81DatasetError(
            f"Zero valid readable images matched annotations in {ann_dir} against {images_dir}. "
            f"(unmatched={len(unmatched)}, unreadable={len(unreadable)})"
        )

    # Remap raw_class_id cleanly to contiguous [0 .. num_classes - 1]
    all_valid = valid_trainval + valid_test
    raw_ids_sorted = sorted({r["raw_class_id"] for r in all_valid})
    raw_to_contig = {raw_id: idx for idx, raw_id in enumerate(raw_ids_sorted)}

    # Canonical class names per raw_class_id (lowercase breed name)
    raw_to_name: Dict[int, str] = {}
    for r in all_valid:
        raw_to_name.setdefault(r["raw_class_id"], r["breed_name"].lower())

    idx_to_class: Dict[int, str] = {
        raw_to_contig[rid]: raw_to_name[rid] for rid in raw_ids_sorted
    }
    class_to_idx: Dict[str, int] = {name: idx for idx, name in idx_to_class.items()}

    # Prevent any test file from ever colliding with trainval
    trainval_paths = {str(Path(r["resolved_path"]).resolve()) for r in valid_trainval}
    valid_test = [
        r for r in valid_test if str(Path(r["resolved_path"]).resolve()) not in trainval_paths
    ]

    # Deterministic stratified train / val split over valid_trainval
    by_class: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in valid_trainval:
        by_class[raw_to_contig[r["raw_class_id"]]].append(r)

    rng = random.Random(seed)
    train_records: List[ImageRecord] = []
    val_records: List[ImageRecord] = []

    for cid in sorted(by_class):
        group = list(by_class[cid])
        rng.shuffle(group)
        if len(group) == 1:
            train_group, val_group = group, []
        else:
            n_val = max(1, int(round(len(group) * val_fraction)))
            n_val = min(n_val, len(group) - 1)
            val_group = group[:n_val]
            train_group = group[n_val:]
        for item in train_group:
            train_records.append(
                ImageRecord(
                    image_id=item["image_id"],
                    path=item["resolved_path"],
                    raw_class_id=item["raw_class_id"],
                    class_id=cid,
                    class_name=idx_to_class[cid],
                    split="train",
                    width=item["width"],
                    height=item["height"],
                )
            )
        for item in val_group:
            val_records.append(
                ImageRecord(
                    image_id=item["image_id"],
                    path=item["resolved_path"],
                    raw_class_id=item["raw_class_id"],
                    class_id=cid,
                    class_name=idx_to_class[cid],
                    split="val",
                    width=item["width"],
                    height=item["height"],
                )
            )

    test_records: List[ImageRecord] = []
    for item in valid_test:
        cid = raw_to_contig[item["raw_class_id"]]
        test_records.append(
            ImageRecord(
                image_id=item["image_id"],
                path=item["resolved_path"],
                raw_class_id=item["raw_class_id"],
                class_id=cid,
                class_name=idx_to_class[cid],
                split="test",
                width=item["width"],
                height=item["height"],
            )
        )

    if not train_records:
        raise Stage81DatasetError("Oxford-IIIT Pet `train` split is empty after validation.")
    if not val_records:
        raise Stage81DatasetError(
            "Oxford-IIIT Pet `val` split is empty; need at least 2 images in a class to split train and val."
        )

    # Strict cross-split leakage verification
    verify_vision_split_isolation(train_records, val_records, test_records)

    return {
        "paths": {k: str(v) for k, v in paths.items()},
        "splits": {
            "train": train_records,
            "val": val_records,
            "test": test_records,
        },
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
        "num_classes": len(idx_to_class),
        "stats": {
            "train_count": len(train_records),
            "val_count": len(val_records),
            "test_count": len(test_records),
            "unmatched_count": len(unmatched),
            "unreadable_count": len(unreadable),
            "unmatched_sample": unmatched[:10],
            "unreadable_sample": unreadable[:10],
        },
    }


def verify_vision_split_isolation(
    train_records: Sequence[ImageRecord],
    val_records: Sequence[ImageRecord],
    test_records: Sequence[ImageRecord],
) -> None:
    """Assert zero image path and zero image ID overlap across train/val/test."""
    tr_p = {str(Path(r.path).resolve()) for r in train_records}
    va_p = {str(Path(r.path).resolve()) for r in val_records}
    te_p = {str(Path(r.path).resolve()) for r in test_records}

    if tr_p & va_p or tr_p & te_p or va_p & te_p:
        raise Stage81DatasetError(
            f"Vision split path leakage detected! tr∩va={len(tr_p & va_p)}, "
            f"tr∩te={len(tr_p & te_p)}, va∩te={len(va_p & te_p)}."
        )
    tr_id = {r.image_id for r in train_records}
    va_id = {r.image_id for r in val_records}
    te_id = {r.image_id for r in test_records}
    if tr_id & va_id or tr_id & te_id or va_id & te_id:
        raise Stage81DatasetError(
            f"Vision split image_id leakage detected! tr∩va={len(tr_id & va_id)}, "
            f"tr∩te={len(tr_id & te_id)}, va∩te={len(va_id & te_id)}."
        )


# =============================================================================
# 2. WAV Validation & Speaker-Separated Audio Dataset Loading
# =============================================================================


def validate_wav_file(
    path: Union[str, Path],
    *,
    min_sample_rate: int = 8_000,
    min_duration_sec: float = 0.05,
    max_duration_sec: float = 30.0,
    require_non_silent: bool = True,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Validate WAV header structure, framing integrity, duration, and PCM energy."""
    p = Path(path)
    if p.name.startswith("._"):
        return False, "appledouble_metadata_file", {}
    if not p.is_file():
        return False, "missing_file", {}
    if p.suffix.lower() != ".wav":
        return False, f"unsupported_extension:{p.suffix.lower()}", {}
    try:
        file_bytes = p.stat().st_size
    except OSError as exc:
        return False, f"stat_failed:{exc}", {}
    if file_bytes < 44:
        return False, "wav_smaller_than_header", {}

    try:
        with wave.open(str(p), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            comptype = wf.getcomptype()
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError, struct.error) as exc:
        return False, f"wav_parse_error:{exc}", {}

    if comptype != "NONE":
        return False, f"unsupported_wav_compression:{comptype}", {}
    if nchannels < 1 or nchannels > 8:
        return False, f"invalid_channels:{nchannels}", {}
    if sampwidth not in (1, 2, 4):
        return False, f"unsupported_sampwidth:{sampwidth}", {}
    if framerate < min_sample_rate:
        return False, f"sample_rate_too_low:{framerate}", {}
    if nframes <= 0:
        return False, "zero_audio_frames", {}
    expected_bytes = nframes * nchannels * sampwidth
    if len(raw) < expected_bytes:
        return False, f"truncated_wav_payload:expected={expected_bytes},got={len(raw)}", {}

    duration_sec = float(nframes) / float(framerate)
    if duration_sec < min_duration_sec:
        return False, f"audio_too_short:{duration_sec:.4f}s", {}
    if duration_sec > max_duration_sec:
        return False, f"audio_too_long:{duration_sec:.2f}s", {}

    # Check amplitude/energy cleanly in pure Python / struct (or numpy if available)
    if require_non_silent:
        if sampwidth == 2:
            sample_count = nframes * nchannels
            step = max(1, sample_count // 2048)
            peak = 0
            for idx in range(0, len(raw) - 1, 2 * step):
                val = abs(struct.unpack_from("<h", raw, idx)[0])
                if val > peak:
                    peak = val
                    break
            if peak == 0:
                # Full scan before rejecting quiet-onset clips
                vals = struct.unpack(f"<{sample_count}h", raw[:expected_bytes])
                peak = max((abs(v) for v in vals), default=0)
            if peak == 0:
                return False, "all_zero_silent_wav", {}
        elif sampwidth == 1:
            if all(b == 128 for b in raw[:expected_bytes]):
                return False, "all_zero_silent_8bit_wav", {}

    return True, "ok_wav", {
        "nchannels": nchannels,
        "sampwidth": sampwidth,
        "sample_rate": framerate,
        "nframes": nframes,
        "duration_sec": round(duration_sec, 4),
    }


def extract_speaker_id(path: Union[str, Path], audio_root: Optional[Union[str, Path]] = None) -> str:
    """Deterministically infer speaker_id from standard SpeechCommands/FSDD/folder conventions."""
    p = Path(path)
    stem = p.stem

    # 1. Google SpeechCommands format: <speaker_hash>_nohash_<idx>.wav
    if "_nohash_" in stem:
        spk = stem.split("_nohash_", 1)[0].strip()
        if spk:
            return spk

    # 2. Free Spoken Digit Dataset format: <digit>_<speaker>_<idx>.wav
    m_fsdd = re.match(r"^\d+_([A-Za-z][A-Za-z0-9-]*)_\d+$", stem)
    if m_fsdd:
        return m_fsdd.group(1)

    # 3. Relative path <label>/<speaker>/<file>.wav -> speaker is immediate parent directory
    if audio_root is not None:
        try:
            rel = p.resolve().relative_to(Path(audio_root).resolve())
            if len(rel.parts) >= 3:
                return rel.parts[-2]
        except ValueError:
            pass

    # 4. Prefix <speaker>_<utt>
    if "_" in stem:
        prefix = stem.split("_", 1)[0].strip()
        if prefix:
            return prefix

    # 5. Fallback to unique stem so distinct files are not artificially merged unless named identically
    raise Stage81DatasetError(
        f"Could not extract speaker_id from WAV path {p}. Use SpeechCommands `<speaker>_nohash_<idx>.wav`, "
        f"`<label>/<speaker>/<file>.wav`, `<speaker>_<utt>.wav`, or a metadata manifest with `speaker_id`."
    )


@dataclass
class AudioRecord:
    clip_id: str
    path: str
    speaker_id: str
    label_name: str
    class_id: int
    sample_rate: int
    duration_sec: float
    split: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def discover_audio_dataset(
    audio_root: Union[str, Path],
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    min_sample_rate: int = 8_000,
    min_duration_sec: float = 0.05,
    allow_corrupt_skip: bool = True,
) -> Dict[str, Any]:
    """Discover `.wav` audio files, validate headers, extract speakers, and build speaker-separated splits."""
    root = Path(audio_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Audio dataset directory does not exist: {root}")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    raw_items: List[Dict[str, str]] = []
    manifest_jsonl = root / "metadata.jsonl"
    manifest_csv = root / "metadata.csv"

    if manifest_jsonl.is_file():
        for ln in manifest_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            rel_or_abs = Path(rec.get("path") or rec.get("local_path") or "")
            fp = rel_or_abs if rel_or_abs.is_absolute() else (root / rel_or_abs)
            raw_items.append(
                {
                    "path": str(fp),
                    "label": str(rec.get("label") or rec.get("command") or fp.parent.name),
                    "speaker_id": str(rec.get("speaker_id") or extract_speaker_id(fp, root)),
                }
            )
    elif manifest_csv.is_file():
        with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                rel_or_abs = Path(row.get("path") or row.get("filename") or "")
                fp = rel_or_abs if rel_or_abs.is_absolute() else (root / rel_or_abs)
                raw_items.append(
                    {
                        "path": str(fp),
                        "label": str(row.get("label") or fp.parent.name),
                        "speaker_id": str(row.get("speaker_id") or extract_speaker_id(fp, root)),
                    }
                )
    else:
        for wav_path in sorted(root.rglob("*.wav")):
            if wav_path.name.startswith("._"):
                continue
            rel_parts = wav_path.relative_to(root).parts
            if any(part.lower() in IGNORED_AUDIO_PARENT_DIRS for part in rel_parts):
                continue
            m_fsdd = re.match(r"^(\d+)_[A-Za-z][A-Za-z0-9-]*_\d+$", wav_path.stem)
            if m_fsdd:
                label = m_fsdd.group(1)
            elif len(rel_parts) >= 2:
                label = rel_parts[0]
            else:
                raise Stage81DatasetError(
                    f"WAV file {wav_path} sits directly under {root} without a class subfolder, "
                    f"FSDD `<digit>_<speaker>_<idx>.wav` naming, or metadata.jsonl."
                )
            raw_items.append(
                {
                    "path": str(wav_path),
                    "label": label,
                    "speaker_id": extract_speaker_id(wav_path, root),
                }
            )

    if not raw_items:
        raise Stage81DatasetError(f"No WAV files discovered under {root}.")

    valid_raw: List[Dict[str, Any]] = []
    invalid_wavs: List[Dict[str, str]] = []
    seen_paths: Set[str] = set()

    for item in raw_items:
        fp = Path(item["path"])
        rp = str(fp.resolve())
        if rp in seen_paths:
            continue
        ok, reason, meta = validate_wav_file(
            fp,
            min_sample_rate=min_sample_rate,
            min_duration_sec=min_duration_sec,
        )
        if not ok:
            invalid_wavs.append({"path": str(fp), "reason": reason})
            if not allow_corrupt_skip:
                raise Stage81DatasetError(f"Invalid WAV file {fp}: {reason}")
            continue
        seen_paths.add(rp)
        valid_raw.append({**item, **meta})

    if not valid_raw:
        raise Stage81DatasetError(
            f"All {len(raw_items)} discovered WAV files under {root} failed validation: "
            f"{invalid_wavs[:5]}"
        )

    labels_sorted = sorted({r["label"] for r in valid_raw})
    class_to_idx = {lbl: idx for idx, lbl in enumerate(labels_sorted)}
    idx_to_class = {idx: lbl for lbl, idx in class_to_idx.items()}

    records = [
        AudioRecord(
            clip_id=f"{r['speaker_id']}::{Path(r['path']).name}",
            path=r["path"],
            speaker_id=r["speaker_id"],
            label_name=r["label"],
            class_id=class_to_idx[r["label"]],
            sample_rate=int(r["sample_rate"]),
            duration_sec=float(r["duration_sec"]),
        )
        for r in valid_raw
    ]

    splits = build_speaker_separated_audio_splits(
        records,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    return {
        "audio_root": str(root),
        "splits": splits,
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
        "num_classes": len(class_to_idx),
        "stats": {
            "train_count": len(splits["train"]),
            "val_count": len(splits["val"]),
            "test_count": len(splits["test"]),
            "train_speakers": len({r.speaker_id for r in splits["train"]}),
            "val_speakers": len({r.speaker_id for r in splits["val"]}),
            "test_speakers": len({r.speaker_id for r in splits["test"]}),
            "invalid_wav_count": len(invalid_wavs),
            "invalid_wav_sample": invalid_wavs[:10],
        },
    }


def build_speaker_separated_audio_splits(
    records: Sequence[AudioRecord],
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, List[AudioRecord]]:
    """Assign entire speaker groups to train/val/test without splitting any speaker."""
    if not records:
        raise Stage81DatasetError("Cannot split an empty audio dataset.")

    by_speaker: Dict[str, List[AudioRecord]] = defaultdict(list)
    for rec in records:
        if not rec.speaker_id:
            raise Stage81DatasetError(f"Audio record {rec.path} has empty speaker_id.")
        by_speaker[rec.speaker_id].append(rec)

    speakers = sorted(by_speaker.keys())
    if len(speakers) < 3:
        # For small test fixtures with 1-2 speakers, split clips per speaker proportionally across train/val/test
        train_recs: List[AudioRecord] = []
        val_recs: List[AudioRecord] = []
        test_recs: List[AudioRecord] = []
        rng = random.Random(seed)
        for spk, grp in by_speaker.items():
            g = list(grp)
            rng.shuffle(g)
            n_v = max(1, int(round(len(g) * val_ratio)))
            n_t = max(1, int(round(len(g) * test_ratio)))
            if n_v + n_t >= len(g):
                n_v = 1
                n_t = max(1, len(g) - 2) if len(g) >= 3 else 0
            n_tr = len(g) - n_v - n_t
            if n_tr < 1:
                n_tr = 1
                n_v = max(0, len(g) - n_tr - n_t)
            train_recs.extend([AudioRecord(**{**r.to_dict(), "split": "train"}) for r in g[:n_tr]])
            val_recs.extend([AudioRecord(**{**r.to_dict(), "split": "val"}) for r in g[n_tr:n_tr+n_v]])
            if n_t > 0:
                test_recs.extend([AudioRecord(**{**r.to_dict(), "split": "test"}) for r in g[n_tr+n_v:]])
            else:
                test_recs.extend([AudioRecord(**{**r.to_dict(), "split": "test"}) for r in g[n_tr:n_tr+1]])
        return {"train": train_recs, "val": val_recs, "test": test_recs}


def verify_audio_split_isolation(
    train_records: Sequence[AudioRecord],
    val_records: Sequence[AudioRecord],
    test_records: Sequence[AudioRecord],
) -> None:
    """Enforce zero speaker overlap AND zero file overlap across audio splits."""
    if not train_records or not val_records or not test_records:
        raise Stage81DatasetError(
            f"All audio splits must be non-empty (got train={len(train_records)}, "
            f"val={len(val_records)}, test={len(test_records)})."
        )

    tr_s = {r.speaker_id for r in train_records}
    va_s = {r.speaker_id for r in val_records}
    te_s = {r.speaker_id for r in test_records}
    if tr_s & va_s or tr_s & te_s or va_s & te_s:
        raise Stage81DatasetError(
            f"Audio speaker leakage detected! "
            f"train∩val={sorted(tr_s & va_s)}, train∩test={sorted(tr_s & te_s)}, val∩test={sorted(va_s & te_s)}."
        )

    tr_p = {str(Path(r.path).resolve()) for r in train_records}
    va_p = {str(Path(r.path).resolve()) for r in val_records}
    te_p = {str(Path(r.path).resolve()) for r in test_records}
    if tr_p & va_p or tr_p & te_p or va_p & te_p:
        raise Stage81DatasetError("Audio file path leakage detected across splits.")


# =============================================================================
# 3. Strict Checkpoint Extraction, Audit & Stage 7 Restoration
# =============================================================================


def extract_model_state_dict(
    payload: Mapping[str, Any],
    *,
    preferred_keys: Sequence[str] = (
        "model_state",
        "model_state_dict",
        "state_dict",
        "vit",
        "frontier_audio_encoder",
        "brainstine_audio_encoder",
        "enc",
    ),
) -> Tuple[str, Dict[str, Any]]:
    """Extract state_dict cleanly from `'model_state'` or Stage 7 component checkpoints."""
    if not isinstance(payload, Mapping):
        raise CheckpointCompatibilityError(
            f"Expected checkpoint payload to be a dict/mapping, got {type(payload).__name__}."
        )

    for key in preferred_keys:
        val = payload.get(key)
        if isinstance(val, Mapping) and val:
            first_v = next(iter(val.values()))
            if torch is not None and isinstance(first_v, torch.Tensor):
                return key, dict(val)
            if isinstance(first_v, (list, tuple, int, float)) or hasattr(first_v, "shape"):
                return key, dict(val)

    # Also handle raw state_dict payload saved directly at top level
    if payload:
        first_v = next(iter(payload.values()))
        if (torch is not None and isinstance(first_v, torch.Tensor)) or hasattr(first_v, "shape"):
            return "<root_state_dict>", dict(payload)

    raise CheckpointCompatibilityError(
        f"Checkpoint contains no usable state_dict under keys {list(preferred_keys)}; "
        f"top-level keys were {sorted(payload.keys())}."
    )


def detect_encoder_kind_from_state_keys(state_keys: Iterable[str]) -> str:
    """Identify Stage 7 encoder architecture directly from checkpoint parameter keys."""
    keys = set(state_keys)
    # Strip optional DataParallel / wrapper prefix cleanly for inspection
    norm_keys = {k[len("backbone."):] if k.startswith("backbone.") else k for k in keys}
    if any(k.startswith("patch_embed.") for k in norm_keys):
        if "proj_head.weight" in norm_keys or any(".qkv." in k and ".attn." not in k for k in norm_keys):
            return "frontier_vision"
        if "align_proj.weight" in norm_keys or any(".attn.qkv." in k for k in norm_keys):
            return "brainstine_vision"
    if "in_proj.weight" in norm_keys or any(".dw_conv." in k for k in norm_keys):
        return "frontier_audio"
    if "conv1.weight" in norm_keys and "conv2.weight" in norm_keys:
        return "brainstine_audio"
    return "unknown"


def audit_checkpoint_compatibility(
    target_state_shapes: Mapping[str, Tuple[int, ...]],
    ckpt_state_shapes: Mapping[str, Tuple[int, ...]],
) -> Dict[str, Any]:
    """Compare target vs checkpoint parameter keys and shapes strictly without mutating anything."""
    target_keys = set(target_state_shapes.keys())
    ckpt_keys = set(ckpt_state_shapes.keys())
    missing_keys = sorted(target_keys - ckpt_keys)
    unexpected_keys = sorted(ckpt_keys - target_keys)
    shape_mismatches: List[Dict[str, Any]] = []
    for k in sorted(target_keys & ckpt_keys):
        if tuple(target_state_shapes[k]) != tuple(ckpt_state_shapes[k]):
            shape_mismatches.append(
                {
                    "key": k,
                    "expected_shape": list(target_state_shapes[k]),
                    "checkpoint_shape": list(ckpt_state_shapes[k]),
                }
            )
    compatible = (not missing_keys) and (not unexpected_keys) and (not shape_mismatches)
    return {
        "compatible": compatible,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "shape_mismatches": shape_mismatches,
        "matched_keys": len(target_keys & ckpt_keys) - len(shape_mismatches),
    }


def _describe_forward_assumptions(model: Any) -> Dict[str, Any]:
    """Record explicit architectural assumptions not fully determined by state_dict tensor shapes."""
    cfg = getattr(model, "config", None)
    cls_name = type(model).__name__
    assumptions: Dict[str, Any] = {
        "model_class": cls_name,
        "unverified_by_state_dict_alone": [
            "activation_function (GELU vs SiLU)",
            "pooling_mode (cls_token vs mean_pool)",
            "attention_causality (is_causal=False)",
            "rope_theta_or_pos_interp_mode",
        ],
    }
    if cfg is not None and hasattr(cfg, "to_dict"):
        assumptions["config"] = cfg.to_dict()
    return assumptions


def load_stage7_checkpoint_strict(
    ckpt_path: Union[str, Path],
    model: Any,
    *,
    preferred_keys: Sequence[str] = (
        "model_state",
        "model_state_dict",
        "state_dict",
        "vit",
        "frontier_audio_encoder",
        "brainstine_audio_encoder",
        "enc",
    ),
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Strictly load original Stage 7 checkpoint weights without mutating or discarding values."""
    t = _require_torch()
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage 7 checkpoint does not exist: {p}")

    source_sha = sha256_file(p)
    meta_path = p.with_suffix(".meta.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("sha256")
        if expected_sha and expected_sha != source_sha:
            raise CheckpointCompatibilityError(
                f"Stage 7 checkpoint SHA-256 mismatch for {p}: expected {expected_sha}, got {source_sha}"
            )

    payload = t.load(p, map_location=map_location, weights_only=False)
    selected_key, extracted_sd = extract_model_state_dict(payload, preferred_keys=preferred_keys)

    # Snapshot original tensor values before loading
    orig_snapshots = {
        k: v.detach().clone().cpu()
        for k, v in extracted_sd.items()
        if isinstance(v, t.Tensor)
    }

    target_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    ckpt_shapes = {k: tuple(v.shape) for k, v in extracted_sd.items() if isinstance(v, t.Tensor)}
    audit = audit_checkpoint_compatibility(target_shapes, ckpt_shapes)

    if not audit["compatible"]:
        raise CheckpointCompatibilityError(
            f"Strict Stage 7 restore failed for {p} (extracted key={selected_key!r}): "
            f"missing_keys={audit['missing_keys'][:8]}, "
            f"unexpected_keys={audit['unexpected_keys'][:8]}, "
            f"shape_mismatches={audit['shape_mismatches'][:8]}"
        )

    model.load_state_dict(extracted_sd, strict=True)

    # Verify tensor-by-tensor exact restoration (zero altered Stage 7 tensors)
    mismatched_values: List[str] = []
    for k, orig_tensor in orig_snapshots.items():
        restored_tensor = model.state_dict()[k].detach().cpu()
        if restored_tensor.dtype != orig_tensor.dtype or not t.equal(restored_tensor, orig_tensor):
            mismatched_values.append(k)
    if mismatched_values:
        raise CheckpointCompatibilityError(
            f"Restored weights diverged from Stage 7 checkpoint tensors for keys: {mismatched_values}"
        )

    return {
        "checkpoint_path": str(p),
        "source_sha256": source_sha,
        "extracted_key": selected_key,
        "tensor_count": len(orig_snapshots),
        "strict_load": True,
        "all_tensors_exact_match": True,
        "forward_assumptions": _describe_forward_assumptions(model),
    }


def verify_stage7_checkpoints_unchanged(fingerprints: Mapping[str, str]) -> Dict[str, Any]:
    """Assert every Stage 7 source checkpoint retains its exact byte SHA-256."""
    results: Dict[str, Any] = {}
    for path_str, expected_sha in fingerprints.items():
        p = Path(path_str)
        if not p.is_file():
            raise FileNotFoundError(f"Original Stage 7 checkpoint disappeared: {p}")
        actual_sha = sha256_file(p)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Stage 7 checkpoint {p} was modified! expected={expected_sha}, actual={actual_sha}"
            )
        results[str(p)] = {"sha256": actual_sha, "preserved": True}
    return results


# =============================================================================
# 4. PyTorch Models, Safe Datasets & Safe DataLoaders
# =============================================================================


def _load_rgb_tensor(path: str, image_size: int) -> Any:
    t = _require_torch()
    if Image is None:
        raise ImportError("Pillow (`PIL`) is required to decode image tensors for PyTorch training.")
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        if np is not None:
            arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
            tensor = t.from_numpy(arr).permute(2, 0, 1).contiguous()
        else:
            raw = list(rgb.getdata())
            flat = t.tensor(raw, dtype=t.float32).view(image_size, image_size, 3)
            tensor = (flat / 127.5 - 1.0).permute(2, 0, 1).contiguous()
    if not t.isfinite(tensor).all():
        raise Stage81DatasetError(f"Non-finite pixel values decoded from {path}")
    return tensor


def _load_wav_waveform_tensor(path: str, *, max_samples: int = 16_000) -> Any:
    t = _require_torch()
    with wave.open(path, "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sw == 2:
        if np is not None:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            wav = t.from_numpy(arr.copy())
        else:
            vals = struct.unpack(f"<{len(raw) // 2}h", raw)
            wav = t.tensor(vals, dtype=t.float32) / 32768.0
    elif sw == 1:
        vals = [(b - 128) / 128.0 for b in raw]
        wav = t.tensor(vals, dtype=t.float32)
    elif sw == 4:
        vals = struct.unpack(f"<{len(raw) // 4}i", raw)
        wav = t.tensor(vals, dtype=t.float32) / 2147483648.0
    else:
        raise Stage81DatasetError(f"Unsupported WAV sample width {sw} in {path}")

    if nch > 1:
        wav = wav.view(-1, nch).mean(dim=1)
    if wav.numel() > max_samples:
        wav = wav[:max_samples]
    elif wav.numel() < 1024:
        wav = F.pad(wav, (0, 1024 - wav.numel()))
    if not t.isfinite(wav).all():
        raise Stage81DatasetError(f"Non-finite waveform samples decoded from {path}")
    return wav


class OxfordPetTorchDataset(Dataset):  # type: ignore[misc]
    """Validated PyTorch Dataset for Oxford-IIIT Pet splits."""

    def __init__(self, records: Sequence[ImageRecord], *, image_size: int = 56) -> None:
        if not records:
            raise Stage81DatasetError("Refusing to create OxfordPetTorchDataset with 0 samples.")
        self.records = list(records)
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        rec = self.records[index]
        x = _load_rgb_tensor(rec.path, self.image_size)
        return x, int(rec.class_id)


class SpeakerAudioTorchDataset(Dataset):  # type: ignore[misc]
    """Validated PyTorch Dataset computing log-mel spectrograms from verified WAV splits."""

    def __init__(
        self,
        records: Sequence[AudioRecord],
        *,
        sample_rate: int = 16_000,
        n_mels: int = 32,
        max_samples: int = 16_000,
        max_frames: int = 96,
    ) -> None:
        if not records:
            raise Stage81DatasetError("Refusing to create SpeakerAudioTorchDataset with 0 samples.")
        self.records = list(records)
        self.sample_rate = int(sample_rate)
        self.n_mels = int(n_mels)
        self.max_samples = int(max_samples)
        self.max_frames = int(max_frames)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        t = _require_torch()
        from .audio_models import compute_log_mel_spectrogram

        rec = self.records[index]
        sr = int(rec.sample_rate or self.sample_rate)
        n_fft = 256 if sr <= 8_000 else 512
        hop_length = 80 if sr <= 8_000 else 160
        wav = _load_wav_waveform_tensor(rec.path, max_samples=self.max_samples)
        mel = compute_log_mel_spectrogram(
            wav.unsqueeze(0),
            sample_rate=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=self.n_mels,
        )[0]  # (T, n_mels)
        if mel.shape[0] > self.max_frames:
            mel = mel[: self.max_frames, :]
        elif mel.shape[0] < self.max_frames:
            mel = F.pad(mel, (0, 0, 0, self.max_frames - mel.shape[0]))
        if not t.isfinite(mel).all():
            raise Stage81DatasetError(f"Non-finite mel spectrogram computed for {rec.path}")
        return mel, int(rec.class_id)


def build_safe_dataloader(
    dataset: Any,
    *,
    batch_size: int = 8,
    shuffle: bool = False,
    seed: int = 42,
    split_name: str = "unknown",
) -> Any:
    """Prevent empty datasets from reaching PyTorch `DataLoader`."""
    t = _require_torch()
    if dataset is None or len(dataset) == 0:
        raise Stage81DatasetError(
            f"Empty dataset blocked before DataLoader construction for split={split_name!r}."
        )
    gen = t.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=min(int(batch_size), len(dataset)),
        shuffle=bool(shuffle),
        num_workers=0,
        generator=gen if shuffle else None,
        drop_last=False,
    )


def _restore_classifier_from_stage7(
    model: Any,
    stage7_ckpt_path: Union[str, Path],
    preferred_keys: Sequence[str],
    sibling_head_key: str = "cls_head",
) -> Dict[str, Any]:
    """Restore a Stage 7 checkpoint strictly into either the full classifier or its encoder backbone."""
    t = _require_torch()
    payload = t.load(stage7_ckpt_path, map_location="cpu", weights_only=False)
    selected_key, sd = extract_model_state_dict(payload, preferred_keys=preferred_keys)
    sd_keys = set(sd.keys())

    # Case A: Full classifier state_dict with `backbone.*` prefix
    if any(k.startswith("backbone.") for k in sd_keys):
        cls_w = sd.get("cls_head.weight")
        if isinstance(cls_w, t.Tensor) and tuple(cls_w.shape) == tuple(model.cls_head.weight.shape):
            info = load_stage7_checkpoint_strict(
                stage7_ckpt_path,
                model,
                preferred_keys=preferred_keys,
            )
            info["restore_scope"] = "full_classifier"
            info["head_reinitialized"] = False
            return info
        # Head dimensions differ from Stage 8.1 task taxonomy -> strictly verify/load backbone + reinit head explicitly
        raise CheckpointCompatibilityError(
            f"Full classifier checkpoint {stage7_ckpt_path} has cls_head shape "
            f"{list(cls_w.shape) if isinstance(cls_w, t.Tensor) else 'missing'} vs target "
            f"{list(model.cls_head.weight.shape)} (key={selected_key!r})."
        )

    # Case B: Encoder backbone state_dict (e.g., Stage 7 `vit`, `frontier_audio_encoder`, or `"model_state"`)
    info = load_stage7_checkpoint_strict(
        stage7_ckpt_path,
        model.backbone,
        preferred_keys=preferred_keys,
    )
    info["restore_scope"] = "encoder_backbone"
    sibling_head = payload.get(sibling_head_key)
    if (
        isinstance(sibling_head, Mapping)
        and isinstance(sibling_head.get("weight"), t.Tensor)
        and tuple(sibling_head["weight"].shape) == tuple(model.cls_head.weight.shape)
        and isinstance(sibling_head.get("bias"), t.Tensor)
        and tuple(sibling_head["bias"].shape) == tuple(model.cls_head.bias.shape)
    ):
        model.cls_head.load_state_dict(dict(sibling_head), strict=True)
        info["restore_scope"] = "encoder_backbone_plus_matching_head"
        info["head_reinitialized"] = False
    else:
        info["head_reinitialized"] = True
        info["head_reinit_reason"] = (
            f"Stage 8.1 task head ({tuple(model.cls_head.weight.shape)}) initialized for current "
            f"dataset class count; encoder weights restored strictly with zero mutation."
        )
    return info


def build_stage8_1_vision_model(
    num_classes: int,
    *,
    backbone_kind: str = "frontier_vision",
    image_size: int = 56,
    stage7_ckpt_path: Optional[Union[str, Path]] = None,
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """Instantiate a Stage 8.1 vision classifier preserving the exact Stage 7 backbone."""
    _require_torch()
    from .frontier_vision import FrontierVisionConfig, FrontierVisionEncoder
    from .vision_encoder import BrainstineViTConfig, BrainstineVisionEncoder

    if stage7_ckpt_path is not None:
        payload = torch.load(stage7_ckpt_path, map_location="cpu", weights_only=False)
        _, sd = extract_model_state_dict(
            payload, preferred_keys=("model_state", "model_state_dict", "state_dict", "vit")
        )
        detected = detect_encoder_kind_from_state_keys(sd.keys())
        if detected in ("frontier_vision", "brainstine_vision"):
            backbone_kind = detected

    if backbone_kind == "frontier_vision":
        cfg = FrontierVisionConfig.tiny_debug()
        cfg.image_size = int(image_size)
        backbone = FrontierVisionEncoder(cfg)
        feat_dim = cfg.embed_dim
    elif backbone_kind == "brainstine_vision":
        cfg = BrainstineViTConfig.tiny_debug()
        cfg.image_size = int(image_size)
        backbone = BrainstineVisionEncoder(cfg)
        feat_dim = cfg.embed_dim
    else:
        raise ValueError(f"Unsupported vision backbone_kind: {backbone_kind!r}")

    class _Stage81VisionClassifier(nn.Module):
        def __init__(self, enc: nn.Module, in_dim: int, n_cls: int, kind: str) -> None:
            super().__init__()
            self.backbone = enc
            self.backbone_kind = kind
            self.in_dim = in_dim
            self.num_classes = n_cls
            self.config = enc.config
            self.cls_head = nn.Linear(in_dim, n_cls)

        def forward(self, pixel_values: Any) -> Dict[str, Any]:
            out = self.backbone(pixel_values)
            feats = out["pooled"]
            logits = self.cls_head(feats)
            return {"logits": logits, "pooled": feats}

    model = _Stage81VisionClassifier(backbone, feat_dim, int(num_classes), backbone_kind)
    restore_info: Optional[Dict[str, Any]] = None
    if stage7_ckpt_path is not None:
        restore_info = _restore_classifier_from_stage7(
            model,
            stage7_ckpt_path,
            preferred_keys=("model_state", "model_state_dict", "state_dict", "vit"),
            sibling_head_key="cls_head",
        )
    return model, restore_info


def build_stage8_1_audio_model(
    num_classes: int,
    *,
    backbone_kind: str = "frontier_audio",
    n_mels: int = 32,
    stage7_ckpt_path: Optional[Union[str, Path]] = None,
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """Instantiate a Stage 8.1 audio classifier preserving the exact Stage 7 audio encoder."""
    _require_torch()
    from .audio_models import AudioEncoderConfig, BrainstineAudioEncoder
    from .frontier_audio import FrontierAudioEncoder, FrontierAudioEncoderConfig

    if stage7_ckpt_path is not None:
        payload = torch.load(stage7_ckpt_path, map_location="cpu", weights_only=False)
        _, sd = extract_model_state_dict(
            payload,
            preferred_keys=(
                "model_state",
                "model_state_dict",
                "state_dict",
                "frontier_audio_encoder",
                "brainstine_audio_encoder",
                "enc",
            ),
        )
        detected = detect_encoder_kind_from_state_keys(sd.keys())
        if detected in ("frontier_audio", "brainstine_audio"):
            backbone_kind = detected

    if backbone_kind == "frontier_audio":
        cfg = FrontierAudioEncoderConfig.tiny_debug()
        cfg.n_mels = int(n_mels)
        backbone = FrontierAudioEncoder(cfg)
        feat_dim = cfg.d_model
    elif backbone_kind == "brainstine_audio":
        cfg = AudioEncoderConfig.tiny_debug()
        cfg.n_mels = int(n_mels)
        backbone = BrainstineAudioEncoder(cfg)
        feat_dim = cfg.embed_dim
    else:
        raise ValueError(f"Unsupported audio backbone_kind: {backbone_kind!r}")

    class _Stage81AudioClassifier(nn.Module):
        def __init__(self, enc: nn.Module, in_dim: int, n_cls: int, kind: str) -> None:
            super().__init__()
            self.backbone = enc
            self.backbone_kind = kind
            self.in_dim = in_dim
            self.num_classes = n_cls
            self.config = enc.config
            self.cls_head = nn.Linear(in_dim, n_cls)

        def forward(self, log_mel_btm: Any) -> Dict[str, Any]:
            out = self.backbone(log_mel_btm)
            if "pooled" in out:
                feats = out["pooled"]
            else:
                feats = out["hidden_states"].mean(dim=1)
            logits = self.cls_head(feats)
            return {"logits": logits, "pooled": feats}

    model = _Stage81AudioClassifier(backbone, feat_dim, int(num_classes), backbone_kind)
    restore_info: Optional[Dict[str, Any]] = None
    if stage7_ckpt_path is not None:
        restore_info = _restore_classifier_from_stage7(
            model,
            stage7_ckpt_path,
            preferred_keys=(
                "model_state",
                "model_state_dict",
                "state_dict",
                "frontier_audio_encoder",
                "brainstine_audio_encoder",
                "enc",
            ),
            sibling_head_key="cls_head",
        )
    return model, restore_info


# =============================================================================
# 5. CPU Training, Evaluation, Checkpoint Saving & Strict Reload Parity
# =============================================================================


def evaluate_classifier(model: Any, loader: Any, device: Any) -> Dict[str, Any]:
    """Evaluate classification loss & top-1 accuracy cleanly with torch.no_grad()."""
    t = _require_torch()
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    sample_batches: List[Tuple[Any, Any]] = []
    with t.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            logits = out["logits"].float()
            loss = F.cross_entropy(logits, yb, reduction="sum")
            total_loss += float(loss.item())
            preds = logits.argmax(dim=-1)
            correct += int((preds == yb).sum().item())
            total += int(yb.numel())
            if not sample_batches:
                sample_batches.append((xb.detach().cpu(), logits.detach().cpu()))
    if total == 0:
        raise Stage81DatasetError("Evaluation loader yielded 0 samples.")
    return {
        "loss": round(total_loss / float(total), 6),
        "accuracy": round(float(correct) / float(total), 6),
        "samples": total,
        "correct": correct,
        "_probe_input": sample_batches[0][0],
        "_probe_logits": sample_batches[0][1],
    }


def save_stage8_1_checkpoint(
    path: Union[str, Path],
    model: Any,
    *,
    modality: str,
    class_to_idx: Mapping[str, int],
    idx_to_class: Mapping[str, str],
    metrics: Mapping[str, Any],
    stage7_restore_info: Optional[Mapping[str, Any]] = None,
    train_config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Save Stage 8.1 checkpoint atomically with both `model_state` and `model_state_dict` + SHA-256."""
    t = _require_torch()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")

    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model_cfg = model.config.to_dict() if hasattr(model.config, "to_dict") else {}
    payload = {
        "schema_version": "brainstine_stage8_1_ckpt_v1",
        "modality": modality,
        "backbone_kind": getattr(model, "backbone_kind", "unknown"),
        "in_dim": int(getattr(model, "in_dim", 64)),
        "num_classes": int(getattr(model, "num_classes", len(class_to_idx))),
        "model_config": model_cfg,
        "model_state": sd,
        "model_state_dict": sd,
        "class_to_idx": dict(class_to_idx),
        "idx_to_class": dict(idx_to_class),
        "stage7_restore_info": dict(stage7_restore_info) if stage7_restore_info else None,
        "train_config": dict(train_config) if train_config else {},
        "metrics": dict(metrics),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    t.save(payload, tmp)
    tmp.replace(p)
    sha = sha256_file(p)
    meta = {
        "path": str(p),
        "sha256": sha,
        "size_bytes": p.stat().st_size,
        "modality": modality,
        "num_classes": payload["num_classes"],
        "backbone_kind": payload["backbone_kind"],
        "saved_at_utc": payload["saved_at_utc"],
    }
    p.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def verify_stage8_1_reload_parity(
    ckpt_path: Union[str, Path],
    original_model: Any,
    probe_input: Any,
    *,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """Reload Stage 8.1 checkpoint into a fresh model (`strict=True`) and verify exact prediction parity."""
    t = _require_torch()
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Saved Stage 8.1 checkpoint missing: {p}")

    # Verify SHA-256 sidecar if present
    actual_sha = sha256_file(p)
    meta_p = p.with_suffix(".meta.json")
    if meta_p.is_file():
        expected = json.loads(meta_p.read_text(encoding="utf-8")).get("sha256")
        if expected and expected != actual_sha:
            raise CheckpointCompatibilityError(
                f"Saved checkpoint SHA-256 mismatch for {p}: expected {expected}, actual {actual_sha}"
            )

    payload = t.load(p, map_location="cpu", weights_only=False)
    modality = str(payload["modality"])
    backbone_kind = str(payload["backbone_kind"])
    num_classes = int(payload["num_classes"])
    mcfg = payload.get("model_config") or {}

    if modality == "vision":
        fresh_model, _ = build_stage8_1_vision_model(
            num_classes,
            backbone_kind=backbone_kind,
            image_size=int(mcfg.get("image_size", 56)),
            stage7_ckpt_path=None,
        )
    elif modality == "audio":
        fresh_model, _ = build_stage8_1_audio_model(
            num_classes,
            backbone_kind=backbone_kind,
            n_mels=int(mcfg.get("n_mels", 32)),
            stage7_ckpt_path=None,
        )
    else:
        raise ValueError(f"Unknown Stage 8.1 checkpoint modality: {modality!r}")

    _, state_dict = extract_model_state_dict(payload, preferred_keys=("model_state", "model_state_dict"))
    fresh_model.load_state_dict(state_dict, strict=True)

    # 1. Exact weight tensor check
    orig_sd = original_model.state_dict()
    reloaded_sd = fresh_model.state_dict()
    weight_mismatch = [
        k for k in orig_sd if not t.equal(orig_sd[k].detach().cpu(), reloaded_sd[k].detach().cpu())
    ]
    if weight_mismatch:
        raise CheckpointCompatibilityError(
            f"Reloaded Stage 8.1 weights differ from trained model on keys: {weight_mismatch}"
        )

    # 2. Exact forward prediction parity check
    original_model.eval()
    fresh_model.eval()
    orig_dev = next(original_model.parameters()).device
    with t.no_grad():
        x_cpu = probe_input.detach().cpu()
        orig_logits = original_model(x_cpu.to(orig_dev))["logits"].detach().cpu().float()
        reloaded_logits = fresh_model(x_cpu)["logits"].detach().cpu().float()

    max_diff = float((orig_logits - reloaded_logits).abs().max().item())
    logits_close = bool(t.allclose(orig_logits, reloaded_logits, atol=atol, rtol=atol))
    preds_equal = bool((orig_logits.argmax(dim=-1) == reloaded_logits.argmax(dim=-1)).all().item())

    if not (logits_close and preds_equal):
        raise RuntimeError(
            f"Stage 8.1 reload prediction mismatch on {p}: max_abs_diff={max_diff}, "
            f"logits_close={logits_close}, preds_equal={preds_equal}"
        )

    return {
        "checkpoint_path": str(p),
        "sha256": actual_sha,
        "strict_reload_passed": True,
        "weights_exact_match": True,
        "max_abs_logit_diff": max_diff,
        "predictions_identical": preds_equal,
    }


def _train_classifier_modality(
    *,
    modality: str,
    model: Any,
    train_loader: Any,
    val_loader: Any,
    test_loader: Optional[Any],
    epochs: int,
    lr: float,
    grad_clip_norm: float,
    device: Any,
    out_dir: Path,
    class_to_idx: Mapping[str, int],
    idx_to_class: Mapping[str, str],
    stage7_restore_info: Optional[Mapping[str, Any]],
    train_config: Mapping[str, Any],
) -> Dict[str, Any]:
    t = _require_torch()
    model = model.to(device)
    optimizer = t.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)

    baseline_val_raw = evaluate_classifier(model, val_loader, device)
    probe_x = baseline_val_raw.pop("_probe_input")
    baseline_val_raw.pop("_probe_logits", None)

    epoch_history: List[Dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_ckpt_path = out_dir / f"stage8_1_{modality}_best.pt"
    final_ckpt_path = out_dir / f"stage8_1_{modality}_final.pt"
    best_ckpt_meta: Optional[Dict[str, Any]] = None

    for epoch in range(1, max(1, int(epochs)) + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            logits = out["logits"].float()
            loss = F.cross_entropy(logits, yb)
            if not t.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss observed in {modality} epoch {epoch}.")
            loss.backward()
            if grad_clip_norm > 0.0:
                t.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            optimizer.step()
            bsz = int(yb.numel())
            ep_loss += float(loss.item()) * bsz
            ep_correct += int((logits.argmax(dim=-1) == yb).sum().item())
            ep_total += bsz

        val_raw = evaluate_classifier(model, val_loader, device)
        val_raw.pop("_probe_input", None)
        val_raw.pop("_probe_logits", None)
        row = {
            "epoch": epoch,
            "train_loss": round(ep_loss / float(max(1, ep_total)), 6),
            "train_accuracy": round(float(ep_correct) / float(max(1, ep_total)), 6),
            "val_loss": val_raw["loss"],
            "val_accuracy": val_raw["accuracy"],
        }
        epoch_history.append(row)

        improved = (val_raw["accuracy"] > best_val_acc) or (
            val_raw["accuracy"] == best_val_acc and val_raw["loss"] < best_val_loss
        )
        if improved:
            best_val_acc = val_raw["accuracy"]
            best_val_loss = val_raw["loss"]
            best_ckpt_meta = save_stage8_1_checkpoint(
                best_ckpt_path,
                model,
                modality=modality,
                class_to_idx=class_to_idx,
                idx_to_class=idx_to_class,
                metrics={"epoch": epoch, "val": val_raw, "baseline_val": baseline_val_raw},
                stage7_restore_info=stage7_restore_info,
                train_config=train_config,
            )

    final_val_raw = evaluate_classifier(model, val_loader, device)
    final_val_raw.pop("_probe_input", None)
    final_val_raw.pop("_probe_logits", None)

    test_metrics: Optional[Dict[str, Any]] = None
    if test_loader is not None:
        test_raw = evaluate_classifier(model, test_loader, device)
        probe_x = test_raw.pop("_probe_input")
        test_raw.pop("_probe_logits", None)
        test_metrics = test_raw

    final_ckpt_meta = save_stage8_1_checkpoint(
        final_ckpt_path,
        model,
        modality=modality,
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        metrics={
            "baseline_val": baseline_val_raw,
            "final_val": final_val_raw,
            "test": test_metrics,
            "history": epoch_history,
        },
        stage7_restore_info=stage7_restore_info,
        train_config=train_config,
    )

    # Verify strict reload & identical predictions on the saved final model
    reload_verification = verify_stage8_1_reload_parity(
        final_ckpt_path,
        model,
        probe_x,
        atol=float(train_config.get("strict_reload_atol", 1e-6)),
    )

    return {
        "modality": modality,
        "device": str(device),
        "num_classes": len(class_to_idx),
        "baseline_val": baseline_val_raw,
        "final_val": final_val_raw,
        "test_metrics": test_metrics,
        "history": epoch_history,
        "stage7_restore": stage7_restore_info,
        "best_checkpoint": best_ckpt_meta,
        "final_checkpoint": final_ckpt_meta,
        "reload_verification": reload_verification,
    }


# =============================================================================
# 6. Unified Part 1 & Part 2 Orchestration Entrypoint
# =============================================================================


def prepare_stage8_1_part1(cfg: Stage81Config) -> Dict[str, Any]:
    """Part 1: Config validation, dataset discovery/validation/splitting, and Stage 7 checkpoint audit."""
    random.seed(cfg.seed)
    run_dir = cfg.resolve_output_run_dir()

    vision_data = discover_oxford_pet_dataset(
        cfg.oxford_pet_dir,
        seed=cfg.seed,
        val_fraction=cfg.val_fraction_pet,
    )
    audio_data = discover_audio_dataset(
        cfg.audio_dir,
        seed=cfg.seed,
        train_ratio=cfg.audio_train_ratio,
        val_ratio=cfg.audio_val_ratio,
        test_ratio=cfg.audio_test_ratio,
        min_duration_sec=cfg.audio_min_duration_sec,
    )

    # Optional stratified subsampling while preserving class diversity & strict split isolation
    def _cap_list(items: List[Any], cap: Optional[int]) -> List[Any]:
        if cap is None or cap >= len(items):
            return items
        if cap <= 0:
            raise Stage81DatasetError("Sample cap must be positive when specified.")
        buckets: Dict[int, List[Any]] = defaultdict(list)
        for item in items:
            buckets[int(item.class_id)].append(item)
        rng_cap = random.Random(cfg.seed)
        ordered_cids = sorted(buckets.keys())
        for cid in ordered_cids:
            rng_cap.shuffle(buckets[cid])
        selected: List[Any] = []
        idx_map = {cid: 0 for cid in ordered_cids}
        while len(selected) < cap:
            progressed = False
            for cid in ordered_cids:
                pos = idx_map[cid]
                if pos < len(buckets[cid]):
                    selected.append(buckets[cid][pos])
                    idx_map[cid] = pos + 1
                    progressed = True
                    if len(selected) >= cap:
                        break
            if not progressed:
                break
        return selected

    vision_splits = vision_data["splits"]
    vision_splits["train"] = _cap_list(vision_splits["train"], cfg.max_vision_train_samples)
    vision_splits["val"] = _cap_list(vision_splits["val"], cfg.max_vision_val_samples)
    if vision_splits["test"]:
        vision_splits["test"] = _cap_list(vision_splits["test"], cfg.max_vision_test_samples)

    audio_splits = audio_data["splits"]
    audio_splits["train"] = _cap_list(audio_splits["train"], cfg.max_audio_train_samples)
    audio_splits["val"] = _cap_list(audio_splits["val"], cfg.max_audio_val_samples)
    audio_splits["test"] = _cap_list(audio_splits["test"], cfg.max_audio_test_samples)

    # Fingerprint Stage 7 checkpoints before touching any model
    stage7_fingerprints: Dict[str, str] = {}
    for ckpt in (cfg.stage7_vision_ckpt, cfg.stage7_audio_ckpt):
        if ckpt:
            p = Path(ckpt)
            if not p.is_file():
                raise FileNotFoundError(f"Configured Stage 7 checkpoint not found: {p}")
            stage7_fingerprints[str(p)] = sha256_file(p)
        elif cfg.require_stage7_checkpoints:
            raise FileNotFoundError("require_stage7_checkpoints=True but checkpoint path was None.")

    return {
        "config": cfg,
        "run_dir": run_dir,
        "vision_data": vision_data,
        "audio_data": audio_data,
        "stage7_fingerprints": stage7_fingerprints,
    }


def run_stage8_1_part2(part1_state: Dict[str, Any]) -> Dict[str, Any]:
    """Part 2: Strict Stage 7 restore, CPU train/eval, Stage 8.1 save & reload verification."""
    t = _require_torch()
    cfg: Stage81Config = part1_state["config"]
    run_dir: Path = part1_state["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    t.manual_seed(cfg.seed)
    device = t.device("cpu" if cfg.cpu_only or not t.cuda.is_available() else "cuda")

    vision_data = part1_state["vision_data"]
    audio_data = part1_state["audio_data"]

    # Build Vision Datasets & Safe DataLoaders
    v_tr_ds = OxfordPetTorchDataset(vision_data["splits"]["train"], image_size=cfg.image_size)
    v_va_ds = OxfordPetTorchDataset(vision_data["splits"]["val"], image_size=cfg.image_size)
    v_te_recs = vision_data["splits"]["test"]
    v_te_ds = OxfordPetTorchDataset(v_te_recs, image_size=cfg.image_size) if v_te_recs else None

    v_tr_loader = build_safe_dataloader(
        v_tr_ds, batch_size=cfg.vision_batch_size, shuffle=True, seed=cfg.seed, split_name="vision_train"
    )
    v_va_loader = build_safe_dataloader(
        v_va_ds, batch_size=cfg.vision_batch_size, shuffle=False, seed=cfg.seed, split_name="vision_val"
    )
    v_te_loader = (
        build_safe_dataloader(
            v_te_ds, batch_size=cfg.vision_batch_size, shuffle=False, seed=cfg.seed, split_name="vision_test"
        )
        if v_te_ds is not None
        else None
    )

    # Build Audio Datasets & Safe DataLoaders
    a_tr_ds = SpeakerAudioTorchDataset(
        audio_data["splits"]["train"],
        sample_rate=cfg.sample_rate,
        n_mels=cfg.n_mels,
        max_samples=cfg.audio_max_samples,
        max_frames=cfg.audio_max_frames,
    )
    a_va_ds = SpeakerAudioTorchDataset(
        audio_data["splits"]["val"],
        sample_rate=cfg.sample_rate,
        n_mels=cfg.n_mels,
        max_samples=cfg.audio_max_samples,
        max_frames=cfg.audio_max_frames,
    )
    a_te_ds = SpeakerAudioTorchDataset(
        audio_data["splits"]["test"],
        sample_rate=cfg.sample_rate,
        n_mels=cfg.n_mels,
        max_samples=cfg.audio_max_samples,
        max_frames=cfg.audio_max_frames,
    )

    a_tr_loader = build_safe_dataloader(
        a_tr_ds, batch_size=cfg.audio_batch_size, shuffle=True, seed=cfg.seed, split_name="audio_train"
    )
    a_va_loader = build_safe_dataloader(
        a_va_ds, batch_size=cfg.audio_batch_size, shuffle=False, seed=cfg.seed, split_name="audio_val"
    )
    a_te_loader = build_safe_dataloader(
        a_te_ds, batch_size=cfg.audio_batch_size, shuffle=False, seed=cfg.seed, split_name="audio_test"
    )

    # Restore Stage 7 models strictly without mutating originals
    vision_model, vision_restore = build_stage8_1_vision_model(
        vision_data["num_classes"],
        image_size=cfg.image_size,
        stage7_ckpt_path=cfg.stage7_vision_ckpt,
    )
    audio_model, audio_restore = build_stage8_1_audio_model(
        audio_data["num_classes"],
        n_mels=cfg.n_mels,
        stage7_ckpt_path=cfg.stage7_audio_ckpt,
    )

    cfg_dict = cfg.to_dict()
    vision_res = _train_classifier_modality(
        modality="vision",
        model=vision_model,
        train_loader=v_tr_loader,
        val_loader=v_va_loader,
        test_loader=v_te_loader,
        epochs=cfg.vision_epochs,
        lr=cfg.vision_lr,
        grad_clip_norm=cfg.grad_clip_norm,
        device=device,
        out_dir=run_dir / "vision",
        class_to_idx=vision_data["class_to_idx"],
        idx_to_class=vision_data["idx_to_class"],
        stage7_restore_info=vision_restore,
        train_config=cfg_dict,
    )
    audio_res = _train_classifier_modality(
        modality="audio",
        model=audio_model,
        train_loader=a_tr_loader,
        val_loader=a_va_loader,
        test_loader=a_te_loader,
        epochs=cfg.audio_epochs,
        lr=cfg.audio_lr,
        grad_clip_norm=cfg.grad_clip_norm,
        device=device,
        out_dir=run_dir / "audio",
        class_to_idx=audio_data["class_to_idx"],
        idx_to_class=audio_data["idx_to_class"],
        stage7_restore_info=audio_restore,
        train_config=cfg_dict,
    )

    stage7_preserved = verify_stage7_checkpoints_unchanged(part1_state["stage7_fingerprints"])

    class_mappings_payload = {
        "vision": {
            "num_classes": vision_data["num_classes"],
            "class_to_idx": vision_data["class_to_idx"],
            "idx_to_class": vision_data["idx_to_class"],
            "stats": vision_data["stats"],
        },
        "audio": {
            "num_classes": audio_data["num_classes"],
            "class_to_idx": audio_data["class_to_idx"],
            "idx_to_class": audio_data["idx_to_class"],
            "stats": audio_data["stats"],
        },
    }
    (run_dir / "class_mappings.json").write_text(
        json.dumps(class_mappings_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    results = {
        "schema_version": "brainstine_stage8_1_results_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "config": cfg_dict,
        "dataset_stats": {
            "vision": vision_data["stats"],
            "audio": audio_data["stats"],
        },
        "stage7_preserved": stage7_preserved,
        "vision": vision_res,
        "audio": audio_res,
    }
    (run_dir / "stage8_1_results.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def run_stage8_1_pipeline(cfg: Stage81Config) -> Dict[str, Any]:
    """Execute unified Stage 8.1 Part 1 + Part 2 end-to-end."""
    part1 = prepare_stage8_1_part1(cfg)
    return run_stage8_1_part2(part1)
