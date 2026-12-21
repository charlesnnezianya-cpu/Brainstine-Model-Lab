"""Brainstine Multimodal Dataset Registry & Manifest Validator (Part 11).

Strictly isolates non-text modality datasets (images, image-text pairs, video,
video captions, audio, speech transcripts, music, audio-video pairs) from the
1-billion-token text corpus accounting. Never counts media samples as text tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

ModalityDatasetType = Literal[
    "images",
    "image_text_pairs",
    "video",
    "video_captions",
    "audio",
    "speech_transcripts",
    "music",
    "audio_video_pairs",
]

ALL_MULTIMODAL_DATASET_TYPES: Tuple[ModalityDatasetType, ...] = (
    "images",
    "image_text_pairs",
    "video",
    "video_captions",
    "audio",
    "speech_transcripts",
    "music",
    "audio_video_pairs",
)

ALLOWED_MEDIA_LICENSES: Set[str] = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
    "Public Domain",
    "MIT",
    "Apache-2.0",
}


@dataclass
class MultimodalSampleRecord:
    """Single verified media sample record (independent of text token accounting)."""

    sample_id: str
    modality_type: ModalityDatasetType
    source_name: str
    source_url: str
    license: str
    content_sha256: str
    split: Literal["train", "val", "test"]
    storage_bytes: int
    resolution_wh: Optional[Tuple[int, int]] = None
    duration_seconds: Optional[float] = None
    sample_rate_hz: Optional[int] = None
    caption_or_transcript: Optional[str] = None
    acquired_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def validate(self) -> None:
        if self.modality_type not in ALL_MULTIMODAL_DATASET_TYPES:
            raise ValueError(f"Unsupported modality_type: {self.modality_type!r}")
        if self.license not in ALLOWED_MEDIA_LICENSES:
            raise ValueError(f"Disallowed or undocumented license: {self.license!r}")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {self.split!r}")
        if not self.source_name or not self.source_url or len(self.content_sha256) < 16:
            raise ValueError("Sample requires source_name, source_url, and content_sha256.")


class MultimodalDatasetRegistry:
    """Tracks non-text modality datasets with exact dedup, split isolation, and manifests."""

    def __init__(self, root_dir: Union[str, Path]) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.root_dir / "multimodal_dataset_manifest.json"
        self.records: Dict[ModalityDatasetType, List[MultimodalSampleRecord]] = {
            m: [] for m in ALL_MULTIMODAL_DATASET_TYPES
        }
        self._seen_hashes: Dict[ModalityDatasetType, Dict[str, str]] = {
            m: {} for m in ALL_MULTIMODAL_DATASET_TYPES
        }

    def add_sample(self, rec: MultimodalSampleRecord) -> bool:
        """Add sample enforcing license, deduplication, and zero cross-split leakage."""
        rec.validate()
        seen = self._seen_hashes[rec.modality_type]
        if rec.content_sha256 in seen:
            existing_split = seen[rec.content_sha256]
            if existing_split != rec.split:
                raise ValueError(
                    f"Cross-split leakage detected in {rec.modality_type}: "
                    f"{rec.content_sha256[:12]} already in {existing_split}."
                )
            return False  # exact duplicate skipped
        seen[rec.content_sha256] = rec.split
        self.records[rec.modality_type].append(rec)
        return True

    def summary(self) -> Dict[str, Any]:
        by_type: Dict[str, Any] = {}
        total_samples = 0
        total_bytes = 0
        for m in ALL_MULTIMODAL_DATASET_TYPES:
            items = self.records[m]
            splits = {"train": 0, "val": 0, "test": 0}
            licenses: Dict[str, int] = {}
            dur = 0.0
            sb = 0
            for r in items:
                splits[r.split] += 1
                licenses[r.license] = licenses.get(r.license, 0) + 1
                sb += int(r.storage_bytes)
                if r.duration_seconds:
                    dur += float(r.duration_seconds)
            total_samples += len(items)
            total_bytes += sb
            by_type[m] = {
                "unique_samples": len(items),
                "splits": splits,
                "licenses": licenses,
                "storage_bytes": sb,
                "total_duration_seconds": round(dur, 3),
                "counted_as_text_tokens": False,  # Strict accounting invariant
            }
        return {
            "manifest_version": "brainstine_multimodal_data_v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "text_token_accounting_isolated": True,
            "total_unique_media_samples": total_samples,
            "total_media_storage_bytes": total_bytes,
            "modalities": by_type,
        }

    def save_manifest(self) -> Tuple[Path, str]:
        data = self.summary()
        raw = (json.dumps(data, indent=2) + "\n").encode("utf-8")
        tmp = self._manifest_path.with_suffix(".json.tmp")
        tmp.write_bytes(raw)
        tmp.replace(self._manifest_path)
        return self._manifest_path, hashlib.sha256(raw).hexdigest()


def bootstrap_default_multimodal_data_manifest(
    root_dir: Union[str, Path] = "data/multimodal_datasets_v1",
) -> Dict[str, Any]:
    """Initialize empty honest multimodal dataset manifests (zero fabricated media samples)."""
    reg = MultimodalDatasetRegistry(root_dir)
    path, sha = reg.save_manifest()
    return {
        "manifest_path": str(path),
        "manifest_sha256": sha,
        "summary": reg.summary(),
        "recommended_open_sources": {
            "images_and_image_text_pairs": ["Wikimedia Commons (CC0/CC-BY/CC-BY-SA)", "Open Images (CC-BY-4.0)"],
            "video_and_video_captions": ["Wikimedia Commons Video (CC0/CC-BY-SA)", "WebVid/OpenVid licensed subsets"],
            "audio_and_speech_transcripts": ["LibriSpeech (CC-BY-4.0)", "Common Voice (CC0-1.0)"],
            "music": ["Free Music Archive CC0/CC-BY subsets", "Musopen Public Domain"],
        },
    }
