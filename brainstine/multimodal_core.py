"""Brainstine Multimodal Core — Unified Registry, Routing & Honest Orchestration.

Connects all 7 Brainstine model modules:
  1. ``language_4b``           (BrainstineLMv2 — ~3.94B)
  2. ``vision_630m``           (BrainstineVisionEncoder — ~630M)
  3. ``image_dit_1b``          (BrainstineImageDiT — ~1B)
  4. ``video_understanding``   (Shared ViT + 24L Temporal Transformer)
  5. ``video_dit_2b``          (BrainstineVideoDiT — ~2B)
  6. ``audio_understanding``   (BrainstineAudioEncoder — ~300M)
  7. ``audio_generation``      (BrainstineAudioGenerator — ~1B)

Strict honesty policy:
  Each component declares an explicit lifecycle status from:
    ``implemented`` -> ``instantiated`` -> ``trained`` -> ``evaluated`` -> ``deployment_ready``
  Inference calls REFUSE to pretend an untrained component is operational.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from .audio_models import (
    AudioEncoderConfig,
    AudioGeneratorConfig,
    estimate_audio_encoder_params,
    estimate_audio_gen_params,
)
from .image_dit import ImageDiTConfig, estimate_image_dit_params
from .lm_v2 import BrainstineLMv2Config, estimate_lm_v2_memory_gib, estimate_lm_v2_params
from .video_dit import VideoDiTConfig, estimate_video_dit_params
from .video_understanding import VideoUnderstandingConfig, estimate_video_understanding_params
from .vision_encoder import BrainstineViTConfig, estimate_vit_memory_gib, estimate_vit_params

LifecycleStatus = Literal[
    "implemented",
    "instantiated",
    "trained",
    "evaluated",
    "deployment_ready",
]

VALID_STATUSES: Tuple[str, ...] = (
    "implemented",
    "instantiated",
    "trained",
    "evaluated",
    "deployment_ready",
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".ppm", ".gif"}
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


@dataclass
class MultimodalModelEntry:
    """Registry metadata for a single Brainstine component."""

    model_id: str
    display_name: str
    modality: str
    operation: str
    architecture_version: str
    target_param_count: int
    status: LifecycleStatus = "implemented"
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    memory_estimate: Dict[str, Any] = field(default_factory=dict)
    eval_summary: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def is_operational(self) -> bool:
        """True ONLY when a verified trained checkpoint exists and status >= trained."""
        return (
            self.status in ("trained", "evaluated", "deployment_ready")
            and bool(self.checkpoint_path)
            and Path(self.checkpoint_path).is_file()
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "operational": self.is_operational(),
        }


def detect_modalities(
    *,
    text: Optional[str] = None,
    attachments: Optional[Sequence[Union[str, Path]]] = None,
) -> Dict[str, Any]:
    """Detect input/requested modalities deterministically from text and file paths."""
    found: List[str] = []
    files_by_mod: Dict[str, List[str]] = {"image": [], "video": [], "audio": [], "other": []}
    if text and text.strip():
        found.append("text")
    for item in attachments or ():
        p = Path(item)
        ext = p.suffix.lower()
        if ext in _IMAGE_EXTS:
            files_by_mod["image"].append(str(p))
            if "image" not in found:
                found.append("image")
        elif ext in _VIDEO_EXTS:
            files_by_mod["video"].append(str(p))
            if "video" not in found:
                found.append("video")
        elif ext in _AUDIO_EXTS:
            files_by_mod["audio"].append(str(p))
            if "audio" not in found:
                found.append("audio")
        else:
            files_by_mod["other"].append(str(p))

    t_low = (text or "").lower()
    requested_op = "understanding"
    target_models: List[str] = []

    if any(k in t_low for k in ("generate video", "create video", "animate", "text-to-video", "image-to-video")):
        requested_op = "generation"
        target_models.append("video_dit_2b")
    elif any(k in t_low for k in ("generate image", "create image", "draw ", "illustrate", "text-to-image")):
        requested_op = "generation"
        target_models.append("image_dit_1b")
    elif any(k in t_low for k in ("generate audio", "generate music", "text-to-speech", "speak this", "sound effect")):
        requested_op = "generation"
        target_models.append("audio_generation")

    if files_by_mod["video"]:
        target_models.append("video_understanding")
    if files_by_mod["image"]:
        target_models.append("vision_630m")
    if files_by_mod["audio"]:
        target_models.append("audio_understanding")
    if "text" in found and ("language_4b" not in target_models):
        target_models.append("language_4b")

    return {
        "modalities": found,
        "attachments": files_by_mod,
        "requested_operation": requested_op,
        "target_models": target_models,
        "is_multimodal": len(found) > 1 or any(m != "language_4b" for m in target_models),
    }


def _estimate_generic_mem(params: int, dtype_bytes: int = 2) -> Dict[str, float]:
    gib = float(1024**3)
    w = (params * dtype_bytes) / gib
    # Weight + grad + AdamW (m+v) in FP32
    train_est = (params * (2 * dtype_bytes + 8)) / gib
    return {
        "total_params": float(params),
        "weights_only_bf16_gib": round(w, 3),
        "train_weights_grad_optim_gib": round(train_est, 3),
        "fits_free_colab_t4_16gb_train": train_est <= 14.5,
        "fits_free_colab_t4_16gb_infer_bf16": w <= 14.5,
    }


class BrainstineMultimodalCore:
    """Unified registry, context manager, checkpoint verifier, and honest router."""

    def __init__(self) -> None:
        lm4b_cfg = BrainstineLMv2Config.brainstine_4b()
        vit_cfg = BrainstineViTConfig.vit_630m()
        idit_cfg = ImageDiTConfig.dit_1b()
        vund_cfg = VideoUnderstandingConfig.video_full()
        vdit_cfg = VideoDiTConfig.vdit_2b()
        aenc_cfg = AudioEncoderConfig.audio_300m()
        agen_cfg = AudioGeneratorConfig.audio_1b()

        lm_p = estimate_lm_v2_params(lm4b_cfg)["total"]
        vit_p = estimate_vit_params(vit_cfg)["total"]
        idit_p = estimate_image_dit_params(idit_cfg)["total"]
        vund_p = estimate_video_understanding_params(vund_cfg, vit_cfg)["temporal_transformer_and_fusion"]
        vdit_p = estimate_video_dit_params(vdit_cfg)["total"]
        aenc_p = estimate_audio_encoder_params(aenc_cfg)["total"]
        agen_p = estimate_audio_gen_params(agen_cfg)["total"]

        self.registry: Dict[str, MultimodalModelEntry] = {
            "language_4b": MultimodalModelEntry(
                model_id="language_4b",
                display_name="Brainstine Language v2 (4B RoPE+RMSNorm)",
                modality="text",
                operation="understanding_and_generation",
                architecture_version=lm4b_cfg.architecture_version,
                target_param_count=lm_p,
                status="implemented",
                memory_estimate=estimate_lm_v2_memory_gib(lm4b_cfg, seq_len=2048),
                notes="Full 4B architecture implemented & meta-verified; untrained (free Colab GPU required for training).",
            ),
            "vision_630m": MultimodalModelEntry(
                model_id="vision_630m",
                display_name="Brainstine Vision Encoder (ViT-630M)",
                modality="image",
                operation="understanding",
                architecture_version=vit_cfg.architecture_version,
                target_param_count=vit_p,
                status="implemented",
                memory_estimate=estimate_vit_memory_gib(vit_cfg),
                notes="32L/20H/1280D/5120 FFN ViT @ 448x448 (patch 14). Untrained.",
            ),
            "image_dit_1b": MultimodalModelEntry(
                model_id="image_dit_1b",
                display_name="Brainstine Image Diffusion Transformer (~1B)",
                modality="image",
                operation="generation",
                architecture_version=idit_cfg.architecture_version,
                target_param_count=idit_p,
                status="implemented",
                memory_estimate=_estimate_generic_mem(idit_p),
                notes="32L/24H/1536D/6144 FFN DiT @ 512/1024. Untrained.",
            ),
            "video_understanding": MultimodalModelEntry(
                model_id="video_understanding",
                display_name="Brainstine Video Understanding (Temporal 24L + shared ViT)",
                modality="video",
                operation="understanding",
                architecture_version=vund_cfg.architecture_version,
                target_param_count=vund_p,
                status="implemented",
                memory_estimate=_estimate_generic_mem(vund_p),
                notes="Temporal params only (excludes shared ViT-630M); includes AudioFingerprintIndex.",
            ),
            "video_dit_2b": MultimodalModelEntry(
                model_id="video_dit_2b",
                display_name="Brainstine Video Diffusion Transformer (~2B)",
                modality="video",
                operation="generation",
                architecture_version=vdit_cfg.architecture_version,
                target_param_count=vdit_p,
                status="implemented",
                memory_estimate=_estimate_generic_mem(vdit_p),
                notes="40L/32H/2048D/8192 FFN VDiT @ 5s-30s, 24 FPS. Untrained.",
            ),
            "audio_understanding": MultimodalModelEntry(
                model_id="audio_understanding",
                display_name="Brainstine Audio Understanding (~300M)",
                modality="audio",
                operation="understanding",
                architecture_version=aenc_cfg.architecture_version,
                target_param_count=aenc_p,
                status="implemented",
                memory_estimate=_estimate_generic_mem(aenc_p),
                notes="24L/16H/1024D/4096 FFN log-mel Transformer + CTC/sound/align heads. Untrained.",
            ),
            "audio_generation": MultimodalModelEntry(
                model_id="audio_generation",
                display_name="Brainstine Audio Generation (~1B)",
                modality="audio",
                operation="generation",
                architecture_version=agen_cfg.architecture_version,
                target_param_count=agen_p,
                status="implemented",
                memory_estimate=_estimate_generic_mem(agen_p),
                notes="32L/24H/1536D/6144 FFN conditional mel Transformer + Griffin-Lim WAV writer. Untrained.",
            ),
        }
        self._attached_instances: Dict[str, Any] = {}
        self.context_history: List[Dict[str, Any]] = []

    def register_checkpoint(
        self,
        model_id: str,
        checkpoint_path: Union[str, Path],
        *,
        status: LifecycleStatus = "trained",
        eval_summary: Optional[Dict[str, Any]] = None,
    ) -> MultimodalModelEntry:
        if model_id not in self.registry:
            raise KeyError(f"Unknown model_id {model_id!r}.")
        p = Path(checkpoint_path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status {status!r}.")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        entry = self.registry[model_id]
        entry.checkpoint_path = str(p)
        entry.checkpoint_sha256 = sha
        entry.status = status
        if eval_summary is not None:
            entry.eval_summary = dict(eval_summary)
        return entry

    def route_request(
        self,
        *,
        text: Optional[str] = None,
        attachments: Optional[Sequence[Union[str, Path]]] = None,
    ) -> Dict[str, Any]:
        """Route a multimodal request and honestly disclose if weights are not yet trained."""
        det = detect_modalities(text=text, attachments=attachments)
        readiness: List[Dict[str, Any]] = []
        all_ready = True
        for mid in det["target_models"]:
            entry = self.registry[mid]
            op = entry.is_operational()
            if not op:
                all_ready = False
            readiness.append(
                {
                    "model_id": mid,
                    "status": entry.status,
                    "operational": op,
                    "checkpoint_present": bool(entry.checkpoint_path and Path(entry.checkpoint_path).is_file()),
                }
            )
        record = {
            "detection": det,
            "model_readiness": readiness,
            "can_execute_trained_inference": bool(det["target_models"]) and all_ready,
            "honest_disclosure": (
                None
                if all_ready
                else "One or more requested multimodal Brainstine models are implemented as architectures but do not yet have verified trained checkpoints loaded. Refusing to pretend untrained models are operational."
            ),
            "paid_external_apis_enabled": False,
        }
        self.context_history.append({"text_preview": (text or "")[:120], "modalities": det["modalities"]})
        if len(self.context_history) > 50:
            self.context_history = self.context_history[-50:]
        return record

    def total_family_parameters(self) -> int:
        """Total unique target parameters across the entire 7-module family (ViT counted once)."""
        return sum(e.target_param_count for e in self.registry.values())

    def export_manifest(self, path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        payload = {
            "registry_version": "brainstine_multimodal_core_v1",
            "paid_external_apis": False,
            "total_unique_family_parameters": self.total_family_parameters(),
            "operational_model_count": sum(1 for e in self.registry.values() if e.is_operational()),
            "total_registered_models": len(self.registry),
            "models": {k: v.to_dict() for k, v in self.registry.items()},
        }
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
