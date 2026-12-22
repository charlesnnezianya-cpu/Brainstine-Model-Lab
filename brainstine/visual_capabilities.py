"""Modular visual & video capability interfaces and open-source local model registry.

Strictly separates image/video understanding and generation from Brainstine's
text-only decoder Transformer. Zero paid APIs, zero external hosted endpoints,
zero pretended image/video generation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from .knowledge import KnowledgeEngine, _query_terms


# ---------------------------------------------------------------------------
# Request / Result Contracts
# ---------------------------------------------------------------------------

@dataclass
class VisualGenerationRequest:
    """Normalized generation request for future local image or video backends."""

    prompt: str
    modality: str = "image"  # "image" or "video"
    aspect_ratio: str = "1:1"
    style: Optional[str] = None
    resolution: Optional[str] = None
    duration_seconds: Optional[float] = None
    fps: Optional[int] = None
    motion_cue: Optional[str] = None
    seed: Optional[int] = None
    negative_prompt: Optional[str] = None
    knowledge_context: List[str] = field(default_factory=list)


@dataclass
class VisualUnderstandingRequest:
    """Normalized understanding request for future local vision/video encoders."""

    media_path: str
    question: str
    modality: str = "image"  # "image" or "video"
    sample_fps: Optional[float] = None
    max_frames: Optional[int] = None


@dataclass
class VisualCapabilityResult:
    """Normalized output returned by a locally attached visual backend."""

    status: str  # "ok", "backend_unavailable", "error"
    modality: str
    operation: str  # "generation" or "understanding"
    executed: bool
    artifact_path: Optional[str] = None
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VisualInstructionPlan:
    """Structured prompt/instruction packet prepared for a future local visual model."""

    user_request: str
    modality: str
    operation: str
    subject: str
    extracted_style: Optional[str]
    aspect_ratio: str
    motion_cue: Optional[str]
    duration_seconds: Optional[float]
    fps: Optional[int]
    structured_prompt: str
    knowledge_context_used: List[Dict[str, str]]
    generation_executed: bool
    status: str
    honest_disclosure: str
    recommended_local_models: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Runtime-Checkable Protocols
# ---------------------------------------------------------------------------

@runtime_checkable
class ImageUnderstandingBackend(Protocol):
    """Protocol for attaching a locally runnable image understanding backend."""

    backend_name: str

    def analyze_image(self, request: VisualUnderstandingRequest) -> VisualCapabilityResult:
        """Analyze a local image file and return structured visual findings."""


@runtime_checkable
class ImageGenerationBackend(Protocol):
    """Protocol for attaching a locally runnable image generation backend."""

    backend_name: str

    def generate(self, request: VisualGenerationRequest) -> VisualCapabilityResult:
        """Generate an image locally from a normalized request."""


@runtime_checkable
class VideoUnderstandingBackend(Protocol):
    """Protocol for attaching a locally runnable video understanding backend."""

    backend_name: str

    def analyze_video(self, request: VisualUnderstandingRequest) -> VisualCapabilityResult:
        """Analyze a local video file and return structured temporal findings."""


@runtime_checkable
class VideoGenerationBackend(Protocol):
    """Protocol for attaching a locally runnable video generation backend."""

    backend_name: str

    def generate_video(self, request: VisualGenerationRequest) -> VisualCapabilityResult:
        """Generate a video locally from a normalized request."""


# ---------------------------------------------------------------------------
# Accurate Catalog of Open-Source Locally Runnable Visual Architectures
# ---------------------------------------------------------------------------

LOCAL_OPEN_SOURCE_VISUAL_MODELS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "FLUX.1-schnell",
        "repo": "black-forest-labs/FLUX.1-schnell",
        "modality": "image",
        "capability": "generation",
        "architecture": "12B Flow-Matching Diffusion Transformer (DiT) + T5-XXL / CLIP encoders",
        "license": "Apache-2.0",
        "commercial_use": "Permitted under Apache-2.0",
        "vram_native": "~33 GB VRAM (BF16)",
        "vram_optimized": "~24 GB with CPU offload; ~8-16 GB quantized (NF4/GGUF/INT8)",
        "deployment_notes": "Requires PyTorch + diffusers + GPU; supports 4-step fast local inference.",
    },
    {
        "name": "Stable Diffusion XL (SDXL 1.0)",
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "modality": "image",
        "capability": "generation",
        "architecture": "Latent Diffusion UNet + dual CLIP text encoders",
        "license": "CreativeML Open RAIL++-M",
        "commercial_use": "Permitted with responsible-use restrictions",
        "vram_native": "~8-12 GB VRAM (FP16/BF16 at 1024x1024)",
        "vram_optimized": "~6 GB VRAM with attention slicing / CPU offloading",
        "deployment_notes": "Widely supported offline via diffusers or ComfyUI; lower hardware bar than FLUX.",
    },
    {
        "name": "Wan2.1-T2V-1.3B",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B",
        "modality": "video",
        "capability": "generation",
        "architecture": "1.3B Video Diffusion Transformer (DiT)",
        "license": "Apache-2.0",
        "commercial_use": "Permitted under Apache-2.0 (with standard accountability clauses)",
        "vram_native": "~16-18 GB VRAM",
        "vram_optimized": "~8-12 GB VRAM at reduced resolution or quantized",
        "deployment_notes": "Accessible single-GPU local text-to-video baseline.",
    },
    {
        "name": "Wan2.1-T2V-14B",
        "repo": "Wan-AI/Wan2.1-T2V-14B",
        "modality": "video",
        "capability": "generation",
        "architecture": "14B Video Diffusion Transformer (DiT) + T5 text encoder",
        "license": "Apache-2.0",
        "commercial_use": "Permitted under Apache-2.0",
        "vram_native": "Multi-GPU / high-memory server GPU in BF16",
        "vram_optimized": "~24 GB VRAM (RTX 3090/4090) with FP8/GGUF quantization + T5 CPU offload",
        "deployment_notes": "Higher visual quality; substantial RAM/disk footprint for encoder offloading.",
    },
    {
        "name": "CogVideoX-2B",
        "repo": "zai-org/CogVideoX-2b",
        "modality": "video",
        "capability": "generation",
        "architecture": "2B 3D Causal VAE + Diffusion Transformer",
        "license": "Apache-2.0",
        "commercial_use": "Permitted under Apache-2.0",
        "vram_native": "~12-16 GB VRAM (FP16/BF16)",
        "vram_optimized": "Lower with diffusers slicing/offloading",
        "deployment_notes": "Open-license local text-to-video model suitable for consumer GPUs.",
    },
    {
        "name": "CogVideoX-5B",
        "repo": "zai-org/CogVideoX-5b",
        "modality": "video",
        "capability": "generation",
        "architecture": "5B 3D Causal VAE + Diffusion Transformer",
        "license": "Custom CogVideoX License",
        "commercial_use": "Check THUDM CogVideoX license terms before commercial deployment",
        "vram_native": "~24 GB VRAM (BF16)",
        "vram_optimized": "~7-9 GB VRAM quantized (INT8/TorchAO/Quanto)",
        "deployment_notes": "Strong quality-to-VRAM ratio when quantized locally.",
    },
    {
        "name": "LTX-Video",
        "repo": "Lightricks/LTX-Video",
        "modality": "video",
        "capability": "generation",
        "architecture": "Latent Transformer Video Diffusion",
        "license": "Custom Community License Agreement",
        "commercial_use": "Review LTX community license terms for commercial restrictions",
        "vram_native": "~32-80 GB VRAM recommended for full/dev configs",
        "vram_optimized": "~12-24 GB VRAM with distilled/FP8 weights at lower resolutions",
        "deployment_notes": "Fast generation speed on modern GPUs; requires CUDA stack.",
    },
    {
        "name": "Qwen2.5-VL-3B / 7B-Instruct",
        "repo": "Qwen/Qwen2.5-VL-7B-Instruct",
        "modality": "multimodal",
        "capability": "understanding",
        "architecture": "Vision-Language Transformer (image + video frame understanding)",
        "license": "Apache-2.0",
        "commercial_use": "Permitted under Apache-2.0",
        "vram_native": "~6-8 GB (3B) / ~14-18 GB (7B) in FP16/BF16",
        "vram_optimized": "~6-8 GB (7B INT4 quantized)",
        "deployment_notes": "Handles image OCR, diagram QA, and sampled video-frame understanding locally.",
    },
    {
        "name": "OpenCLIP",
        "repo": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        "modality": "image",
        "capability": "understanding",
        "architecture": "Dual Vision-Text Contrastive Encoder (ViT + Transformer)",
        "license": "MIT / Apache-2.0 (varies by checkpoint)",
        "commercial_use": "Generally permissive; verify individual checkpoint card",
        "vram_native": "~1-2 GB (ViT-B-32) / ~4-10 GB (ViT-H/g-14)",
        "vram_optimized": "Runs comfortably on CPU for single-image embedding retrieval",
        "deployment_notes": "Lightweight local visual search, zero-shot tagging, and image-text matching.",
    },
    {
        "name": "SigLIP",
        "repo": "google/siglip-base-patch16-224",
        "modality": "image",
        "capability": "understanding",
        "architecture": "Sigmoid-Loss Vision-Language Encoder",
        "license": "Apache-2.0",
        "commercial_use": "Permitted under Apache-2.0",
        "vram_native": "~2-4 GB (Base/Large) / ~4-8 GB (So400m)",
        "vram_optimized": "CPU-feasible for low-throughput local image tagging and retrieval",
        "deployment_notes": "Strong lightweight encoder for local image-knowledge retrieval alignment.",
    },
)


def recommend_local_visual_models(modality: str, operation: str) -> List[Dict[str, Any]]:
    """Return accurate locally runnable open-source model specs matching modality/operation."""
    mod = modality.lower()
    op = operation.lower()
    out: List[Dict[str, Any]] = []
    for spec in LOCAL_OPEN_SOURCE_VISUAL_MODELS:
        if spec["capability"] != op:
            continue
        if spec["modality"] == mod or spec["modality"] == "multimodal":
            out.append(dict(spec))
    return out


# ---------------------------------------------------------------------------
# Visual Request Analyzer & Instruction Builder
# ---------------------------------------------------------------------------

_STYLE_KEYWORDS = (
    "photorealistic", "realistic", "cinematic", "minimalist", "watercolor", "oil painting",
    "sketch", "diagram", "blueprint", "3d render", "isometric", "pixel art", "anime",
    "vector", "editorial", "noir", "documentary", "scientific illustration", "technical drawing",
)
_ASPECT_RE = re.compile(r"\b(\d{1,2}:\d{1,2})\b")
_DURATION_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", re.IGNORECASE)
_FPS_RE = re.compile(r"\b(\d{2,3})\s*fps\b", re.IGNORECASE)
_MOTION_CUES = (
    "pan", "tilt", "zoom", "tracking shot", "dolly", "orbit", "slow motion",
    "timelapse", "time-lapse", "static camera", "handheld", "drone shot", "flythrough",
)


def _strip_visual_command(text: str) -> str:
    cleaned = re.sub(
        r"^(?:image|video)\s*:\s*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^(?:please\s+)?(?:generate|create|draw|paint|sketch|render|produce|animate|make|design)\s+"
        r"(?:me\s+)?(?:an?\s+|the\s+)?(?:[\w-]+\s+){0,1}"
        r"(?:image|picture|photo|photograph|illustration|diagram|artwork|poster|logo|video|clip|animation|short film|motion graphic)\s*"
        r"(?:of|showing|depicting|about|for)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" .,:;") or text.strip()


def prepare_visual_instruction(
    request: str,
    *,
    modality: str = "image",
    operation: str = "generation",
    knowledge_engine: Optional[KnowledgeEngine] = None,
    max_context_hits: int = 3,
) -> VisualInstructionPlan:
    """Analyze a visual request, enrich with verified local knowledge, and build a prompt plan.

    Never claims generation was executed and never calls any paid or external API.
    """
    mod = modality.lower()
    op = operation.lower()
    if mod not in ("image", "video"):
        raise ValueError("modality must be 'image' or 'video'.")
    if op not in ("generation", "understanding"):
        raise ValueError("operation must be 'generation' or 'understanding'.")

    subject = _strip_visual_command(request)
    lower = request.lower()

    extracted_style: Optional[str] = None
    for st in _STYLE_KEYWORDS:
        if st in lower:
            extracted_style = st
            break

    aspect_m = _ASPECT_RE.search(request)
    aspect_ratio = aspect_m.group(1) if aspect_m else ("16:9" if mod == "video" else "1:1")

    duration_seconds: Optional[float] = None
    fps: Optional[int] = None
    motion_cue: Optional[str] = None
    if mod == "video":
        dm = _DURATION_RE.search(request)
        if dm:
            duration_seconds = float(dm.group(1))
        fm = _FPS_RE.search(request)
        if fm:
            fps = int(fm.group(1))
        for mc in _MOTION_CUES:
            if mc in lower:
                motion_cue = mc
                break

    knowledge_context_used: List[Dict[str, str]] = []
    if knowledge_engine is not None and _query_terms(subject):
        hits = knowledge_engine.retrieve(subject, top_k=max_context_hits)
        for h in hits:
            knowledge_context_used.append(
                {
                    "doc_id": h.doc_id,
                    "title": h.title,
                    "category_id": h.category_id,
                    "source_name": h.source_name,
                    "snippet": h.snippet,
                }
            )

    parts = [f"Subject: {subject}"]
    if extracted_style:
        parts.append(f"Style: {extracted_style}")
    parts.append(f"Aspect Ratio: {aspect_ratio}")
    if mod == "video":
        if duration_seconds is not None:
            parts.append(f"Duration: {duration_seconds:g}s")
        if fps is not None:
            parts.append(f"Frame Rate: {fps} fps")
        if motion_cue:
            parts.append(f"Camera / Motion: {motion_cue}")
    if knowledge_context_used:
        facts = "; ".join(f"{c['title']}: {c['snippet'][:120]}" for c in knowledge_context_used[:2])
        parts.append(f"Verified Local Reference Context: {facts}")

    disclosure = (
        f"No local {mod} {op} model backend is currently attached. "
        "Brainstine's core model is a text-only decoder Transformer and does not execute "
        f"{mod} {op} directly. Below is a prepared local instruction packet ready for an "
        "open-source backend attached via VisualCapabilityRegistry."
    )

    return VisualInstructionPlan(
        user_request=request.strip(),
        modality=mod,
        operation=op,
        subject=subject,
        extracted_style=extracted_style,
        aspect_ratio=aspect_ratio,
        motion_cue=motion_cue,
        duration_seconds=duration_seconds,
        fps=fps,
        structured_prompt=" | ".join(parts),
        knowledge_context_used=knowledge_context_used,
        generation_executed=False,
        status="backend_unavailable",
        honest_disclosure=disclosure,
        recommended_local_models=recommend_local_visual_models(mod, op),
    )


class VisualCapabilityRegistry:
    """Optional registry for attaching locally runnable image/video backends."""

    def __init__(
        self,
        *,
        image_understanding: Optional[ImageUnderstandingBackend] = None,
        image_generation: Optional[ImageGenerationBackend] = None,
        video_understanding: Optional[VideoUnderstandingBackend] = None,
        video_generation: Optional[VideoGenerationBackend] = None,
    ) -> None:
        self.image_understanding = image_understanding
        self.image_generation = image_generation
        self.video_understanding = video_understanding
        self.video_generation = video_generation

    def register_image_understanding(self, backend: ImageUnderstandingBackend) -> None:
        if not isinstance(backend, ImageUnderstandingBackend):
            raise TypeError("backend must implement ImageUnderstandingBackend.")
        self.image_understanding = backend

    def register_image_generation(self, backend: ImageGenerationBackend) -> None:
        if not isinstance(backend, ImageGenerationBackend):
            raise TypeError("backend must implement ImageGenerationBackend.")
        self.image_generation = backend

    def register_video_understanding(self, backend: VideoUnderstandingBackend) -> None:
        if not isinstance(backend, VideoUnderstandingBackend):
            raise TypeError("backend must implement VideoUnderstandingBackend.")
        self.video_understanding = backend

    def register_video_generation(self, backend: VideoGenerationBackend) -> None:
        if not isinstance(backend, VideoGenerationBackend):
            raise TypeError("backend must implement VideoGenerationBackend.")
        self.video_generation = backend

    def status(self) -> Dict[str, Any]:
        return {
            "image_understanding_attached": self.image_understanding is not None,
            "image_understanding_backend": getattr(self.image_understanding, "backend_name", None),
            "image_generation_attached": self.image_generation is not None,
            "image_generation_backend": getattr(self.image_generation, "backend_name", None),
            "video_understanding_attached": self.video_understanding is not None,
            "video_understanding_backend": getattr(self.video_understanding, "backend_name", None),
            "video_generation_attached": self.video_generation is not None,
            "video_generation_backend": getattr(self.video_generation, "backend_name", None),
            "paid_external_apis_enabled": False,
        }
