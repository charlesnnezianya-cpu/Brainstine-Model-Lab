"""Brainstine Video Understanding & Audio/Music Fingerprinting Subsystem.

Required specification (``VideoUnderstandingConfig.video_full()``):
  - Shared vision encoder:     BrainstineViTConfig.vit_630m() (~630M)
  - Temporal Transformer:      24 layers, 16 heads, hidden 1,024, head dim 64, FFN 4,096
  - Initial frame sampling:    8-32 frames
  - Expanded frame processing: 64-128 frames

Also implements:
  - Scene-change detection & motion energy estimator (frame deltas)
  - Temporal event-ordering & audio-video alignment cross-attention interface
  - ``AudioFingerprintIndex``: pure PyTorch/Python constellation peak-pair
    spectral music fingerprinting (Shazam-style landmark hashing) with SQLite/JSON
    reference matching & time-offset estimation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .lm_v2 import RMSNorm, _compute_rope_cos_sin, apply_rope
from .vision_encoder import BrainstineViTConfig, BrainstineVisionEncoder


@dataclass
class VideoUnderstandingConfig:
    """Configuration for Brainstine Video Understanding (shared ViT + Temporal Transformer)."""

    architecture_version: str = "brainstine_video_understanding_v1"
    d_model: int = 1_024
    n_layers: int = 24
    n_heads: int = 16
    d_ff: int = 4_096
    initial_min_frames: int = 8
    initial_max_frames: int = 32
    expanded_max_frames: int = 128
    audio_dim: int = 1_024
    norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def video_full(cls, *, gradient_checkpointing: bool = True) -> "VideoUnderstandingConfig":
        """Exact required 24L/16H/1024D/4096 FFN temporal stack paired with ViT 630M."""
        return cls(
            architecture_version="brainstine_video_understanding_full",
            d_model=1_024,
            n_layers=24,
            n_heads=16,
            d_ff=4_096,
            initial_min_frames=8,
            initial_max_frames=32,
            expanded_max_frames=128,
            audio_dim=1_024,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def tiny_debug(cls) -> "VideoUnderstandingConfig":
        return cls(
            architecture_version="brainstine_video_understanding_tiny_debug",
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            initial_min_frames=4,
            initial_max_frames=8,
            expanded_max_frames=16,
            audio_dim=64,
            gradient_checkpointing=False,
        )


def estimate_video_understanding_params(
    video_cfg: VideoUnderstandingConfig,
    vision_cfg: BrainstineViTConfig,
) -> Dict[str, int]:
    from .vision_encoder import estimate_vit_params

    vit_p = estimate_vit_params(vision_cfg)["total"]
    d, f = video_cfg.d_model, video_cfg.d_ff
    proj_v = vision_cfg.embed_dim * d + d
    proj_a = video_cfg.audio_dim * d + d
    per_blk = 2 * d + 4 * d * d + 2 * d * f
    temporal = video_cfg.n_layers * per_blk + d
    av_cross = 4 * d * d + d
    event_head = d * 64 + 64
    head_total = proj_v + proj_a + temporal + av_cross + event_head
    return {
        "shared_vision_encoder": vit_p,
        "temporal_transformer_and_fusion": head_total,
        "total_combined": vit_p + head_total,
    }


class TemporalAttentionBlock(nn.Module):
    def __init__(self, config: VideoUnderstandingConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.d_model = config.d_model
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(b, t, self.d_model))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class BrainstineVideoUnderstanding(nn.Module):
    """Video understanding network combining shared ViT + RoPE Temporal Transformer + AV fusion."""

    def __init__(
        self,
        config: VideoUnderstandingConfig,
        vision_encoder: BrainstineVisionEncoder,
    ) -> None:
        super().__init__()
        self.config = config
        self.vision_encoder = vision_encoder
        self.frame_proj = nn.Linear(vision_encoder.config.embed_dim, config.d_model)
        self.audio_proj = nn.Linear(config.audio_dim, config.d_model)
        self.blocks = nn.ModuleList([TemporalAttentionBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.av_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.av_k = nn.Linear(config.d_model, config.d_model, bias=False)
        self.av_v = nn.Linear(config.d_model, config.d_model, bias=False)
        self.av_o = nn.Linear(config.d_model, config.d_model, bias=False)
        self.av_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.motion_head = nn.Linear(config.d_model, 64)

    def forward(
        self,
        frames: torch.Tensor,
        *,
        audio_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """frames shape: (B, T, C, H, W), optional audio_features: (B, Ta, audio_dim)."""
        bsz, n_frames, c, h, w = frames.shape
        flat = frames.view(bsz * n_frames, c, h, w)
        v_out = self.vision_encoder(flat)
        frame_embs = self.frame_proj(v_out["aligned_embedding"]).view(bsz, n_frames, self.config.d_model)

        cos, sin = _compute_rope_cos_sin(
            n_frames, self.config.d_head, self.config.rope_theta, frames.device, frame_embs.dtype
        )
        x = frame_embs
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(inp: torch.Tensor, _b: TemporalAttentionBlock = blk) -> torch.Tensor:
                    return _b(inp, cos, sin)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = self.final_norm(x)

        av_aligned = False
        if audio_features is not None:
            a = self.audio_proj(audio_features.to(dtype=x.dtype))
            nh, hd = self.config.n_heads, self.config.d_head
            q = self.av_q(self.av_norm(x)).view(bsz, n_frames, nh, hd).transpose(1, 2)
            k = self.av_k(a).view(bsz, a.shape[1], nh, hd).transpose(1, 2)
            v = self.av_v(a).view(bsz, a.shape[1], nh, hd).transpose(1, 2)
            fused = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.av_o(fused.transpose(1, 2).contiguous().view(bsz, n_frames, self.config.d_model))
            av_aligned = True

        return {
            "temporal_tokens": x,
            "video_embedding": F.normalize(x.mean(dim=1), dim=-1),
            "motion_signature": self.motion_head(x),
            "av_aligned": torch.tensor(av_aligned, device=frames.device),
        }

    def count_parameters(self, include_shared_vision: bool = True) -> int:
        if include_shared_vision:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        vision_ids = {id(p) for p in self.vision_encoder.parameters()}
        return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in vision_ids)


# ---------------------------------------------------------------------------
# Pure PyTorch Frame Sampling, Scene-Change Detection & Motion Energy
# ---------------------------------------------------------------------------

def sample_frame_indices(total_frames: int, target_frames: int = 16) -> List[int]:
    """Uniformly sample target_frames indices from [0, total_frames)."""
    if total_frames <= 0 or target_frames <= 0:
        return []
    if total_frames <= target_frames:
        return list(range(total_frames))
    if target_frames == 1:
        return [total_frames // 2]
    return [round(i * (total_frames - 1) / (target_frames - 1)) for i in range(target_frames)]


def detect_scenes_and_motion(
    frames_tchw: torch.Tensor,
    *,
    scene_threshold: float = 0.22,
) -> Dict[str, Any]:
    """Detect scene boundaries and per-frame motion energy via L1 frame deltas."""
    if frames_tchw.ndim != 4 or frames_tchw.shape[0] < 2:
        return {"scene_boundaries": [0], "motion_energy": [], "mean_motion": 0.0, "is_static": True}
    f = frames_tchw.float()
    if f.max() > 1.5:
        f = f / 255.0
    deltas = (f[1:] - f[:-1]).abs().mean(dim=(1, 2, 3))
    energy = [round(float(v), 5) for v in deltas.tolist()]
    boundaries = [0] + [idx + 1 for idx, val in enumerate(energy) if val >= scene_threshold]
    mean_m = sum(energy) / max(1, len(energy))
    return {
        "scene_boundaries": boundaries,
        "num_scenes": len(boundaries),
        "motion_energy": energy,
        "mean_motion": round(mean_m, 5),
        "is_static": mean_m < 1e-4,
    }


# ---------------------------------------------------------------------------
# Pure PyTorch Constellation Audio/Music Fingerprinting Subsystem
# ---------------------------------------------------------------------------

def _extract_constellation_hashes(
    waveform_1d: torch.Tensor,
    sample_rate: int = 16_000,
    n_fft: int = 512,
    hop_length: int = 256,
    fan_out: int = 5,
    dt_min: int = 1,
    dt_max: int = 20,
) -> List[Tuple[str, int]]:
    """Extract Shazam-style spectral landmark pair hashes (f1, f2, dt) -> anchor_frame."""
    x = waveform_1d.detach().float().flatten()
    if x.numel() < n_fft:
        return []
    window = torch.hann_window(n_fft, device=x.device)
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True).abs()
    # Log-magnitude spectrum (F, T)
    log_spec = torch.log1p(spec)
    n_freq, n_time = log_spec.shape
    # Pick top peak frequency bin per frame above frame mean + std
    peaks: List[Tuple[int, int]] = []
    for t in range(n_time):
        col = log_spec[:, t]
        thresh = col.mean() + 1.5 * col.std()
        val, idx = col.max(dim=0)
        if float(val) >= float(thresh) and float(val) > 0.25:
            peaks.append((t, int(idx)))

    hashes: List[Tuple[str, int]] = []
    for i, (t1, f1) in enumerate(peaks):
        paired = 0
        for j in range(i + 1, len(peaks)):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt < dt_min:
                continue
            if dt > dt_max:
                break
            digest = hashlib.sha1(f"{f1}|{f2}|{dt}|{sample_rate}".encode("ascii")).hexdigest()[:12]
            hashes.append((digest, t1))
            paired += 1
            if paired >= fan_out:
                break
    return hashes


class AudioFingerprintIndex:
    """Reference-recording music & audio fingerprint matcher (zero external APIs)."""

    def __init__(self, sample_rate: int = 16_000) -> None:
        self.sample_rate = sample_rate
        self._hash_map: Dict[str, List[Tuple[str, int]]] = {}
        self._tracks: Dict[str, Dict[str, Any]] = {}

    def register_track(
        self,
        track_id: str,
        waveform: torch.Tensor,
        *,
        title: str,
        artist: str = "",
        license_id: str = "unspecified",
    ) -> int:
        hashes = _extract_constellation_hashes(waveform, sample_rate=self.sample_rate)
        self._tracks[track_id] = {
            "track_id": track_id,
            "title": title,
            "artist": artist,
            "license": license_id,
            "hash_count": len(hashes),
        }
        for h, t_anchor in hashes:
            self._hash_map.setdefault(h, []).append((track_id, t_anchor))
        return len(hashes)

    def match(self, query_waveform: torch.Tensor, *, min_aligned_votes: int = 3) -> Dict[str, Any]:
        q_hashes = _extract_constellation_hashes(query_waveform, sample_rate=self.sample_rate)
        if not q_hashes:
            return {"matched": False, "reason": "no_spectral_peaks_detected", "query_hashes": 0}
        offset_votes: Counter[Tuple[str, int]] = Counter()
        for h, t_q in q_hashes:
            for track_id, t_ref in self._hash_map.get(h, ()):
                offset_votes[(track_id, t_ref - t_q)] += 1
        if not offset_votes:
            return {"matched": False, "reason": "no_reference_overlap", "query_hashes": len(q_hashes)}
        (best_track, best_dt), votes = offset_votes.most_common(1)[0]
        confidence = round(min(1.0, votes / max(1, min(len(q_hashes), 25))), 4)
        if votes < min_aligned_votes:
            return {
                "matched": False,
                "reason": "below_min_aligned_votes",
                "query_hashes": len(q_hashes),
                "top_votes": votes,
                "confidence": confidence,
            }
        return {
            "matched": True,
            "track": self._tracks[best_track],
            "aligned_votes": votes,
            "estimated_offset_frames": best_dt,
            "estimated_offset_seconds": round(best_dt * 256 / float(self.sample_rate), 3),
            "confidence": confidence,
            "query_hashes": len(q_hashes),
        }

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"sample_rate": self.sample_rate, "tracks": self._tracks, "hash_map": self._hash_map}
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return target
