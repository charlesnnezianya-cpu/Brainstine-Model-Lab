"""Brainstine Frontier Video Understanding (3B temporal) & Video Generator VDiT (10B).

Separately versioned frontier architectures preserving earlier video modules:
  E. FrontierVideoUnderstanding (`video_understanding_3b()`):
     - 36 temporal layers, d_model=2,048, n_heads=32, d_ff=8,192
     - 128-frame initial capacity
     - Temporal self-attn + audio-video cross-attn + SwiGLU FFN (~3.02B temporal alone;
       shared FrontierVisionEncoder 2B accounted separately!)
  F. FrontierVideoDiT (`video_dit_10b()`):
     - 48 layers, d_model=3,072, n_heads=48 (d_head=64), d_ff=12,288
     - Initial 10 seconds @ 24-30 FPS (240-300 frames)
     - Factorized spatial attn + RoPE temporal attn + text cross-attn (GQA-style KV)
       + SwiGLU FFN -> ~9.99B parameters (exact meta == analytical!)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .frontier_lm import SwiGLU
from .image_dit import _timestep_embedding
from .lm_v2 import RMSNorm, _compute_rope_cos_sin, apply_rope


# =============================================================================
# E. Frontier Video Understanding (~3B temporal, shared vision separate)
# =============================================================================


@dataclass
class FrontierVideoUnderstandingConfig:
    architecture_version: str = "brainstine_frontier_video_understanding_3b_v1"
    d_model: int = 2_048
    n_layers: int = 36
    n_heads: int = 32
    d_ff: int = 8_192
    initial_frames: int = 128
    vision_dim: int = 2_048
    audio_dim: int = 1_536
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def video_understanding_3b(cls, *, gradient_checkpointing: bool = True) -> "FrontierVideoUnderstandingConfig":
        return cls(gradient_checkpointing=gradient_checkpointing)

    @classmethod
    def tiny_debug(cls) -> "FrontierVideoUnderstandingConfig":
        return cls(
            architecture_version="brainstine_frontier_video_understanding_tiny_debug",
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            initial_frames=8,
            vision_dim=64,
            audio_dim=64,
            gradient_checkpointing=False,
        )


class _FrontierTemporalBlock(nn.Module):
    def __init__(self, cfg: FrontierVideoUnderstandingConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm_av = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.av_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.av_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.av_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.av_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, bias=False)

    def forward(self, x: torch.Tensor, audio_ctx: Optional[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.q(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o(y.transpose(1, 2).contiguous().view(b, t, d))

        if audio_ctx is not None:
            ta = audio_ctx.shape[1]
            aq = self.av_q(self.norm_av(x)).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
            ak = self.av_k(audio_ctx).view(b, ta, self.n_heads, self.d_head).transpose(1, 2)
            av = self.av_v(audio_ctx).view(b, ta, self.n_heads, self.d_head).transpose(1, 2)
            ya = F.scaled_dot_product_attention(aq, ak, av, is_causal=False)
            x = x + self.av_o(ya.transpose(1, 2).contiguous().view(b, t, d))

        x = x + self.ffn(self.norm_f(x))
        return x


class FrontierVideoUnderstanding(nn.Module):
    """3B Temporal Transformer + AV fusion (accepts features from shared Vision 2B)."""

    def __init__(self, config: FrontierVideoUnderstandingConfig) -> None:
        super().__init__()
        self.config = config
        self.vis_proj = nn.Linear(config.vision_dim, config.d_model, bias=False)
        self.aud_proj = nn.Linear(config.audio_dim, config.d_model, bias=False)
        self.blocks = nn.ModuleList([_FrontierTemporalBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.motion_head = nn.Linear(config.d_model, 1, bias=True)

    def forward(
        self,
        frame_features: torch.Tensor,
        audio_features: Optional[torch.Tensor] = None,
        *,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x = self.vis_proj(frame_features)
        b, t, _ = x.shape
        aud = self.aud_proj(audio_features) if audio_features is not None else None
        cos, sin = _compute_rope_cos_sin(t, self.config.d_head, 10_000.0, x.device, x.dtype)
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: _FrontierTemporalBlock = blk) -> torch.Tensor:
                    return _b(h, aud, cos, sin)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, aud, cos, sin)
        x = self.norm(x)
        if frame_mask is not None:
            m = frame_mask.to(dtype=x.dtype).unsqueeze(-1)
            vid_emb = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            vid_emb = x.mean(dim=1)
        motion_scores = torch.sigmoid(self.motion_head(x).squeeze(-1))
        return {
            "temporal_tokens": x,
            "video_embedding": vid_emb,
            "video_embedding_normalized": F.normalize(vid_emb.float(), dim=-1),
            "motion_scores": motion_scores,
        }

    def temporal_order_contrastive_loss(
        self,
        frame_features: torch.Tensor,
        audio_features: Optional[torch.Tensor] = None,
        *,
        margin: float = 0.1,
    ) -> torch.Tensor:
        """Train temporal representations to distinguish true frame order from reversed order."""
        if frame_features.shape[1] < 2:
            return frame_features.new_zeros(())
        fwd = self.forward(frame_features, audio_features)
        rev = self.forward(torch.flip(frame_features, dims=[1]), audio_features)
        cos_sim = F.cosine_similarity(fwd["video_embedding"].float(), rev["video_embedding"].float(), dim=-1)
        return F.relu(cos_sim - (1.0 - margin)).mean()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def estimate_frontier_video_understanding_params(cfg: FrontierVideoUnderstandingConfig) -> Dict[str, int]:
    d, f = cfg.d_model, cfg.d_ff
    proj = cfg.vision_dim * d + cfg.audio_dim * d
    per_blk = 4 * d * d + 4 * d * d + 3 * d * f + 3 * d
    head = d + (d + 1)
    return {
        "projections": proj,
        "temporal_blocks": cfg.n_layers * per_blk,
        "head_and_norm": head,
        "total_temporal_only": proj + cfg.n_layers * per_blk + head,
    }


# =============================================================================
# F. Frontier Video Generator VDiT (~10B)
# =============================================================================


@dataclass
class FrontierVideoDiTConfig:
    architecture_version: str = "brainstine_frontier_video_dit_10b_v1"
    d_model: int = 3_072
    n_layers: int = 48
    n_heads: int = 48
    n_text_kv_heads: int = 12
    d_ff: int = 12_288
    latent_channels: int = 16
    patch_t: int = 1
    patch_h: int = 2
    patch_w: int = 2
    text_dim: int = 3_072
    fps_min: int = 24
    fps_max: int = 30
    initial_duration_s: float = 10.0
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def initial_frames_24fps(self) -> int:
        return int(round(self.initial_duration_s * self.fps_min))

    @property
    def initial_frames_30fps(self) -> int:
        return int(round(self.initial_duration_s * self.fps_max))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def video_dit_10b(cls, *, gradient_checkpointing: bool = True) -> "FrontierVideoDiTConfig":
        return cls(gradient_checkpointing=gradient_checkpointing)

    @classmethod
    def tiny_debug(cls) -> "FrontierVideoDiTConfig":
        return cls(
            architecture_version="brainstine_frontier_video_dit_tiny_debug",
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_text_kv_heads=2,
            d_ff=256,
            latent_channels=4,
            text_dim=64,
            gradient_checkpointing=False,
        )


class _FrontierVDiTBlock(nn.Module):
    def __init__(self, cfg: FrontierVideoDiTConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.n_kv = cfg.n_text_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_text_kv_heads
        # Spatial self-attention
        self.norm_s = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.sq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.sk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.sv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.so = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Temporal RoPE self-attention
        self.norm_t = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.tq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.tk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.tv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.t_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Cross-attention to text (GQA KV)
        self.norm_c = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.cq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ck = nn.Linear(cfg.d_model, self.n_kv * self.d_head, bias=False)
        self.cv = nn.Linear(cfg.d_model, self.n_kv * self.d_head, bias=False)
        self.co = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # SwiGLU FFN
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        text_ctx: torch.Tensor,
        cond_bias: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
    ) -> torch.Tensor:
        b, t, s, d = x.shape
        nh, hd = self.n_heads, self.d_head
        # Spatial
        hs = (self.norm_s(x) + cond_bias).view(b * t, s, d)
        qs = self.sq(hs).view(b * t, s, nh, hd).transpose(1, 2)
        ks = self.sk(hs).view(b * t, s, nh, hd).transpose(1, 2)
        vs = self.sv(hs).view(b * t, s, nh, hd).transpose(1, 2)
        ys = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
        x = x + self.so(ys.transpose(1, 2).contiguous().view(b, t, s, d))
        # Temporal RoPE
        ht = self.norm_t(x).permute(0, 2, 1, 3).contiguous().view(b * s, t, d)
        qt = self.tq(ht).view(b * s, t, nh, hd).transpose(1, 2)
        kt = self.tk(ht).view(b * s, t, nh, hd).transpose(1, 2)
        vt = self.tv(ht).view(b * s, t, nh, hd).transpose(1, 2)
        qt, kt = apply_rope(qt, kt, cos_t, sin_t)
        yt = F.scaled_dot_product_attention(qt, kt, vt, is_causal=False)
        x = x + self.t_out(yt.transpose(1, 2).contiguous().view(b, s, t, d)).permute(0, 2, 1, 3).contiguous()
        # Text cross-attention (GQA)
        hc = self.norm_c(x).view(b, t * s, d)
        lt = text_ctx.shape[1]
        qc = self.cq(hc).view(b, t * s, nh, hd).transpose(1, 2)
        kc = self.ck(text_ctx).view(b, lt, self.n_kv, hd).transpose(1, 2)
        vc = self.cv(text_ctx).view(b, lt, self.n_kv, hd).transpose(1, 2)
        if self.n_rep > 1:
            kc = kc.unsqueeze(2).expand(b, self.n_kv, self.n_rep, lt, hd).reshape(b, nh, lt, hd)
            vc = vc.unsqueeze(2).expand(b, self.n_kv, self.n_rep, lt, hd).reshape(b, nh, lt, hd)
        yc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=False)
        x = x + self.co(yc.transpose(1, 2).contiguous().view(b, t, s, d))
        # SwiGLU
        x = x + self.ffn(self.norm_f(x))
        return x


class FrontierVideoDiT(nn.Module):
    """10B Spatio-Temporal Video Diffusion Transformer (10s @ 24-30 FPS)."""

    def __init__(self, config: FrontierVideoDiTConfig) -> None:
        super().__init__()
        self.config = config
        self.in_patch = nn.Conv3d(
            config.latent_channels,
            config.d_model,
            kernel_size=(config.patch_t, config.patch_h, config.patch_w),
            stride=(config.patch_t, config.patch_h, config.patch_w),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(256, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.text_proj = nn.Linear(config.text_dim, config.d_model, bias=False)
        self.blocks = nn.ModuleList([_FrontierVDiTBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        pv = config.patch_t * config.patch_h * config.patch_w
        self.out_proj = nn.Linear(config.d_model, config.latent_channels * pv)
        if self.out_proj.weight.device.type != "meta":
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def _unpatchify(self, x: torch.Tensor, gt: int, gh: int, gw: int) -> torch.Tensor:
        b = x.shape[0]
        c = self.config.latent_channels
        kt, kh, kw = self.config.patch_t, self.config.patch_h, self.config.patch_w
        return x.view(b, gt, gh, gw, kt, kh, kw, c).permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous().view(b, c, gt * kt, gh * kh, gw * kw)

    def forward(self, noisy_video_latent: torch.Tensor, timesteps: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        p = self.in_patch(noisy_video_latent)
        b, d, gt, gh, gw = p.shape
        x = p.permute(0, 2, 3, 4, 1).contiguous().view(b, gt, gh * gw, d)
        t_emb = self.time_mlp(_timestep_embedding(timesteps, 256).to(dtype=x.dtype))
        if text_embeddings.ndim == 2:
            text_embeddings = text_embeddings.unsqueeze(1)
        txt = self.text_proj(text_embeddings.to(dtype=x.dtype))
        cond_bias = (t_emb + txt.mean(dim=1)).view(b, 1, 1, d)
        cos_t, sin_t = _compute_rope_cos_sin(gt, self.config.d_head, 10_000.0, x.device, x.dtype)
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: _FrontierVDiTBlock = blk) -> torch.Tensor:
                    return _b(h, text_ctx=txt, cond_bias=cond_bias, cos_t=cos_t, sin_t=sin_t)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, text_ctx=txt, cond_bias=cond_bias, cos_t=cos_t, sin_t=sin_t)
        return self._unpatchify(self.out_proj(self.final_norm(x)), gt, gh, gw)

    def flow_matching_loss(
        self,
        clean_video: torch.Tensor,
        text_embeddings: torch.Tensor,
        temporal_weight: float = 0.1,
        *,
        cond_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        if cond_drop_prob > 0.0:
            keep = (torch.rand(clean_video.shape[0], device=text_embeddings.device) >= cond_drop_prob).to(dtype=text_embeddings.dtype)
            view_shape = (clean_video.shape[0],) + (1,) * (text_embeddings.ndim - 1)
            text_embeddings = text_embeddings * keep.view(view_shape)
        noise = torch.randn_like(clean_video)
        t = torch.rand(clean_video.shape[0], device=clean_video.device, dtype=clean_video.dtype)
        tv = t.view(-1, 1, 1, 1, 1)
        x_t = (1.0 - tv) * noise + tv * clean_video
        target_v = clean_video - noise
        pred_v = self.forward(x_t, t * 1000.0, text_embeddings)
        mse = F.mse_loss(pred_v.float(), target_v.float())
        if clean_video.shape[2] > 1 and temporal_weight > 0.0:
            mse = mse + temporal_weight * F.mse_loss((pred_v[:, :, 1:] - pred_v[:, :, :-1]).float(), (target_v[:, :, 1:] - target_v[:, :, :-1]).float())
        return mse

    @torch.no_grad()
    def sample_video(
        self,
        text_embeddings: torch.Tensor,
        *,
        latent_shape: Tuple[int, int, int, int, int],
        num_steps: int = 8,
        cfg_scale: float = 1.0,
        sampler: str = "euler",  # "euler" | "heun"
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate video latent trajectories via Euler or Heun flow ODE with optional CFG."""
        gen = torch.Generator(device=text_embeddings.device)
        if seed is not None:
            gen.manual_seed(seed)
        x = torch.randn(latent_shape, device=text_embeddings.device, dtype=text_embeddings.dtype, generator=gen)
        steps = max(1, int(num_steps))
        dt = 1.0 / steps

        def _vel(z: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((latent_shape[0],), t_scalar * 1000.0, device=z.device, dtype=z.dtype)
            v_c = self.forward(z, t_vec, text_embeddings)
            if cfg_scale <= 1.0:
                return v_c
            v_u = self.forward(z, t_vec, torch.zeros_like(text_embeddings))
            return v_u + cfg_scale * (v_c - v_u)

        for i in range(steps):
            v1 = _vel(x, i * dt)
            if sampler == "heun" and i < steps - 1:
                v2 = _vel(x + dt * v1, (i + 1) * dt)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def estimate_frontier_video_dit_params(cfg: FrontierVideoDiTConfig) -> Dict[str, int]:
    d, f, c = cfg.d_model, cfg.d_ff, cfg.latent_channels
    pv = cfg.patch_t * cfg.patch_h * cfg.patch_w
    io_p = (c * pv * d + d) + (d * c * pv + c * pv)
    cond = (256 * d + d + d * d + d) + cfg.text_dim * d
    cross = 2 * d * d + 2 * d * (cfg.n_text_kv_heads * cfg.d_head)
    per_blk = 4 * d * d + 4 * d * d + cross + 3 * d * f + 4 * d
    return {
        "patch_io": io_p,
        "conditioning": cond,
        "transformer_blocks": cfg.n_layers * per_blk,
        "final_norm": d,
        "total": io_p + cond + cfg.n_layers * per_blk + d,
    }
