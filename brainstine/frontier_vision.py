"""Brainstine Frontier Vision Model (2B) & Image Generator DiT (5B).

Separately versioned frontier architectures preserving ViT-630M & ImageDiT-1B:
  C. FrontierVisionEncoder (`vision_2b()`):
     - 40 layers, d_model=2,048, n_heads=32, d_ff=8,192
     - 1,024x1,024 resolution, patch size 14 (73x73 = 5,329 patches)
     - ~2.02B parameters (exact meta count == analytical estimate)
  D. FrontierImageDiT (`image_dit_5b()`):
     - 48 layers, d_model=2,560, n_heads=32, d_ff=10,240
     - 1,024x1,024 initial output resolution (latent 128x128 @ 8x downsample)
     - AdaLN-modulated self-attn + text cross-attn + FFN + flow-matching loss
     - ~5.04B parameters (exact meta count == analytical estimate)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .image_dit import _timestep_embedding
from .lm_v2 import RMSNorm


# =============================================================================
# C. Frontier Vision Encoder (~2B)
# =============================================================================


@dataclass
class FrontierVisionConfig:
    architecture_version: str = "brainstine_frontier_vision_2b_v1"
    image_size: int = 1024
    patch_size: int = 14
    in_channels: int = 3
    d_model: int = 2_048
    n_layers: int = 40
    n_heads: int = 32
    d_ff: int = 8_192
    embed_dim: int = 2_048
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def vision_2b(cls, *, gradient_checkpointing: bool = True) -> "FrontierVisionConfig":
        return cls(gradient_checkpointing=gradient_checkpointing)

    @classmethod
    def tiny_debug(cls) -> "FrontierVisionConfig":
        return cls(
            architecture_version="brainstine_frontier_vision_tiny_debug",
            image_size=56,
            patch_size=14,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            embed_dim=64,
            gradient_checkpointing=False,
        )


class _FrontierViTBlock(nn.Module):
    def __init__(self, cfg: FrontierVisionConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=False)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(b, n, d))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class FrontierVisionEncoder(nn.Module):
    """High-resolution 1024x1024 patch-14 Vision Transformer (~2B parameters)."""

    def __init__(self, config: FrontierVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = nn.Conv2d(
            config.in_channels,
            config.d_model,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + config.num_patches, config.d_model))
        self.blocks = nn.ModuleList([_FrontierViTBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.proj_head = nn.Linear(config.d_model, config.embed_dim, bias=False)
        if self.cls_token.device.type != "meta":
            nn.init.normal_(self.cls_token, std=0.02)
            nn.init.normal_(self.pos_embed, std=0.02)

    def _interp_pos(self, gh: int, gw: int) -> torch.Tensor:
        if gh * gw == self.config.num_patches:
            return self.pos_embed
        cls_pos = self.pos_embed[:, :1, :]
        patch_pos = self.pos_embed[:, 1:, :].reshape(1, self.config.grid_size, self.config.grid_size, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        return torch.cat([cls_pos, patch_pos.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)], dim=1)

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        p = self.patch_embed(pixel_values)  # (B, D, Gh, Gw)
        b, d, gh, gw = p.shape
        x = p.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + self._interp_pos(gh, gw)
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            x = grad_checkpoint(blk, x, use_reentrant=False) if use_ckpt else blk(x)
        x = self.norm(x)
        pooled = self.proj_head(x[:, 0, :])
        patch_tokens = x[:, 1:, :]
        return {
            "patch_tokens": patch_tokens,
            "patch_tokens_normalized": F.normalize(patch_tokens.float(), dim=-1),
            "cls_token": x[:, 0, :],
            "pooled": pooled,
            "pooled_normalized": F.normalize(pooled.float(), dim=-1),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def estimate_frontier_vision_params(cfg: FrontierVisionConfig) -> Dict[str, int]:
    d, f = cfg.d_model, cfg.d_ff
    patch = cfg.in_channels * cfg.patch_size * cfg.patch_size * d + d
    tokens = d + (1 + cfg.num_patches) * d
    per_blk = 4 * d * d + 2 * d * f + 2 * d
    head = d + d * cfg.embed_dim
    return {
        "patch_and_pos": patch + tokens,
        "transformer_blocks": cfg.n_layers * per_blk,
        "head": head,
        "total": patch + tokens + cfg.n_layers * per_blk + head,
    }


# =============================================================================
# D. Frontier Image Generator DiT (~5B)
# =============================================================================


@dataclass
class FrontierImageDiTConfig:
    architecture_version: str = "brainstine_frontier_image_dit_5b_v1"
    image_size: int = 1024
    latent_downsample: int = 8
    latent_channels: int = 16
    patch_size: int = 2
    d_model: int = 2_560
    n_layers: int = 48
    n_heads: int = 32
    d_ff: int = 10_240
    text_dim: int = 2_560
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = True
    use_adaln_zero: bool = False  # False preserves exact v1 registry param count (5,047,633,984)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def latent_size(self) -> int:
        return self.image_size // self.latent_downsample

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def image_dit_5b(cls, *, gradient_checkpointing: bool = True) -> "FrontierImageDiTConfig":
        return cls(gradient_checkpointing=gradient_checkpointing)

    @classmethod
    def image_dit_adaln_v2(cls, *, gradient_checkpointing: bool = True) -> "FrontierImageDiTConfig":
        """Experimental v2 config enabling full adaLN-Zero scale/shift/gate modulation."""
        return cls(
            architecture_version="brainstine_frontier_image_dit_adaln_v2",
            gradient_checkpointing=gradient_checkpointing,
            use_adaln_zero=True,
        )

    @classmethod
    def tiny_debug(cls, *, use_adaln_zero: bool = False) -> "FrontierImageDiTConfig":
        return cls(
            architecture_version="brainstine_frontier_image_dit_tiny_debug",
            image_size=64,
            latent_downsample=8,
            latent_channels=4,
            patch_size=2,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            text_dim=64,
            gradient_checkpointing=False,
            use_adaln_zero=use_adaln_zero,
        )


class _FrontierDiTBlock(nn.Module):
    def __init__(self, cfg: FrontierImageDiTConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.norm_s = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.sq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.sk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.sv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.so = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm_c = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.cq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ck = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.cv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.co = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.use_adaln_zero = bool(cfg.use_adaln_zero)
        if self.use_adaln_zero:
            # 6 modulation vectors: shift/scale/gate for self-attn and FFN
            self.adaln_mlp = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, 6 * cfg.d_model, bias=True))
            nn.init.zeros_(self.adaln_mlp[-1].weight)
            nn.init.zeros_(self.adaln_mlp[-1].bias)

    def _mha(self, q_in: torch.Tensor, kv_in: torch.Tensor, qp: nn.Linear, kp: nn.Linear, vp: nn.Linear, op: nn.Linear) -> torch.Tensor:
        b, tq, d = q_in.shape
        tk = kv_in.shape[1]
        q = qp(q_in).view(b, tq, self.n_heads, self.d_head).transpose(1, 2)
        k = kp(kv_in).view(b, tk, self.n_heads, self.d_head).transpose(1, 2)
        v = vp(kv_in).view(b, tk, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return op(y.transpose(1, 2).contiguous().view(b, tq, d))

    def forward(self, x: torch.Tensor, text_ctx: torch.Tensor, t_bias: torch.Tensor) -> torch.Tensor:
        if self.use_adaln_zero:
            shift_s, scale_s, gate_s, shift_f, scale_f, gate_f = self.adaln_mlp(t_bias).chunk(6, dim=-1)
            hs = self.norm_s(x) * (1.0 + scale_s) + shift_s
            x = x + gate_s * self._mha(hs, hs, self.sq, self.sk, self.sv, self.so)
            x = x + self._mha(self.norm_c(x), text_ctx, self.cq, self.ck, self.cv, self.co)
            hf = self.norm_f(x) * (1.0 + scale_f) + shift_f
            x = x + gate_f * self.fc2(F.gelu(self.fc1(hf)))
            return x
        hs = self.norm_s(x) + t_bias
        x = x + self._mha(hs, hs, self.sq, self.sk, self.sv, self.so)
        x = x + self._mha(self.norm_c(x), text_ctx, self.cq, self.ck, self.cv, self.co)
        x = x + self.fc2(F.gelu(self.fc1(self.norm_f(x))))
        return x


class FrontierImageDiT(nn.Module):
    """5B Diffusion Transformer for 1024x1024 text-to-image flow matching."""

    def __init__(self, config: FrontierImageDiTConfig) -> None:
        super().__init__()
        self.config = config
        self.in_patch = nn.Conv2d(
            config.latent_channels,
            config.d_model,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(256, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.text_proj = nn.Linear(config.text_dim, config.d_model, bias=False)
        self.blocks = nn.ModuleList([_FrontierDiTBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        p2 = config.patch_size * config.patch_size
        self.out_proj = nn.Linear(config.d_model, config.latent_channels * p2, bias=True)
        if self.out_proj.weight.device.type != "meta":
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def _unpatchify(self, x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        b = x.shape[0]
        p, c = self.config.patch_size, self.config.latent_channels
        return x.view(b, gh, gw, p, p, c).permute(0, 5, 1, 3, 2, 4).contiguous().view(b, c, gh * p, gw * p)

    def forward(self, noisy_latent: torch.Tensor, timesteps: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        p = self.in_patch(noisy_latent)
        b, d, gh, gw = p.shape
        x = p.flatten(2).transpose(1, 2)
        t_bias = self.time_mlp(_timestep_embedding(timesteps, 256).to(dtype=x.dtype)).unsqueeze(1)
        if text_embeddings.ndim == 2:
            text_embeddings = text_embeddings.unsqueeze(1)
        txt = self.text_proj(text_embeddings.to(dtype=x.dtype))
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: _FrontierDiTBlock = blk) -> torch.Tensor:
                    return _b(h, txt, t_bias)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, txt, t_bias)
        return self._unpatchify(self.out_proj(self.final_norm(x)), gh, gw)

    def flow_matching_loss(
        self,
        clean_latent: torch.Tensor,
        text_embeddings: torch.Tensor,
        *,
        cond_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        if cond_drop_prob > 0.0:
            keep = (torch.rand(clean_latent.shape[0], device=text_embeddings.device) >= cond_drop_prob).to(dtype=text_embeddings.dtype)
            view_shape = (clean_latent.shape[0],) + (1,) * (text_embeddings.ndim - 1)
            text_embeddings = text_embeddings * keep.view(view_shape)
        noise = torch.randn_like(clean_latent)
        t = torch.rand(clean_latent.shape[0], device=clean_latent.device, dtype=clean_latent.dtype)
        tv = t.view(-1, 1, 1, 1)
        x_t = (1.0 - tv) * noise + tv * clean_latent
        pred_v = self.forward(x_t, t * 1000.0, text_embeddings)
        return F.mse_loss(pred_v.float(), (clean_latent - noise).float())

    def _guided_velocity(
        self,
        x: torch.Tensor,
        t_vec: torch.Tensor,
        text_embeddings: torch.Tensor,
        cfg_scale: float,
    ) -> torch.Tensor:
        v_cond = self.forward(x, t_vec, text_embeddings)
        if cfg_scale <= 1.0:
            return v_cond
        v_uncond = self.forward(x, t_vec, torch.zeros_like(text_embeddings))
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    @torch.no_grad()
    def sample_euler(
        self,
        text_embeddings: torch.Tensor,
        *,
        latent_shape: Tuple[int, int, int, int],
        num_steps: int = 4,
        cfg_scale: float = 1.0,
        sampler: str = "euler",  # "euler" | "heun"
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        gen = torch.Generator(device=text_embeddings.device)
        if seed is not None:
            gen.manual_seed(seed)
        x = torch.randn(latent_shape, device=text_embeddings.device, dtype=text_embeddings.dtype, generator=gen)
        steps = max(1, int(num_steps))
        dt = 1.0 / steps
        for i in range(steps):
            t_cur = torch.full((latent_shape[0],), i * dt * 1000.0, device=x.device, dtype=x.dtype)
            v1 = self._guided_velocity(x, t_cur, text_embeddings, cfg_scale)
            if sampler == "heun" and i < steps - 1:
                x_pred = x + dt * v1
                t_next = torch.full((latent_shape[0],), (i + 1) * dt * 1000.0, device=x.device, dtype=x.dtype)
                v2 = self._guided_velocity(x_pred, t_next, text_embeddings, cfg_scale)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def estimate_frontier_image_dit_params(cfg: FrontierImageDiTConfig) -> Dict[str, int]:
    d, f, c, p2 = cfg.d_model, cfg.d_ff, cfg.latent_channels, cfg.patch_size ** 2
    io_p = (c * p2 * d + d) + (d * c * p2 + c * p2)
    cond = (256 * d + d + d * d + d) + (cfg.text_dim * d)
    per_blk = 4 * d * d + 4 * d * d + 2 * d * f + 3 * d
    return {
        "patch_io": io_p,
        "conditioning": cond,
        "transformer_blocks": cfg.n_layers * per_blk,
        "final_norm": d,
        "total": io_p + cond + cfg.n_layers * per_blk + d,
    }
