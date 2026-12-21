"""Brainstine Vision Encoder — ~630M-Parameter Vision Transformer (ViT).

Required specification (``BrainstineViTConfig.vit_630m()``):
  - Architecture:       Vision Transformer (Pre-Norm RMSNorm, patch embedding)
  - Layers:             32
  - Attention heads:    20
  - Hidden dimension:   1,280
  - Head dimension:     64
  - Feed-forward dim:   5,120
  - Initial resolution: 448 x 448
  - Patch size:         14 x 14 (1,024 patches)
  - Approx. parameters: ~630 million

Includes image preprocessing (pure PyTorch resize/normalize/tiling for high-res
diagrams and screenshots), dynamic 2D positional embedding interpolation, OCR
region hook protocol, and image-text contrastive alignment projection head.
Zero external pretrained weights or APIs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .lm_v2 import RMSNorm


@dataclass
class BrainstineViTConfig:
    """Configuration for Brainstine's standalone Vision Transformer."""

    architecture_version: str = "brainstine_vit_v1"
    image_size: int = 448
    patch_size: int = 14
    in_channels: int = 3
    d_model: int = 1_280
    n_layers: int = 32
    n_heads: int = 20
    d_ff: int = 5_120
    embed_dim: int = 1_280  # Contrastive image-text alignment projection dim
    dropout: float = 0.0
    bias: bool = True
    norm_eps: float = 1e-6
    init_std: float = 0.02
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})."
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )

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
    def vit_630m(cls, *, gradient_checkpointing: bool = True) -> "BrainstineViTConfig":
        """Exact required ~630M-parameter ViT (32L, 20H, 1280D, 5120 FFN, 448px, p=14)."""
        return cls(
            architecture_version="brainstine_vit_630m",
            image_size=448,
            patch_size=14,
            d_model=1_280,
            n_layers=32,
            n_heads=20,
            d_ff=5_120,
            embed_dim=1_280,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def tiny_debug(cls) -> "BrainstineViTConfig":
        """Tiny executable config for real CPU forward/backward/alignment tests."""
        return cls(
            architecture_version="brainstine_vit_tiny_debug",
            image_size=56,
            patch_size=14,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            embed_dim=64,
            gradient_checkpointing=False,
        )


def estimate_vit_params(config: BrainstineViTConfig) -> Dict[str, int]:
    d, f, p, c = config.d_model, config.d_ff, config.patch_size, config.in_channels
    b = 1 if config.bias else 0
    patch_emb = (c * p * p * d) + d
    cls_pos = d + (config.num_patches + 1) * d
    per_block = 2 * d + (4 * (d * d + b * d)) + ((d * f + b * f) + (f * d + b * d))
    blocks = config.n_layers * per_block
    final_norm = d
    proj = d * config.embed_dim + config.embed_dim
    total = patch_emb + cls_pos + blocks + final_norm + proj
    return {
        "patch_embedding": patch_emb,
        "cls_and_pos_embeddings": cls_pos,
        "transformer_blocks": blocks,
        "final_norm": final_norm,
        "alignment_projection": proj,
        "total": total,
    }


def estimate_vit_memory_gib(config: BrainstineViTConfig, *, batch_size: int = 1, dtype_bytes: int = 2) -> Dict[str, float]:
    total_params = estimate_vit_params(config)["total"]
    gib = float(1024**3)
    w = (total_params * dtype_bytes) / gib
    g = (total_params * dtype_bytes) / gib
    o = (total_params * 8) / gib
    tokens = config.num_patches + 1
    act_one = batch_size * tokens * (6 * config.d_model + 2 * config.d_ff) * dtype_bytes
    act = (act_one * (2 if config.gradient_checkpointing else config.n_layers)) / gib
    return {
        "total_params": float(total_params),
        "weights_gib": round(w, 3),
        "train_total_est_gib": round(w + g + o + act, 3),
        "num_patches": config.num_patches,
        "fits_colab_t4_16gb_train": (w + g + o + act) <= 14.5,
    }


@runtime_checkable
class OCRHook(Protocol):
    """Optional local OCR engine hook (zero external paid APIs)."""

    def extract_text(self, image_tensor: torch.Tensor) -> List[Dict[str, Any]]: ...


class ViTAttention(nn.Module):
    def __init__(self, config: BrainstineViTConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.d_model = config.d_model
        self.dropout_p = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, _ = x.shape
        qkv = self.qkv(x).view(bsz, n_tok, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
        )
        y = y.transpose(1, 2).contiguous().view(bsz, n_tok, self.d_model)
        return self.out_proj(y)


class ViTBlock(nn.Module):
    def __init__(self, config: BrainstineViTConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = ViTAttention(config)
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.fc2(self.act(self.fc1(self.norm2(x)))))
        return x


def preprocess_image_tensor(
    image: torch.Tensor,
    target_size: int = 448,
    *,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> torch.Tensor:
    """Normalize and bilinear-resize image tensor (B, C, H, W) or (C, H, W) to target_size."""
    x = image.float()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.max() > 1.5:
        x = x / 255.0
    if x.shape[-2] != target_size or x.shape[-1] != target_size:
        x = F.interpolate(x, size=(target_size, target_size), mode="bilinear", align_corners=False)
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


def tile_high_resolution_image(
    image: torch.Tensor,
    *,
    tile_size: int = 448,
    max_tiles: int = 4,
) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    """Split a high-resolution diagram/screenshot into non-overlapping crops + global thumbnail."""
    x = image.unsqueeze(0) if image.ndim == 3 else image
    _, c, h, w = x.shape
    tiles: List[torch.Tensor] = [preprocess_image_tensor(x, tile_size).squeeze(0)]
    coords: List[Tuple[int, int]] = [(0, 0)]
    if max_tiles > 1 and (h > tile_size or w > tile_size):
        gh = max(1, min(2, math.ceil(h / tile_size)))
        gw = max(1, min(2, math.ceil(w / tile_size)))
        for gy in range(gh):
            for gx in range(gw):
                if len(tiles) >= max_tiles:
                    break
                y0 = int(gy * h / gh)
                y1 = int((gy + 1) * h / gh)
                x0 = int(gx * w / gw)
                x1 = int((gx + 1) * w / gw)
                crop = x[:, :, y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
                tiles.append(preprocess_image_tensor(crop, tile_size).squeeze(0))
                coords.append((gy, gx))
    return torch.stack(tiles, dim=0), coords


class BrainstineVisionEncoder(nn.Module):
    """Standalone Vision Transformer encoder with dynamic resolution & image-text head."""

    def __init__(self, config: BrainstineViTConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = nn.Conv2d(
            config.in_channels,
            config.d_model,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, config.num_patches + 1, config.d_model))
        self.blocks = nn.ModuleList([ViTBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.align_proj = nn.Linear(config.d_model, config.embed_dim, bias=True)
        self.ocr_hook: Optional[OCRHook] = None

        if self.cls_token.device.type != "meta":
            nn.init.normal_(self.cls_token, std=config.init_std)
            nn.init.normal_(self.pos_embed, std=config.init_std)

    def _interpolate_pos_embed(self, h_grid: int, w_grid: int) -> torch.Tensor:
        if h_grid == self.config.grid_size and w_grid == self.config.grid_size:
            return self.pos_embed
        cls_pos = self.pos_embed[:, :1, :]
        patch_pos = self.pos_embed[:, 1:, :].reshape(
            1, self.config.grid_size, self.config.grid_size, self.config.d_model
        ).permute(0, 3, 1, 2)
        interp = F.interpolate(
            patch_pos, size=(h_grid, w_grid), mode="bicubic", align_corners=False
        ).permute(0, 2, 3, 1).reshape(1, h_grid * w_grid, self.config.d_model)
        return torch.cat([cls_pos, interp], dim=1)

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = pixel_values.shape[0]
        feats = self.patch_embed(pixel_values)  # (B, D, H', W')
        h_g, w_g = feats.shape[-2], feats.shape[-1]
        tokens = feats.flatten(2).transpose(1, 2)  # (B, N, D)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls_tok, tokens], dim=1) + self._interpolate_pos_embed(h_g, w_g)

        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                x = grad_checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.final_norm(x)
        pooled = x[:, 0, :]
        aligned = F.normalize(self.align_proj(pooled), dim=-1)
        return {
            "last_hidden_state": x,
            "patch_tokens": x[:, 1:, :],
            "pooled": pooled,
            "aligned_embedding": aligned,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_parameters(self) -> int:
        return self.count_parameters()


def contrastive_image_text_loss(
    image_emb: torch.Tensor,
    text_emb: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE loss for image-text alignment training."""
    img = F.normalize(image_emb.float(), dim=-1)
    txt = F.normalize(text_emb.float(), dim=-1)
    logits = torch.matmul(img, txt.transpose(-2, -1)) / temperature
    labels = torch.arange(img.shape[0], device=img.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
