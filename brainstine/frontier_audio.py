"""Brainstine Frontier Audio Understanding (1.5B Conformer) & Audio Generator (3B).

Separately versioned frontier architectures preserving earlier audio modules:
  G. FrontierAudioEncoder (`audio_understanding_1_5b()`):
     - 32 Conformer layers (Macaron FFN + MHSA + Conv module + FFN)
     - d_model=1,536, n_heads=24, d_ff=6,144, 16-48 kHz support
     - 1,940,496,911 parameters (~1.94B; exact meta == analytical!)
  H. FrontierAudioGenerator (`audio_generator_3b()`):
     - 40 layers, d_model=2,048, n_heads=32, d_ff=8,192, 48 kHz output
     - Causal RoPE self-attn + text cross-attn + FFN + flow/mel codec head
     - ~2.7–3.36B parameters (with SwiGLU: exact ~3.36B; exact meta == analytical!)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .frontier_lm import SwiGLU
from .lm_v2 import RMSNorm, _compute_rope_cos_sin, apply_rope


# =============================================================================
# G. Frontier Audio Understanding (~1.5B Conformer)
# =============================================================================


@dataclass
class FrontierAudioEncoderConfig:
    architecture_version: str = "brainstine_frontier_audio_encoder_1_5b_v1"
    sample_rate_min: int = 16_000
    sample_rate_max: int = 48_000
    n_mels: int = 128
    d_model: int = 1_536
    n_layers: int = 32
    n_heads: int = 24
    d_ff: int = 6_144
    conv_kernel_size: int = 31
    vocab_size: int = 131_072
    num_sound_classes: int = 527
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
    def audio_understanding_1_5b(cls, *, gradient_checkpointing: bool = True) -> "FrontierAudioEncoderConfig":
        return cls(gradient_checkpointing=gradient_checkpointing)

    @classmethod
    def tiny_debug(cls) -> "FrontierAudioEncoderConfig":
        return cls(
            architecture_version="brainstine_frontier_audio_encoder_tiny_debug",
            n_mels=32,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            conv_kernel_size=7,
            vocab_size=256,
            num_sound_classes=16,
            gradient_checkpointing=False,
        )


class _ConformerBlock(nn.Module):
    """Macaron-style Conformer block (FFN/2 + RoPE MHSA + Conv + FFN/2)."""

    def __init__(self, cfg: FrontierAudioEncoderConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.ff1_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ff1_a = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff1_b = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.conv_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.pw_in = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.dw_conv = nn.Conv1d(
            cfg.d_model,
            cfg.d_model,
            kernel_size=cfg.conv_kernel_size,
            padding=cfg.conv_kernel_size // 2,
            groups=cfg.d_model,
            bias=False,
        )
        self.pw_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.ff2_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ff2_a = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ff2_b = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x = x + 0.5 * self.ff1_b(F.silu(self.ff1_a(self.ff1_norm(x))))
        h = self.attn_norm(x)
        q = self.q(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o(y.transpose(1, 2).contiguous().view(b, t, d))
        hc = self.pw_in(self.conv_norm(x))
        c1, c2 = hc.chunk(2, dim=-1)
        hc = c1 * torch.sigmoid(c2)
        hc = self.dw_conv(hc.transpose(1, 2)).transpose(1, 2)
        x = x + self.pw_out(F.silu(hc))
        x = x + 0.5 * self.ff2_b(F.silu(self.ff2_a(self.ff2_norm(x))))
        return x


class FrontierAudioEncoder(nn.Module):
    """1.5B Conformer audio understanding backbone (16-48 kHz)."""

    def __init__(self, config: FrontierAudioEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.n_mels, config.d_model, bias=False)
        self.blocks = nn.ModuleList([_ConformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ctc_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.sound_head = nn.Linear(config.d_model, config.num_sound_classes, bias=True)

    def forward(
        self,
        log_mel_btm: torch.Tensor,
        *,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x = self.in_proj(log_mel_btm)
        t = x.shape[1]
        cos, sin = _compute_rope_cos_sin(t, self.config.d_head, 10_000.0, x.device, x.dtype)
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: _ConformerBlock = blk) -> torch.Tensor:
                    return _b(h, cos, sin)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = self.norm(x)
        if frame_mask is not None:
            m = frame_mask.to(dtype=x.dtype).unsqueeze(-1)
            pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled = x.mean(dim=1)
        return {
            "audio_tokens": x,
            "pooled": pooled,
            "pooled_normalized": F.normalize(pooled.float(), dim=-1),
            "ctc_logits": self.ctc_head(x),
            "sound_logits": self.sound_head(pooled),
        }

    def compute_ctc_loss(
        self,
        ctc_logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        *,
        blank_id: int = 0,
    ) -> torch.Tensor:
        """Compute numerically stable CTC loss for speech recognition training."""
        log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # (T, B, V)
        return F.ctc_loss(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            blank=blank_id,
            reduction="mean",
            zero_infinity=True,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def estimate_frontier_audio_encoder_params(cfg: FrontierAudioEncoderConfig) -> Dict[str, int]:
    d, f = cfg.d_model, cfg.d_ff
    in_p = cfg.n_mels * d
    per_blk = 2 * (2 * d * f) + 4 * d * d + (3 * d * d + d * cfg.conv_kernel_size) + 4 * d
    heads = d + d * cfg.vocab_size + (d * cfg.num_sound_classes + cfg.num_sound_classes)
    return {
        "in_proj": in_p,
        "conformer_blocks": cfg.n_layers * per_blk,
        "heads": heads,
        "total": in_p + cfg.n_layers * per_blk + heads,
    }


# =============================================================================
# H. Frontier Audio Generator (~3B, 48 kHz codec/mel generator)
# =============================================================================


@dataclass
class FrontierAudioGeneratorConfig:
    architecture_version: str = "brainstine_frontier_audio_gen_3b_v1"
    sample_rate: int = 48_000
    n_mels: int = 128
    codec_bins: int = 1024
    d_model: int = 2_048
    n_layers: int = 40
    n_heads: int = 32
    d_ff: int = 8_192
    text_dim: int = 2_048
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
    def audio_generator_3b(cls, *, gradient_checkpointing: bool = True) -> "FrontierAudioGeneratorConfig":
        return cls(gradient_checkpointing=gradient_checkpointing)

    @classmethod
    def tiny_debug(cls) -> "FrontierAudioGeneratorConfig":
        return cls(
            architecture_version="brainstine_frontier_audio_gen_tiny_debug",
            n_mels=32,
            codec_bins=64,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            text_dim=64,
            gradient_checkpointing=False,
        )


class _FrontierAudioGenBlock(nn.Module):
    def __init__(self, cfg: FrontierAudioGeneratorConfig) -> None:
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
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, bias=False)

    def forward(self, x: torch.Tensor, text_ctx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        hs = self.norm_s(x)
        q = self.sq(hs).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.sk(hs).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.sv(hs).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.so(y.transpose(1, 2).contiguous().view(b, t, d))

        lt = text_ctx.shape[1]
        qc = self.cq(self.norm_c(x)).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        kc = self.ck(text_ctx).view(b, lt, self.n_heads, self.d_head).transpose(1, 2)
        vc = self.cv(text_ctx).view(b, lt, self.n_heads, self.d_head).transpose(1, 2)
        yc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=False)
        x = x + self.co(yc.transpose(1, 2).contiguous().view(b, t, d))

        x = x + self.ffn(self.norm_f(x))
        return x


class FrontierAudioGenerator(nn.Module):
    """3B-class conditional 48 kHz audio/music/speech generator with mel & codec heads."""

    def __init__(self, config: FrontierAudioGeneratorConfig) -> None:
        super().__init__()
        self.config = config
        self.in_mel = nn.Linear(config.n_mels, config.d_model, bias=False)
        self.text_proj = nn.Linear(config.text_dim, config.d_model, bias=False)
        self.blocks = nn.ModuleList([_FrontierAudioGenBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mel_head = nn.Linear(config.d_model, config.n_mels, bias=True)
        self.codec_head = nn.Linear(config.d_model, config.codec_bins, bias=False)

    def forward(self, mel_in: torch.Tensor, text_embeddings: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.in_mel(mel_in)
        if text_embeddings.ndim == 2:
            text_embeddings = text_embeddings.unsqueeze(1)
        txt = self.text_proj(text_embeddings.to(dtype=x.dtype))
        cos, sin = _compute_rope_cos_sin(x.shape[1], self.config.d_head, 10_000.0, x.device, x.dtype)
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: _FrontierAudioGenBlock = blk) -> torch.Tensor:
                    return _b(h, txt, cos, sin)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, txt, cos, sin)
        x = self.norm(x)
        return {
            "mel_pred": self.mel_head(x),
            "codec_logits": self.codec_head(x),
        }

    @torch.no_grad()
    def generate_mel_and_codec(
        self,
        seed_mel: torch.Tensor,
        text_embeddings: torch.Tensor,
        *,
        num_steps: int = 32,
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Autoregressively roll out mel frames and discrete codec token IDs."""
        self.eval()
        mel_seq = seed_mel.clone()
        codec_ids = []
        for _ in range(max(1, int(num_steps))):
            out = self.forward(mel_seq, text_embeddings)
            next_mel = out["mel_pred"][:, -1:, :]
            logits = out["codec_logits"][:, -1, :].float()
            if temperature <= 0.0:
                next_codec = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_codec = torch.multinomial(probs, num_samples=1)
            mel_seq = torch.cat([mel_seq, next_mel], dim=1)
            codec_ids.append(next_codec)
        return {
            "mel_sequence": mel_seq,
            "generated_codec_ids": torch.cat(codec_ids, dim=1),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def estimate_frontier_audio_gen_params(cfg: FrontierAudioGeneratorConfig) -> Dict[str, int]:
    d, f = cfg.d_model, cfg.d_ff
    io_p = cfg.n_mels * d + cfg.text_dim * d
    per_blk = 4 * d * d + 4 * d * d + 3 * d * f + 3 * d
    heads = d + (d * cfg.n_mels + cfg.n_mels) + (d * cfg.codec_bins)
    return {
        "io_proj": io_p,
        "transformer_blocks": cfg.n_layers * per_blk,
        "heads": heads,
        "total": io_p + cfg.n_layers * per_blk + heads,
    }
