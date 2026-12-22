"""Brainstine LM v2 — Expanded 4-Billion-Parameter Causal Transformer Architecture.

Separately versioned from ``brainstine.model.BrainstineLM`` (Phase 1-20 baseline)
so all historical configs, tokenizers, shards, and checkpoints remain 100%
untouched and backward compatible.

Required 4B specification (``BrainstineLMv2Config.brainstine_4b()``):
  - Vocabulary:            65,536
  - Transformer layers:    48
  - Attention heads:       40
  - Key-Value heads:       40 (standard MHA; optional GQA evaluation supported)
  - Hidden dimension:      2,560
  - Head dimension:        64
  - Feed-forward dim:      10,240
  - Context length:        32,768
  - Position encoding:     RoPE (Rotary Position Embedding)
  - Normalization:         RMSNorm (Pre-Norm)
  - Attention:             Causal Multi-Head Attention (SDPA or manual FP32)
  - Embeddings:            Tied (input embedding & LM head share weights)
  - Parameter scale:       ~3.94B exact (with bias=False, 2-layer GELU FFN)

Zero external pretrained weights, zero external APIs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .model import ModelOutput, build_document_ids

FFNType = Literal["gelu", "swiglu"]


@dataclass
class BrainstineLMv2Config:
    """Configuration for the versioned Brainstine LM v2 architecture."""

    architecture_version: str = "brainstine_lm_v2"
    vocab_size: int = 65_536
    context_length: int = 32_768
    d_model: int = 2_560
    n_layers: int = 48
    n_heads: int = 40
    n_kv_heads: int = 40  # Default equals n_heads (exact MHA); set < n_heads for GQA eval
    d_ff: int = 10_240
    ffn_type: FFNType = "gelu"
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True
    norm_eps: float = 1e-6
    rope_theta: float = 500_000.0
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3
    init_std: float = 0.02
    gradient_checkpointing: bool = False
    use_sdpa: bool = True

    def __post_init__(self) -> None:
        self.validate()

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def uses_gqa(self) -> bool:
        return self.n_kv_heads < self.n_heads

    def validate(self) -> None:
        for name in (
            "vocab_size",
            "context_length",
            "d_model",
            "n_layers",
            "n_heads",
            "n_kv_heads",
            "d_ff",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.d_head % 2 != 0:
            raise ValueError(f"d_head ({self.d_head}) must be even for RoPE.")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if self.ffn_type not in ("gelu", "swiglu"):
            raise ValueError(f"ffn_type must be 'gelu' or 'swiglu', got {self.ffn_type!r}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if self.norm_eps <= 0.0 or self.rope_theta <= 0.0 or self.init_std <= 0.0:
            raise ValueError("norm_eps, rope_theta, and init_std must be positive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BrainstineLMv2Config":
        valid = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid)
        if unknown:
            raise ValueError(f"Unknown BrainstineLMv2Config fields: {unknown}")
        return cls(**data)

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BrainstineLMv2Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # --- Preset configurations ---
    @classmethod
    def brainstine_4b(cls, *, gradient_checkpointing: bool = True) -> "BrainstineLMv2Config":
        """Exact required Brainstine 4B specification (MHA, RoPE, RMSNorm, 32K ctx, 65,536 vocab)."""
        return cls(
            architecture_version="brainstine_lm_v2_4b",
            vocab_size=65_536,
            context_length=32_768,
            d_model=2_560,
            n_layers=48,
            n_heads=40,
            n_kv_heads=40,
            d_ff=10_240,
            ffn_type="gelu",
            bias=False,
            tie_weights=True,
            rope_theta=500_000.0,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def brainstine_4b_gqa_eval(cls, *, n_kv_heads: int = 8) -> "BrainstineLMv2Config":
        """Optional GQA evaluation variant (NOT default) for KV-cache & param comparison."""
        return cls(
            architecture_version=f"brainstine_lm_v2_4b_gqa{n_kv_heads}",
            vocab_size=65_536,
            context_length=32_768,
            d_model=2_560,
            n_layers=48,
            n_heads=40,
            n_kv_heads=n_kv_heads,
            d_ff=10_240,
            ffn_type="gelu",
            bias=False,
            tie_weights=True,
            rope_theta=500_000.0,
            gradient_checkpointing=True,
        )

    @classmethod
    def colab_scale_125m(cls, vocab_size: int = 4096) -> "BrainstineLMv2Config":
        """Executable mid-scale RoPE+RMSNorm v2 variant for free Colab GPU runs (~113M-160M)."""
        return cls(
            architecture_version="brainstine_lm_v2_colab_125m",
            vocab_size=vocab_size,
            context_length=2048,
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=12,
            d_ff=3072,
            ffn_type="gelu",
            bias=False,
            tie_weights=True,
            rope_theta=10_000.0,
            gradient_checkpointing=True,
        )

    @classmethod
    def small_local(cls, vocab_size: int = 4096) -> "BrainstineLMv2Config":
        """Small CPU/T4-friendly v2 model sharing exact RoPE+RMSNorm mechanics (~6.2M)."""
        return cls(
            architecture_version="brainstine_lm_v2_small_local",
            vocab_size=vocab_size,
            context_length=512,
            d_model=256,
            n_layers=6,
            n_heads=8,
            n_kv_heads=8,
            d_ff=1024,
            ffn_type="gelu",
            bias=False,
            tie_weights=True,
            rope_theta=10_000.0,
            gradient_checkpointing=False,
        )

    @classmethod
    def tiny_debug(cls, vocab_size: int = 256) -> "BrainstineLMv2Config":
        """Tiny deterministic configuration for fast CPU unit tests."""
        return cls(
            architecture_version="brainstine_lm_v2_tiny_debug",
            vocab_size=vocab_size,
            context_length=64,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=4,
            d_ff=256,
            ffn_type="gelu",
            bias=False,
            tie_weights=True,
            rope_theta=10_000.0,
            gradient_checkpointing=False,
        )


def estimate_lm_v2_params(config: BrainstineLMv2Config) -> Dict[str, int]:
    """Analytically compute exact parameter counts for BrainstineLMv2."""
    d = config.d_model
    v = config.vocab_size
    f = config.d_ff
    hd = config.d_head
    kv_d = config.n_kv_heads * hd
    b = 1 if config.bias else 0

    tok_emb = v * d
    norm_per_block = 2 * d  # RMSNorm has weight only (no bias)
    attn_per_block = (d * d + b * d) + 2 * (d * kv_d + b * kv_d) + (d * d + b * d)
    if config.ffn_type == "swiglu":
        ffn_per_block = 2 * (d * f + b * f) + (f * d + b * d)
    else:
        ffn_per_block = (d * f + b * f) + (f * d + b * d)
    one_block = norm_per_block + attn_per_block + ffn_per_block
    all_blocks = config.n_layers * one_block
    final_norm = d
    lm_head = 0 if config.tie_weights else v * d
    total = tok_emb + all_blocks + final_norm + lm_head
    return {
        "token_embeddings": tok_emb,
        "positional_embeddings": 0,  # RoPE has zero learned parameters
        "per_block_params": one_block,
        "per_block_attn": attn_per_block,
        "per_block_ffn": ffn_per_block,
        "transformer_blocks": all_blocks,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "non_embedding": all_blocks + final_norm + lm_head,
        "total": total,
    }


def estimate_lm_v2_memory_gib(
    config: BrainstineLMv2Config,
    *,
    batch_size: int = 1,
    seq_len: int = 2048,
    dtype_bytes: int = 2,
    optimizer_bytes_per_param: int = 8,
    gradient_checkpointing: bool = True,
) -> Dict[str, float]:
    """Estimate training weights, gradients, AdamW state, activations, and 32K KV-cache (GiB)."""
    total_params = estimate_lm_v2_params(config)["total"]
    gib = float(1024**3)
    weights_gib = (total_params * dtype_bytes) / gib
    grads_gib = (total_params * dtype_bytes) / gib
    master_and_optim_gib = (total_params * optimizer_bytes_per_param) / gib
    # Activation estimate: per-layer MLP + QKV + attention scores (unless SDPA/checkpointing)
    b_t = batch_size * seq_len
    per_layer_act = (
        6 * b_t * config.d_model * dtype_bytes
        + 2 * b_t * config.d_ff * dtype_bytes
    )
    if gradient_checkpointing:
        # Only layer boundary tensors + 1 recomputed layer
        act_bytes = config.n_layers * b_t * config.d_model * dtype_bytes + per_layer_act
    else:
        act_bytes = config.n_layers * per_layer_act
    logits_gib = (b_t * config.vocab_size * 4) / gib
    activations_gib = act_bytes / gib
    # KV cache at full context length (batch=1, fp16/bf16 = 2 bytes)
    kv_per_token_bytes = 2 * config.n_layers * config.n_kv_heads * config.d_head * 2
    kv_cache_32k_gib = (kv_per_token_bytes * config.context_length) / gib
    kv_cache_seq_gib = (kv_per_token_bytes * seq_len * batch_size) / gib
    total_train_gib = weights_gib + grads_gib + master_and_optim_gib + activations_gib + logits_gib
    return {
        "total_params": float(total_params),
        "weights_gib": round(weights_gib, 3),
        "gradients_gib": round(grads_gib, 3),
        "optimizer_states_gib": round(master_and_optim_gib, 3),
        "activations_gib": round(activations_gib, 3),
        "logits_fp32_gib": round(logits_gib, 3),
        "estimated_total_train_gib": round(total_train_gib, 3),
        "inference_weights_only_gib": round(weights_gib, 3),
        "kv_cache_at_seq_len_gib": round(kv_cache_seq_gib, 3),
        "kv_cache_at_max_ctx_gib": round(kv_cache_32k_gib, 3),
        "fits_free_colab_t4_16gb_train": total_train_gib <= 14.5,
        "fits_free_colab_t4_16gb_infer_bf16": (weights_gib + kv_cache_seq_gib) <= 14.5,
    }


def evaluate_gqa_vs_mha(n_kv_options: Tuple[int, ...] = (40, 20, 10, 8, 5, 4)) -> List[Dict[str, Any]]:
    """Analytical GQA vs specified MHA comparison without altering default 4B MHA config."""
    mha_cfg = BrainstineLMv2Config.brainstine_4b()
    mha_params = estimate_lm_v2_params(mha_cfg)["total"]
    mha_kv = estimate_lm_v2_memory_gib(mha_cfg, seq_len=32_768)["kv_cache_at_max_ctx_gib"]
    rows: List[Dict[str, Any]] = []
    for nkv in n_kv_options:
        if mha_cfg.n_heads % nkv != 0:
            continue
        cfg = BrainstineLMv2Config.brainstine_4b_gqa_eval(n_kv_heads=nkv)
        p = estimate_lm_v2_params(cfg)["total"]
        mem = estimate_lm_v2_memory_gib(cfg, seq_len=32_768)
        rows.append(
            {
                "mode": "MHA_specified_default" if nkv == mha_cfg.n_heads else f"GQA_eval_kv{nkv}",
                "n_heads": cfg.n_heads,
                "n_kv_heads": nkv,
                "group_size": cfg.n_heads // nkv,
                "total_params": p,
                "param_delta_vs_mha": p - mha_params,
                "kv_cache_32k_bf16_gib": mem["kv_cache_at_max_ctx_gib"],
                "kv_cache_reduction_pct": round((1.0 - mem["kv_cache_at_max_ctx_gib"] / max(1e-9, mha_kv)) * 100.0, 2),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Core Layers: RMSNorm, RoPE, Causal Self-Attention (MHA / optional GQA), FFN
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(dtype=x.dtype) * self.weight


def _compute_rope_cos_sin(
    seq_len: int,
    d_head: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
    position_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute rotary embedding (cos, sin) tables lazily for any length up to 32K+."""
    half = d_head // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(position_offset, position_offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, d_head)
    return emb.cos().to(dtype=dtype).unsqueeze(0).unsqueeze(0), emb.sin().to(dtype=dtype).unsqueeze(0).unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embedding to Q and K: shape (B, H, T, D)."""
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class RotaryCausalAttention(nn.Module):
    """Causal multi-head attention with RoPE and optional GQA KV sharing."""

    def __init__(self, config: BrainstineLMv2Config) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.d_model = config.d_model
        self.d_head = config.d_head
        self.rope_theta = config.rope_theta
        self.dropout_p = config.dropout
        self.use_sdpa = config.use_sdpa

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.d_head, bias=config.bias)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.d_head, bias=config.bias)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.d_head, bias=config.bias)
        self.out_proj = nn.Linear(config.n_heads * self.d_head, config.d_model, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if self.use_sdpa and not return_attention and attention_mask is None and document_ids is None:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
            attn_out: Optional[torch.Tensor] = None
        else:
            scale = 1.0 / math.sqrt(self.d_head)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device))
            allowed = causal.view(1, 1, seq_len, seq_len)
            if document_ids is not None:
                same_doc = document_ids.unsqueeze(2) == document_ids.unsqueeze(1)
                allowed = allowed & same_doc.unsqueeze(1)
            if attention_mask is not None:
                key_ok = attention_mask.to(dtype=torch.bool, device=x.device).view(bsz, 1, 1, seq_len)
                allowed = allowed & key_ok
            row_ok = allowed.any(dim=-1, keepdim=True)
            masked = scores.masked_fill(~allowed, float("-inf"))
            safe = torch.where(row_ok, masked, torch.zeros_like(masked))
            weights = F.softmax(safe, dim=-1)
            weights = torch.where(row_ok, weights, torch.zeros_like(weights))
            drop_w = F.dropout(weights, p=self.dropout_p, training=self.training).to(dtype=v.dtype)
            y = torch.matmul(drop_w, v)
            if attention_mask is not None:
                q_ok = attention_mask.to(dtype=y.dtype, device=x.device).view(bsz, 1, seq_len, 1)
                y = y * q_ok
            attn_out = weights if return_attention else None

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(y)), attn_out


class FeedForwardV2(nn.Module):
    """Two-layer GELU FFN (default matching exact 4B spec) or optional SwiGLU FFN."""

    def __init__(self, config: BrainstineLMv2Config) -> None:
        super().__init__()
        self.ffn_type = config.ffn_type
        if self.ffn_type == "swiglu":
            self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
            self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
            self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        else:
            self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "swiglu":
            return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlockV2(nn.Module):
    """Pre-Norm RMSNorm Transformer block with RoPE causal attention."""

    def __init__(self, config: BrainstineLMv2Config) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = RotaryCausalAttention(config)
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = FeedForwardV2(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, weights = self.attn(
            self.norm1(x),
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            document_ids=document_ids,
            return_attention=return_attention,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, weights


class BrainstineLMv2(nn.Module):
    """Brainstine LM v2 — Standalone RoPE + RMSNorm decoder-only Transformer (up to 4B+)."""

    def __init__(self, config: BrainstineLMv2Config) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlockV2(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_emb.weight

        if self.token_emb.weight.device.type != "meta":
            self.apply(self._init_weights)
            self._apply_residual_scaling()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _apply_residual_scaling(self) -> None:
        scaled = self.config.init_std / math.sqrt(2.0 * self.config.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.out_proj.weight, mean=0.0, std=scaled)
            down = blk.ffn.down_proj if blk.ffn.ffn_type == "swiglu" else blk.ffn.fc2
            nn.init.normal_(down.weight, mean=0.0, std=scaled)

    def count_parameters(self, trainable_only: bool = True) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if trainable_only and not p.requires_grad:
                continue
            total += p.numel()
        return total

    @property
    def num_parameters(self) -> int:
        return self.count_parameters(trainable_only=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
        isolate_documents: bool = False,
        ignore_index: Optional[int] = None,
        shift_targets: bool = False,
        return_attentions: bool = False,
        position_offset: int = 0,
    ) -> ModelOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}.")
        bsz, seq_len = input_ids.shape
        if position_offset + seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence range [{position_offset}, {position_offset + seq_len}) exceeds "
                f"context_length={self.config.context_length}."
            )
        ids = input_ids.long()
        if document_ids is None and isolate_documents:
            document_ids = build_document_ids(ids, eos_token_id=self.config.eos_token_id)

        x = self.emb_dropout(self.token_emb(ids))
        cos, sin = _compute_rope_cos_sin(
            seq_len, self.config.d_head, self.config.rope_theta, ids.device, x.dtype, position_offset
        )

        attentions: Optional[List[torch.Tensor]] = [] if return_attentions else None
        use_ckpt = self.config.gradient_checkpointing and self.training and not return_attentions
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: TransformerBlockV2 = blk) -> torch.Tensor:
                    out, _ = _b(h, cos, sin, attention_mask=attention_mask, document_ids=document_ids)
                    return out
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x, weights = blk(
                    x,
                    cos,
                    sin,
                    attention_mask=attention_mask,
                    document_ids=document_ids,
                    return_attention=return_attentions,
                )
                if attentions is not None and weights is not None:
                    attentions.append(weights)

        logits = self.lm_head(self.final_norm(x))
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            ign = self.config.pad_token_id if ignore_index is None else ignore_index
            t_ids = targets.long()
            if attention_mask is not None or isolate_documents:
                t_ids = t_ids.clone()
                if attention_mask is not None:
                    if shift_targets:
                        t_ids[:, 1:] = t_ids[:, 1:].masked_fill(
                            attention_mask[:, 1:].to(device=t_ids.device) == 0,
                            ign,
                        )
                    else:
                        t_ids = t_ids.masked_fill(
                            attention_mask.to(device=t_ids.device) == 0,
                            ign,
                        )
                if isolate_documents:
                    if shift_targets:
                        if t_ids.size(1) > 1:
                            t_ids[:, 1:] = t_ids[:, 1:].masked_fill(
                                ids[:, :-1] == self.config.eos_token_id,
                                ign,
                            )
                    else:
                        t_ids = t_ids.masked_fill(ids == self.config.eos_token_id, ign)
            if shift_targets:
                pred_logits = logits[:, :-1, :].contiguous()
                gold = t_ids[:, 1:].contiguous()
            else:
                pred_logits = logits
                gold = t_ids
            loss = F.cross_entropy(
                pred_logits.float().reshape(-1, pred_logits.size(-1)),
                gold.reshape(-1),
                ignore_index=ign,
            )
        return ModelOutput(logits=logits, loss=loss, attentions=attentions)

    def encode_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return final normalized hidden states (B, T, d_model) for multimodal fusion."""
        ids = input_ids.long()
        x = self.token_emb(ids)
        cos, sin = _compute_rope_cos_sin(
            ids.shape[1], self.config.d_head, self.config.rope_theta, ids.device, x.dtype
        )
        for blk in self.blocks:
            x, _ = blk(x, cos, sin)
        return self.final_norm(x)

    def save_v2_checkpoint(
        self,
        output_path: Union[str, Path],
        *,
        step: int = 0,
        tokens_seen: int = 0,
        metrics: Optional[Dict[str, Any]] = None,
        training_status: str = "untrained_init",
    ) -> Dict[str, Any]:
        """Atomically save a BrainstineLMv2 checkpoint + SHA-256 metadata sidecar."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".pt.tmp")
        payload = {
            "format_version": "brainstine_lm_v2_ckpt_1",
            "config": self.config.to_dict(),
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "training_status": training_status,
            "metrics": dict(metrics or {}),
            "model_state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        torch.save(payload, tmp)
        tmp.replace(target)
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
        sidecar = target.with_suffix(".meta.json")
        meta = {
            "path": str(target),
            "sha256": sha,
            "size_bytes": target.stat().st_size,
            "param_count": self.num_parameters,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "training_status": training_status,
            "config": self.config.to_dict(),
            "metrics": dict(metrics or {}),
        }
        sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    @classmethod
    def load_v2_checkpoint(
        cls,
        path: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
    ) -> Tuple["BrainstineLMv2", Dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        cfg = BrainstineLMv2Config.from_dict(ckpt["config"])
        model = cls(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        if cfg.tie_weights:
            model.lm_head.weight = model.token_emb.weight
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
        return model, meta
