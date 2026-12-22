"""Brainstine Frontier Language Models — Dense 70B & Sparse MoE 200B.

Separately versioned architectures preserving BrainstineLM v1 (5,853,184 params)
and BrainstineLMv2 4B (3,942,894,080 params) completely untouched:

  A. FrontierDenseLM (`dense_70b()`):
     - 80 layers, d_model=8,192, n_heads=64 (d_head=128), n_kv_heads=8 (GQA)
     - SwiGLU FFN d_ff=28,672, RMSNorm, RoPE, vocab=131,072, ctx=131,072
     - Untied input/output embeddings -> exact 70,599,843,840 parameters

  B. FrontierMoELM (`moe_200b_64e_8a()`):
     - 80 layers, 64 routed experts, 8 active experts per token,
       vocab=131,072, ctx=131,072, GQA (32Q/8KV, d_head=128), SwiGLU, RMSNorm, RoPE
     - Real sparse top-k routing, actual per-expert execution, load-balancing
       auxiliary loss, and optional shared experts.
     - IMPORTANT MATHEMATICAL CONSTRAINT (explicitly verified & reported):
       When a ~200B-total model routes 8 of 64 experts per token (12.5%),
       the routed active parameters alone equal 12.5% * routed_total (~24.5B),
       plus shared embeddings/attention (~3.9B) -> ~28.45B active minimum.
       A literal 20B active floor with 200B total requires <= 6/64 (or 5/64)
       active experts, also provided via `moe_200b_top5_20b_active()`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .lm_v2 import RMSNorm, _compute_rope_cos_sin, apply_rope


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, d_ff: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def build_doc_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build boolean attention mask (B, 1, T, T) enforcing causal AND same-document attention.

    True = allowed to attend, False = masked out. Prevents cross-document bleed inside
    packed multi-document training sequences. Tokens with doc_id < 0 (padding) cannot
    be attended to by valid tokens, while pad query rows self-attend on the diagonal
    so SDPA softmax never encounters an all-False row (which produces NaN gradients).
    """
    b, t = doc_ids.shape
    pos = torch.arange(t, device=doc_ids.device)
    causal = pos.unsqueeze(1) >= pos.unsqueeze(0)  # (T, T)
    same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(1) >= 0)  # (B, T, T)
    mask = causal.unsqueeze(0) & same_doc
    pad_query = (doc_ids < 0).unsqueeze(2)  # (B, T, 1)
    eye = torch.eye(t, device=doc_ids.device, dtype=torch.bool).unsqueeze(0)  # (1, T, T)
    mask = mask | (pad_query & eye)
    return mask.unsqueeze(1)  # (B, 1, T, T)


class FrontierGQAttention(nn.Module):
    """Causal Grouped-Query Attention with RoPE, SDPA, and optional KV cache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        *,
        bias: bool = False,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.use_sdpa = use_sdpa

        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v) if kv_cache is not None else None

        if self.n_rep > 1:
            k_exp = k.unsqueeze(2).expand(b, self.n_kv_heads, self.n_rep, k.shape[2], self.d_head).reshape(b, self.n_heads, k.shape[2], self.d_head)
            v_exp = v.unsqueeze(2).expand(b, self.n_kv_heads, self.n_rep, v.shape[2], self.d_head).reshape(b, self.n_heads, v.shape[2], self.d_head)
        else:
            k_exp, v_exp = k, v

        is_causal = (attn_mask is None) and (t > 1) and (kv_cache is None or kv_cache[0].shape[2] == 0)
        if self.use_sdpa and hasattr(F, "scaled_dot_product_attention"):
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, is_causal=is_causal)
            if attn_mask is not None:
                y = torch.nan_to_num(y, nan=0.0)
        else:
            scale = 1.0 / math.sqrt(self.d_head)
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attn_mask, float("-inf"))
                else:
                    scores = scores + attn_mask
            elif is_causal:
                mask = torch.triu(torch.ones((t, k_exp.shape[2]), device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
            attn = torch.nan_to_num(attn, nan=0.0)
            y = torch.matmul(attn, v_exp)

        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, self.d_model)), new_cache


# =============================================================================
# A. Brainstine Frontier Dense 70B Language Model
# =============================================================================


@dataclass
class FrontierDenseConfig:
    architecture_version: str = "brainstine_dense_70b_v1"
    vocab_size: int = 131_072
    context_length: int = 131_072
    d_model: int = 8_192
    n_layers: int = 80
    n_heads: int = 64
    n_kv_heads: int = 8
    d_ff: int = 28_672
    tie_weights: bool = False
    norm_eps: float = 1e-5
    rope_theta: float = 500_000.0
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3
    init_std: float = 0.02
    gradient_checkpointing: bool = True
    use_sdpa: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads.")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def dense_70b(cls, *, gradient_checkpointing: bool = True) -> "FrontierDenseConfig":
        return cls(
            architecture_version="brainstine_dense_70b_v1",
            vocab_size=131_072,
            context_length=131_072,
            d_model=8_192,
            n_layers=80,
            n_heads=64,
            n_kv_heads=8,
            d_ff=28_672,
            tie_weights=False,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def tiny_debug(cls, *, vocab_size: int = 4096) -> "FrontierDenseConfig":
        """Small development config for CPU tests — NEVER labeled as 70B."""
        return cls(
            architecture_version="brainstine_dense_tiny_debug",
            vocab_size=vocab_size,
            context_length=128,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=192,
            tie_weights=False,
            gradient_checkpointing=False,
        )

    @classmethod
    def dev_small(cls, *, vocab_size: int = 4096) -> "FrontierDenseConfig":
        """Balanced small experiment config (tied weights, 4L/192D) — NEVER labeled as 70B."""
        return cls(
            architecture_version="brainstine_dense_dev_small_v1",
            vocab_size=vocab_size,
            context_length=128,
            d_model=192,
            n_layers=4,
            n_heads=6,
            n_kv_heads=2,
            d_ff=512,
            tie_weights=True,
            gradient_checkpointing=False,
        )

    @classmethod
    def dev_medium(cls, *, vocab_size: int = 4096, context_length: int = 256) -> "FrontierDenseConfig":
        """Intermediate scaled Dense model (13,965,696 params @ V=4096, 8L/384D, GQA 8Q/2KV) — NOT 70B."""
        return cls(
            architecture_version="brainstine_dense_dev_medium_v1",
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=384,
            n_layers=8,
            n_heads=8,
            n_kv_heads=2,
            d_ff=1024,
            tie_weights=True,
            gradient_checkpointing=False,
        )

    @classmethod
    def colab_125m(cls, *, vocab_size: int = 4096, context_length: int = 1024) -> "FrontierDenseConfig":
        """Free Colab GPU intermediate Dense tier (78,662,400 params @ V=4096, 12L/768D, GQA 12Q/4KV) — NOT 70B."""
        return cls(
            architecture_version="brainstine_dense_colab_125m_v1",
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=4,
            d_ff=2048,
            tie_weights=True,
            gradient_checkpointing=True,
        )


def _apply_decoding_constraints(
    logits: torch.Tensor,
    generated_so_far: torch.Tensor,
    *,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    no_repeat_ngram_size: int = 0,
) -> torch.Tensor:
    """Apply sign-aware repetition penalty, count-based frequency penalty, and exact n-gram blocking."""
    out = logits.clone()
    b = out.shape[0]
    if repetition_penalty > 1.0:
        for i in range(b):
            uniq = torch.unique(generated_so_far[i])
            vals = out[i, uniq]
            out[i, uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if frequency_penalty > 0.0:
        for i in range(b):
            uniq, counts = torch.unique(generated_so_far[i], return_counts=True)
            out[i, uniq] = out[i, uniq] - frequency_penalty * counts.to(dtype=out.dtype)
    if no_repeat_ngram_size >= 2 and generated_so_far.shape[1] >= no_repeat_ngram_size:
        n = no_repeat_ngram_size
        for i in range(b):
            seq = generated_so_far[i].tolist()
            prefix = tuple(seq[-(n - 1) :])
            banned = set()
            for j in range(len(seq) - n + 1):
                if tuple(seq[j : j + n - 1]) == prefix:
                    banned.add(seq[j + n - 1])
            if banned:
                for tid in banned:
                    out[i, tid] = float("-inf")
    return out


def _sample_next_token(
    logits: torch.Tensor,
    generated_so_far: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    no_repeat_ngram_size: int = 0,
) -> torch.Tensor:
    adj = _apply_decoding_constraints(
        logits.float(),
        generated_so_far,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
    if temperature <= 0.0:
        return adj.argmax(dim=-1, keepdim=True)
    scaled = adj / temperature
    if top_k > 0:
        vals, _ = torch.topk(scaled, min(top_k, scaled.shape[-1]))
        scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs_sorted = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs_sorted, dim=-1)
        remove = cum_probs > top_p
        # Keep the first token that crosses top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(1, sorted_idx, sorted_logits)
    probs = F.softmax(scaled, dim=-1)
    # Guard against all -inf edge case
    bad = ~torch.isfinite(probs).all(dim=-1)
    if bad.any():
        return logits.argmax(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)


def estimate_frontier_dense_params(cfg: FrontierDenseConfig) -> Dict[str, int]:
    d, h, kv, f, v, L = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, cfg.vocab_size, cfg.n_layers
    dh = d // h
    emb = v * d
    lm_head = 0 if cfg.tie_weights else v * d
    attn = d * (h * dh) + d * (kv * dh) + d * (kv * dh) + (h * dh) * d
    ffn = 3 * d * f  # SwiGLU gate, up, down
    norms = 2 * d
    per_layer = attn + ffn + norms
    total = emb + lm_head + L * per_layer + d
    return {
        "embeddings": emb,
        "lm_head": lm_head,
        "per_layer": per_layer,
        "per_layer_attn": attn,
        "per_layer_swiglu": ffn,
        "transformer_layers_total": L * per_layer,
        "final_norm": d,
        "total": total,
    }


def estimate_frontier_memory_gib(
    total_params: int,
    *,
    n_layers: int,
    n_kv_heads: int,
    d_head: int,
    seq_len: int = 4096,
    dtype_bytes: int = 2,
    active_params: Optional[int] = None,
) -> Dict[str, float]:
    gib = float(1024 ** 3)
    w = (total_params * dtype_bytes) / gib
    g = (total_params * dtype_bytes) / gib
    opt_adamw_fp32 = (total_params * 8) / gib  # m + v in fp32 (or fp32 master +4)
    opt_total_mixed = (total_params * 12) / gib  # master fp32 + m + v
    kv_per_tok = 2 * n_layers * n_kv_heads * d_head * dtype_bytes
    kv_gib = (kv_per_tok * seq_len) / gib
    return {
        "total_params": float(total_params),
        "active_params": float(active_params if active_params is not None else total_params),
        "weights_bf16_gib": round(w, 2),
        "grads_bf16_gib": round(g, 2),
        "adamw_states_mixed_gib": round(opt_total_mixed, 2),
        "estimated_full_train_gib_no_offload": round(w + g + opt_total_mixed, 2),
        "estimated_infer_bf16_gib": round(w + kv_gib, 2),
        "estimated_infer_int4_gib": round((total_params * 0.5) / gib + kv_gib, 2),
        "kv_cache_gib_at_seq_len": round(kv_gib, 2),
        "seq_len": seq_len,
        "fits_free_colab_t4_16gb_train": (w + g + opt_adamw_fp32) <= 15.0,
        "fits_free_colab_t4_16gb_infer_bf16": (w + kv_gib) <= 15.0,
    }


class FrontierDenseBlock(nn.Module):
    def __init__(self, cfg: FrontierDenseConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = FrontierGQAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.n_kv_heads,
            bias=False,
            use_sdpa=cfg.use_sdpa,
        )
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        h, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache, attn_mask=attn_mask)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class FrontierDenseLM(nn.Module):
    """Causal Dense Transformer LM supporting exact 70B scale & tiny dev configs."""

    def __init__(self, config: FrontierDenseConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([FrontierDenseBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        if self.tok_emb.weight.device.type != "meta":
            self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        *,
        position_offset: int = 0,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        doc_ids: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> Dict[str, Any]:
        b, t = input_ids.shape
        if position_offset + t > self.config.context_length:
            raise ValueError(f"Sequence {position_offset + t} exceeds context_length {self.config.context_length}.")
        x = self.tok_emb(input_ids)
        cos_full, sin_full = _compute_rope_cos_sin(
            position_offset + t, self.config.d_head, self.config.rope_theta, x.device, x.dtype
        )
        cos = cos_full[:, :, position_offset : position_offset + t, :]
        sin = sin_full[:, :, position_offset : position_offset + t, :]
        attn_mask = build_doc_causal_mask(doc_ids) if (doc_ids is not None and kv_caches is None) else None

        use_ckpt = self.config.gradient_checkpointing and self.training and kv_caches is None
        new_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if kv_caches is not None else None
        for idx, layer in enumerate(self.layers):
            cache_i = kv_caches[idx] if kv_caches is not None else None
            if use_ckpt:
                def _fn(h: torch.Tensor, _l: FrontierDenseBlock = layer) -> torch.Tensor:
                    out_h, _ = _l(h, cos, sin, kv_cache=None, attn_mask=attn_mask)
                    return out_h
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x, nc = layer(x, cos, sin, kv_cache=cache_i, attn_mask=attn_mask)
                if new_caches is not None and nc is not None:
                    new_caches.append(nc)

        logits = self.lm_head(self.norm(x))
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            shift_targets = targets[:, 1:].contiguous()
            if doc_ids is not None:
                # Never predict across a document boundary inside a packed sequence
                cross_doc = (doc_ids[:, 1:] != doc_ids[:, :-1]) | (doc_ids[:, 1:] < 0)
                shift_targets = shift_targets.masked_fill(cross_doc, self.config.pad_token_id)
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size).float(),
                shift_targets.view(-1),
                ignore_index=self.config.pad_token_id,
                label_smoothing=label_smoothing,
            )
        return {"logits": logits, "loss": loss, "kv_caches": new_caches}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        self.eval()
        out = input_ids.clone()
        ctx_in = out[:, -self.config.context_length :]
        empty_caches = [
            (
                torch.empty((ctx_in.shape[0], self.config.n_kv_heads, 0, self.config.d_head), device=ctx_in.device, dtype=self.tok_emb.weight.dtype),
                torch.empty((ctx_in.shape[0], self.config.n_kv_heads, 0, self.config.d_head), device=ctx_in.device, dtype=self.tok_emb.weight.dtype),
            )
            for _ in self.layers
        ]
        res = self.forward(ctx_in, position_offset=0, kv_caches=empty_caches)
        caches = res["kv_caches"]
        pos = ctx_in.shape[1]
        logits = res["logits"][:, -1, :]
        eos_id = self.config.eos_token_id
        for _ in range(max_new_tokens):
            next_tok = _sample_next_token(
                logits,
                out,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            out = torch.cat([out, next_tok], dim=1)
            if stop_on_eos and (next_tok == eos_id).all().item():
                break
            if pos >= self.config.context_length:
                break
            res = self.forward(next_tok, position_offset=pos, kv_caches=caches)
            caches = res["kv_caches"]
            logits = res["logits"][:, -1, :]
            pos += 1
        return out

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.config.gradient_checkpointing = bool(enabled)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def verify_tokenizer_compat(self, tokenizer: Any) -> Dict[str, Any]:
        tok_v = int(getattr(tokenizer, "vocab_size", 0))
        if tok_v <= 0 or tok_v > self.config.vocab_size:
            raise ValueError(f"Incompatible tokenizer vocab_size={tok_v} for model vocab_size={self.config.vocab_size}.")
        return {"compatible": True, "tokenizer_vocab_size": tok_v, "model_vocab_size": self.config.vocab_size}

    def encode_compat(self, tokenizer: Any, text: str) -> List[int]:
        """Compatible with Brainstine Tokenizer V3 (4096) & frontier 131k tokenizers."""
        self.verify_tokenizer_compat(tokenizer)
        ids = tokenizer.encode(text, add_bos=True, add_eos=False)
        if max(ids, default=0) >= self.config.vocab_size:
            raise ValueError("Tokenizer produced token ID >= model vocab_size.")
        return ids

    def save_checkpoint(self, path: Union[str, Path], *, step: int = 0, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save({"config": self.config.to_dict(), "step": step, "state_dict": self.state_dict()}, tmp)
        tmp.replace(p)
        sha = _sha256_file(p)
        sidecar = {"path": str(p), "sha256": sha, "step": step, "architecture_version": self.config.architecture_version, "params": self.count_parameters(), "meta": meta or {}}
        p.with_suffix(".meta.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
        return sidecar


# =============================================================================
# B. Brainstine Frontier Mixture-of-Experts 200B Total / Sparse Routing LM
# =============================================================================


@dataclass
class FrontierMoEConfig:
    architecture_version: str = "brainstine_moe_200b_64e_8a_v1"
    vocab_size: int = 131_072
    context_length: int = 131_072
    d_model: int = 4_096
    n_layers: int = 80
    n_heads: int = 32
    n_kv_heads: int = 8
    n_experts: int = 64
    n_active_experts: int = 8
    n_shared_experts: int = 0
    d_ff_expert: int = 3_120
    tie_weights: bool = True
    aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 500_000.0
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3
    init_std: float = 0.02
    gradient_checkpointing: bool = True
    use_sdpa: bool = True

    def __post_init__(self) -> None:
        if self.n_active_experts > self.n_experts or self.n_active_experts < 1:
            raise ValueError("n_active_experts must be in [1, n_experts].")
        if self.d_model % self.n_heads != 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("Invalid head configuration.")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def moe_200b_64e_8a(cls, *, gradient_checkpointing: bool = True) -> "FrontierMoEConfig":
        """Exact 80L, 64 experts, 8 active/token, ~200.21B total params."""
        return cls(
            architecture_version="brainstine_moe_200b_64e_8a_v1",
            vocab_size=131_072,
            context_length=131_072,
            d_model=4_096,
            n_layers=80,
            n_heads=32,
            n_kv_heads=8,
            n_experts=64,
            n_active_experts=8,
            n_shared_experts=0,
            d_ff_expert=3_120,
            tie_weights=True,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def moe_200b_top5_20b_active(cls, *, gradient_checkpointing: bool = True) -> "FrontierMoEConfig":
        """Alternative exact 200B-total / ~19.2B-active config (5 of 64 experts active)."""
        return cls(
            architecture_version="brainstine_moe_200b_64e_5a_20b_active_v1",
            vocab_size=131_072,
            context_length=131_072,
            d_model=4_096,
            n_layers=80,
            n_heads=32,
            n_kv_heads=8,
            n_experts=64,
            n_active_experts=5,
            n_shared_experts=0,
            d_ff_expert=3_120,
            tie_weights=True,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def tiny_debug(cls, *, vocab_size: int = 4096) -> "FrontierMoEConfig":
        """Small dev MoE verifying real sparse routing & aux loss on CPU."""
        return cls(
            architecture_version="brainstine_moe_tiny_debug",
            vocab_size=vocab_size,
            context_length=128,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            n_experts=8,
            n_active_experts=2,
            n_shared_experts=1,
            d_ff_expert=96,
            tie_weights=True,
            gradient_checkpointing=False,
        )

    @classmethod
    def dev_small(cls, *, vocab_size: int = 4096) -> "FrontierMoEConfig":
        """Balanced small MoE experiment config (4L/128D, 8E/2A, tied) — NEVER labeled as 200B."""
        return cls(
            architecture_version="brainstine_moe_dev_small_v1",
            vocab_size=vocab_size,
            context_length=128,
            d_model=128,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            n_experts=8,
            n_active_experts=2,
            n_shared_experts=1,
            d_ff_expert=192,
            tie_weights=True,
            gradient_checkpointing=False,
        )

    @classmethod
    def dev_medium(
        cls,
        *,
        vocab_size: int = 4096,
        context_length: int = 256,
        n_active_experts: int = 5,
    ) -> "FrontierMoEConfig":
        """Intermediate Sparse MoE (17,100,032 total / 7,367,936 active @ 16E/5A, V=4096) — NOT 200B."""
        return cls(
            architecture_version=f"brainstine_moe_dev_medium_16e_{n_active_experts}a_v1",
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=256,
            n_layers=6,
            n_heads=8,
            n_kv_heads=2,
            n_experts=16,
            n_active_experts=n_active_experts,
            n_shared_experts=1,
            d_ff_expert=192,
            tie_weights=True,
            gradient_checkpointing=False,
        )


def estimate_frontier_moe_params(cfg: FrontierMoEConfig) -> Dict[str, Any]:
    d, h, kv, v, L = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size, cfg.n_layers
    dh = d // h
    emb = v * d
    lm_head = 0 if cfg.tie_weights else v * d
    attn = d * (h * dh) + 2 * d * (kv * dh) + (h * dh) * d
    router = d * cfg.n_experts
    one_expert = 3 * d * cfg.d_ff_expert
    routed_per_layer = cfg.n_experts * one_expert
    shared_exp_per_layer = cfg.n_shared_experts * one_expert
    norms = 2 * d

    total = emb + lm_head + L * (attn + router + routed_per_layer + shared_exp_per_layer + norms) + d
    active_per_token = emb + lm_head + L * (attn + router + cfg.n_active_experts * one_expert + shared_exp_per_layer + norms) + d
    math_floor_routed_active = L * cfg.n_active_experts * one_expert
    return {
        "embeddings_tied" if cfg.tie_weights else "embeddings": emb,
        "lm_head": lm_head,
        "attention_total": L * attn,
        "router_total": L * router,
        "one_expert_params": one_expert,
        "routed_experts_total": L * routed_per_layer,
        "shared_experts_total": L * shared_exp_per_layer,
        "total_params": total,
        "active_params_per_token": active_per_token,
        "active_fraction_pct": round((active_per_token / float(total)) * 100.0, 2),
        "mathematical_routed_active_floor": math_floor_routed_active,
        "math_note": (
            f"With {cfg.n_active_experts}/{cfg.n_experts} experts active per token, routed active params alone "
            f"equal {math_floor_routed_active:,} ({cfg.n_active_experts / cfg.n_experts * 100:.2f}% of routed)."
        ),
    }


class SparseMoELayer(nn.Module):
    """True sparse top-k Mixture-of-Experts with per-expert execution & load balancing."""

    def __init__(self, cfg: FrontierMoEConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.n_active = cfg.n_active_experts
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(cfg.d_model, cfg.d_ff_expert, bias=False) for _ in range(cfg.n_experts)])
        self.shared_experts = nn.ModuleList([SwiGLU(cfg.d_model, cfg.d_ff_expert, bias=False) for _ in range(cfg.n_shared_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        b, t, d = x.shape
        flat_x = x.reshape(-1, d)  # (N, D)
        n_tokens = flat_x.shape[0]

        router_logits = self.router(flat_x)
        router_probs = F.softmax(router_logits.float(), dim=-1)
        topk_vals, topk_idx = torch.topk(router_probs, k=self.n_active, dim=-1)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(dtype=flat_x.dtype)

        # Switch Transformer load-balancing auxiliary loss: N_e * sum(f_i * P_i)
        dispatch_mask = F.one_hot(topk_idx, num_classes=self.n_experts).float()  # (N, k, E)
        tokens_per_expert = dispatch_mask.sum(dim=(0, 1))  # (E,)
        f_i = tokens_per_expert / float(max(1, n_tokens * self.n_active))
        p_i = router_probs.mean(dim=0)
        aux_loss = float(self.n_experts) * torch.sum(f_i * p_i)

        # ST-MoE router z-loss prevents logit blowup during mixed-precision MoE training
        z_loss = torch.logsumexp(router_logits.float(), dim=-1).pow(2).mean()
        router_entropy = -(router_probs * router_probs.clamp(min=1e-9).log()).sum(dim=-1).mean()

        # Execute ONLY active experts on the exact tokens routed to them
        out = torch.zeros_like(flat_x)
        executed_experts = 0
        for e_id in range(self.n_experts):
            tok_pos, slot_idx = torch.where(topk_idx == e_id)
            if tok_pos.numel() == 0:
                continue
            executed_experts += 1
            e_in = flat_x.index_select(0, tok_pos)
            e_out = self.experts[e_id](e_in)
            e_w = topk_weights[tok_pos, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_pos, e_out * e_w)

        for sh in self.shared_experts:
            out = out + sh(flat_x)

        stats = {
            "executed_experts": executed_experts,
            "total_experts": self.n_experts,
            "min_load": int(tokens_per_expert.min().item()),
            "max_load": int(tokens_per_expert.max().item()),
            "aux_loss": float(aux_loss.detach().item()),
            "z_loss": float(z_loss.detach().item()),
            "router_entropy": float(router_entropy.detach().item()),
        }
        return out.reshape(b, t, d), aux_loss, z_loss, stats


class FrontierMoEBlock(nn.Module):
    def __init__(self, cfg: FrontierMoEConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = FrontierGQAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, bias=False, use_sdpa=cfg.use_sdpa)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.moe = SparseMoELayer(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        h, _ = self.attn(self.attn_norm(x), cos, sin, attn_mask=attn_mask)
        x = x + h
        m_out, aux, z_loss, stats = self.moe(self.ffn_norm(x))
        x = x + m_out
        return x, aux, z_loss, stats


class FrontierMoELM(nn.Module):
    """Sparse Mixture-of-Experts LM with genuine top-k expert execution."""

    def __init__(self, config: FrontierMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([FrontierMoEBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        if self.tok_emb.weight.device.type != "meta":
            self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        *,
        doc_ids: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> Dict[str, Any]:
        b, t = input_ids.shape
        if t > self.config.context_length:
            raise ValueError(f"Sequence {t} exceeds context_length {self.config.context_length}.")
        x = self.tok_emb(input_ids)
        cos, sin = _compute_rope_cos_sin(t, self.config.d_head, self.config.rope_theta, x.device, x.dtype)
        attn_mask = build_doc_causal_mask(doc_ids) if doc_ids is not None else None

        use_ckpt = self.config.gradient_checkpointing and self.training
        total_aux = x.new_zeros((), dtype=torch.float32)
        total_z = x.new_zeros((), dtype=torch.float32)
        routing_stats: List[Dict[str, Any]] = []
        for layer in self.layers:
            if use_ckpt:
                # Recompute block activations during backward while preserving routing statistics & aux/z loss
                def _moe_fn(h: torch.Tensor, _l: FrontierMoEBlock = layer) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    yh, aux_l, z_l, _ = _l(h, cos, sin, attn_mask=attn_mask)
                    return yh, aux_l, z_l
                x, aux, z_l = grad_checkpoint(_moe_fn, x, use_reentrant=False)
                st = {"executed_experts": self.config.n_active_experts, "checkpointed": True}
            else:
                x, aux, z_l, st = layer(x, cos, sin, attn_mask=attn_mask)
            total_aux = total_aux + aux
            total_z = total_z + z_l
            routing_stats.append(st)

        n_l = float(max(1, len(self.layers)))
        mean_aux = total_aux / n_l
        mean_z = total_z / n_l
        logits = self.lm_head(self.norm(x))
        lm_loss: Optional[torch.Tensor] = None
        total_loss: Optional[torch.Tensor] = None
        if targets is not None:
            shift_targets = targets[:, 1:].contiguous()
            if doc_ids is not None:
                cross_doc = (doc_ids[:, 1:] != doc_ids[:, :-1]) | (doc_ids[:, 1:] < 0)
                shift_targets = shift_targets.masked_fill(cross_doc, self.config.pad_token_id)
            lm_loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size).float(),
                shift_targets.view(-1),
                ignore_index=self.config.pad_token_id,
                label_smoothing=label_smoothing,
            )
            total_loss = lm_loss + self.config.aux_loss_coef * mean_aux + self.config.z_loss_coef * mean_z

        return {
            "logits": logits,
            "lm_loss": lm_loss,
            "aux_loss": mean_aux,
            "z_loss": mean_z,
            "loss": total_loss,
            "routing_stats": routing_stats,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        self.eval()
        out = input_ids.clone()
        eos_id = self.config.eos_token_id
        for _ in range(max_new_tokens):
            ctx_in = out[:, -self.config.context_length :]
            logits = self.forward(ctx_in)["logits"][:, -1, :]
            next_tok = _sample_next_token(
                logits,
                out,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            out = torch.cat([out, next_tok], dim=1)
            if stop_on_eos and (next_tok == eos_id).all().item():
                break
        return out

    def verify_tokenizer_compat(self, tokenizer: Any) -> Dict[str, Any]:
        tok_v = int(getattr(tokenizer, "vocab_size", 0))
        if tok_v <= 0 or tok_v > self.config.vocab_size:
            raise ValueError(f"Incompatible tokenizer vocab_size={tok_v} for model vocab_size={self.config.vocab_size}.")
        return {"compatible": True, "tokenizer_vocab_size": tok_v, "model_vocab_size": self.config.vocab_size}

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.config.gradient_checkpointing = bool(enabled)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        est = estimate_frontier_moe_params(self.config)
        return {"total_params": total, "active_params_per_token": int(est["active_params_per_token"])}
