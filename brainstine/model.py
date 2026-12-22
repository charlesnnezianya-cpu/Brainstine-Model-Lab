"""Standalone decoder-only Transformer language model for Brainstine.

Implemented from scratch in PyTorch with randomly initialized weights.
Contains no pretrained weights, no wrappers around external language models,
and no calls to external APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AUTHORITATIVE_ARCHITECTURE_SPEC, BrainstineConfig


@dataclass
class ModelOutput:
    """Structured output returned by :meth:`BrainstineLM.forward`."""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    attentions: Optional[List[torch.Tensor]] = None


class LearnedPositionalEmbedding(nn.Module):
    """Learnable absolute positional embedding lookup table."""

    def __init__(self, context_length: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(context_length, d_model)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(0, seq_len, dtype=torch.long, device=device)
        return self.embedding(positions).unsqueeze(0)  # (1, T, d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, context_length: int, d_model: int) -> None:
        super().__init__()
        position = torch.arange(0, context_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(context_length, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return self.pe[:, :seq_len, :].to(device=device)


def build_document_ids(input_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """Assign incrementing document IDs per sequence separated by ``eos_token_id``.

    An ``eos_token_id`` belongs to the document it terminates; the token
    immediately following it starts a new document ID.
    """
    if input_ids.ndim != 2:
        raise ValueError(
            f"input_ids must be 2D (batch, seq_len), got shape {tuple(input_ids.shape)}."
        )
    if input_ids.shape[1] == 0:
        return torch.zeros_like(input_ids, dtype=torch.long)
    is_prev_eos = F.pad(input_ids[:, :-1] == eos_token_id, (1, 0), value=False)
    return torch.cumsum(is_prev_eos.long(), dim=1)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with explicit lower-triangular masking."""

    def __init__(self, config: BrainstineConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.d_head = config.d_head
        self.context_length = config.context_length

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.tril(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool)
        )
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, config.context_length, config.context_length),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len, channels = x.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.context_length}."
            )
        if channels != self.d_model:
            raise ValueError(f"Expected hidden dim {self.d_model}, got {channels}.")

        # Project and split heads: (B, T, d_model) -> (B, n_heads, T, d_head)
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # Compute scaled dot-product scores in FP32 for numerical stability.
        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale

        # Causal mask: True = allowed to attend, False = future token (masked out).
        allowed = self.causal_mask[:, :, :seq_len, :seq_len]
        if document_ids is not None:
            if document_ids.shape != (batch_size, seq_len):
                raise ValueError(
                    f"document_ids must have shape {(batch_size, seq_len)}, "
                    f"got {tuple(document_ids.shape)}."
                )
            doc_ids = document_ids.to(device=x.device)
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, T, T)
            allowed = allowed & same_doc.unsqueeze(1)

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"attention_mask must have shape {(batch_size, seq_len)}, "
                    f"got {tuple(attention_mask.shape)}."
                )
            key_valid = attention_mask.to(dtype=torch.bool, device=x.device).view(
                batch_size, 1, 1, seq_len
            )
            allowed = allowed & key_valid

        # Guard against rows where every key is masked (e.g., all-padding query rows)
        # so softmax never produces NaN values.
        row_has_valid_key = allowed.any(dim=-1, keepdim=True)
        neg_inf = float("-inf")
        masked_scores = scores.masked_fill(~allowed, neg_inf)
        safe_scores = torch.where(row_has_valid_key, masked_scores, torch.zeros_like(masked_scores))

        attn_weights = F.softmax(safe_scores, dim=-1)
        attn_weights = torch.where(row_has_valid_key, attn_weights, torch.zeros_like(attn_weights))

        # Apply dropout only to the forward computation; return clean weights if inspected.
        dropped_weights = self.attn_dropout(attn_weights).to(dtype=v.dtype)
        y = torch.matmul(dropped_weights, v)

        # Zero out outputs for masked query positions when padding mask is supplied.
        if attention_mask is not None:
            query_valid = attention_mask.to(dtype=y.dtype, device=x.device).view(
                batch_size, 1, seq_len, 1
            )
            y = y * query_valid

        # Merge heads back: (B, n_heads, T, d_head) -> (B, T, d_model)
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        y = self.resid_dropout(self.out_proj(y))
        return y, (attn_weights if return_attention else None)


class FeedForward(nn.Module):
    """Position-wise two-layer feed-forward network with GELU activation."""

    def __init__(self, config: BrainstineConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """Pre-Norm decoder Transformer block with residual connections."""

    def __init__(self, config: BrainstineConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.attn(
            self.ln1(x),
            attention_mask=attention_mask,
            document_ids=document_ids,
            return_attention=return_attention,
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights


class BrainstineLM(nn.Module):
    """Brainstine standalone decoder-only causal language model.

    All weights are initialized randomly at construction time.
    """

    def __init__(self, config: BrainstineConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos_encoding == "learned":
            self.pos_emb: nn.Module = LearnedPositionalEmbedding(
                config.context_length, config.d_model
            )
        else:
            self.pos_emb = SinusoidalPositionalEncoding(config.context_length, config.d_model)

        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        self._apply_residual_projection_scaling()

        if config.tie_weights:
            self.lm_head.weight = self.token_emb.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _apply_residual_projection_scaling(self) -> None:
        """Scale residual output projections by 1/sqrt(2 * n_layers) for stability."""
        scaled_std = self.config.init_std / math.sqrt(2.0 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=scaled_std)

    def count_parameters(
        self,
        trainable_only: bool = True,
        include_embeddings: bool = True,
    ) -> int:
        """Return unique parameter count (tied weights are counted only once)."""
        seen: set[int] = set()
        total = 0
        embedding_ids = {id(self.token_emb.weight)}
        if isinstance(self.pos_emb, LearnedPositionalEmbedding):
            embedding_ids.add(id(self.pos_emb.embedding.weight))

        for param in self.parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            if trainable_only and not param.requires_grad:
                continue
            if not include_embeddings and pid in embedding_ids:
                continue
            total += param.numel()
        return total

    @property
    def num_parameters(self) -> int:
        """Total unique trainable parameter count."""
        return self.count_parameters(trainable_only=True, include_embeddings=True)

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
    ) -> ModelOutput:
        """Run forward propagation and optional cross-entropy loss calculation.

        Args:
            input_ids: Integer tensor of token IDs with shape ``(batch, seq_len)``.
            targets: Optional integer target token IDs.
                - If ``shift_targets=False`` (default): ``targets`` has shape
                  ``(batch, seq_len)`` and is already aligned so ``logits[:, t]``
                  predicts ``targets[:, t]``.
                - If ``shift_targets=True``: ``targets`` is an unshifted sequence
                  of shape ``(batch, seq_len)`` so ``logits[:, :-1]`` predicts
                  ``targets[:, 1:]``.
            attention_mask: Optional mask of shape ``(batch, seq_len)`` with 1 for
                real tokens and 0 for padded tokens.
            document_ids: Optional integer tensor ``(batch, seq_len)`` restricting
                attention so tokens only attend within the same document ID.
            isolate_documents: If True and ``document_ids`` is not supplied,
                automatically derive document boundaries from ``config.eos_token_id``.
            ignore_index: Target ID ignored by cross-entropy loss. Defaults to
                ``self.config.pad_token_id``. Pass ``-100`` or any explicit ID to
                override.
            shift_targets: Whether to shift ``logits`` and ``targets`` inside forward.
            return_attentions: If True, collect attention weights from every block.
        """
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must be a 2D tensor (batch, seq_len), got shape {tuple(input_ids.shape)}."
            )
        batch_size, seq_len = input_ids.shape
        if batch_size == 0 or seq_len == 0:
            raise ValueError(
                f"input_ids must have non-zero batch and sequence dimensions, got {(batch_size, seq_len)}."
            )
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds configured context_length "
                f"{self.config.context_length}."
            )
        if input_ids.dtype not in (torch.int64, torch.int32, torch.int16, torch.uint8):
            raise ValueError(f"input_ids must have an integer dtype, got {input_ids.dtype}.")

        ids = input_ids.long()
        min_id = int(ids.min().item())
        max_id = int(ids.max().item())
        if min_id < 0 or max_id >= self.config.vocab_size:
            raise ValueError(
                f"input_ids values must be in [0, vocab_size={self.config.vocab_size}), "
                f"got min={min_id}, max={max_id}."
            )

        effective_doc_ids = document_ids
        if effective_doc_ids is None and isolate_documents:
            effective_doc_ids = build_document_ids(ids, eos_token_id=self.config.eos_token_id)

        x = self.token_emb(ids) + self.pos_emb(seq_len, device=ids.device).to(
            dtype=self.token_emb.weight.dtype
        )
        x = self.emb_dropout(x)

        attentions: Optional[List[torch.Tensor]] = [] if return_attentions else None
        for block in self.blocks:
            x, attn_weights = block(
                x,
                attention_mask=attention_mask,
                document_ids=effective_doc_ids,
                return_attention=return_attention_flag(return_attentions),
            )
            if attentions is not None and attn_weights is not None:
                attentions.append(attn_weights)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            eff_ignore = self.config.pad_token_id if ignore_index is None else ignore_index
            masked_targets = targets.long()
            if attention_mask is not None or isolate_documents:
                masked_targets = masked_targets.clone()
                if attention_mask is not None:
                    if shift_targets:
                        masked_targets[:, 1:] = masked_targets[:, 1:].masked_fill(
                            attention_mask[:, 1:].to(device=masked_targets.device) == 0,
                            eff_ignore,
                        )
                    else:
                        masked_targets = masked_targets.masked_fill(
                            attention_mask.to(device=masked_targets.device) == 0,
                            eff_ignore,
                        )
                if isolate_documents:
                    if shift_targets:
                        if masked_targets.size(1) > 1:
                            is_eos_boundary = ids[:, :-1] == self.config.eos_token_id
                            masked_targets[:, 1:] = masked_targets[:, 1:].masked_fill(
                                is_eos_boundary, eff_ignore
                            )
                    else:
                        is_eos_boundary = ids == self.config.eos_token_id
                        masked_targets = masked_targets.masked_fill(is_eos_boundary, eff_ignore)
            loss = self.compute_loss(
                logits=logits,
                targets=masked_targets,
                ignore_index=eff_ignore,
                shift_targets=shift_targets,
            )

        return ModelOutput(logits=logits, loss=loss, attentions=attentions)

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = 0,
        shift_targets: bool = False,
    ) -> torch.Tensor:
        """Compute numerically stable FP32 cross-entropy loss."""
        if targets.shape != logits.shape[:2]:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match logits batch/seq shape "
                f"{tuple(logits.shape[:2])}."
            )

        target_ids = targets.long()
        if shift_targets:
            if logits.shape[1] < 2:
                raise ValueError("shift_targets=True requires sequence length >= 2.")
            pred_logits = logits[:, :-1, :].contiguous()
            gold_targets = target_ids[:, 1:].contiguous()
        else:
            pred_logits = logits
            gold_targets = target_ids

        valid_mask = gold_targets != ignore_index
        if not bool(valid_mask.any().item()):
            raise ValueError(
                "All target tokens match ignore_index; cannot compute cross-entropy loss."
            )

        return F.cross_entropy(
            pred_logits.float().reshape(-1, pred_logits.size(-1)),
            gold_targets.reshape(-1),
            ignore_index=ignore_index,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        exempt_repetition_token_ids: Optional[Sequence[int]] = None,
        no_repeat_ngram_size: Optional[int] = None,
        suppress_token_ids: Optional[Sequence[int]] = None,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
        stop_on_eos: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Autoregressively generate token IDs using this model's own weights."""
        from .generation import generate_tokens

        return generate_tokens(
            model=self,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            exempt_repetition_token_ids=exempt_repetition_token_ids,
            no_repeat_ngram_size=no_repeat_ngram_size,
            suppress_token_ids=suppress_token_ids,
            do_sample=do_sample,
            eos_token_id=self.config.eos_token_id if eos_token_id is None else eos_token_id,
            stop_on_eos=stop_on_eos,
            generator=generator,
        )


def return_attention_flag(flag: bool) -> bool:
    return bool(flag)


def validate_architecture_consistency(
    config: BrainstineConfig,
    model: Optional[BrainstineLM] = None,
    tokenizer: Optional[Any] = None,
    strict_vocab_match: bool = True,
) -> Dict[str, Any]:
    """Verify that BrainstineConfig, BrainstineLM, and optional tokenizer match the authoritative spec."""
    config.validate()

    if model is not None:
        if model.config.to_dict() != config.to_dict():
            raise ValueError(
                "Model configuration does not match expected BrainstineConfig."
            )
        if len(model.blocks) != config.n_layers:
            raise ValueError(
                f"Expected {config.n_layers} TransformerBlock layers, found {len(model.blocks)}."
            )
        for idx, block in enumerate(model.blocks):
            if not isinstance(block.ln1, nn.LayerNorm) or not isinstance(block.ln2, nn.LayerNorm):
                raise ValueError(f"Block {idx} must use Pre-Norm LayerNorm.")
            if not isinstance(block.attn, CausalSelfAttention):
                raise ValueError(f"Block {idx} must use CausalSelfAttention.")
            if not isinstance(block.ffn, FeedForward) or not isinstance(block.ffn.act, nn.GELU):
                raise ValueError(f"Block {idx} must use GELU FeedForward.")
        if config.pos_encoding == "learned" and not isinstance(model.pos_emb, LearnedPositionalEmbedding):
            raise ValueError("pos_encoding='learned' requires LearnedPositionalEmbedding.")
        if config.pos_encoding == "sinusoidal" and not isinstance(model.pos_emb, SinusoidalPositionalEncoding):
            raise ValueError("pos_encoding='sinusoidal' requires SinusoidalPositionalEncoding.")
        if config.tie_weights and model.lm_head.weight is not model.token_emb.weight:
            raise ValueError("tie_weights=True requires lm_head.weight to share token_emb.weight.")

    if tokenizer is not None:
        tok_vocab = int(tokenizer.vocab_size)
        if strict_vocab_match and tok_vocab != config.vocab_size:
            raise ValueError(
                f"Tokenizer vocab_size ({tok_vocab}) must match config.vocab_size ({config.vocab_size})."
            )
        if not strict_vocab_match and tok_vocab > config.vocab_size:
            raise ValueError(
                f"Tokenizer vocab_size ({tok_vocab}) exceeds config.vocab_size ({config.vocab_size})."
            )
        for field_name in ("pad_token_id", "bos_token_id", "eos_token_id"):
            if int(getattr(tokenizer, field_name)) != int(getattr(config, field_name)):
                raise ValueError(
                    f"Tokenizer {field_name} ({getattr(tokenizer, field_name)}) != "
                    f"config {field_name} ({getattr(config, field_name)})."
                )

    return {
        "consistent": True,
        "authoritative_spec": AUTHORITATIVE_ARCHITECTURE_SPEC,
        "vocab_size": config.vocab_size,
        "pos_encoding": config.pos_encoding,
        "tie_weights": config.tie_weights,
        "n_layers": config.n_layers,
        "n_heads": config.n_heads,
        "d_model": config.d_model,
        "d_ff": config.d_ff,
        "model_verified": model is not None,
        "tokenizer_verified": tokenizer is not None,
    }

