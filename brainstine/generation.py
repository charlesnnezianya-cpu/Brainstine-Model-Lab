"""Autoregressive text generation using Brainstine's own model weights.

Supports greedy decoding, temperature scaling, top-k sampling, top-p nucleus sampling,
EOS stopping, and strict context-window cropping. Never calls any external model or API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .generation_quality import analyze_generation_quality, detect_repetition_loop

if TYPE_CHECKING:
    from .model import BrainstineLM
    from .tokenizer import BrainstineTokenizer


@dataclass
class GenerationConfig:
    """Sampling and stopping settings for autoregressive generation."""

    max_new_tokens: int = 32
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    exempt_repetition_token_ids: Optional[Tuple[int, ...]] = None
    no_repeat_ngram_size: Optional[int] = None
    suppress_token_ids: Optional[Tuple[int, ...]] = None
    do_sample: bool = True
    eos_token_id: Optional[int] = None
    stop_on_eos: bool = True

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}.")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}.")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive when provided, got {self.top_k}.")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0] when provided, got {self.top_p}.")
        if self.repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be positive, got {self.repetition_penalty}.")
        if self.frequency_penalty < 0.0:
            raise ValueError(f"frequency_penalty must be >= 0.0, got {self.frequency_penalty}.")
        if self.presence_penalty < 0.0:
            raise ValueError(f"presence_penalty must be >= 0.0, got {self.presence_penalty}.")
        if self.no_repeat_ngram_size is not None and self.no_repeat_ngram_size < 2:
            raise ValueError(
                f"no_repeat_ngram_size must be >= 2 when provided, got {self.no_repeat_ngram_size}."
            )


def _ban_repeated_ngrams(
    logits: torch.Tensor,
    sequences: torch.Tensor,
    ngram_size: int,
) -> torch.Tensor:
    """Mask candidate next tokens that would reproduce an already-seen n-gram."""
    if sequences.size(1) < ngram_size - 1:
        return logits
    out = logits.clone()
    batch_size, seq_len = sequences.shape
    prefix_len = ngram_size - 1
    for b in range(batch_size):
        row = sequences[b].tolist()
        seen: Dict[Tuple[int, ...], Set[int]] = {}
        for i in range(seq_len - ngram_size + 1):
            prefix = tuple(row[i : i + prefix_len])
            seen.setdefault(prefix, set()).add(row[i + prefix_len])
        cur_prefix = tuple(row[-prefix_len:])
        banned = seen.get(cur_prefix)
        if banned:
            valid = [tok for tok in banned if 0 <= tok < out.size(-1)]
            if valid and len(valid) < out.size(-1):
                out[b, valid] = float("-inf")
    return out


def _apply_top_p_filtering(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Zero out tokens outside the smallest nucleus whose cumulative probability >= top_p."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_mask = cumulative_probs > float(top_p)
    # Shift mask right so the token pushing cumulative mass over top_p is kept,
    # and always retain at least the highest-probability token.
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
    sorted_mask[..., 0] = False
    filtered_sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
    restored = torch.full_like(logits, float("-inf"))
    return restored.scatter(-1, sorted_indices, filtered_sorted_logits)


def _apply_repetition_penalties(
    logits: torch.Tensor,
    window: torch.Tensor,
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
    exempt_token_ids: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Apply multiplicative, frequency, and presence repetition penalties over ``window``.

    Tokens in ``exempt_token_ids`` (such as single word-separator space ``' '`` or
    single newline ``'\\n'``) are excluded so word boundaries never get starved.
    """
    vocab_size = logits.size(-1)
    valid_exempt = (
        [t for t in exempt_token_ids if 0 <= t < vocab_size]
        if exempt_token_ids
        else []
    )
    out = logits

    if repetition_penalty != 1.0:
        mask = torch.zeros_like(out, dtype=torch.bool)
        mask.scatter_(1, window, True)
        if valid_exempt:
            mask[:, valid_exempt] = False
        pos = out > 0
        penalty = float(repetition_penalty)
        out = torch.where(mask & pos, out / penalty, out)
        out = torch.where(mask & (~pos), out * penalty, out)

    if frequency_penalty > 0.0 or presence_penalty > 0.0:
        counts = torch.zeros_like(out)
        ones = torch.ones_like(window, dtype=out.dtype)
        counts.scatter_add_(1, window, ones)
        if valid_exempt:
            counts[:, valid_exempt] = 0.0
        if frequency_penalty > 0.0:
            out = out - float(frequency_penalty) * counts
        if presence_penalty > 0.0:
            out = out - float(presence_penalty) * (counts > 0).to(dtype=out.dtype)

    return out


@torch.no_grad()
def generate_tokens(
    model: "BrainstineLM",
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
    """Generate new token IDs autoregressively from ``model``.

    Note: An untrained (randomly initialized) model will produce meaningless
    token sequences until it is pretrained on a real corpus.
    """
    cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        exempt_repetition_token_ids=(
            tuple(int(t) for t in exempt_repetition_token_ids)
            if exempt_repetition_token_ids
            else None
        ),
        no_repeat_ngram_size=no_repeat_ngram_size,
        suppress_token_ids=tuple(int(t) for t in suppress_token_ids) if suppress_token_ids else None,
        do_sample=do_sample,
        eos_token_id=model.config.eos_token_id if eos_token_id is None else eos_token_id,
        stop_on_eos=stop_on_eos,
    )

    if input_ids.ndim == 1:
        sequences = input_ids.unsqueeze(0)
        squeeze_output = True
    elif input_ids.ndim == 2:
        sequences = input_ids
        squeeze_output = False
    else:
        raise ValueError(
            f"input_ids must be 1D (seq_len,) or 2D (batch, seq_len), got {tuple(input_ids.shape)}."
        )

    if sequences.shape[0] == 0 or sequences.shape[1] == 0:
        raise ValueError("input_ids prompt must be non-empty.")

    device = next(model.parameters()).device
    sequences = sequences.to(device=device, dtype=torch.long).clone()

    if cfg.max_new_tokens == 0:
        return sequences.squeeze(0) if squeeze_output else sequences

    was_training = model.training
    model.eval()
    try:
        batch_size = sequences.shape[0]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        effective_eos = cfg.eos_token_id
        context_limit = model.config.context_length
        pad_id = model.config.pad_token_id

        for _ in range(cfg.max_new_tokens):
            # Enforce the model's context-window limit by keeping the latest tokens.
            model_input = sequences[:, -context_limit:]
            output = model(model_input)
            next_logits = output.logits[:, -1, :].float()

            if (
                cfg.repetition_penalty != 1.0
                or cfg.frequency_penalty > 0.0
                or cfg.presence_penalty > 0.0
            ):
                next_logits = _apply_repetition_penalties(
                    logits=next_logits,
                    window=model_input,
                    repetition_penalty=cfg.repetition_penalty,
                    frequency_penalty=cfg.frequency_penalty,
                    presence_penalty=cfg.presence_penalty,
                    exempt_token_ids=cfg.exempt_repetition_token_ids,
                )

            if cfg.suppress_token_ids:
                valid_sup = [t for t in cfg.suppress_token_ids if 0 <= t < next_logits.size(-1)]
                if valid_sup and len(valid_sup) < next_logits.size(-1):
                    next_logits[:, valid_sup] = float("-inf")

            if cfg.no_repeat_ngram_size is not None:
                next_logits = _ban_repeated_ngrams(
                    next_logits, model_input, cfg.no_repeat_ngram_size
                )

            if not cfg.do_sample or cfg.temperature == 0.0:
                next_tokens = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / cfg.temperature
                if cfg.top_k is not None:
                    k = min(cfg.top_k, scaled_logits.size(-1))
                    top_values, _ = torch.topk(scaled_logits, k, dim=-1)
                    cutoff = top_values[:, -1:].expand_as(scaled_logits)
                    scaled_logits = scaled_logits.masked_fill(scaled_logits < cutoff, float("-inf"))
                if cfg.top_p is not None and cfg.top_p < 1.0:
                    scaled_logits = _apply_top_p_filtering(scaled_logits, cfg.top_p)
                probs = F.softmax(scaled_logits, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1, generator=generator)

            if cfg.stop_on_eos and effective_eos is not None:
                # Finished sequences emit PAD while remaining batch items continue.
                next_tokens = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_tokens, pad_id),
                    next_tokens,
                )

            sequences = torch.cat([sequences, next_tokens], dim=1)

            if cfg.stop_on_eos and effective_eos is not None:
                finished = finished | (next_tokens.squeeze(1) == effective_eos)
                if bool(finished.all().item()):
                    break
    finally:
        if was_training:
            model.train()

    return sequences.squeeze(0) if squeeze_output else sequences


@torch.no_grad()
def generate_text(
    model: "BrainstineLM",
    tokenizer: "BrainstineTokenizer",
    prompt: str,
    max_new_tokens: int = 32,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    exempt_repetition_token_ids: Optional[Sequence[int]] = None,
    auto_exempt_whitespace: bool = True,
    no_repeat_ngram_size: Optional[int] = None,
    suppress_token_ids: Optional[Sequence[int]] = None,
    do_sample: bool = True,
    add_bos: bool = True,
    stop_on_eos: bool = True,
    skip_special_tokens: bool = True,
    generator: Optional[torch.Generator] = None,
) -> str:
    """Encode a text prompt, generate continuation tokens with ``model``, and decode."""
    prompt_ids = tokenizer.encode(prompt, add_bos=add_bos, add_eos=False)
    if not prompt_ids:
        raise ValueError("Prompt encoded to an empty token sequence.")

    eff_exempt = exempt_repetition_token_ids
    if eff_exempt is None and auto_exempt_whitespace and hasattr(tokenizer, "whitespace_structure_token_ids"):
        eff_exempt = tokenizer.whitespace_structure_token_ids()

    device = next(model.parameters()).device
    input_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    output_ids = generate_tokens(
        model=model,
        input_ids=input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        exempt_repetition_token_ids=eff_exempt,
        no_repeat_ngram_size=no_repeat_ngram_size,
        suppress_token_ids=suppress_token_ids,
        do_sample=do_sample,
        eos_token_id=tokenizer.eos_token_id,
        stop_on_eos=stop_on_eos,
        generator=generator,
    )
    return tokenizer.decode(output_ids.tolist(), skip_special_tokens=skip_special_tokens)
