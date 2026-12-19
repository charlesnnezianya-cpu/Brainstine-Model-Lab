"""Configuration and memory-estimation utilities for Brainstine Model Lab.

All model dimensions, training hyperparameters, and analytical memory formulas
live here so architecture code never relies on hard-coded magic numbers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

PosEncodingType = Literal["learned", "sinusoidal"]

AUTHORITATIVE_ARCHITECTURE_SPEC: Dict[str, Any] = {
    "family": "decoder_only_causal_transformer",
    "normalization": "pre_norm_layernorm",
    "positional_encoding_options": ("learned", "sinusoidal"),
    "default_pos_encoding": "learned",
    "attention": "multi_head_causal_self_attention",
    "ffn_activation": "gelu",
    "default_vocab_size_colab_starter": 4096,
    "default_tie_weights": True,
}


@dataclass
class BrainstineConfig:
    """Configuration for a standalone decoder-only Transformer language model.

    The default values define ``colab_starter`` (~5.8M parameters with weight
    tying): small enough for rapid experimentation and unit testing on CPU
    while large enough to learn basic patterns on a free Google Colab GPU.
    """

    vocab_size: int = 4096
    context_length: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    bias: bool = True
    tie_weights: bool = True
    norm_eps: float = 1e-5
    pos_encoding: PosEncodingType = "learned"
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3
    init_std: float = 0.02

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all architectural hyperparameters and raise ValueError on mismatch."""
        int_fields = {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
        }
        for name, value in int_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")

        for name in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads", "d_ff"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")

        if self.vocab_size < 4:
            raise ValueError(
                f"vocab_size must be at least 4 to hold PAD, UNK, BOS, and EOS; got {self.vocab_size}."
            )

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )

        if self.pos_encoding == "sinusoidal" and self.d_model % 2 != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be even when pos_encoding='sinusoidal'."
            )

        if self.pos_encoding not in ("learned", "sinusoidal"):
            raise ValueError(
                f"pos_encoding must be 'learned' or 'sinusoidal', got {self.pos_encoding!r}."
            )

        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")

        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be positive, got {self.norm_eps}.")

        if self.init_std <= 0.0:
            raise ValueError(f"init_std must be positive, got {self.init_std}.")

        for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
            token_id = getattr(self, name)
            if not (0 <= token_id < self.vocab_size):
                raise ValueError(
                    f"{name} ({token_id}) must be in [0, vocab_size={self.vocab_size})."
                )

    @property
    def d_head(self) -> int:
        """Per-head attention dimension."""
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BrainstineConfig":
        """Create a validated config from a dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown configuration fields: {unknown}")
        return cls(**data)

    def save(self, path: Union[str, Path]) -> Path:
        """Save configuration as formatted JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BrainstineConfig":
        """Load and validate configuration from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def tiny_debug(cls, vocab_size: int = 256) -> "BrainstineConfig":
        """Ultra-small configuration for fast CPU unit tests."""
        return cls(
            vocab_size=vocab_size,
            context_length=32,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            dropout=0.0,
        )

    @classmethod
    def colab_starter(cls, vocab_size: int = 4096) -> "BrainstineConfig":
        """Recommended initial configuration for Colab T4 experimentation (~5.8M params)."""
        return cls(
            vocab_size=vocab_size,
            context_length=256,
            d_model=256,
            n_layers=6,
            n_heads=8,
            d_ff=1024,
            dropout=0.1,
        )

    @classmethod
    def colab_medium(cls, vocab_size: int = 8192) -> "BrainstineConfig":
        """Medium configuration for extended Colab T4 runs (~17.5M params)."""
        return cls(
            vocab_size=vocab_size,
            context_length=512,
            d_model=384,
            n_layers=8,
            n_heads=6,
            d_ff=1536,
            dropout=0.1,
        )


PrecisionMode = Literal["none", "auto", "fp16", "bf16"]


@dataclass
class TrainingConfig:
    """Configurable hyperparameters and runtime settings for Brainstine training.

    ``max_steps`` counts optimizer update steps (each aggregating ``grad_accum_steps``
    micro-batches), whereas ``max_tokens`` caps processed non-pad target tokens cleanly
    without overshooting across micro-batches.
    """

    batch_size: int = 16
    seq_len: int = 256
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 0
    lr_schedule: Literal["cosine", "constant"] = "cosine"
    grad_accum_steps: int = 1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0
    max_steps: int = 100
    max_tokens: Optional[int] = None
    eval_interval: int = 25
    checkpoint_interval: int = 50
    log_interval: int = 10
    seed: int = 42
    dataset_dir: Optional[str] = None
    train_manifest: Optional[str] = None
    val_manifest: Optional[str] = None
    tokenizer_path: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    device: str = "auto"
    mixed_precision: PrecisionMode = "none"
    isolate_documents: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.betas, list):
            self.betas = (float(self.betas[0]), float(self.betas[1]))
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")
        if not (0.0 <= self.min_learning_rate <= self.learning_rate):
            raise ValueError(
                f"min_learning_rate ({self.min_learning_rate}) must be in [0.0, learning_rate={self.learning_rate}]."
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {self.warmup_steps}.")
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(
                f"lr_schedule must be 'cosine' or 'constant', got {self.lr_schedule!r}."
            )
        if self.grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be positive, got {self.grad_accum_steps}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}.")
        if self.adam_eps <= 0.0:
            raise ValueError(f"adam_eps must be positive, got {self.adam_eps}.")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be positive, got {self.max_grad_norm}.")
        if self.max_steps < 0:
            raise ValueError(f"max_steps must be non-negative, got {self.max_steps}.")
        if self.max_tokens is not None and (isinstance(self.max_tokens, bool) or self.max_tokens <= 0):
            raise ValueError(f"max_tokens must be a positive integer or None, got {self.max_tokens!r}.")
        if self.eval_interval < 0:
            raise ValueError(f"eval_interval must be non-negative, got {self.eval_interval}.")
        if self.checkpoint_interval < 0:
            raise ValueError(
                f"checkpoint_interval must be non-negative, got {self.checkpoint_interval}."
            )
        if self.log_interval < 0:
            raise ValueError(f"log_interval must be non-negative, got {self.log_interval}.")
        if self.max_steps > 0 and self.warmup_steps > self.max_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) cannot exceed max_steps ({self.max_steps})."
            )
        if len(self.betas) != 2 or not (0.0 <= self.betas[0] < 1.0) or not (0.0 <= self.betas[1] < 1.0):
            raise ValueError(f"betas must be a 2-tuple in [0.0, 1.0), got {self.betas!r}.")
        if not self.device or not isinstance(self.device, str):
            raise ValueError(f"device must be a non-empty string, got {self.device!r}.")
        if self.mixed_precision not in ("none", "auto", "fp16", "bf16"):
            raise ValueError(
                f"mixed_precision must be 'none', 'auto', 'fp16', or 'bf16', got {self.mixed_precision!r}."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize training config to a JSON-compatible dictionary."""
        data = asdict(self)
        data["betas"] = list(self.betas)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        """Create a validated TrainingConfig from a dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown training configuration fields: {unknown}")
        parsed = dict(data)
        if "betas" in parsed and isinstance(parsed["betas"], list):
            parsed["betas"] = (float(parsed["betas"][0]), float(parsed["betas"][1]))
        return cls(**parsed)

    def save(self, path: Union[str, Path]) -> Path:
        """Save training configuration as formatted JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.tmp")
        tmp_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(target)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TrainingConfig":
        """Load and validate training configuration from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def estimate_parameter_count(config: BrainstineConfig) -> Dict[str, int]:
    """Analytically calculate parameter counts matching BrainstineLM."""
    d = config.d_model
    v = config.vocab_size
    c = config.context_length
    f = config.d_ff
    b = 1 if config.bias else 0

    token_emb = v * d
    pos_emb = c * d if config.pos_encoding == "learned" else 0

    # Per block: ln1 + (q, k, v, out) + ln2 + (fc1, fc2)
    ln_per_block = 2 * (2 * d)
    attn_per_block = 4 * (d * d + b * d)
    ffn_per_block = (d * f + b * f) + (f * d + b * d)
    one_block = ln_per_block + attn_per_block + ffn_per_block
    all_blocks = config.n_layers * one_block

    final_norm = 2 * d
    lm_head = 0 if config.tie_weights else v * d

    total = token_emb + pos_emb + all_blocks + final_norm + lm_head
    non_embedding = all_blocks + final_norm + lm_head
    return {
        "token_embeddings": token_emb,
        "positional_embeddings": pos_emb,
        "transformer_blocks": all_blocks,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "non_embedding": non_embedding,
        "total": total,
    }


def estimate_memory_bytes(
    config: BrainstineConfig,
    batch_size: int = 16,
    seq_len: int | None = None,
    precision_bytes: int = 4,
    optimizer_state_bytes_per_param: int = 8,
) -> Dict[str, float]:
    """Estimate parameter, gradient, optimizer, and approximate activation memory.

    Assumptions:
    - FP32 training uses 4 bytes/param for weights, 4 bytes/param for gradients,
      and 8 bytes/param for AdamW first and second moments (m, v).
    - Activation memory is an order-of-magnitude approximation for a single
      forward pass storing attention score tensors, residual/FFN tensors, and
      FP32 output logits.
    - Actual runtime GPU memory also includes PyTorch allocator fragmentation
      and CUDA context overhead (typically ~300-600 MB on a Colab T4).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    effective_seq_len = config.context_length if seq_len is None else seq_len
    if effective_seq_len <= 0 or effective_seq_len > config.context_length:
        raise ValueError(
            f"seq_len must be in [1, {config.context_length}], got {effective_seq_len}."
        )

    counts = estimate_parameter_count(config)
    total_params = counts["total"]

    param_bytes = total_params * precision_bytes
    grad_bytes = total_params * precision_bytes
    optim_bytes = total_params * optimizer_state_bytes_per_param

    # Approximate stored activations per layer (simplified, excludes dropout masks):
    # - Q, K, V + output projections: ~4 * B * T * d_model
    # - Attention scores + probabilities: ~2 * B * n_heads * T * T (computed in FP32)
    # - FFN hidden + GELU intermediate + LayerNorm outputs: ~2 * B * T * d_ff + 2 * B * T * d_model
    b_t = batch_size * effective_seq_len
    per_layer_activation = (
        6 * b_t * config.d_model * precision_bytes
        + 2 * b_t * config.d_ff * precision_bytes
        + 2 * batch_size * config.n_heads * effective_seq_len * effective_seq_len * 4
    )
    activation_bytes = config.n_layers * per_layer_activation
    # Cross-entropy computes logits in FP32
    logits_bytes = b_t * config.vocab_size * 4
    total_bytes = param_bytes + grad_bytes + optim_bytes + activation_bytes + logits_bytes

    mib = float(1024 * 1024)
    return {
        "total_params": float(total_params),
        "params_mib": param_bytes / mib,
        "gradients_mib": grad_bytes / mib,
        "optimizer_states_mib": optim_bytes / mib,
        "activations_mib": activation_bytes / mib,
        "logits_fp32_mib": logits_bytes / mib,
        "estimated_total_mib": total_bytes / mib,
        "estimated_total_gib": total_bytes / (mib * 1024.0),
    }
