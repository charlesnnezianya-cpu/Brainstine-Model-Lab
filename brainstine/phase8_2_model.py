"""Brainstine Phase 8.2 — Versioned Model Specifications & Full Checkpoint Recovery.

Preserves V1 (`BrainstineLM`, 5,853,184 params, 101 tensors, Tokenizer V3) untouched
while introducing the Phase 8.2 ~100M-parameter Brainstine V2 architecture built on
`brainstine.lm_v2.BrainstineLMv2` (RoPE + RMSNorm + SwiGLU + GQA + causal SDPA).

Parameter Math Check:
  Starting proposal: 12L, d_model=768, n_heads=8, n_kv_heads=4 (GQA), d_ff=2048,
  vocab=16384, ctx=2048, SwiGLU, RMSNorm, bias=False, tie_weights=True
    -> 90,458,880 params (90.46M; -9.54M below 100M target).
  Deliberate adjustment: d_ff=2368 (multiple of 64, 3.08x d_model)
    -> 99,306,240 exact params (99.31M; -0.69% from 100M target).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .config import BrainstineConfig, estimate_parameter_count
from .lm_v2 import (
    BrainstineLMv2,
    BrainstineLMv2Config,
    estimate_lm_v2_memory_gib,
    estimate_lm_v2_params,
)
from .model import BrainstineLM

ModelFamily = Literal["v1", "v2"]
RunMode = Literal["fresh", "resume"]

EXPECTED_V1_PARAMS = 5_853_184
EXPECTED_V1_TENSORS = 101
EXPECTED_V2_100M_PARAMS = 99_306_240
PROTECTED_CHECKPOINT_DIRS = (
    "phase1_lm",
    "phase2_lm",
    "phase3_lm",
    "phase4_lm",
    "phase5_lm",
    "phase6_lm",
    "phase7_lm",
    "phase8_lm",
    "phase8_1_lm",
)


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(path: Union[str, Path]) -> str:
    target = Path(path)
    digest = sha256_file(target)
    sidecar = target.with_name(target.name + ".sha256")
    sidecar.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    return digest


def verify_sha256_sidecar(path: Union[str, Path]) -> Dict[str, Any]:
    target = Path(path)
    sidecar = target.with_name(target.name + ".sha256")
    if not target.is_file():
        return {"ok": False, "reason": f"file_missing:{target}"}
    actual = sha256_file(target)
    if not sidecar.is_file():
        return {"ok": True, "sidecar_present": False, "sha256": actual}
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
    return {
        "ok": actual == expected,
        "sidecar_present": True,
        "expected": expected,
        "actual": actual,
        "sha256": actual,
    }


def get_v1_authoritative_config() -> BrainstineConfig:
    """Exact preserved Phase 1-8.1 Brainstine V1 baseline (5,853,184 params, 101 tensors)."""
    return BrainstineConfig(
        vocab_size=4096,
        context_length=256,
        d_model=256,
        n_layers=6,
        n_heads=8,
        d_ff=1024,
        dropout=0.1,
        bias=True,
        tie_weights=True,
        norm_eps=1e-5,
        pos_encoding="learned",
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        init_std=0.02,
    )


def get_v2_100m_config(
    *,
    vocab_size: int = 16_384,
    context_length: int = 2_048,
    gradient_checkpointing: bool = False,
    dropout: float = 0.0,
) -> BrainstineLMv2Config:
    """Phase 8.2 ~100M Brainstine V2 primary architecture (99,306,240 exact params at V=16,384)."""
    return BrainstineLMv2Config(
        architecture_version="brainstine_lm_v2_p8_2_100m_gqa4_swiglu",
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=768,
        n_layers=12,
        n_heads=8,
        n_kv_heads=4,
        d_ff=2_368,
        ffn_type="swiglu",
        dropout=dropout,
        bias=False,
        tie_weights=True,
        norm_eps=1e-6,
        rope_theta=10_000.0,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        init_std=0.02,
        gradient_checkpointing=gradient_checkpointing,
        use_sdpa=True,
    )


def get_v2_reference_variants() -> Dict[str, BrainstineLMv2Config]:
    return {
        "proposed_gqa4_ff2048_tied": BrainstineLMv2Config(
            architecture_version="v2_proposal_12l_768d_2048ff_gqa4_tied",
            vocab_size=16_384, context_length=2_048, d_model=768, n_layers=12,
            n_heads=8, n_kv_heads=4, d_ff=2_048, ffn_type="swiglu", bias=False, tie_weights=True,
        ),
        "selected_100m_gqa4_ff2368_tied": get_v2_100m_config(),
        "alt_mha_ff2048_tied": BrainstineLMv2Config(
            architecture_version="v2_alt_12l_768d_2048ff_mha_tied",
            vocab_size=16_384, context_length=2_048, d_model=768, n_layers=12,
            n_heads=8, n_kv_heads=8, d_ff=2_048, ffn_type="swiglu", bias=False, tie_weights=True,
        ),
        "alt_gqa4_ff2048_untied": BrainstineLMv2Config(
            architecture_version="v2_alt_12l_768d_2048ff_gqa4_untied",
            vocab_size=16_384, context_length=2_048, d_model=768, n_layers=12,
            n_heads=8, n_kv_heads=4, d_ff=2_048, ffn_type="swiglu", bias=False, tie_weights=False,
        ),
    }


def get_v2_comparable_cpu_config(
    *,
    vocab_size: int = 4_096,
    context_length: int = 256,
    dropout: float = 0.0,
) -> BrainstineLMv2Config:
    return BrainstineLMv2Config(
        architecture_version="brainstine_lm_v2_p8_2_cpu_comparable",
        vocab_size=vocab_size, context_length=context_length, d_model=256, n_layers=6,
        n_heads=8, n_kv_heads=4, d_ff=768, ffn_type="swiglu", dropout=dropout,
        bias=False, tie_weights=True, norm_eps=1e-6, rope_theta=10_000.0,
        pad_token_id=0, bos_token_id=2, eos_token_id=3, init_std=0.02,
        gradient_checkpointing=False, use_sdpa=True,
    )


def get_v2_tiny_test_config(vocab_size: int = 512, context_length: int = 64) -> BrainstineLMv2Config:
    return BrainstineLMv2Config(
        architecture_version="brainstine_lm_v2_p8_2_tiny_test",
        vocab_size=vocab_size, context_length=context_length, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=192, ffn_type="swiglu", dropout=0.0,
        bias=False, tie_weights=True, gradient_checkpointing=False,
    )


def build_model(
    family: ModelFamily,
    config: Union[BrainstineConfig, BrainstineLMv2Config],
    *,
    device: str = "cpu",
) -> Union[BrainstineLM, BrainstineLMv2]:
    if family == "v1":
        if not isinstance(config, BrainstineConfig):
            raise TypeError("family='v1' requires BrainstineConfig.")
        return BrainstineLM(config).to(device)
    if family == "v2":
        if not isinstance(config, BrainstineLMv2Config):
            raise TypeError("family='v2' requires BrainstineLMv2Config.")
        return BrainstineLMv2(config).to(device)
    raise ValueError(f"Unsupported model family: {family!r}")


def count_unique_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    seen: Set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        if trainable_only and not p.requires_grad:
            continue
        total += p.numel()
    return total


def capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: Optional[Dict[str, Any]]) -> bool:
    if not states:
        return False
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and "torch_cuda_all" in states:
        cuda_states = [
            s.detach().to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in states["torch_cuda_all"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)
    return True


def _is_protected_path(path: Path) -> bool:
    parts = set(path.resolve().parts)
    return any(p in parts for p in PROTECTED_CHECKPOINT_DIRS)


def save_full_checkpoint(
    path: Union[str, Path],
    *,
    family: ModelFamily,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    scaler: Optional[Any],
    global_step: int,
    tokens_seen: int,
    best_val_loss: Optional[float],
    tokenizer_version: str,
    tokenizer_sha256: str,
    dataset_manifest_sha256: str,
    training_config: Dict[str, Any],
    run_mode: RunMode,
    is_authentic_phase7_continuation: bool = False,
    metrics: Optional[Dict[str, Any]] = None,
    dataset_state: Optional[Dict[str, Any]] = None,
    allow_overwrite_protected: bool = False,
) -> Dict[str, Any]:
    target = Path(path)
    if _is_protected_path(target) and not allow_overwrite_protected:
        raise PermissionError(f"Refusing to write inside protected historical checkpoint dir: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    cfg_dict = model.config.to_dict()  # type: ignore[attr-defined]
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    param_count = count_unique_parameters(model, trainable_only=False)
    tensor_count = len(state_dict)

    payload: Dict[str, Any] = {
        "format_version": "brainstine_phase8_2_ckpt_v2",
        "model_family": family,
        "architecture_config": cfg_dict,
        "num_parameters": int(param_count),
        "tensor_count": int(tensor_count),
        "global_step": int(global_step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
        "tokenizer_version": str(tokenizer_version),
        "tokenizer_sha256": str(tokenizer_sha256),
        "dataset_manifest_sha256": str(dataset_manifest_sha256),
        "training_config": dict(training_config),
        "run_mode": str(run_mode),
        "is_authentic_phase7_continuation": bool(is_authentic_phase7_continuation),
        "metrics": dict(metrics or {}),
        "model_state_dict": state_dict,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_states": capture_rng_states(),
        "dataset_state": dict(dataset_state) if dataset_state is not None else None,
    }

    tmp = target.with_name(f".{target.name}.tmp")
    torch.save(payload, tmp)
    tmp.replace(target)

    digest = write_sha256_sidecar(target)
    meta = {
        "format_version": payload["format_version"],
        "path": str(target),
        "size_bytes": int(target.stat().st_size),
        "sha256": digest,
        "model_family": family,
        "num_parameters": int(param_count),
        "tensor_count": int(tensor_count),
        "global_step": int(global_step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": payload["best_val_loss"],
        "tokenizer_version": str(tokenizer_version),
        "tokenizer_sha256": str(tokenizer_sha256),
        "dataset_manifest_sha256": str(dataset_manifest_sha256),
        "has_optimizer_state": payload["optimizer_state_dict"] is not None,
        "has_scheduler_state": payload["scheduler_state_dict"] is not None,
        "has_scaler_state": payload["scaler_state_dict"] is not None,
        "has_rng_states": True,
        "has_dataset_state": payload["dataset_state"] is not None,
        "run_mode": str(run_mode),
        "is_authentic_phase7_continuation": bool(is_authentic_phase7_continuation),
        "architecture_config": cfg_dict,
        "training_config": dict(training_config),
        "metrics": dict(metrics or {}),
    }
    target.with_suffix(".config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_full_checkpoint(
    path: Union[str, Path],
    *,
    expected_family: ModelFamily,
    expected_config: Optional[Union[BrainstineConfig, BrainstineLMv2Config]] = None,
    expected_tokenizer_sha256: Optional[str] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    restore_rng: bool = True,
    device: str = "cpu",
    require_optimizer_state: bool = False,
) -> Tuple[Union[BrainstineLM, BrainstineLMv2], Dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"CHECKPOINT_MISSING: Resume checkpoint not found at {target}")

    sidecar_check = verify_sha256_sidecar(target)
    if not sidecar_check["ok"]:
        raise ValueError(
            f"CHECKPOINT_CORRUPT: SHA-256 mismatch for {target}: "
            f"expected={sidecar_check.get('expected')} actual={sidecar_check.get('actual')}"
        )

    payload = torch.load(target, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"CHECKPOINT_INVALID: Missing model_state_dict in {target}")

    family = payload.get("model_family")
    if family != expected_family:
        raise ValueError(
            f"ARCHITECTURE_MISMATCH: Checkpoint model_family={family!r} != expected {expected_family!r}"
        )

    raw_cfg = payload.get("architecture_config")
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"CHECKPOINT_INVALID: Missing architecture_config in {target}")
    cfg: Union[BrainstineConfig, BrainstineLMv2Config] = (
        BrainstineConfig.from_dict(raw_cfg)
        if family == "v1"
        else BrainstineLMv2Config.from_dict(raw_cfg)
    )
    if expected_config is not None and cfg.to_dict() != expected_config.to_dict():
        raise ValueError(
            f"ARCHITECTURE_MISMATCH: Checkpoint config differs from requested config.\n"
            f"  ckpt={cfg.to_dict()}\n  expected={expected_config.to_dict()}"
        )

    ckpt_tok_sha = payload.get("tokenizer_sha256")
    if expected_tokenizer_sha256 and ckpt_tok_sha and ckpt_tok_sha != expected_tokenizer_sha256:
        raise ValueError(
            f"TOKENIZER_MISMATCH: Checkpoint tokenizer_sha256={ckpt_tok_sha} != {expected_tokenizer_sha256}"
        )

    model = build_model(family, cfg, device=device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if cfg.tie_weights:
        model.lm_head.weight = model.token_emb.weight  # type: ignore[union-attr]

    actual_params = count_unique_parameters(model, trainable_only=False)
    if "num_parameters" in payload and int(payload["num_parameters"]) != actual_params:
        raise ValueError(
            f"PARAM_COUNT_MISMATCH: Saved={payload['num_parameters']} vs loaded={actual_params}"
        )

    opt_restored = False
    if optimizer is not None:
        if payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
            opt_restored = True
        elif require_optimizer_state:
            raise ValueError(f"OPTIMIZER_STATE_MISSING: Exact continuation requested but absent in {target}")

    sched_restored = False
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        if hasattr(scheduler, "optimizer") and getattr(scheduler, "_last_lr", None):
            for pg, restored_lr in zip(scheduler.optimizer.param_groups, scheduler._last_lr):
                pg["lr"] = float(restored_lr)
        sched_restored = True

    scaler_restored = False
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])
        scaler_restored = True

    rng_restored = False
    if restore_rng and payload.get("rng_states") is not None:
        rng_restored = restore_rng_states(payload["rng_states"])

    saved_dataset_state = payload.get("dataset_state")
    has_dataset_state = isinstance(saved_dataset_state, dict) and bool(saved_dataset_state)

    if opt_restored and sched_restored and rng_restored and has_dataset_state:
        cont_type = "exact_continuation"
    elif opt_restored:
        cont_type = "partial_continuation_missing_stream_or_rng_state"
    else:
        cont_type = "model_weight_only_fresh_optimizer"

    meta = {
        k: v
        for k, v in payload.items()
        if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "rng_states", "dataset_state")
    }
    meta.update(
        {
            "sha256": sidecar_check["sha256"],
            "optimizer_restored": opt_restored,
            "scheduler_restored": sched_restored,
            "scaler_restored": scaler_restored,
            "rng_restored": rng_restored,
            "has_dataset_state": has_dataset_state,
            "dataset_state": saved_dataset_state if has_dataset_state else None,
            "continuation_type": cont_type,
        }
    )
    return model, meta


def rotate_step_checkpoints(
    ckpt_dir: Union[str, Path],
    *,
    prefix: str,
    keep_last: int = 2,
    protected_names: Optional[Sequence[str]] = None,
) -> List[str]:
    base = Path(ckpt_dir)
    if _is_protected_path(base):
        raise PermissionError(f"Refusing to rotate protected historical checkpoint dir: {base}")
    if not base.exists() or keep_last < 1:
        return []
    keep_set = set(protected_names or ())
    step_files = sorted(base.glob(f"{prefix}_step_*.pt"))
    candidates = [
        p for p in step_files
        if p.name not in keep_set and "best" not in p.name and "latest" not in p.name and "step_000000" not in p.name
    ]
    removed: List[str] = []
    while len(candidates) > keep_last:
        victim = candidates.pop(0)
        for aux in (
            victim,
            victim.with_name(victim.name + ".sha256"),
            victim.with_suffix(".config.json"),
        ):
            if aux.is_file():
                aux.unlink()
                removed.append(str(aux))
    return removed


def serialize_v2_architecture_audit() -> Dict[str, Any]:
    v1_cfg = get_v1_authoritative_config()
    v1_est = estimate_parameter_count(v1_cfg)
    v1_model = BrainstineLM(v1_cfg)
    v1_actual = v1_model.num_parameters
    v1_tensors = len(v1_model.state_dict())

    variants_report: Dict[str, Any] = {}
    for key, cfg in get_v2_reference_variants().items():
        est = estimate_lm_v2_params(cfg)
        mem_16 = estimate_lm_v2_memory_gib(cfg, batch_size=1, seq_len=2048, dtype_bytes=2, gradient_checkpointing=True)
        mem_fp32 = estimate_lm_v2_memory_gib(cfg, batch_size=1, seq_len=512, dtype_bytes=4, gradient_checkpointing=True)
        variants_report[key] = {
            "architecture_version": cfg.architecture_version,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "ffn_type": cfg.ffn_type,
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "tie_weights": cfg.tie_weights,
            "analytical_params": est["total"],
            "non_embedding_params": est["non_embedding"],
            "delta_vs_100m": est["total"] - 100_000_000,
            "memory_bf16_bs1_ctx2048_gc": mem_16,
            "memory_fp32_bs1_ctx512_gc": mem_fp32,
        }

    v2_100m_cfg = get_v2_100m_config()
    with torch.device("meta"):
        v2_meta = BrainstineLMv2(v2_100m_cfg)
        v2_meta_params = v2_meta.count_parameters(trainable_only=False)
        v2_meta_tensors = len(v2_meta.state_dict())

    return {
        "v1_preserved": {
            "config": v1_cfg.to_dict(),
            "analytical_params": v1_est["total"],
            "actual_instantiated_params": v1_actual,
            "tensor_count": v1_tensors,
            "matches_expected_5853184": v1_actual == EXPECTED_V1_PARAMS and v1_tensors == EXPECTED_V1_TENSORS,
        },
        "v2_100m_selected": {
            "config": v2_100m_cfg.to_dict(),
            "meta_instantiated_params": v2_meta_params,
            "meta_tensor_count": v2_meta_tensors,
            "analytical_params": variants_report["selected_100m_gqa4_ff2368_tied"]["analytical_params"],
            "exact_match_analytical_vs_meta": v2_meta_params == variants_report["selected_100m_gqa4_ff2368_tied"]["analytical_params"],
            "rationale": (
                "Adjusted d_ff from 2048 (90.46M with GQA-4 & tied embeddings) to 2368 (multiple of 64) "
                "so the actual instantiated GQA-4 + SwiGLU + RMSNorm + RoPE model hits 99,306,240 parameters (-0.69% from 100M)."
            ),
        },
        "v2_variants": variants_report,
    }
