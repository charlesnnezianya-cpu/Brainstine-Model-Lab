#!/usr/bin/env python3
"""Exact Parameter, Tensor, and Memory Audit across all LIGHTNING (formerly Brainstine) V1 and V2 architectures."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.config import BrainstineConfig, estimate_parameter_count  # noqa: E402
from brainstine.lm_v2 import (  # noqa: E402
    BrainstineLMv2,
    BrainstineLMv2Config,
    estimate_lm_v2_memory_gib,
    estimate_lm_v2_params,
)
from brainstine.model import BrainstineLM  # noqa: E402
from brainstine.phase8_2_model import (  # noqa: E402
    get_v1_authoritative_config,
    get_v2_100m_config,
    get_v2_comparable_cpu_config,
)


def _load_json_config(rel_path: str) -> Dict[str, Any]:
    p = REPO_ROOT / rel_path
    return json.loads(p.read_text(encoding="utf-8"))


def _audit_v1(model_id: str, display_name: str, cfg: BrainstineConfig, target_params: int) -> Dict[str, Any]:
    est = estimate_parameter_count(cfg)
    with torch.device("meta"):
        model = BrainstineLM(cfg)
        seen: Dict[int, torch.nn.Parameter] = {}
        for p in model.parameters():
            seen[id(p)] = p
        actual_unique = sum(p.numel() for p in seen.values())
        tensor_count = len(model.state_dict())

        tok_emb_params = sum(p.numel() for p in model.token_emb.parameters())
        pos_emb_params = sum(p.numel() for p in model.pos_emb.parameters()) if model.pos_emb is not None else 0
        block0 = model.blocks[0]
        per_block_params = sum(p.numel() for p in block0.parameters())
        all_blocks_params = sum(p.numel() for b in model.blocks for p in b.parameters())
        final_norm_params = sum(p.numel() for p in model.final_norm.parameters())
        lm_head_params = 0 if cfg.tie_weights else sum(p.numel() for p in model.lm_head.parameters())

    fp32_weights_mb = round((actual_unique * 4) / (1024 ** 2), 2)
    bf16_weights_mb = round((actual_unique * 2) / (1024 ** 2), 2)
    # AdamW FP32 weights + grads + 2 states = 16 bytes/param
    adamw_fp32_gib = round((actual_unique * 16) / (1024 ** 3), 3)
    # Mixed precision: BF16 weights + grads (4B) + FP32 master + m + v (12B) = 16B/param
    adamw_amp_gib = round((actual_unique * 16) / (1024 ** 3), 3)

    return {
        "model_id": model_id,
        "display_name": display_name,
        "model_family": "v1",
        "architecture_class": "BrainstineLM",
        "target_parameters": target_params,
        "analytical_parameters": int(est["total"]),
        "meta_instantiated_unique_parameters": int(actual_unique),
        "exact_match_analytical_vs_meta": int(est["total"]) == int(actual_unique),
        "tensor_count": int(tensor_count),
        "delta_vs_target": int(actual_unique) - int(target_params),
        "delta_pct_vs_target": round(((actual_unique - target_params) / float(target_params)) * 100.0, 3),
        "dimensions": {
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_heads,
            "d_model": cfg.d_model,
            "d_head": cfg.d_head,
            "d_ff": cfg.d_ff,
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "pos_encoding": cfg.pos_encoding,
            "norm": "LayerNorm",
            "ffn_type": "gelu",
            "bias": cfg.bias,
            "tie_weights": cfg.tie_weights,
        },
        "component_breakdown": {
            "token_embeddings": int(tok_emb_params),
            "positional_embeddings": int(pos_emb_params),
            "per_block_params": int(per_block_params),
            "all_transformer_blocks": int(all_blocks_params),
            "final_norm": int(final_norm_params),
            "lm_head_untied": int(lm_head_params),
            "non_embedding_params": int(actual_unique - tok_emb_params - pos_emb_params),
        },
        "memory_estimates": {
            "weights_fp32_mib": fp32_weights_mb,
            "weights_bf16_mib": bf16_weights_mb,
            "static_adamw_state_gib": adamw_fp32_gib,
            "amp_static_plus_opt_gib": adamw_amp_gib,
        },
    }


def _audit_v2(model_id: str, display_name: str, cfg: BrainstineLMv2Config, target_params: int) -> Dict[str, Any]:
    est = estimate_lm_v2_params(cfg)
    with torch.device("meta"):
        model = BrainstineLMv2(cfg)
        actual_unique = model.count_parameters(trainable_only=False)
        tensor_count = len(model.state_dict())

        tok_emb_params = model.token_emb.weight.numel()
        block0 = model.blocks[0]
        per_block_params = sum(p.numel() for p in block0.parameters())
        all_blocks_params = sum(p.numel() for b in model.blocks for p in b.parameters())
        final_norm_params = sum(p.numel() for p in model.final_norm.parameters())
        lm_head_params = 0 if cfg.tie_weights else model.lm_head.weight.numel()

    mem_bf16 = estimate_lm_v2_memory_gib(
        cfg,
        batch_size=1,
        seq_len=min(cfg.context_length, 3072),
        dtype_bytes=2,
        gradient_checkpointing=True,
    )
    fp32_weights_mb = round((actual_unique * 4) / (1024 ** 2), 2)
    bf16_weights_mb = round((actual_unique * 2) / (1024 ** 2), 2)

    return {
        "model_id": model_id,
        "display_name": display_name,
        "model_family": "v2",
        "architecture_class": "BrainstineLMv2",
        "target_parameters": target_params,
        "analytical_parameters": int(est["total"]),
        "meta_instantiated_unique_parameters": int(actual_unique),
        "exact_match_analytical_vs_meta": int(est["total"]) == int(actual_unique),
        "tensor_count": int(tensor_count),
        "delta_vs_target": int(actual_unique) - int(target_params),
        "delta_pct_vs_target": round(((actual_unique - target_params) / float(target_params)) * 100.0, 3),
        "dimensions": {
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "d_model": cfg.d_model,
            "d_head": cfg.d_head,
            "d_ff": cfg.d_ff,
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "pos_encoding": "RoPE",
            "norm": "RMSNorm",
            "ffn_type": cfg.ffn_type,
            "bias": cfg.bias,
            "tie_weights": cfg.tie_weights,
        },
        "component_breakdown": {
            "token_embeddings": int(tok_emb_params),
            "positional_embeddings": 0,
            "per_block_params": int(per_block_params),
            "all_transformer_blocks": int(all_blocks_params),
            "final_norm": int(final_norm_params),
            "lm_head_untied": int(lm_head_params),
            "non_embedding_params": int(actual_unique - tok_emb_params),
        },
        "memory_estimates": {
            "weights_fp32_mib": fp32_weights_mb,
            "weights_bf16_mib": bf16_weights_mb,
            "bf16_bs1_grad_ckpt_est_gib": mem_bf16.get("total_gib"),
        },
    }


def run_parameter_audit() -> Dict[str, Any]:
    v1_20m_raw = _load_json_config("configs/brainstine_v1_20m.json")
    v2_comp_20m_raw = _load_json_config("configs/brainstine_v2_comparable_20m.json")
    v2_150m_raw = _load_json_config("configs/brainstine_v2_150m.json")

    v1_20m_cfg = BrainstineConfig.from_dict(v1_20m_raw["architecture_config"])
    v2_comp_20m_cfg = BrainstineLMv2Config.from_dict(v2_comp_20m_raw["architecture_config"])
    v2_150m_cfg = BrainstineLMv2Config.from_dict(v2_150m_raw["architecture_config"])

    models: List[Dict[str, Any]] = [
        _audit_v1(
            "brainstine_v1_starter",
            "LIGHTNING V1 Starter (Preserved Baseline)",
            get_v1_authoritative_config(),
            5_853_184,
        ),
        _audit_v2(
            "brainstine_v2_comparable_starter",
            "LIGHTNING V2-Comparable Starter (Preserved)",
            get_v2_comparable_cpu_config(),
            5_770_496,
        ),
        _audit_v2(
            "brainstine_v2_100m",
            "LIGHTNING V2-100M (Preserved Phase 8.2)",
            get_v2_100m_config(gradient_checkpointing=False),
            100_000_000,
        ),
        _audit_v1(
            "brainstine_v1_20m",
            v1_20m_raw["display_name"],
            v1_20m_cfg,
            int(v1_20m_raw["target_parameters"]),
        ),
        _audit_v2(
            "brainstine_v2_comparable_20m",
            v2_comp_20m_raw["display_name"],
            v2_comp_20m_cfg,
            int(v2_comp_20m_raw["target_parameters"]),
        ),
        _audit_v2(
            "brainstine_v2_150m",
            v2_150m_raw["display_name"],
            v2_150m_cfg,
            int(v2_150m_raw["target_parameters"]),
        ),
    ]

    return {
        "schema_version": "brainstine_model_parameter_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_analytical_match_meta": all(m["exact_match_analytical_vs_meta"] for m in models),
        "models": {m["model_id"]: m for m in models},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LIGHTNING Model Parameter & Architecture Audit")
    parser.add_argument("--out", default="", help="Optional output JSON path")
    args = parser.parse_args()

    report = run_parameter_audit()
    if args.out:
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = REPO_ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
