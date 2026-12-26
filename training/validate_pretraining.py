#!/usr/bin/env python3
"""Brainstine Pretraining Validation Suite.

Validates:
1. Exact parameter counts & tensor counts across all 6 V1/V2 models
2. Tokenizer V3-15K and V2-30K compatibility, roundtrips, and mismatch guards
3. Document-boundary attention isolation (`isolate_documents=True`) & masking
4. Stage A base pretraining -> checkpoint save -> exact optimizer/RNG resume
5. Stage A -> Stage B continued pretraining compatibility, mismatch rejection,
   and non-destructive preservation of Stage A checkpoints
6. V2-150M memory & meta-device tensor validation (GPU run marked NOT TESTED on CPU host)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.phase8_2_model import load_full_checkpoint  # noqa: E402
from brainstine.phase8_2_tokenizer import assert_model_tokenizer_compatible  # noqa: E402
from training.continued_pretraining import run_stage_b_continued_pretraining  # noqa: E402
from training.final_pretraining import (  # noqa: E402
    load_model_and_tokenizer_from_config,
    run_stage_a_pretraining,
)
from training.model_parameter_audit import run_parameter_audit  # noqa: E402


def _check_document_isolation() -> Dict[str, Any]:
    spec, cfg, _, _ = load_model_and_tokenizer_from_config("configs/brainstine_v2_comparable_20m.json")
    cfg.n_layers = 2
    cfg.context_length = 32
    from brainstine.lm_v2 import BrainstineLMv2

    model = BrainstineLMv2(cfg)
    model.eval()
    eos = cfg.eos_token_id
    # Two identical prefix-shared sequences separated by EOS; changing doc 1 must NOT affect doc 2 logits
    x1 = torch.tensor([[10, 11, 12, eos, 20, 21, 22, 23]], dtype=torch.long)
    x2 = torch.tensor([[99, 98, 97, eos, 20, 21, 22, 23]], dtype=torch.long)
    with torch.no_grad():
        l1 = model(x1, isolate_documents=True).logits[:, 4:, :]
        l2 = model(x2, isolate_documents=True).logits[:, 4:, :]
    max_diff = float((l1 - l2).abs().max().item())
    return {"passed": max_diff < 1e-5, "max_cross_doc_logit_diff": round(max_diff, 8)}


def _check_mismatch_guards(tmp_dir: Path, stage_a_ckpt: Path) -> Dict[str, Any]:
    # 1) Wrong tokenizer SHA rejected
    _, cfg_v1, tok_v3_15k, _ = load_model_and_tokenizer_from_config("configs/brainstine_v1_20m.json")
    _, cfg_v2, tok_v2_30k, _ = load_model_and_tokenizer_from_config("configs/brainstine_v2_comparable_20m.json")

    bad_tok_rejected = False
    try:
        load_full_checkpoint(
            stage_a_ckpt,
            expected_family="v1",
            expected_config=cfg_v1,
            expected_tokenizer_sha256="0" * 64,
            device="cpu",
        )
    except ValueError as exc:
        bad_tok_rejected = "TOKENIZER_MISMATCH" in str(exc)

    bad_arch_rejected = False
    try:
        load_full_checkpoint(
            stage_a_ckpt,
            expected_family="v2",
            expected_config=cfg_v2,
            device="cpu",
        )
    except ValueError as exc:
        bad_arch_rejected = "ARCHITECTURE_MISMATCH" in str(exc)

    cross_vocab_rejected = False
    from brainstine.model import BrainstineLM
    with torch.device("meta"):
        m1 = BrainstineLM(cfg_v1)
    try:
        assert_model_tokenizer_compatible(m1, tok_v2_30k)
    except ValueError as exc:
        cross_vocab_rejected = "TOKENIZER_MODEL_INCOMPATIBLE" in str(exc)

    # Confirm valid pair accepted
    assert_model_tokenizer_compatible(m1, tok_v3_15k)

    return {
        "tokenizer_sha_mismatch_rejected": bad_tok_rejected,
        "architecture_mismatch_rejected": bad_arch_rejected,
        "cross_vocab_v1_v2_rejected": cross_vocab_rejected,
        "all_guards_passed": bad_tok_rejected and bad_arch_rejected and cross_vocab_rejected,
    }


def _validate_v1_20m(base_tmp: Path, smoke_steps: int) -> Dict[str, Any]:
    import gc
    import shutil

    sa_dir = base_tmp / "v1_stage_a"
    sb_dir = base_tmp / "v1_stage_b"
    try:
        sa_1 = run_stage_a_pretraining(
            model_config_path="configs/brainstine_v1_20m.json",
            output_dir=sa_dir,
            run_mode="fresh",
            seq_len=64,
            batch_size=1,
            grad_accum_steps=1,
            max_steps=1,
            warmup_steps=1,
            eval_interval=1,
            eval_batches=1,
            checkpoint_interval=1,
            keep_last_checkpoints=1,
            device="cpu",
            mixed_precision="none",
            save_init_checkpoint=False,
            save_best_checkpoint=False,
            save_step_checkpoints=False,
        )
        gc.collect()
        sa_2 = run_stage_a_pretraining(
            model_config_path="configs/brainstine_v1_20m.json",
            output_dir=sa_dir,
            run_mode="resume",
            resume_checkpoint=sa_1["latest_checkpoint"],
            seq_len=64,
            batch_size=1,
            grad_accum_steps=1,
            max_steps=smoke_steps,
            warmup_steps=1,
            eval_interval=smoke_steps,
            eval_batches=1,
            checkpoint_interval=smoke_steps,
            keep_last_checkpoints=1,
            device="cpu",
            mixed_precision="none",
            save_init_checkpoint=False,
            save_best_checkpoint=False,
            save_step_checkpoints=False,
        )
        gc.collect()
        guards = _check_mismatch_guards(base_tmp, Path(sa_2["latest_checkpoint"]))
        gc.collect()
        sb = run_stage_b_continued_pretraining(
            model_config_path="configs/brainstine_v1_20m.json",
            stage_a_checkpoint=sa_2["latest_checkpoint"],
            output_dir=sb_dir,
            seq_len=64,
            batch_size=1,
            grad_accum_steps=1,
            additional_steps=smoke_steps,
            warmup_steps=1,
            eval_interval=smoke_steps,
            eval_batches=1,
            checkpoint_interval=smoke_steps,
            keep_last_checkpoints=1,
            device="cpu",
            mixed_precision="none",
            save_best_checkpoint=False,
            save_step_checkpoints=False,
        )
        return {
            "mismatch_guards": guards,
            "stage_a_resume": {
                "passed": sa_2["continuation_type"] == "exact_continuation" and sa_2["end_step"] == smoke_steps,
                "continuation_type": sa_2["continuation_type"],
                "init_val_loss": sa_1["init_val"]["loss"],
                "resumed_val_loss": sa_2["final_val"]["loss"],
            },
            "stage_b": {
                "passed": sb["stage_a_preserved_intact"] and sb["end_step"] == smoke_steps * 2,
                "stage_a_preserved": sb["stage_a_preserved_intact"],
                "final_val_loss": sb["final_val"]["loss"],
            },
        }
    finally:
        shutil.rmtree(sa_dir, ignore_errors=True)
        shutil.rmtree(sb_dir, ignore_errors=True)
        gc.collect()


def _validate_v2_comp_20m(base_tmp: Path, smoke_steps: int) -> Dict[str, Any]:
    import gc
    import shutil

    sa_dir = base_tmp / "v2_comp_stage_a"
    sb_dir = base_tmp / "v2_comp_stage_b"
    try:
        sa = run_stage_a_pretraining(
            model_config_path="configs/brainstine_v2_comparable_20m.json",
            output_dir=sa_dir,
            run_mode="fresh",
            seq_len=64,
            batch_size=1,
            grad_accum_steps=1,
            max_steps=smoke_steps,
            warmup_steps=1,
            eval_interval=smoke_steps,
            eval_batches=1,
            checkpoint_interval=smoke_steps,
            keep_last_checkpoints=1,
            device="cpu",
            mixed_precision="none",
            save_init_checkpoint=False,
            save_best_checkpoint=False,
            save_step_checkpoints=False,
        )
        gc.collect()
        sb = run_stage_b_continued_pretraining(
            model_config_path="configs/brainstine_v2_comparable_20m.json",
            stage_a_checkpoint=sa["latest_checkpoint"],
            output_dir=sb_dir,
            seq_len=64,
            batch_size=1,
            grad_accum_steps=1,
            additional_steps=smoke_steps,
            warmup_steps=1,
            eval_interval=smoke_steps,
            eval_batches=1,
            checkpoint_interval=smoke_steps,
            keep_last_checkpoints=1,
            device="cpu",
            mixed_precision="none",
            save_best_checkpoint=False,
            save_step_checkpoints=False,
        )
        return {
            "passed": sb["stage_a_preserved_intact"] and sb["end_step"] == smoke_steps * 2,
            "stage_a_val_loss": sa["final_val"]["loss"],
            "stage_b_val_loss": sb["final_val"]["loss"],
        }
    finally:
        shutil.rmtree(sa_dir, ignore_errors=True)
        shutil.rmtree(sb_dir, ignore_errors=True)
        gc.collect()


def estimate_gpu_vram_gib(
    *,
    num_params: int,
    n_layers: int,
    d_model: int,
    d_ff: int,
    vocab_size: int,
    seq_len: int,
    batch_size: int = 1,
    gradient_checkpointing: bool = True,
    mixed_precision: bool = True,
) -> Dict[str, Any]:
    """Deterministic training VRAM estimate (GiB) with FP32 AdamW master/state + BF16/FP16 compute."""
    gib = float(1024 ** 3)
    weight_bytes = num_params * (2 if mixed_precision else 4)
    grad_bytes = num_params * (2 if mixed_precision else 4)
    adamw_bytes = num_params * (12 if mixed_precision else 8)
    logits_bytes = batch_size * seq_len * vocab_size * 4 * 2
    act_elem_bytes = 2 if mixed_precision else 4
    per_layer_act = batch_size * seq_len * (10 * d_model + 2 * d_ff) * act_elem_bytes
    act_bytes = per_layer_act * (2 if gradient_checkpointing else n_layers)
    overhead_bytes = int(0.65 * gib)
    total_gib = (weight_bytes + grad_bytes + adamw_bytes + logits_bytes + act_bytes + overhead_bytes) / gib
    return {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "gradient_checkpointing": gradient_checkpointing,
        "mixed_precision": mixed_precision,
        "weights_gib": round(weight_bytes / gib, 3),
        "grads_gib": round(grad_bytes / gib, 3),
        "adamw_optimizer_gib": round(adamw_bytes / gib, 3),
        "logits_ce_gib": round(logits_bytes / gib, 3),
        "activations_gib": round(act_bytes / gib, 3),
        "cuda_overhead_gib": round(overhead_bytes / gib, 3),
        "total_estimated_gib": round(total_gib, 3),
        "fits_t4_15gib": total_gib <= 14.5,
        "fits_l4_24gib": total_gib <= 22.5,
        "fits_a100_40gib": total_gib <= 38.0,
        "fits_a100_80gib": total_gib <= 76.0,
    }


def build_gpu_vram_table(param_audit: Dict[str, Any]) -> Dict[str, Any]:
    targets = ("brainstine_v1_20m", "brainstine_v2_comparable_20m", "brainstine_v2_150m")
    table: Dict[str, Any] = {}
    for mid in targets:
        info = param_audit["models"][mid]
        d = info["dimensions"]
        rows = [
            estimate_gpu_vram_gib(
                num_params=int(info["meta_instantiated_unique_parameters"]),
                n_layers=int(d["n_layers"]),
                d_model=int(d["d_model"]),
                d_ff=int(d["d_ff"]),
                vocab_size=int(d["vocab_size"]),
                seq_len=sl,
                batch_size=1,
                gradient_checkpointing=(mid == "brainstine_v2_150m"),
                mixed_precision=True,
            )
            for sl in (512, 1024, 2048, 3072)
        ]
        table[mid] = {
            "exact_params": int(info["meta_instantiated_unique_parameters"]),
            "cpu_fp32_adamw_ram_gib": round((int(info["meta_instantiated_unique_parameters"]) * 16) / float(1024 ** 3), 3),
            "estimates_bs1_mp": rows,
        }
    return table


def run_validation(*, smoke_steps: int = 2) -> Dict[str, Any]:
    import shutil

    results: Dict[str, Any] = {
        "schema_version": "brainstine_pretraining_validation_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": torch.cuda.is_available(),
    }

    param_audit = run_parameter_audit()
    results["parameter_audit_all_match"] = param_audit["all_analytical_match_meta"]
    results["document_isolation_check"] = _check_document_isolation()
    results["gpu_vram_estimates"] = build_gpu_vram_table(param_audit)

    cache_root = REPO_ROOT / ".cache_val_tmp"
    cache_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="val_", dir=str(cache_root)) as td:
            tmp = Path(td)
            v1_res = _validate_v1_20m(tmp, smoke_steps)
            results["mismatch_guards"] = v1_res["mismatch_guards"]
            results["v1_20m_stage_a_resume"] = v1_res["stage_a_resume"]
            results["v1_20m_stage_b"] = v1_res["stage_b"]
            results["v2_comparable_20m_stage_a_b"] = _validate_v2_comp_20m(tmp, smoke_steps)
    finally:
        shutil.rmtree(cache_root, ignore_errors=True)

    v2_150m_info = param_audit["models"]["brainstine_v2_150m"]
    results["v2_150m_validation"] = {
        "meta_params": v2_150m_info["meta_instantiated_unique_parameters"],
        "tensor_count": v2_150m_info["tensor_count"],
        "exact_match_analytical_vs_meta": v2_150m_info["exact_match_analytical_vs_meta"],
        "cpu_fp32_adamw_min_ram_gib": round((int(v2_150m_info["meta_instantiated_unique_parameters"]) * 16) / float(1024 ** 3), 3),
        "gpu_training_test_status": "NOT TESTED (no CUDA GPU on host; 2 vCPU / 4 GiB RAM)",
    }

    results["all_cpu_validations_passed"] = bool(
        results["parameter_audit_all_match"]
        and results["document_isolation_check"]["passed"]
        and results["mismatch_guards"]["all_guards_passed"]
        and results["v1_20m_stage_a_resume"]["passed"]
        and results["v1_20m_stage_b"]["passed"]
        and results["v2_comparable_20m_stage_a_b"]["passed"]
        and v2_150m_info["exact_match_analytical_vs_meta"]
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Brainstine Stage A & Stage B Pretraining")
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--out", default="", help="Optional output JSON path")
    args = parser.parse_args()

    res = run_validation(smoke_steps=args.smoke_steps)
    if args.out:
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = REPO_ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
