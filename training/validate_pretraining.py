#!/usr/bin/env python3
"""LIGHTNING (formerly Brainstine) Pretraining Validation Suite (Schema v3).

Validates:
1. Exact parameter counts & tensor counts across all 6 V1/V2 models
2. Tokenizer V3-15K and V2-30K compatibility, roundtrips, and mismatch guards
3. Document-boundary attention isolation (`isolate_documents=True`) & masking
4. Interrupted-vs-uninterrupted exact parity (weights, loss, optimizer, scheduler, RNG & dataset_state)
5. Stage A -> Stage B continued pretraining, Stage B interrupt -> resume, and
   cryptographic SHA-256 preservation of Stage A checkpoints
6. V2-150M meta-device tensor validation + deterministic GPU VRAM table
7. Code, dataset, tokenizer, model config, and shard manifest SHA-256 provenance
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.phase8_2_model import load_full_checkpoint, sha256_file  # noqa: E402
from brainstine.phase8_2_tokenizer import assert_model_tokenizer_compatible  # noqa: E402
from training.continued_pretraining import run_stage_b_continued_pretraining  # noqa: E402
from training.final_pretraining import (  # noqa: E402
    load_model_and_tokenizer_from_config,
    run_stage_a_pretraining,
)
from training.model_parameter_audit import run_parameter_audit  # noqa: E402


def _collect_artifact_hashes() -> Dict[str, Any]:
    def _hash_map(rels: List[str]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for r in rels:
            p = REPO_ROOT / r
            if p.is_file():
                out[r] = sha256_file(p)
        return out

    return {
        "code_sha256": _hash_map([
            "brainstine/phase8_2_model.py",
            "brainstine/phase8_2_trainer.py",
            "training/final_pretraining.py",
            "training/continued_pretraining.py",
            "training/validate_pretraining.py",
            "training/capability_eval.py",
            "scripts/bootstrap_local_runtime.py",
            "scripts/build_final_pretraining_notebook.py",
        ]),
        "config_sha256": _hash_map([
            "configs/lightning_v1_starter.json",
            "configs/lightning_v2_comparable_starter.json",
            "configs/lightning_v2_100m.json",
            "configs/brainstine_v1_20m.json",
            "configs/brainstine_v2_comparable_20m.json",
            "configs/brainstine_v2_150m.json",
            "configs/tokenizer_v3_4k.json",
            "configs/tokenizer_v2_16k.json",
            "configs/tokenizer_v3_15k.json",
            "configs/tokenizer_v2_30k.json",
        ]),
        "tokenizer_sha256": _hash_map([
            "data/phase8_3/tokenizers/tokenizer_v3_15k.json",
            "data/phase8_3/tokenizers/tokenizer_v2_30k.json",
        ]),
        "dataset_and_manifest_sha256": _hash_map([
            "data/phase8_2/dedup/train_docs.jsonl",
            "data/phase8_2/dedup/val_docs.jsonl",
            "data/phase8_2/dedup/test_docs.jsonl",
            "data/phase8_3/shards_v3_15k/train/manifest.json",
            "data/phase8_3/shards_v2_30k/train/manifest.json",
        ]),
    }


def _check_document_isolation() -> Dict[str, Any]:
    _, cfg, _, _ = load_model_and_tokenizer_from_config("configs/brainstine_v2_comparable_20m.json")
    cfg.n_layers = 2
    cfg.context_length = 32
    from brainstine.lm_v2 import BrainstineLMv2

    model = BrainstineLMv2(cfg)
    model.eval()
    eos = cfg.eos_token_id
    x1 = torch.tensor([[10, 11, 12, eos, 20, 21, 22, 23]], dtype=torch.long)
    x2 = torch.tensor([[99, 98, 97, eos, 20, 21, 22, 23]], dtype=torch.long)
    with torch.no_grad():
        l1 = model(x1, isolate_documents=True).logits[:, 4:, :]
        l2 = model(x2, isolate_documents=True).logits[:, 4:, :]
    max_diff = float((l1 - l2).abs().max().item())
    return {"passed": max_diff < 1e-5, "max_cross_doc_logit_diff": round(max_diff, 8)}


def _check_mismatch_guards(stage_a_ckpt: Path) -> Dict[str, Any]:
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

    assert_model_tokenizer_compatible(m1, tok_v3_15k)

    return {
        "tokenizer_sha_mismatch_rejected": bad_tok_rejected,
        "architecture_mismatch_rejected": bad_arch_rejected,
        "cross_vocab_v1_v2_rejected": cross_vocab_rejected,
        "all_guards_passed": bad_tok_rejected and bad_arch_rejected and cross_vocab_rejected,
    }


def check_interrupted_vs_uninterrupted_parity(
    *,
    model_config_path: str = "configs/brainstine_v1_20m.json",
    work_dir: Path,
    total_steps: int = 4,
    interrupt_step: int = 2,
    seq_len: int = 64,
    batch_size: int = 1,
    seed: int = 777,
    device: str = "cpu",
    mixed_precision: str = "none",
    weight_tol: float = 1e-6,
    val_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Verify parity between uninterrupted 0->N and interrupted 0->K->N runs."""
    import shutil

    unint_dir = work_dir / "unint"
    int_dir = work_dir / "int"
    try:
        unint = run_stage_a_pretraining(
            model_config_path=model_config_path,
            output_dir=unint_dir,
            run_mode="fresh",
            seq_len=seq_len, batch_size=batch_size, grad_accum_steps=1,
            max_steps=total_steps, warmup_steps=1,
            eval_interval=total_steps, eval_batches=2,
            checkpoint_interval=total_steps, keep_last_checkpoints=1,
            seed=seed, device=device, mixed_precision=mixed_precision,
            save_init_checkpoint=False, save_best_checkpoint=False, save_step_checkpoints=False,
        )
        part1 = run_stage_a_pretraining(
            model_config_path=model_config_path,
            output_dir=int_dir,
            run_mode="fresh",
            seq_len=seq_len, batch_size=batch_size, grad_accum_steps=1,
            max_steps=total_steps, warmup_steps=1,
            eval_interval=total_steps, eval_batches=2,
            checkpoint_interval=total_steps, keep_last_checkpoints=1,
            seed=seed, device=device, mixed_precision=mixed_precision,
            save_init_checkpoint=False, save_best_checkpoint=False, save_step_checkpoints=False,
            interrupt_at_step=interrupt_step,
        )
        part2 = run_stage_a_pretraining(
            model_config_path=model_config_path,
            output_dir=int_dir,
            run_mode="resume",
            resume_checkpoint=part1["latest_checkpoint"],
            seq_len=seq_len, batch_size=batch_size, grad_accum_steps=1,
            max_steps=total_steps, warmup_steps=1,
            eval_interval=total_steps, eval_batches=2,
            checkpoint_interval=total_steps, keep_last_checkpoints=1,
            seed=seed, device=device, mixed_precision=mixed_precision,
            save_init_checkpoint=False, save_best_checkpoint=False, save_step_checkpoints=False,
        )
        sd_u = torch.load(unint["latest_checkpoint"], map_location="cpu", weights_only=False)["model_state_dict"]
        sd_i = torch.load(part2["latest_checkpoint"], map_location="cpu", weights_only=False)["model_state_dict"]
        max_w_diff = max(float((sd_u[k].float() - sd_i[k].float()).abs().max().item()) for k in sd_u)
        val_diff = abs(float(unint["final_val"]["loss"]) - float(part2["final_val"]["loss"]))
        exact = bool(
            max_w_diff <= weight_tol
            and val_diff <= val_tol
            and part2["continuation_type"] == "exact_continuation"
            and part2["dataset_state_restored"] is True
        )
        return {
            "passed": exact,
            "model_config": model_config_path,
            "device": unint.get("device"),
            "precision": unint.get("precision"),
            "total_steps": total_steps,
            "interrupt_step": interrupt_step,
            "weight_tol": weight_tol,
            "val_tol": val_tol,
            "continuation_type": part2["continuation_type"],
            "dataset_state_restored": part2["dataset_state_restored"],
            "optimizer_restored": part2.get("optimizer_restored"),
            "scheduler_restored": part2.get("scheduler_restored"),
            "scaler_restored": part2.get("scaler_restored"),
            "rng_restored": part2.get("rng_restored"),
            "uninterrupted_final_val": unint["final_val"]["loss"],
            "resumed_final_val": part2["final_val"]["loss"],
            "val_loss_abs_diff": round(val_diff, 9),
            "max_weight_abs_diff": float(f"{max_w_diff:.3e}"),
            "peak_cuda_allocated_mib": part2.get("peak_cuda_allocated_mib"),
            "peak_cuda_reserved_mib": part2.get("peak_cuda_reserved_mib"),
            "tokens_per_sec": part2.get("tokens_per_sec"),
        }
    finally:
        shutil.rmtree(unint_dir, ignore_errors=True)
        shutil.rmtree(int_dir, ignore_errors=True)


def run_gpu_validation(
    *,
    model_config_path: str = "configs/brainstine_v2_comparable_20m.json",
    seq_len: int = 512,
    batch_size: int = 1,
    total_steps: int = 4,
    interrupt_step: int = 2,
    mixed_precision: str = "auto",
) -> Dict[str, Any]:
    """Execute real CUDA validation (measured VRAM, throughput, parity, Stage B resume).

    Returns honest NOT_TESTED_NO_CUDA when no CUDA GPU is available; never fabricates metrics.
    """
    import shutil

    if not torch.cuda.is_available():
        return {
            "schema_version": "brainstine_gpu_validation_v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cuda_available": False,
            "status": "NOT_TESTED_NO_CUDA",
            "passed": False,
            "reason": "No CUDA GPU available on this host. Run on Google Colab T4/L4/A100 GPU runtime.",
        }

    props = torch.cuda.get_device_properties(0)
    prec = mixed_precision
    if prec == "auto":
        prec = "bf16" if torch.cuda.is_bf16_supported() else "fp16"

    with tempfile.TemporaryDirectory(prefix="brainstine_gpu_val_") as td:
        tmp = Path(td)
        parity_fp32 = check_interrupted_vs_uninterrupted_parity(
            model_config_path=model_config_path,
            work_dir=tmp / "parity_fp32",
            total_steps=total_steps,
            interrupt_step=interrupt_step,
            seq_len=min(seq_len, 256),
            batch_size=batch_size,
            device="cuda",
            mixed_precision="none",
            weight_tol=1e-4,
            val_tol=1e-4,
        )
        sa_dir = tmp / "sa_mp"
        sb_dir = tmp / "sb_mp"
        torch.cuda.reset_peak_memory_stats()
        sa = run_stage_a_pretraining(
            model_config_path=model_config_path,
            output_dir=sa_dir,
            run_mode="fresh",
            seq_len=seq_len, batch_size=batch_size, grad_accum_steps=1,
            max_steps=total_steps, warmup_steps=1,
            eval_interval=total_steps, eval_batches=2,
            checkpoint_interval=total_steps, keep_last_checkpoints=1,
            device="cuda", mixed_precision=prec,
            save_init_checkpoint=False, save_best_checkpoint=False, save_step_checkpoints=False,
        )
        sb1 = run_stage_b_continued_pretraining(
            model_config_path=model_config_path,
            stage_a_checkpoint=sa["latest_checkpoint"],
            output_dir=sb_dir,
            run_mode="fresh",
            seq_len=seq_len, batch_size=batch_size, grad_accum_steps=1,
            additional_steps=total_steps, warmup_steps=1,
            eval_interval=max(1, total_steps // 2), eval_batches=1,
            checkpoint_interval=max(1, total_steps // 2), keep_last_checkpoints=1,
            device="cuda", mixed_precision=prec,
            save_best_checkpoint=False, save_step_checkpoints=False,
            interrupt_at_local_step=interrupt_step,
        )
        sb2 = run_stage_b_continued_pretraining(
            model_config_path=model_config_path,
            stage_a_checkpoint=sa["latest_checkpoint"],
            output_dir=sb_dir,
            run_mode="resume",
            resume_checkpoint=sb1["latest_checkpoint"],
            seq_len=seq_len, batch_size=batch_size, grad_accum_steps=1,
            additional_steps=total_steps, warmup_steps=1,
            eval_interval=max(1, total_steps // 2), eval_batches=1,
            checkpoint_interval=max(1, total_steps // 2), keep_last_checkpoints=1,
            device="cuda", mixed_precision=prec,
            save_best_checkpoint=False, save_step_checkpoints=False,
        )
        shutil.rmtree(sa_dir, ignore_errors=True)
        shutil.rmtree(sb_dir, ignore_errors=True)

    passed = bool(
        parity_fp32["passed"]
        and sb2["continuation_type"] == "exact_continuation"
        and sb2["dataset_state_restored"] is True
        and sb2["stage_a_preserved_intact"] is True
    )
    return {
        "schema_version": "brainstine_gpu_validation_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": True,
        "status": "PASSED" if passed else "FAILED",
        "passed": passed,
        "gpu_name": props.name,
        "cuda_capability": f"{props.major}.{props.minor}",
        "total_vram_gib": round(props.total_memory / float(1024 ** 3), 3),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "mixed_precision_tested": prec,
        "model_config": model_config_path,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "parity_fp32": parity_fp32,
        "stage_a_measured": {
            "peak_cuda_allocated_mib": sa.get("peak_cuda_allocated_mib"),
            "peak_cuda_reserved_mib": sa.get("peak_cuda_reserved_mib"),
            "tokens_per_sec": sa.get("tokens_per_sec"),
            "elapsed_seconds": sa.get("elapsed_seconds"),
            "init_val": sa.get("init_val"),
            "final_val": sa.get("final_val"),
            "latest_checkpoint_sha256": sa.get("latest_checkpoint_sha256"),
        },
        "stage_b_resume_measured": {
            "continuation_type": sb2.get("continuation_type"),
            "dataset_state_restored": sb2.get("dataset_state_restored"),
            "optimizer_restored": sb2.get("optimizer_restored"),
            "scheduler_restored": sb2.get("scheduler_restored"),
            "scaler_restored": sb2.get("scaler_restored"),
            "rng_restored": sb2.get("rng_restored"),
            "stage_a_sha256_before": sb2.get("stage_a_sha256_before"),
            "stage_a_sha256_after": sb2.get("stage_a_sha256_after"),
            "stage_a_preserved_intact": sb2.get("stage_a_preserved_intact"),
            "peak_cuda_allocated_mib": sb2.get("peak_cuda_allocated_mib"),
            "peak_cuda_reserved_mib": sb2.get("peak_cuda_reserved_mib"),
            "tokens_per_sec": sb2.get("tokens_per_sec"),
            "elapsed_seconds": sb2.get("elapsed_seconds"),
            "final_val": sb2.get("final_val"),
            "latest_checkpoint_sha256": sb2.get("latest_checkpoint_sha256"),
        },
    }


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

    param_audit = run_parameter_audit()
    results: Dict[str, Any] = {
        "schema_version": "brainstine_pretraining_validation_v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": torch.cuda.is_available(),
        "artifact_hashes": _collect_artifact_hashes(),
        "parameter_audit_all_match": param_audit["all_analytical_match_meta"],
        "document_isolation_check": _check_document_isolation(),
        "gpu_vram_estimates": build_gpu_vram_table(param_audit),
    }

    with tempfile.TemporaryDirectory(prefix="brainstine_val_") as td:
        tmp = Path(td)
        results["stage_a_parity_check"] = check_interrupted_vs_uninterrupted_parity(
            model_config_path="configs/brainstine_v1_20m.json",
            work_dir=tmp / "parity",
            total_steps=max(4, smoke_steps * 2),
            interrupt_step=max(2, smoke_steps),
        )
        sa_dir = tmp / "v1_sa"
        sb_dir = tmp / "v1_sb"
        sa = run_stage_a_pretraining(
            model_config_path="configs/brainstine_v1_20m.json",
            output_dir=sa_dir, run_mode="fresh",
            seq_len=64, batch_size=1, grad_accum_steps=1,
            max_steps=smoke_steps, warmup_steps=1, eval_interval=smoke_steps, eval_batches=1,
            checkpoint_interval=smoke_steps, keep_last_checkpoints=1,
            device="cpu", mixed_precision="none",
            save_init_checkpoint=False, save_best_checkpoint=False, save_step_checkpoints=False,
        )
        results["mismatch_guards"] = _check_mismatch_guards(Path(sa["latest_checkpoint"]))
        sb1 = run_stage_b_continued_pretraining(
            model_config_path="configs/brainstine_v1_20m.json",
            stage_a_checkpoint=sa["latest_checkpoint"],
            output_dir=sb_dir, run_mode="fresh",
            seq_len=64, batch_size=1, grad_accum_steps=1,
            additional_steps=4, warmup_steps=1, eval_interval=2, eval_batches=1,
            checkpoint_interval=2, keep_last_checkpoints=1,
            device="cpu", mixed_precision="none",
            save_best_checkpoint=False, save_step_checkpoints=False,
            interrupt_at_local_step=2,
        )
        sb2 = run_stage_b_continued_pretraining(
            model_config_path="configs/brainstine_v1_20m.json",
            stage_a_checkpoint=sa["latest_checkpoint"],
            output_dir=sb_dir, run_mode="resume",
            resume_checkpoint=sb1["latest_checkpoint"],
            seq_len=64, batch_size=1, grad_accum_steps=1,
            additional_steps=4, warmup_steps=1, eval_interval=2, eval_batches=1,
            checkpoint_interval=2, keep_last_checkpoints=1,
            device="cpu", mixed_precision="none",
            save_best_checkpoint=False, save_step_checkpoints=False,
        )
        results["v1_20m_stage_b_resume"] = {
            "passed": bool(
                sb2["continuation_type"] == "exact_continuation"
                and sb2["dataset_state_restored"] is True
                and sb2["stage_a_preserved_intact"] is True
                and sb2["end_step"] == smoke_steps + 4
            ),
            "continuation_type": sb2["continuation_type"],
            "stage_a_sha256_before": sb2["stage_a_sha256_before"],
            "stage_a_sha256_after": sb2["stage_a_sha256_after"],
            "stage_a_preserved_intact": sb2["stage_a_preserved_intact"],
            "end_step": sb2["end_step"],
        }
        shutil.rmtree(sa_dir, ignore_errors=True)
        shutil.rmtree(sb_dir, ignore_errors=True)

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
        and results["stage_a_parity_check"]["passed"]
        and results["v1_20m_stage_b_resume"]["passed"]
        and v2_150m_info["exact_match_analytical_vs_meta"]
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate LIGHTNING Stage A & Stage B Pretraining")
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--gpu-validate", action="store_true", help="Run real CUDA validation (never fakes metrics on CPU)")
    parser.add_argument("--model-config", default="configs/brainstine_v2_comparable_20m.json")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--out", default="", help="Optional output JSON path")
    args = parser.parse_args()

    if args.gpu_validate:
        res = run_gpu_validation(
            model_config_path=args.model_config,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
        )
    else:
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
