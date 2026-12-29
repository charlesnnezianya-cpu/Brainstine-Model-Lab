"""Command-line interface for Brainstine Phase 4 training, evaluation, and checkpoint verification.

Usage:
    python -m brainstine.train_cli --help
    brainstine-train --help
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from .checkpoint import verify_checkpoint_integrity
from .config import BrainstineConfig, TrainingConfig
from .engine import check_split_leakage, run_training_pipeline
from .evaluation import (
    build_dataset_coverage_report,
    compare_base_vs_instruction,
    default_generation_settings,
    recommend_improvements,
    render_phase7_report_markdown,
    run_improvement_experiments,
)
from .instruction import (
    ConversationTurn,
    deduplicate_conversation_examples,
    load_conversation_dataset,
    verify_instruction_dataset,
)
from .instruction_trainer import (
    default_sft_stage_a_smoke,
    default_sft_stage_b_pilot,
    default_sft_stage_c_scale,
    evaluate_instruction_model,
    generate_instruction_reply,
    load_instruction_model,
    run_staged_instruction_training,
)
from .pretraining import (
    default_stage_a_smoke,
    default_stage_b_pilot,
    default_stage_c_scale,
    run_staged_pretraining,
    verify_pretraining_dataset,
)
from .deployment import run_deployment_server
from .tokenizer import BrainstineTokenizer
from .training import get_device_info


def _load_model_config(args: argparse.Namespace) -> BrainstineConfig:
    if args.model_config:
        return BrainstineConfig.load(args.model_config)
    preset = args.preset
    vocab_size = args.vocab_size
    if preset == "tiny_debug":
        return BrainstineConfig.tiny_debug(vocab_size=vocab_size)
    if preset == "colab_starter":
        return BrainstineConfig.colab_starter(vocab_size=vocab_size)
    if preset == "colab_medium":
        return BrainstineConfig.colab_medium(vocab_size=vocab_size)
    raise ValueError(f"Unsupported model preset: {preset!r}.")


def _cmd_train(args: argparse.Namespace) -> int:
    model_cfg = _load_model_config(args)
    if args.training_config:
        train_cfg = TrainingConfig.load(args.training_config)
    else:
        train_cfg = TrainingConfig(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            warmup_steps=args.warmup_steps,
            lr_schedule=args.lr_schedule,
            grad_accum_steps=args.grad_accum_steps,
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            eval_interval=args.eval_interval,
            checkpoint_interval=args.checkpoint_interval,
            log_interval=args.log_interval,
            seed=args.seed,
            dataset_dir=args.dataset_dir,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            tokenizer_path=args.tokenizer,
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
            mixed_precision=args.mixed_precision,
            isolate_documents=args.isolate_documents,
        )

    result = run_training_pipeline(
        model_config=model_cfg,
        training_config=train_cfg,
        dataset_dir=args.dataset_dir or train_cfg.dataset_dir,
        checkpoint_dir=args.checkpoint_dir or train_cfg.checkpoint_dir,
        resume_from=args.resume_from,
        verify_checksums=not args.skip_checksums,
        check_leakage=not args.skip_leakage_check,
        stop_after_step=args.stop_after_step,
        on_log=lambda r: print(json.dumps(r), flush=True),
        on_eval=lambda r: print(json.dumps(r), flush=True),
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "stop_reason": result.stop_reason,
                "start_step": result.start_step,
                "final_step": result.final_step,
                "final_epoch": result.final_epoch,
                "total_non_pad_tokens_seen": result.total_non_pad_tokens_seen,
                "resolved_device": result.resolved_device,
                "resolved_precision": result.resolved_precision,
                "fallback_reason": result.fallback_reason,
                "mean_tokens_per_sec": result.mean_tokens_per_sec,
                "initial_val_metrics": result.initial_val_metrics,
                "final_val_metrics": result.final_val_metrics,
                "health_report": result.health_report,
                "checkpoint_history": result.checkpoint_history,
                "latest_checkpoint": result.latest_checkpoint,
                "summary_path": result.summary_path,
            },
            indent=2,
        )
    )
    return 0


def _cmd_pretrain_audit(args: argparse.Namespace) -> int:
    model_cfg = _load_model_config(args) if args.model_config or args.preset_check else None
    report = verify_pretraining_dataset(
        dataset_dir=args.dataset_dir,
        model_config=model_cfg,
        registry_path=args.registry,
        require_documented_permissions=not args.allow_undocumented_licenses,
        check_leakage=not args.skip_leakage_check,
        verify_checksums=not args.skip_checksums,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_pretrain_stages(args: argparse.Namespace) -> int:
    model_cfg = _load_model_config(args)
    seq_len = min(args.seq_len, model_cfg.context_length)
    stage_a = default_stage_a_smoke(seq_len=seq_len)
    stage_a.batch_size = args.batch_size
    stage_a.mixed_precision = args.mixed_precision
    stage_b = default_stage_b_pilot(
        seq_len=seq_len,
        max_steps=args.stage_b_steps,
        max_tokens=args.stage_b_max_tokens,
    )
    stage_b.batch_size = args.batch_size
    stage_b.grad_accum_steps = args.grad_accum_steps
    stage_b.mixed_precision = args.mixed_precision
    stage_c = default_stage_c_scale(
        seq_len=min(256, model_cfg.context_length),
        max_steps=args.stage_c_steps,
        max_tokens=args.stage_c_max_tokens,
        min_corpus_tokens_required=args.min_stage_c_tokens,
    )
    report = run_staged_pretraining(
        model_config=model_cfg,
        dataset_dir=args.dataset_dir,
        work_dir=args.work_dir,
        tokenizer_path=args.tokenizer,
        registry_path=args.registry,
        device=args.device,
        stage_a=stage_a,
        stage_b=stage_b,
        stage_c=stage_c,
        run_stage_c_if_ready=args.run_stage_c,
        verify_pilot_resume=not args.skip_resume_verify,
        require_documented_permissions=not args.allow_undocumented_licenses,
        on_log=lambda r: print(json.dumps(r), flush=True),
        on_eval=lambda r: print(json.dumps(r), flush=True),
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_check_device(args: argparse.Namespace) -> int:
    print(json.dumps(get_device_info(args.device), indent=2))
    return 0


def _cmd_check_leakage(args: argparse.Namespace) -> int:
    report = check_split_leakage(
        args.dataset_dir,
        ngram_size=args.ngram_size,
        fail_on_doc_overlap=not args.no_fail,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_verify_checkpoint(args: argparse.Namespace) -> int:
    report = verify_checkpoint_integrity(args.checkpoint)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_sft_audit(args: argparse.Namespace) -> int:
    train_raw, train_stats = load_conversation_dataset(args.train_dataset, strict=not args.non_strict)
    val_raw, val_stats = load_conversation_dataset(args.val_dataset, strict=not args.non_strict)
    train_ex, train_dedup = deduplicate_conversation_examples(train_raw)
    val_ex, val_dedup = deduplicate_conversation_examples(val_raw)
    tok = BrainstineTokenizer.load(args.tokenizer) if args.tokenizer else None
    report = verify_instruction_dataset(
        train_examples=train_ex,
        val_examples=val_ex,
        tokenizer=tok,
        max_seq_len=args.max_seq_len,
    )
    print(
        json.dumps(
            {
                "load_stats": {"train": train_stats, "val": val_stats},
                "dedup_stats": {"train": train_dedup, "val": val_dedup},
                "audit": report,
            },
            indent=2,
        )
    )
    return 0


def _cmd_sft_stages(args: argparse.Namespace) -> int:
    tok = BrainstineTokenizer.load(args.tokenizer)
    train_raw, _ = load_conversation_dataset(args.train_dataset, strict=True)
    val_raw, _ = load_conversation_dataset(args.val_dataset, strict=True)
    train_ex, _ = deduplicate_conversation_examples(train_raw)
    val_ex, _ = deduplicate_conversation_examples(val_raw)

    stage_a = default_sft_stage_a_smoke(max_seq_len=args.max_seq_len)
    stage_a.batch_size = args.batch_size
    stage_a.mixed_precision = args.mixed_precision
    stage_b = default_sft_stage_b_pilot(max_seq_len=args.max_seq_len, max_steps=args.stage_b_steps)
    stage_b.batch_size = args.batch_size
    stage_b.grad_accum_steps = args.grad_accum_steps
    stage_b.mixed_precision = args.mixed_precision
    stage_c = default_sft_stage_c_scale(
        max_seq_len=args.max_seq_len,
        max_steps=args.stage_c_steps,
        min_base_tokens_required=args.min_base_tokens,
    )

    report = run_staged_instruction_training(
        tokenizer=tok,
        train_examples=train_ex,
        val_examples=val_ex,
        work_dir=args.work_dir,
        base_checkpoint=args.base_checkpoint,
        device=args.device,
        stage_a=stage_a,
        stage_b=stage_b,
        stage_c=stage_c,
        run_stage_c_if_ready=args.run_stage_c,
        verify_pilot_resume=not args.skip_resume_verify,
        on_log=lambda r: print(json.dumps(r), flush=True),
        on_eval=lambda r: print(json.dumps(r), flush=True),
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_sft_eval(args: argparse.Namespace) -> int:
    tok = BrainstineTokenizer.load(args.tokenizer)
    model, meta = load_instruction_model(args.checkpoint, tokenizer=tok, device=args.device)
    val_ex, _ = load_conversation_dataset(args.val_dataset, strict=True)
    train_ex = None
    if args.train_dataset:
        train_ex, _ = load_conversation_dataset(args.train_dataset, strict=True)
    ev = evaluate_instruction_model(
        model=model,
        tokenizer=tok,
        eval_examples=val_ex,
        train_examples=train_ex,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
    )
    ev["checkpoint_step"] = meta.get("step")
    ev["training_stage"] = (meta.get("extra_metadata") or {}).get("training_stage")
    print(json.dumps(ev, indent=2))
    return 0


def _cmd_sft_generate(args: argparse.Namespace) -> int:
    tok = BrainstineTokenizer.load(args.tokenizer)
    model, _ = load_instruction_model(args.checkpoint, tokenizer=tok, device=args.device)
    turns = []
    if args.system:
        turns.append(ConversationTurn(role="system", content=args.system))
    turns.append(ConversationTurn(role="user", content=args.prompt))
    res = generate_instruction_reply(
        model=model,
        tokenizer=tok,
        messages=turns,
        context=args.context or "",
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        do_sample=args.temperature > 0.0,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_p7_coverage(args: argparse.Namespace) -> int:
    train_raw, train_stats = load_conversation_dataset(args.train_dataset, strict=True)
    val_raw, val_stats = load_conversation_dataset(args.val_dataset, strict=True)
    train_ex, _ = deduplicate_conversation_examples(train_raw)
    val_ex, _ = deduplicate_conversation_examples(val_raw)
    tok = BrainstineTokenizer.load(args.tokenizer) if args.tokenizer else None
    report = build_dataset_coverage_report(
        train_examples=train_ex,
        val_examples=val_ex,
        tokenizer=tok,
        pretraining_jsonl=args.pretraining_jsonl,
        train_load_stats=train_stats,
        val_load_stats=val_stats,
        max_seq_len=args.max_seq_len,
    )
    rendered = json.dumps(report, indent=2)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _cmd_p7_compare(args: argparse.Namespace) -> int:
    tok = BrainstineTokenizer.load(args.tokenizer)
    val_raw, _ = load_conversation_dataset(args.val_dataset, strict=True)
    val_ex, _ = deduplicate_conversation_examples(val_raw)
    train_ex = None
    if args.train_dataset:
        train_raw, _ = load_conversation_dataset(args.train_dataset, strict=True)
        train_ex, _ = deduplicate_conversation_examples(train_raw)
    report = compare_base_vs_instruction(
        base_checkpoint=args.base_checkpoint,
        sft_checkpoint=args.sft_checkpoint,
        tokenizer=tok,
        eval_examples=val_ex,
        train_examples=train_ex,
        settings=default_generation_settings(max_new_tokens=args.max_new_tokens),
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        device=args.device,
    )
    rendered = json.dumps(report, indent=2)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _cmd_p7_improve(args: argparse.Namespace) -> int:
    from datetime import datetime, timezone

    tok = BrainstineTokenizer.load(args.tokenizer)
    train_raw, train_stats = load_conversation_dataset(args.train_dataset, strict=True)
    val_raw, val_stats = load_conversation_dataset(args.val_dataset, strict=True)
    train_ex, _ = deduplicate_conversation_examples(train_raw)
    val_ex, _ = deduplicate_conversation_examples(val_raw)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    coverage = build_dataset_coverage_report(
        train_examples=train_ex,
        val_examples=val_ex,
        tokenizer=tok,
        pretraining_jsonl=args.pretraining_jsonl,
        train_load_stats=train_stats,
        val_load_stats=val_stats,
    )
    imp = run_improvement_experiments(
        work_dir=work_dir,
        base_checkpoint=args.base_checkpoint,
        baseline_sft_checkpoint=args.sft_checkpoint,
        tokenizer=tok,
        train_examples=train_ex,
        val_examples=val_ex,
        settings=default_generation_settings(max_new_tokens=args.max_new_tokens),
        device=args.device,
    )
    recs = recommend_improvements(imp["baseline_comparison"], coverage=coverage)
    report = {
        "phase": "phase_7_evaluation_and_improvement",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": get_device_info(args.device),
        "dataset_coverage": coverage,
        "improvement_run": imp,
        "recommendations": recs,
    }
    json_path = Path(args.output_json) if args.output_json else (work_dir / "phase7_evaluation_report.json")
    md_path = Path(args.output_markdown) if args.output_markdown else (work_dir / "phase7_evaluation_report.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2)
    json_path.write_text(rendered + "\n", encoding="utf-8")
    md_path.write_text(render_phase7_report_markdown(report), encoding="utf-8")
    print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brainstine-train",
        description="LIGHTNING (formerly Brainstine Model Lab) — training, pretraining, SFT, evaluation, and improvement CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run or resume a Brainstine training run.")
    p_train.add_argument("--model-config", default=None, help="Path to BrainstineConfig JSON.")
    p_train.add_argument("--training-config", default=None, help="Path to TrainingConfig JSON.")
    p_train.add_argument(
        "--preset",
        default="colab_starter",
        choices=("tiny_debug", "colab_starter", "colab_medium"),
    )
    p_train.add_argument("--vocab-size", type=int, default=4096)
    p_train.add_argument("--dataset-dir", default=None)
    p_train.add_argument("--train-manifest", default=None)
    p_train.add_argument("--val-manifest", default=None)
    p_train.add_argument("--tokenizer", default=None)
    p_train.add_argument("--checkpoint-dir", default="./checkpoints")
    p_train.add_argument("--resume-from", default=None, help="Checkpoint path or 'latest'.")
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--seq-len", type=int, default=256)
    p_train.add_argument("--grad-accum-steps", type=int, default=1)
    p_train.add_argument("--learning-rate", type=float, default=3e-4)
    p_train.add_argument("--min-learning-rate", type=float, default=3e-5)
    p_train.add_argument("--warmup-steps", type=int, default=0)
    p_train.add_argument("--lr-schedule", default="cosine", choices=("cosine", "constant"))
    p_train.add_argument("--weight-decay", type=float, default=0.1)
    p_train.add_argument("--max-grad-norm", type=float, default=1.0)
    p_train.add_argument("--max-steps", type=int, default=100)
    p_train.add_argument("--max-tokens", type=int, default=None, help="Optional token budget limit.")
    p_train.add_argument("--stop-after-step", type=int, default=None, help="Pause cleanly after this global step while keeping max_steps LR schedule.")
    p_train.add_argument("--eval-interval", type=int, default=25)
    p_train.add_argument("--checkpoint-interval", type=int, default=50)
    p_train.add_argument("--log-interval", type=int, default=10)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument(
        "--mixed-precision",
        default="none",
        choices=("none", "auto", "fp16", "bf16"),
    )
    p_train.add_argument("--isolate-documents", action="store_true")
    p_train.add_argument("--skip-checksums", action="store_true")
    p_train.add_argument("--skip-leakage-check", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_dev = sub.add_parser("check-device", help="Inspect available CPU/CUDA/MPS device info.")
    p_dev.add_argument("--device", default="auto")
    p_dev.set_defaults(func=_cmd_check_device)

    p_leak = sub.add_parser("check-leakage", help="Check train/val document and token n-gram overlap.")
    p_leak.add_argument("--dataset-dir", required=True)
    p_leak.add_argument("--ngram-size", type=int, default=16)
    p_leak.add_argument("--no-fail", action="store_true")
    p_leak.set_defaults(func=_cmd_check_leakage)

    p_vckpt = sub.add_parser("verify-checkpoint", help="Verify checkpoint integrity and finiteness.")
    p_vckpt.add_argument("--checkpoint", required=True)
    p_vckpt.set_defaults(func=_cmd_verify_checkpoint)

    p_paudit = sub.add_parser(
        "pretrain-audit",
        help="Validate dataset integrity, checksums, leakage, EOS boundaries, and license permissions.",
    )
    p_paudit.add_argument("--dataset-dir", required=True)
    p_paudit.add_argument("--registry", default=None)
    p_paudit.add_argument("--model-config", default=None)
    p_paudit.add_argument("--preset", default="colab_starter", choices=("tiny_debug", "colab_starter", "colab_medium"))
    p_paudit.add_argument("--vocab-size", type=int, default=4096)
    p_paudit.add_argument("--preset-check", action="store_true")
    p_paudit.add_argument("--allow-undocumented-licenses", action="store_true")
    p_paudit.add_argument("--skip-checksums", action="store_true")
    p_paudit.add_argument("--skip-leakage-check", action="store_true")
    p_paudit.set_defaults(func=_cmd_pretrain_audit)

    p_stages = sub.add_parser(
        "pretrain-stages",
        help="Run Phase 5 controlled staged pretraining (Stage A smoke, Stage B pilot, gated Stage C).",
    )
    p_stages.add_argument("--model-config", default=None)
    p_stages.add_argument("--preset", default="tiny_debug", choices=("tiny_debug", "colab_starter", "colab_medium"))
    p_stages.add_argument("--vocab-size", type=int, default=512)
    p_stages.add_argument("--dataset-dir", required=True)
    p_stages.add_argument("--tokenizer", default=None)
    p_stages.add_argument("--registry", default=None)
    p_stages.add_argument("--work-dir", default="./artifacts/phase5_pretraining")
    p_stages.add_argument("--batch-size", type=int, default=2)
    p_stages.add_argument("--seq-len", type=int, default=24)
    p_stages.add_argument("--grad-accum-steps", type=int, default=2)
    p_stages.add_argument("--stage-b-steps", type=int, default=16, help="Optimizer steps for Stage B pilot.")
    p_stages.add_argument("--stage-b-max-tokens", type=int, default=1600, help="Max processed non-pad tokens for Stage B pilot.")
    p_stages.add_argument(
        "--stage-c-steps",
        type=int,
        default=2442,
        help="Optimizer steps for Stage C (default 2442 aligns with 20M processed tokens at 8,192 tok/step).",
    )
    p_stages.add_argument(
        "--stage-c-max-tokens",
        type=int,
        default=20000000,
        help="Hard cap on processed non-pad tokens for Stage C (default 20,000,000).",
    )
    p_stages.add_argument(
        "--min-stage-c-tokens",
        type=int,
        default=100000,
        help="Minimum unique training corpus tokens in dataset shards required to unlock Stage C.",
    )
    p_stages.add_argument("--run-stage-c", action="store_true")
    p_stages.add_argument("--skip-resume-verify", action="store_true")
    p_stages.add_argument("--allow-undocumented-licenses", action="store_true")
    p_stages.add_argument("--device", default="auto")
    p_stages.add_argument("--mixed-precision", default="auto", choices=("none", "auto", "fp16", "bf16"))
    p_stages.set_defaults(func=_cmd_pretrain_stages)

    p_saudit = sub.add_parser("sft-audit", help="Audit Phase 6 conversation train/val JSONL datasets.")
    p_saudit.add_argument("--train-dataset", required=True)
    p_saudit.add_argument("--val-dataset", required=True)
    p_saudit.add_argument("--tokenizer", default=None)
    p_saudit.add_argument("--max-seq-len", type=int, default=256)
    p_saudit.add_argument("--non-strict", action="store_true")
    p_saudit.set_defaults(func=_cmd_sft_audit)

    p_sft = sub.add_parser("sft-stages", help="Run Phase 6 staged instruction SFT starting from a Phase 5 checkpoint.")
    p_sft.add_argument("--base-checkpoint", required=True)
    p_sft.add_argument("--tokenizer", required=True)
    p_sft.add_argument("--train-dataset", required=True)
    p_sft.add_argument("--val-dataset", required=True)
    p_sft.add_argument("--work-dir", default="./artifacts/phase6_instruction")
    p_sft.add_argument("--batch-size", type=int, default=2)
    p_sft.add_argument("--max-seq-len", type=int, default=160)
    p_sft.add_argument("--grad-accum-steps", type=int, default=2)
    p_sft.add_argument("--stage-b-steps", type=int, default=10)
    p_sft.add_argument("--stage-c-steps", type=int, default=1000)
    p_sft.add_argument("--min-base-tokens", type=int, default=100000)
    p_sft.add_argument("--run-stage-c", action="store_true")
    p_sft.add_argument("--skip-resume-verify", action="store_true")
    p_sft.add_argument("--device", default="auto")
    p_sft.add_argument("--mixed-precision", default="auto", choices=("none", "auto", "fp16", "bf16"))
    p_sft.set_defaults(func=_cmd_sft_stages)

    p_seval = sub.add_parser("sft-eval", help="Evaluate a Phase 6 SFT checkpoint on held-out probes.")
    p_seval.add_argument("--checkpoint", required=True)
    p_seval.add_argument("--tokenizer", required=True)
    p_seval.add_argument("--val-dataset", required=True)
    p_seval.add_argument("--train-dataset", default=None)
    p_seval.add_argument("--batch-size", type=int, default=2)
    p_seval.add_argument("--max-seq-len", type=int, default=160)
    p_seval.add_argument("--max-new-tokens", type=int, default=48)
    p_seval.add_argument("--device", default="auto")
    p_seval.set_defaults(func=_cmd_sft_eval)

    p_sgen = sub.add_parser("sft-generate", help="Run standalone assistant inference from a Phase 6 checkpoint.")
    p_sgen.add_argument("--checkpoint", required=True)
    p_sgen.add_argument("--tokenizer", required=True)
    p_sgen.add_argument("--prompt", required=True)
    p_sgen.add_argument("--system", default=None)
    p_sgen.add_argument("--context", default=None)
    p_sgen.add_argument("--max-new-tokens", type=int, default=64)
    p_sgen.add_argument("--temperature", type=float, default=0.0)
    p_sgen.add_argument("--device", default="auto")
    p_sgen.set_defaults(func=_cmd_sft_generate)

    p_p7cov = sub.add_parser("p7-coverage", help="Audit Phase 7 dataset and domain coverage.")
    p_p7cov.add_argument("--train-dataset", required=True)
    p_p7cov.add_argument("--val-dataset", required=True)
    p_p7cov.add_argument("--pretraining-jsonl", default=None)
    p_p7cov.add_argument("--tokenizer", default=None)
    p_p7cov.add_argument("--max-seq-len", type=int, default=256)
    p_p7cov.add_argument("--output-json", default=None)
    p_p7cov.set_defaults(func=_cmd_p7_coverage)

    p_p7cmp = sub.add_parser(
        "p7-compare",
        help="Compare a Phase 5 base checkpoint vs Phase 6 SFT checkpoint across decoding settings.",
    )
    p_p7cmp.add_argument("--base-checkpoint", required=True)
    p_p7cmp.add_argument("--sft-checkpoint", required=True)
    p_p7cmp.add_argument("--tokenizer", required=True)
    p_p7cmp.add_argument("--val-dataset", required=True)
    p_p7cmp.add_argument("--train-dataset", default=None)
    p_p7cmp.add_argument("--batch-size", type=int, default=2)
    p_p7cmp.add_argument("--max-seq-len", type=int, default=160)
    p_p7cmp.add_argument("--max-new-tokens", type=int, default=48)
    p_p7cmp.add_argument("--device", default="auto")
    p_p7cmp.add_argument("--output-json", default=None)
    p_p7cmp.set_defaults(func=_cmd_p7_compare)

    p_p7imp = sub.add_parser(
        "p7-improve",
        help="Run controlled Phase 7 improvement experiments, save reports, and preserve the best checkpoint.",
    )
    p_p7imp.add_argument("--base-checkpoint", required=True)
    p_p7imp.add_argument("--sft-checkpoint", required=True)
    p_p7imp.add_argument("--tokenizer", required=True)
    p_p7imp.add_argument("--train-dataset", required=True)
    p_p7imp.add_argument("--val-dataset", required=True)
    p_p7imp.add_argument("--pretraining-jsonl", default=None)
    p_p7imp.add_argument("--work-dir", default="./artifacts/phase7_evaluation")
    p_p7imp.add_argument("--max-new-tokens", type=int, default=48)
    p_p7imp.add_argument("--device", default="auto")
    p_p7imp.add_argument("--output-json", default=None)
    p_p7imp.add_argument("--output-markdown", default=None)
    p_p7imp.set_defaults(func=_cmd_p7_improve)

    p_serve = sub.add_parser("serve", help="Start the Brainstine REST deployment inference server.")
    p_serve.add_argument("--checkpoint", required=True)
    p_serve.add_argument("--tokenizer", default=None)
    p_serve.add_argument("--knowledge-db", default=None, help="Persistent SQLite knowledge database path.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=3000)
    p_serve.add_argument("--device", default="cpu")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    server = run_deployment_server(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        host=args.host,
        port=args.port,
        device=args.device,
        knowledge_db_path=args.knowledge_db,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping deployment server...")
        server.server_close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
