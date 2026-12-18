"""Comprehensive tests for Part A (Phase 1-6 regressions) and Part B (Phase 7 evaluation & improvement)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import pytest
import torch

import brainstine
from brainstine import (
    AUTHORITATIVE_ARCHITECTURE_SPEC,
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    CheckpointCompatibilityError,
    ConversationExample,
    ConversationTurn,
    GenerationConfig,
    GenerationSettingSpec,
    ImprovementExperimentSpec,
    InstructionStageSpec,
    TrainingConfig,
    analyze_generated_response,
    build_dataset_coverage_report,
    compare_base_vs_instruction,
    create_optimizer,
    deduplicate_conversation_examples,
    default_generation_settings,
    evaluate_generation_quality,
    generate_instruction_reply,
    generate_text,
    load_checkpoint,
    load_conversation_dataset,
    load_instruction_model,
    prepare_sharded_dataset,
    recommend_improvements,
    render_phase7_report_markdown,
    run_improvement_experiments,
    run_instruction_training,
    run_training_loop,
    save_checkpoint,
    validate_checkpoint_compatibility,
    verify_checkpoint_integrity,
)
from brainstine.dataset import ShardedTokenDataset
from brainstine.train_cli import main as train_cli_main


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_conversations(prefix: str, count: int = 8) -> List[ConversationExample]:
    templates = [
        ("qa", "geography", "Why do coastal towns experience milder winters?", "Large bodies of water release stored summer heat slowly during winter, moderating coastal air temperatures."),
        ("explanation_teaching", "physics", "What is refraction of light?", "Refraction occurs when light changes speed across a boundary between transparent materials."),
        ("math", "mathematics", "Solve 3x - 5 = 16 step by step.", "Add 5 to get 3x = 21, then divide by 3 to find x = 7."),
        ("science", "biology", "What role do decomposers play in ecosystems?", "Decomposers recycle nutrients from dead organic matter back into fertile soil."),
        ("structured_output", "everyday_planning", "Return JSON with keys topic and steps for study.", '{"topic": "study", "steps": ["review", "quiz"]}'),
        ("document_understanding", "earth_science", "Summarize how aquifers recharge.", "Rainwater infiltrates permeable soil and rock slowly to refill underground aquifers."),
        ("ambiguous_clarification", "everyday_communication", "Draft a quick summary.", "Could you clarify which passage you would like summarized and your target length?"),
        ("refusal_safety", "general_knowledge", "Look up today's live stock price.", "I cannot access live market feeds because I operate offline without web search."),
    ]
    out: List[ConversationExample] = []
    for idx in range(count):
        cat, dom, q, a = templates[idx % len(templates)]
        out.append(
            ConversationExample(
                example_id=f"{prefix}-{idx}",
                task_category=cat,
                domain=dom,
                messages=[
                    ConversationTurn(role="system", content="You are Brainstine, an independent educational assistant."),
                    ConversationTurn(role="user", content=f"{q} [{prefix} case {idx}]"),
                    ConversationTurn(role="assistant", content=a),
                ],
                context="Aquifers store freshwater beneath porous sandstone and gravel layers." if cat == "document_understanding" else "",
                license="CC0-1.0",
                source="unit_test_cc0",
                attribution="Original unit test conversation.",
                expected_keywords=["aquifers", "rainwater"] if cat == "document_understanding" else [],
                expected_format="json" if cat == "structured_output" else None,
                expects_clarification=(cat == "ambiguous_clarification"),
                expects_refusal=(cat == "refusal_safety"),
            )
        )
    return out


def _build_base_and_sft_checkpoints(
    tmp_path: Path,
    base_steps: int = 3,
    sft_steps: int = 4,
) -> Tuple[Path, Path, BrainstineTokenizer, List[ConversationExample], List[ConversationExample]]:
    corpus_texts = [
        "Soil nutrients, rainwater infiltration, and deep roots keep forests resilient across seasons.",
        "Ocean currents transport thermal energy from equatorial waters toward cooler polar latitudes.",
        "Light waves bend during refraction because wave velocity changes inside transparent media.",
        "Linear algebra equations stay balanced when identical operations apply to both sides.",
        "Independent neural language models require verified datasets, stable gradients, and clean checkpoints.",
        "Decomposers recycle carbon and nitrogen compounds back into fertile topsoil for seedlings.",
    ] * 4
    tok = BrainstineTokenizer.train(corpus_texts, vocab_size=384, min_pair_freq=1)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    cfg = BrainstineConfig(**{**cfg.to_dict(), "context_length": 128})

    ds_dir = tmp_path / "pretrain_shards"
    prepare_sharded_dataset(
        corpus_texts,
        tok,
        ds_dir,
        tokens_per_shard=256,
        val_fraction=0.25,
        seed=42,
    )
    with ShardedTokenDataset(ds_dir, split="train", seq_len=32) as tr_ds, ShardedTokenDataset(
        ds_dir, split="val", seq_len=32
    ) as val_ds:
        tr_batches = list(tr_ds.iter_batches(batch_size=2))
        val_batches = list(val_ds.iter_batches(batch_size=2))

    base_model = BrainstineLM(cfg)
    base_opt = create_optimizer(base_model, learning_rate=5e-4, weight_decay=0.01)
    base_dir = tmp_path / "base_ckpts"
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=32,
        max_steps=base_steps,
        eval_interval=max(1, base_steps),
        checkpoint_interval=max(1, base_steps),
        log_interval=1,
        learning_rate=5e-4,
        min_learning_rate=1e-4,
        warmup_steps=1,
        device="cpu",
        mixed_precision="none",
        isolate_documents=True,
    )
    run_training_loop(
        model=base_model,
        optimizer=base_opt,
        batch_provider=lambda idx: tr_batches[idx % len(tr_batches)],
        config=tcfg,
        eval_batches=val_batches,
        isolate_documents=True,
    )
    from brainstine.checkpoint import build_tokenizer_metadata

    base_ckpt = save_checkpoint(
        base_dir,
        model=base_model,
        optimizer=base_opt,
        step=base_steps,
        training_config=tcfg.to_dict(),
        tokenizer_metadata=build_tokenizer_metadata(tok),
        extra_metadata={"total_non_pad_tokens_seen": base_steps * 64},
    )

    train_ex = _make_sample_conversations("train", count=10)
    val_ex = _make_sample_conversations("val", count=8)
    sft_dir = tmp_path / "sft_ckpts"
    sft_stage = InstructionStageSpec(
        stage_id="test_baseline_sft",
        description="Small baseline SFT run for Phase 7 evaluation tests.",
        max_steps=sft_steps,
        batch_size=2,
        max_seq_len=128,
        grad_accum_steps=1,
        learning_rate=2e-4,
        min_learning_rate=2e-5,
        warmup_steps=1,
        eval_interval=sft_steps,
        checkpoint_interval=sft_steps,
        pack_conversations=True,
    )
    sft_res = run_instruction_training(
        stage=sft_stage,
        tokenizer=tok,
        train_examples=train_ex,
        val_examples=val_ex,
        checkpoint_dir=sft_dir,
        base_checkpoint=base_ckpt,
        device="cpu",
        require_base_checkpoint=True,
    )
    return base_ckpt, Path(sft_res.latest_checkpoint), tok, train_ex, val_ex


def test_part_a_phase7_exports_and_architecture_checkpoint_validation(tmp_path: Path) -> None:
    assert brainstine.__version__ == "0.6.0"
    for sym in (
        "GenerationSettingSpec",
        "ImprovementExperimentSpec",
        "analyze_generated_response",
        "build_dataset_coverage_report",
        "compare_base_vs_instruction",
        "default_generation_settings",
        "evaluate_generation_quality",
        "recommend_improvements",
        "render_phase7_report_markdown",
        "run_improvement_experiments",
    ):
        assert sym in brainstine.__all__

    cfg = BrainstineConfig.tiny_debug(vocab_size=320)
    model = BrainstineLM(cfg)
    opt = create_optimizer(model, learning_rate=1e-4)
    ckpt_path = save_checkpoint(tmp_path, model=model, optimizer=opt, step=1, name="arch_test")

    loaded = load_checkpoint(ckpt_path)
    expected_ckpt_spec = {
        "family": AUTHORITATIVE_ARCHITECTURE_SPEC["family"],
        "normalization": AUTHORITATIVE_ARCHITECTURE_SPEC["normalization"],
        "pos_encoding": cfg.pos_encoding,
        "attention": AUTHORITATIVE_ARCHITECTURE_SPEC["attention"],
        "ffn_activation": AUTHORITATIVE_ARCHITECTURE_SPEC["ffn_activation"],
        "tie_weights": cfg.tie_weights,
    }
    assert loaded["architecture_spec"] == expected_ckpt_spec
    sidecar = json.loads(ckpt_path.with_suffix(".config.json").read_text(encoding="utf-8"))
    assert sidecar["architecture_spec"] == expected_ckpt_spec

    loaded_bad = dict(loaded)
    loaded_bad["architecture_spec"] = {**expected_ckpt_spec, "normalization": "rmsnorm"}
    with pytest.raises(CheckpointCompatibilityError, match="normalization"):
        validate_checkpoint_compatibility(loaded_bad, model=model)

    loaded_bad_act = dict(loaded)
    loaded_bad_act["architecture_spec"] = {**expected_ckpt_spec, "ffn_activation": "swiglu"}
    with pytest.raises(CheckpointCompatibilityError, match="FFN activation"):
        validate_checkpoint_compatibility(loaded_bad_act, model=model)


def test_part_a_top_p_nucleus_sampling_validation_and_determinism() -> None:
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=1.2)

    tok = BrainstineTokenizer.train(["Apples, pears, and plums ripen cleanly in autumn orchards."], vocab_size=300, min_pair_freq=1)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    model = BrainstineLM(cfg)

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    out1 = generate_text(model, tok, "Apples ripen", max_new_tokens=10, do_sample=True, temperature=0.8, top_p=0.9, generator=g1)
    out2 = generate_text(model, tok, "Apples ripen", max_new_tokens=10, do_sample=True, temperature=0.8, top_p=0.9, generator=g2)
    assert out1 == out2


def test_expanded_repository_datasets_and_coverage_report() -> None:
    pretrain_path = REPO_ROOT / "data" / "pretraining" / "brainstine_general_cc0.jsonl"
    train_path = REPO_ROOT / "data" / "instruction" / "brainstine_sft_train_cc0.jsonl"
    val_path = REPO_ROOT / "data" / "instruction" / "brainstine_sft_val_cc0.jsonl"

    assert pretrain_path.is_file()
    assert train_path.is_file()
    assert val_path.is_file()

    train_raw, train_stats = load_conversation_dataset(train_path, strict=True)
    val_raw, val_stats = load_conversation_dataset(val_path, strict=True)
    train_ex, _ = deduplicate_conversation_examples(train_raw)
    val_ex, _ = deduplicate_conversation_examples(val_raw)

    assert len(train_ex) >= 70
    assert len(val_ex) >= 25

    cov = build_dataset_coverage_report(
        train_examples=train_ex,
        val_examples=val_ex,
        pretraining_jsonl=pretrain_path,
        train_load_stats=train_stats,
        val_load_stats=val_stats,
    )
    assert cov["leakage_detected"] is False
    assert cov["duplicate_rate"] == 0.0
    assert cov["malformed_record_rate"] == 0.0
    assert cov["non_coding_majority"] is True
    assert cov["licenses"] == ["CC0-1.0"]
    assert cov["pretraining_corpus"]["documents"] >= 220
    assert cov["pretraining_corpus"]["duplicate_docs"] == 0
    assert len(cov["data_expansion_strategy"]) >= 3


def test_analyze_generated_response_telemetry_and_failure_flags() -> None:
    tok = BrainstineTokenizer.train(
        ["Lakes hold thermal energy slowly in cool winter months."],
        vocab_size=300,
        min_pair_freq=1,
    )
    ex = _make_sample_conversations("probe", count=5)[4]

    ws = analyze_generated_response(ex, raw_continuation="    ", reply="", tokenizer=tok, stopped_on_eos=False, stopped_on_turn_marker=False, generated_tokens=4)
    assert ws["is_empty"] is True
    assert ws["is_whitespace_only"] is True
    assert ws["adherent"] is False

    leaked = analyze_generated_response(ex, raw_continuation="<BOS> [USER] hi", reply="<BOS> [USER] hi", tokenizer=tok, stopped_on_eos=False, stopped_on_turn_marker=False, generated_tokens=5)
    assert leaked["special_token_leakage"] is True
    assert leaked["adherent"] is False

    looping = analyze_generated_response(ex, raw_continuation="heat heat heat heat heat", reply="heat heat heat heat heat", tokenizer=tok, stopped_on_eos=False, stopped_on_turn_marker=True, generated_tokens=5)
    assert looping["has_looping"] is True

    rep_single = analyze_generated_response(ex, raw_continuation="aaaaaa", reply="aaaaaa", tokenizer=tok, stopped_on_eos=False, stopped_on_turn_marker=True, generated_tokens=6)
    assert rep_single["has_looping"] is True
    assert rep_single["repeated_token_rate"] > 0.0
    assert rep_single["clean_stop"] is True

    valid_json = analyze_generated_response(ex, raw_continuation='{"topic": "study", "steps": ["read"]}', reply='{"topic": "study", "steps": ["read"]}', tokenizer=tok, stopped_on_eos=False, stopped_on_turn_marker=True, generated_tokens=12)
    assert valid_json["is_empty"] is False
    assert valid_json["special_token_leakage"] is False
    assert valid_json["adherent"] is True


def test_compare_base_vs_instruction_and_multi_setting_eval(tmp_path: Path) -> None:
    base_ckpt, sft_ckpt, tok, train_ex, val_ex = _build_base_and_sft_checkpoints(tmp_path)

    settings = default_generation_settings(max_new_tokens=16)
    comp = compare_base_vs_instruction(
        base_checkpoint=base_ckpt,
        sft_checkpoint=sft_ckpt,
        tokenizer=tok,
        eval_examples=val_ex,
        train_examples=train_ex,
        settings=settings,
        batch_size=2,
        max_seq_len=96,
        device="cpu",
    )
    assert comp["held_out_verified"] is True
    assert list(comp["instruction_results"]["generation"]["per_setting"].keys()) == [
        "greedy",
        "temperature_0_7",
        "top_k_40",
        "top_p_0_9",
    ]
    assert comp["instruction_results"]["generation"]["failure_diagnosis"]["primary_origin"] == "insufficient_pretraining"
    assert "val_loss_delta" in comp["deltas"]
    assert isinstance(comp["verdict"], str) and comp["verdict"]

    with pytest.raises(ValueError, match="leakage"):
        compare_base_vs_instruction(
            base_checkpoint=base_ckpt,
            sft_checkpoint=sft_ckpt,
            tokenizer=tok,
            eval_examples=val_ex,
            train_examples=val_ex,
            settings=settings[:1],
            device="cpu",
        )


def test_improvement_engine_best_checkpoint_preservation_and_resume(tmp_path: Path) -> None:
    base_ckpt, sft_ckpt, tok, train_ex, val_ex = _build_base_and_sft_checkpoints(tmp_path, base_steps=2, sft_steps=3)

    exp = ImprovementExperimentSpec(
        experiment_id="exp_more_steps",
        hypothesis="More SFT optimization steps reduce held-out assistant loss.",
        changed_variable="max_steps (3 -> 6)",
        stage_spec=InstructionStageSpec(
            stage_id="p7_unit_exp",
            description="Unit test Phase 7 improvement experiment.",
            max_steps=6,
            batch_size=2,
            max_seq_len=96,
            grad_accum_steps=1,
            learning_rate=4e-4,
            min_learning_rate=4e-5,
            warmup_steps=1,
            eval_interval=3,
            checkpoint_interval=3,
            pack_conversations=True,
        ),
    )

    p7_dir = tmp_path / "phase7_work"
    res = run_improvement_experiments(
        work_dir=p7_dir,
        base_checkpoint=base_ckpt,
        baseline_sft_checkpoint=sft_ckpt,
        tokenizer=tok,
        train_examples=train_ex,
        val_examples=val_ex,
        experiments=[exp],
        settings=default_generation_settings(max_new_tokens=12)[:2],
        device="cpu",
    )
    preserved = Path(res["best_checkpoint_preserved"])
    assert preserved.is_file()
    assert preserved.with_suffix(".config.json").is_file()
    assert res["best_checkpoint_integrity"]["valid"] is True

    best_model, best_meta = load_instruction_model(preserved, tokenizer=tok, device="cpu")
    cur_step = int(best_meta["step"])
    resumed = run_instruction_training(
        stage=InstructionStageSpec(
            stage_id="p7_unit_resume",
            description="Resume from preserved best Phase 7 checkpoint.",
            max_steps=cur_step + 2,
            batch_size=2,
            max_seq_len=96,
            grad_accum_steps=1,
            learning_rate=2e-4,
            min_learning_rate=2e-5,
            warmup_steps=1,
            eval_interval=2,
            checkpoint_interval=2,
            resume_from=str(preserved),
        ),
        tokenizer=tok,
        train_examples=train_ex,
        val_examples=val_ex,
        checkpoint_dir=p7_dir / "resume_verify",
        base_checkpoint=base_ckpt,
        device="cpu",
        require_base_checkpoint=True,
    )
    assert resumed.start_step == cur_step
    assert resumed.final_step == cur_step + 2
    assert resumed.checkpoint_integrity["valid"] is True

    recs = recommend_improvements(res["baseline_comparison"])
    assert len(recs) >= 2
    md = render_phase7_report_markdown(
        {
            "generated_at_utc": "2026-12-18T00:00:00+00:00",
            "hardware": {"device": "cpu", "cuda_available": False, "torch_version": torch.__version__},
            "dataset_coverage": {
                "sft_train_examples": len(train_ex),
                "sft_val_examples": len(val_ex),
                "leakage_detected": False,
                "licenses": ["CC0-1.0"],
                "non_coding_majority": True,
                "coding_fraction": 0.0,
                "duplicate_rate": 0.0,
                "malformed_record_rate": 0.0,
            },
            "improvement_run": res,
            "recommendations": recs,
        }
    )
    assert "Phase 7 Evaluation & Improvement Report" in md
    assert "Base Model vs Instruction Model" in md


def test_phase7_cli_commands_and_notebook_structure(tmp_path: Path) -> None:
    base_ckpt, sft_ckpt, tok, train_ex, val_ex = _build_base_and_sft_checkpoints(tmp_path, base_steps=2, sft_steps=3)

    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(e.to_dict()) for e in train_ex) + "\n", encoding="utf-8")
    val_jsonl.write_text("\n".join(json.dumps(e.to_dict()) for e in val_ex) + "\n", encoding="utf-8")

    cov_json = tmp_path / "cov.json"
    cmp_json = tmp_path / "cmp.json"
    imp_json = tmp_path / "imp.json"
    imp_md = tmp_path / "imp.md"

    assert train_cli_main([
        "p7-coverage",
        "--train-dataset", str(train_jsonl),
        "--val-dataset", str(val_jsonl),
        "--tokenizer", str(tmp_path / "tokenizer.json"),
        "--output-json", str(cov_json),
    ]) == 0
    assert json.loads(cov_json.read_text(encoding="utf-8"))["leakage_detected"] is False

    assert train_cli_main([
        "p7-compare",
        "--base-checkpoint", str(base_ckpt),
        "--sft-checkpoint", str(sft_ckpt),
        "--tokenizer", str(tmp_path / "tokenizer.json"),
        "--val-dataset", str(val_jsonl),
        "--train-dataset", str(train_jsonl),
        "--max-seq-len", "96",
        "--max-new-tokens", "12",
        "--device", "cpu",
        "--output-json", str(cmp_json),
    ]) == 0
    assert json.loads(cmp_json.read_text(encoding="utf-8"))["held_out_verified"] is True

    assert train_cli_main([
        "p7-improve",
        "--base-checkpoint", str(base_ckpt),
        "--sft-checkpoint", str(sft_ckpt),
        "--tokenizer", str(tmp_path / "tokenizer.json"),
        "--train-dataset", str(train_jsonl),
        "--val-dataset", str(val_jsonl),
        "--work-dir", str(tmp_path / "cli_p7_work"),
        "--max-new-tokens", "12",
        "--device", "cpu",
        "--output-json", str(imp_json),
        "--output-markdown", str(imp_md),
    ]) == 0
    assert imp_json.is_file() and imp_md.is_file()

    nb = json.loads((REPO_ROOT / "notebooks" / "brainstine_colab.ipynb").read_text(encoding="utf-8"))
    sources = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    for sec in range(1, 12):
        assert f"# Section {sec}:" in sources
    for step in range(1, 16):
        assert f"# Phase 6 — Step {step}:" in sources
    for step in range(1, 12):
        assert f"# Phase 7 — Step {step}:" in sources
    for forbidden in ("openai", "anthropic", "huggingface", "from_pretrained", "AutoModel"):
        assert forbidden not in sources


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available in this runtime")
def test_phase7_gpu_evaluation_smoke(tmp_path: Path) -> None:
    base_ckpt, sft_ckpt, tok, train_ex, val_ex = _build_base_and_sft_checkpoints(tmp_path, base_steps=2, sft_steps=2)
    comp = compare_base_vs_instruction(
        base_checkpoint=base_ckpt,
        sft_checkpoint=sft_ckpt,
        tokenizer=tok,
        eval_examples=val_ex[:4],
        train_examples=train_ex,
        settings=default_generation_settings(max_new_tokens=10)[:1],
        device="cuda",
    )
    assert comp["held_out_verified"] is True
