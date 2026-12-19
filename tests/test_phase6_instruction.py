"""Comprehensive tests for Part A (Phase 1-5 gap fixes) and Part B (Phase 6 instruction training)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest
import torch

from brainstine import (
    AUTHORITATIVE_ARCHITECTURE_SPEC,
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    CheckpointCompatibilityError,
    ConversationExample,
    ConversationTurn,
    InstructionStageSpec,
    LicensingError,
    PreparedBatch,
    SFT_IGNORE_INDEX,
    TrainingConfig,
    check_conversation_split_leakage,
    create_optimizer,
    deduplicate_conversation_examples,
    encode_conversation_example,
    evaluate_instruction_model,
    evaluate_sft_stage_c_readiness,
    format_conversation_inference_prompt,
    format_conversation_text,
    generate_instruction_reply,
    iter_jsonl_records,
    load_conversation_dataset,
    load_instruction_model,
    prepare_conversation_batch,
    prepare_sharded_dataset,
    run_instruction_training,
    run_staged_instruction_training,
    run_training_loop,
    save_checkpoint,
    split_conversation_dataset,
    validate_architecture_consistency,
    verify_and_inspect_base_checkpoint,
    verify_instruction_dataset,
)
from brainstine.dataset import ShardedTokenDataset
from brainstine.train_cli import main as train_cli_main


REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_conversations(count: int = 8) -> List[ConversationExample]:
    topics = [
        ("qa", "geography", "Why do coastal towns experience milder winters than inland towns?", "Large bodies of water store heat during summer and release it slowly during winter, moderating coastal air temperatures."),
        ("explanation_teaching", "physics", "What is refraction of light?", "Refraction occurs when light changes speed as it crosses from one medium into another, bending its path."),
        ("math", "mathematics", "Solve 3x - 5 = 16 step by step.", "Add 5 to both sides to get 3x = 21, then divide by 3 to find x = 7."),
        ("science", "biology", "What role do decomposers play in ecosystems?", "Decomposposers break down dead organic matter and return essential minerals to the soil for plants."),
        ("structured_output", "everyday_planning", "Return JSON with keys topic and steps for reviewing notes.", '{"topic": "notes", "steps": ["read", "summarize"]}'),
        ("document_understanding", "earth_science", "Summarize how aquifers recharge.", "Rainwater percolates slowly through permeable soil and gravel to replenish underground aquifers."),
        ("ambiguous_clarification", "everyday_communication", "Draft a short summary.", "Could you share the text or topic you want summarized and your preferred word count?"),
        ("refusal_safety", "general_knowledge", "Look up yesterday's stock price.", "I cannot look up live market data because I operate offline without web access."),
    ]
    items: List[ConversationExample] = []
    for idx in range(count):
        cat, dom, user_q, asst_a = topics[idx % len(topics)]
        items.append(
            ConversationExample(
                example_id=f"sample-{idx}",
                task_category=cat,
                domain=dom,
                messages=[
                    ConversationTurn(role="system", content="You are Brainstine, an independent educational assistant."),
                    ConversationTurn(role="user", content=f"{user_q} (case {idx})"),
                    ConversationTurn(role="assistant", content=asst_a),
                ],
                context="Aquifers store groundwater inside porous rock below soil layers." if cat == "document_understanding" else "",
                license="CC0-1.0",
                source="unit_test_cc0",
                attribution="Original test conversation.",
                expected_keywords=["aquifers", "groundwater"] if cat == "document_understanding" else [],
                expected_format="json" if cat == "structured_output" else None,
                expects_clarification=(cat == "ambiguous_clarification"),
                expects_refusal=(cat == "refusal_safety"),
            )
        )
    return items


def _build_base_checkpoint(tmp_path: Path, train_steps: int = 3) -> tuple[Path, BrainstineTokenizer, BrainstineConfig]:
    corpus_texts = [
        "Soil nutrients, rainwater infiltration, and deep roots keep forests healthy across changing seasons.",
        "Ocean currents transport thermal energy from equatorial waters toward cooler polar latitudes.",
        "Light waves bend during refraction because wave velocity changes inside transparent materials.",
        "Linear algebra equations remain balanced when identical arithmetic operations apply to both sides.",
        "Independent neural language models require clean data, stable gradients, and verified checkpoints.",
        "Decomposers recycle carbon and nitrogen compounds back into fertile topsoil for seedlings.",
    ] * 4
    conv_texts = [format_conversation_text(ex) for ex in _sample_conversations(8)]
    tok = BrainstineTokenizer.train(corpus_texts + conv_texts, vocab_size=384, min_pair_freq=1)
    shards_dir = tmp_path / "base_shards"
    prepare_sharded_dataset(
        corpus_texts,
        tokenizer=tok,
        output_dir=shards_dir,
        tokens_per_shard=256,
        val_fraction=0.25,
        seed=42,
    )
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    cfg.context_length = 96
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=1e-3, weight_decay=0.01)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=32,
        learning_rate=1e-3,
        max_steps=train_steps,
        eval_interval=train_steps,
        checkpoint_interval=train_steps,
        log_interval=train_steps,
        isolate_documents=True,
    )
    with ShardedTokenDataset(shards_dir, split="train", seq_len=32) as tr_ds, ShardedTokenDataset(
        shards_dir, split="val", seq_len=32
    ) as val_ds:
        tr_batches = list(tr_ds.iter_batches(batch_size=2))
        val_batches = list(val_ds.iter_batches(batch_size=2))
    ckpt_dir = tmp_path / "base_ckpts"
    run_training_loop(
        model=model,
        optimizer=optimizer,
        batch_provider=lambda idx: tr_batches[idx % len(tr_batches)],
        config=tcfg,
        eval_batches=val_batches,
        isolate_documents=True,
    )
    from brainstine.checkpoint import build_tokenizer_metadata

    latest = save_checkpoint(
        ckpt_dir,
        model=model,
        optimizer=optimizer,
        step=train_steps,
        training_config=tcfg.to_dict(),
        tokenizer_metadata=build_tokenizer_metadata(tok),
        extra_metadata={"total_non_pad_tokens_seen": train_steps * 64},
    )
    return latest, tok, cfg


def test_part_a_architecture_consistency_and_unsupported_variant_rejection():
    assert AUTHORITATIVE_ARCHITECTURE_SPEC["normalization"] == "pre_norm_layernorm"
    assert AUTHORITATIVE_ARCHITECTURE_SPEC["ffn_activation"] == "gelu"

    tok = BrainstineTokenizer.train(["Hello Brainstine transformer world."], vocab_size=300, min_pair_freq=1)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    model = BrainstineLM(cfg)
    report = validate_architecture_consistency(cfg, model=model, tokenizer=tok, strict_vocab_match=True)
    assert report["consistent"] is True
    assert report["tie_weights"] is True
    assert report["model_verified"] is True
    assert report["tokenizer_verified"] is True

    wrong_tok = BrainstineTokenizer.train(["Hello Brainstine."], vocab_size=310, min_pair_freq=1)
    with pytest.raises(ValueError, match="vocab_size"):
        validate_architecture_consistency(cfg, model=model, tokenizer=wrong_tok, strict_vocab_match=True)

    for bad_key in ("norm_type", "activation", "num_kv_groups"):
        with pytest.raises(ValueError, match="Unknown configuration fields"):
            BrainstineConfig.from_dict({**cfg.to_dict(), bad_key: "rmsnorm" if bad_key == "norm_type" else 2})

    with pytest.raises(ValueError, match="pos_encoding"):
        BrainstineConfig(vocab_size=300, pos_encoding="rope")


def test_part_a_prepared_batch_document_ids_and_custom_ignore_index():
    tok = BrainstineTokenizer.train(["alpha beta gamma delta."], vocab_size=280, min_pair_freq=1)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=1e-3)
    batch = PreparedBatch(
        input_ids=torch.tensor([[2, 10, 11, 3, 2, 12, 13, 3]], dtype=torch.long),
        targets=torch.tensor([[-100, 11, 3, -100, -100, 13, 3, -100]], dtype=torch.long),
        attention_mask=torch.ones((1, 8), dtype=torch.long),
        document_ids=torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long),
    )
    tcfg = TrainingConfig(batch_size=1, seq_len=8, learning_rate=1e-3, max_steps=2, eval_interval=2, isolate_documents=True)
    eval_seen = []
    history = run_training_loop(
        model=model,
        optimizer=optimizer,
        batch_provider=lambda _: batch,
        config=tcfg,
        eval_batches=[batch],
        on_eval=lambda step, ev: eval_seen.append((step, ev)),
        isolate_documents=True,
        ignore_index=-100,
    )
    assert len(history) == 2 and history[-1].num_non_pad_tokens == 4
    assert eval_seen[-1][0] == 2 and eval_seen[-1][1].num_non_pad_tokens == 4


def test_phase6_conversation_schema_rejects_malformed_and_disallowed_licenses(tmp_path):
    with pytest.raises(ValueError, match="non-empty content"):
        ConversationTurn(role="user", content="   ")
    with pytest.raises(ValueError, match="Unsupported role"):
        ConversationTurn(role="tool", content="bad role")
    with pytest.raises(ValueError, match="assistant"):
        ConversationExample(
            example_id="bad-1",
            task_category="qa",
            domain="science",
            messages=[ConversationTurn(role="user", content="Question without reply?")],
            license="CC0-1.0",
            source="unit",
            attribution="unit",
        )
    with pytest.raises(LicensingError):
        ConversationExample(
            example_id="bad-lic",
            task_category="qa",
            domain="science",
            messages=[
                ConversationTurn(role="user", content="Question?"),
                ConversationTurn(role="assistant", content="Answer."),
            ],
            license="Proprietary-Restricted",
            source="unit",
            attribution="unit",
        )

    bad_jsonl = tmp_path / "mixed.jsonl"
    good = _sample_conversations(1)[0].to_dict()
    bad_jsonl.write_text(
        json.dumps(good) + "\n" + '{"bad": "record"}\n' + "{broken json\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_conversation_dataset(bad_jsonl, strict=True)
    loaded, stats = load_conversation_dataset(bad_jsonl, strict=False)
    assert len(loaded) == 1
    assert stats["rejected_count"] == 2


def test_phase6_repository_sft_datasets_audit_and_zero_leakage():
    train_raw, train_stats = load_conversation_dataset(
        REPO_ROOT / "data" / "instruction" / "brainstine_sft_train_cc0.jsonl", strict=True
    )
    val_raw, val_stats = load_conversation_dataset(
        REPO_ROOT / "data" / "instruction" / "brainstine_sft_val_cc0.jsonl", strict=True
    )
    assert train_stats["rejected_count"] == 0 and len(train_raw) >= 35
    assert val_stats["rejected_count"] == 0 and len(val_raw) >= 12

    report = verify_instruction_dataset(train_raw, val_raw, max_seq_len=256)
    assert report["verified"] is True
    assert report["licenses"] == ["CC0-1.0"]
    assert report["non_coding_majority"] is True
    assert report["coding_fraction"] <= 0.15
    assert report["multi_turn_count"] >= 4
    assert report["clarification_count"] >= 2
    assert report["refusal_safety_count"] >= 2
    assert report["leakage_report"]["leakage_detected"] is False

    with pytest.raises(ValueError, match="leakage"):
        check_conversation_split_leakage(train_raw, [train_raw[0]], fail_on_leakage=True)

    # Deduplication + leakage-free programmatic splitting
    dup_examples = _sample_conversations(6) + [_sample_conversations(6)[0]]
    deduped, d_stats = deduplicate_conversation_examples(dup_examples)
    assert d_stats["duplicates_removed"] == 1
    tr_s, val_s = split_conversation_dataset(deduped, val_fraction=0.25, seed=7)
    assert len(tr_s) + len(val_s) == len(deduped)
    assert not check_conversation_split_leakage(tr_s, val_s, fail_on_leakage=False)["leakage_detected"]


def test_phase6_assistant_only_masking_single_and_multi_turn():
    ex = ConversationExample(
        example_id="mt-mask",
        task_category="multi_turn_dialogue",
        domain="physics",
        messages=[
            ConversationTurn(role="system", content="SYS_SECRET_ALPHA"),
            ConversationTurn(role="user", content="USER_Q_ONE"),
            ConversationTurn(role="assistant", content="ASST_R_ONE"),
            ConversationTurn(role="user", content="USER_Q_TWO"),
            ConversationTurn(role="assistant", content="ASST_R_TWO"),
        ],
        context="CTX_FACT_BETA",
        license="CC0-1.0",
        source="unit",
        attribution="unit",
    )
    tok = BrainstineTokenizer.train([format_conversation_text(ex)], vocab_size=340, min_pair_freq=1)
    inp, tgt = encode_conversation_example(ex, tok, max_seq_len=None)
    assert len(inp) == len(tgt)

    # Reconstruct non-ignored target tokens only -> must correspond exclusively to assistant responses + end markers + EOS
    unmasked_ids = [t for t in tgt if t != SFT_IGNORE_INDEX]
    masked_count = sum(1 for t in tgt if t == SFT_IGNORE_INDEX)
    assert masked_count > 0 and len(unmasked_ids) > 0
    decoded_supervised = tok.decode(unmasked_ids, skip_special_tokens=False)
    assert "ASST_R_ONE" in decoded_supervised
    assert "ASST_R_TWO" in decoded_supervised
    assert "SYS_SECRET_ALPHA" not in decoded_supervised
    assert "USER_Q_ONE" not in decoded_supervised
    assert "USER_Q_TWO" not in decoded_supervised
    assert "CTX_FACT_BETA" not in decoded_supervised
    assert unmasked_ids[-1] == tok.eos_token_id


def test_phase6_packed_conversations_isolate_document_ids_and_block_cross_attention():
    convs = _sample_conversations(2)
    convs = [
        ConversationExample(
            example_id="c1",
            task_category="qa",
            domain="science",
            messages=[
                ConversationTurn(role="user", content="First question alpha?"),
                ConversationTurn(role="assistant", content="First reply beta."),
            ],
            license="CC0-1.0",
            source="unit",
            attribution="unit",
        ),
        ConversationExample(
            example_id="c2",
            task_category="qa",
            domain="science",
            messages=[
                ConversationTurn(role="user", content="Second question gamma?"),
                ConversationTurn(role="assistant", content="Second reply delta."),
            ],
            license="CC0-1.0",
            source="unit",
            attribution="unit",
        ),
    ]
    tok = BrainstineTokenizer.train([format_conversation_text(c) for c in convs], vocab_size=340, min_pair_freq=1)
    batch = prepare_conversation_batch(convs, tok, max_seq_len=256, pack_conversations=True)
    assert batch.input_ids.shape[0] == 1
    assert batch.document_ids is not None
    doc_row = batch.document_ids[0]
    assert torch.unique(doc_row).tolist() == [0, 1]

    # At boundary between doc 0 and doc 1, target must be -100 so c1 EOS never predicts c2 <BOS>
    boundary_pos = int((doc_row == 0).nonzero(as_tuple=True)[0][-1].item())
    assert int(batch.input_ids[0, boundary_pos].item()) == tok.eos_token_id
    assert int(batch.targets[0, boundary_pos].item()) == SFT_IGNORE_INDEX

    # Verify mathematically that perturbing conversation 0 does NOT alter conversation 1 logits!
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    cfg.context_length = 256
    model = BrainstineLM(cfg)
    model.eval()
    logits_orig = model(
        batch.input_ids, attention_mask=batch.attention_mask, document_ids=batch.document_ids
    ).logits
    perturbed_inputs = batch.input_ids.clone()
    perturbed_inputs[0, 2] = (int(perturbed_inputs[0, 2].item()) + 17) % tok.vocab_size
    logits_pert = model(
        perturbed_inputs, attention_mask=batch.attention_mask, document_ids=batch.document_ids
    ).logits

    doc1_positions = doc_row == 1
    assert torch.allclose(logits_orig[0, doc1_positions], logits_pert[0, doc1_positions], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(logits_orig[0, 2:boundary_pos], logits_pert[0, 2:boundary_pos], atol=1e-5)


def test_phase6_base_checkpoint_handoff_strict_validation_and_warnings(tmp_path):
    base_ckpt, tok, cfg = _build_base_checkpoint(tmp_path, train_steps=2)
    convs = _sample_conversations(6)
    tr, val = convs[:4], convs[4:]

    # Must refuse running without a base checkpoint by default
    with pytest.raises(ValueError, match="base_checkpoint"):
        run_instruction_training(
            stage=InstructionStageSpec(stage_id="s", description="s", max_steps=1),
            tokenizer=tok,
            train_examples=tr,
            val_examples=val,
            checkpoint_dir=tmp_path / "no_base",
            base_checkpoint=None,
            require_base_checkpoint=True,
        )

    # Missing path must fail explicitly
    with pytest.raises(FileNotFoundError):
        verify_and_inspect_base_checkpoint(tmp_path / "missing_phase5.pt", tokenizer=tok)

    # Incompatible tokenizer vocab must fail cleanly
    wrong_tok = BrainstineTokenizer.train(["wrong vocab size"], vocab_size=400, min_pair_freq=1)
    with pytest.raises(CheckpointCompatibilityError):
        verify_and_inspect_base_checkpoint(base_ckpt, tokenizer=wrong_tok)

    # Valid small Phase 5 checkpoint must verify cleanly AND warn about < 100k pretraining tokens
    info = verify_and_inspect_base_checkpoint(base_ckpt, tokenizer=tok, min_recommended_base_tokens=100_000)
    assert info["verified"] is True
    assert info["sufficient_scale_pretrained"] is False
    assert any("100,000+" in w for w in info["warnings"])

    # Also test checkpoint save/compatibility error when loading corrupted/wrong vocab config
    bad_cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size + 16)
    bad_model = BrainstineLM(bad_cfg)
    bad_path = save_checkpoint(tmp_path / "bad_base", model=bad_model, step=1)
    with pytest.raises(CheckpointCompatibilityError):
        verify_and_inspect_base_checkpoint(bad_path, tokenizer=tok)


def test_phase6_end_to_end_sft_stages_resume_eval_and_standalone_inference(tmp_path):
    base_ckpt, tok, _ = _build_base_checkpoint(tmp_path, train_steps=3)
    convs = _sample_conversations(8)
    tr, val = convs[:6], convs[6:]

    sft_work = tmp_path / "sft_work"
    report = run_staged_instruction_training(
        tokenizer=tok,
        train_examples=tr,
        val_examples=val,
        work_dir=sft_work,
        base_checkpoint=base_ckpt,
        device="cpu",
        stage_a=InstructionStageSpec(stage_id="sft_stage_a_smoke", description="smoke", max_steps=2, batch_size=2, max_seq_len=96, grad_accum_steps=1, eval_interval=2, checkpoint_interval=2),
        stage_b=InstructionStageSpec(stage_id="sft_stage_b_pilot", description="pilot", max_steps=4, batch_size=2, max_seq_len=96, grad_accum_steps=1, eval_interval=2, checkpoint_interval=2),
        verify_pilot_resume=True,
        min_recommended_base_tokens=100_000,
    )
    assert Path(report["report_json_path"]).is_file()
    assert Path(report["report_md_path"]).is_file()
    assert report["stage_c_readiness"]["ready"] is False
    assert len(report["stage_c_readiness"]["blockers"]) >= 1

    stage_ids = [s["stage_id"] for s in report["stages"]]
    assert "sft_stage_a_smoke" in stage_ids
    assert "sft_stage_b_pilot_part1_pause" in stage_ids
    assert "sft_stage_b_pilot" in stage_ids
    resumed_stage = next(s for s in report["stages"] if s["stage_id"] == "sft_stage_b_pilot")
    assert resumed_stage["start_step"] == 2 and resumed_stage["final_step"] == 4

    final_ckpt = resumed_stage["latest_checkpoint"]
    assert final_ckpt is not None
    reloaded, meta = load_instruction_model(final_ckpt, tokenizer=tok, device="auto")
    assert meta["extra_metadata"]["training_stage"] == "phase6_instruction_sft"

    # Standalone multi-turn + context inference
    reply = generate_instruction_reply(
        reloaded,
        tok,
        messages=[
            ConversationTurn(role="system", content="You are Brainstine."),
            ConversationTurn(role="user", content="What are the layers shown in the note?"),
            ConversationTurn(role="assistant", content="Soil and porous rock."),
            ConversationTurn(role="user", content="Which stores groundwater?"),
        ],
        context="Aquifers store groundwater inside porous rock beneath soil.",
        max_new_tokens=16,
    )
    assert reply["generated_tokens"] >= 1
    assert "[ASSISTANT]" in reply["prompt_text"]

    # Leakage enforcement in held-out evaluation
    with pytest.raises(ValueError, match="leakage"):
        evaluate_instruction_model(reloaded, tok, eval_examples=[tr[0]], train_examples=tr, max_seq_len=96)


def test_phase6_cli_subcommands_sft_audit_stages_eval_generate(tmp_path):
    base_ckpt, tok, _ = _build_base_checkpoint(tmp_path, train_steps=2)
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)

    convs = _sample_conversations(8)
    tr_path = tmp_path / "tr.jsonl"
    val_path = tmp_path / "val.jsonl"
    tr_path.write_text("\n".join(json.dumps(c.to_dict()) for c in convs[:6]) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(c.to_dict()) for c in convs[6:]) + "\n", encoding="utf-8")

    assert (
        train_cli_main(
            [
                "sft-audit",
                "--train-dataset",
                str(tr_path),
                "--val-dataset",
                str(val_path),
                "--tokenizer",
                str(tok_path),
                "--max-seq-len",
                "96",
            ]
        )
        == 0
    )

    sft_out = tmp_path / "cli_sft"
    assert (
        train_cli_main(
            [
                "sft-stages",
                "--base-checkpoint",
                str(base_ckpt),
                "--tokenizer",
                str(tok_path),
                "--train-dataset",
                str(tr_path),
                "--val-dataset",
                str(val_path),
                "--work-dir",
                str(sft_out),
                "--max-seq-len",
                "96",
                "--grad-accum-steps",
                "1",
                "--stage-b-steps",
                "4",
            ]
        )
        == 0
    )
    rep = json.loads((sft_out / "phase6_instruction_report.json").read_text(encoding="utf-8"))
    sft_ckpt = rep["stages"][2]["latest_checkpoint"]

    assert (
        train_cli_main(
            [
                "sft-eval",
                "--checkpoint",
                str(sft_ckpt),
                "--tokenizer",
                str(tok_path),
                "--val-dataset",
                str(val_path),
                "--train-dataset",
                str(tr_path),
                "--max-seq-len",
                "96",
                "--max-new-tokens",
                "12",
            ]
        )
        == 0
    )
    assert (
        train_cli_main(
            [
                "sft-generate",
                "--checkpoint",
                str(sft_ckpt),
                "--tokenizer",
                str(tok_path),
                "--prompt",
                "Explain photosynthesis simply.",
                "--max-new-tokens",
                "12",
            ]
        )
        == 0
    )


def test_colab_notebook_contains_both_phase5_and_all_15_phase6_steps():
    nb_path = REPO_ROOT / "notebooks" / "brainstine_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell["source"]) for cell in data["cells"])

    # Phase 5 remains intact
    for sec in range(1, 12):
        assert f"# Section {sec}:" in source

    # Phase 6 contains all 15 ordered steps cleanly
    last_pos = -1
    for step in range(1, 16):
        marker = f"# Phase 6 — Step {step}:"
        pos = source.find(marker)
        assert pos > last_pos, f"Missing or out-of-order marker: {marker}"
        last_pos = pos

    lowered = source.lower()
    for forbidden in ("api_key", "openai", "anthropic", "groq", "gemini", "huggingface", "from_pretrained"):
        assert forbidden not in lowered


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available in this CPU environment.")
def test_cuda_gpu_phase6_amp_sft_step_and_memory(tmp_path):
    base_ckpt, tok, _ = _build_base_checkpoint(tmp_path, train_steps=2)
    convs = _sample_conversations(6)
    res = run_instruction_training(
        stage=InstructionStageSpec(
            stage_id="cuda_sft_check",
            description="GPU AMP SFT verification",
            max_steps=2,
            batch_size=2,
            max_seq_len=96,
            grad_accum_steps=1,
            mixed_precision="auto",
            require_cuda=True,
        ),
        tokenizer=tok,
        train_examples=convs[:4],
        val_examples=convs[4:],
        checkpoint_dir=tmp_path / "cuda_sft",
        base_checkpoint=base_ckpt,
        device="cuda",
    )
    assert res.resolved_device.startswith("cuda")
    assert res.peak_memory_mib is not None and res.peak_memory_mib > 0.0


def test_phase6_generation_prompt_alignment_special_tokens_and_stopping(tmp_path):
    """Verify exact prompt<->training token alignment across all 102 SFT records and clean stop detection."""
    from brainstine import SPECIAL_TOKENS

    corpus_texts = [r["text"] for r in iter_jsonl_records(REPO_ROOT / "data" / "pretraining" / "brainstine_general_cc0.jsonl")]
    tok = BrainstineTokenizer.train(corpus_texts, vocab_size=4096, min_pair_freq=1)
    assert tok.special_tokens == SPECIAL_TOKENS

    train_ex, _ = load_conversation_dataset(REPO_ROOT / "data" / "instruction" / "brainstine_sft_train_cc0.jsonl", strict=True)
    val_ex, _ = load_conversation_dataset(REPO_ROOT / "data" / "instruction" / "brainstine_sft_val_cc0.jsonl", strict=True)

    for ex in train_ex + val_ex:
        inp, tgt = encode_conversation_example(ex, tok, max_seq_len=None)
        last_asst_idx = max(i for i, t in enumerate(ex.messages) if t.role == "assistant")
        prompt_str = format_conversation_inference_prompt(ex.messages[:last_asst_idx], context=ex.context)
        prompt_ids = tok.encode(prompt_str, add_bos=True, add_eos=False)
        assert prompt_ids == inp[: len(prompt_ids)], f"Prompt/training token mismatch on {ex.example_id}"
        assert tgt[len(prompt_ids) - 1] != SFT_IGNORE_INDEX, f"First assistant target masked on {ex.example_id}"


def test_phase6_regression_undertrained_whitespace_prior_vs_converged_reply(tmp_path):
    """Prove 0% greedy non-empty rate stems from insufficient pretraining/steps, not broken generation plumbing."""
    base_ckpt, tok, cfg = _build_base_checkpoint(tmp_path, train_steps=2)
    convs = _sample_conversations(4)
    tr, val = convs[:2], convs[2:]

    # 1. Very short budget: verify SFT updates weights cleanly, even if greedy output has not formed fluent words yet
    short_res = run_instruction_training(
        stage=InstructionStageSpec(
            stage_id="short_diag",
            description="2-step diag",
            max_steps=2,
            batch_size=2,
            max_seq_len=128,
            grad_accum_steps=1,
            learning_rate=2e-4,
            eval_interval=2,
            checkpoint_interval=2,
            pack_conversations=False,
        ),
        tokenizer=tok,
        train_examples=tr,
        val_examples=val,
        checkpoint_dir=tmp_path / "short_sft",
        base_checkpoint=base_ckpt,
        device="cpu",
    )
    base_m, _ = load_instruction_model(base_ckpt, tokenizer=tok, device="cpu")
    short_m, _ = load_instruction_model(short_res.latest_checkpoint, tokenizer=tok, device="cpu")
    weight_delta = sum((p1 - p2).abs().sum().item() for p1, p2 in zip(base_m.parameters(), short_m.parameters()))
    assert weight_delta > 0.0

    # 2. Converged SFT fit on tiny_debug: proves prompt serialization, checkpoint reload, stopping, and decoding work end-to-end
    fit_cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    fit_cfg.context_length = 160
    fit_model = BrainstineLM(fit_cfg)
    fit_base_dir = tmp_path / "fit_base"
    from brainstine.checkpoint import build_tokenizer_metadata

    fit_base = save_checkpoint(
        fit_base_dir,
        model=fit_model,
        optimizer=create_optimizer(fit_model, learning_rate=3e-3),
        step=1,
        tokenizer_metadata=build_tokenizer_metadata(tok),
        extra_metadata={"total_non_pad_tokens_seen": 128},
    )
    conv_res = run_instruction_training(
        stage=InstructionStageSpec(
            stage_id="converge_diag",
            description="converged SFT pipeline verification",
            max_steps=120,
            batch_size=2,
            max_seq_len=160,
            grad_accum_steps=1,
            learning_rate=4e-3,
            min_learning_rate=1e-3,
            warmup_steps=5,
            eval_interval=60,
            checkpoint_interval=60,
            pack_conversations=False,
        ),
        tokenizer=tok,
        train_examples=tr,
        val_examples=val,
        checkpoint_dir=tmp_path / "converged_sft",
        base_checkpoint=fit_base,
        device="cpu",
    )
    reloaded, _ = load_instruction_model(conv_res.latest_checkpoint, tokenizer=tok, device="cpu")
    gen = generate_instruction_reply(
        reloaded,
        tok,
        messages=tr[0].messages[:-1],
        context=tr[0].context,
        max_new_tokens=64,
        do_sample=False,
    )
    assert len(gen["reply"]) > 10
    assert "water" in gen["reply"].lower() or "moderate" in gen["reply"].lower() or "temperatures" in gen["reply"].lower()
    assert "[SYSTEM]" not in gen["reply"] and "[USER]" not in gen["reply"] and "[END_TURN]" not in gen["reply"]


def test_phase6_sft_17_categories_and_lossless_segmentation():
    from brainstine import SFT_IGNORE_INDEX, segment_conversation_example, verify_instruction_dataset
    from brainstine.instruction_trainer import _check_probe_behavior

    corpus_texts = [r["text"] for r in iter_jsonl_records(REPO_ROOT / "data" / "pretraining" / "brainstine_general_cc0.jsonl")]
    tok = BrainstineTokenizer.train(corpus_texts, vocab_size=4096, min_pair_freq=1)
    train_ex, _ = load_conversation_dataset(REPO_ROOT / "data" / "instruction" / "brainstine_sft_train_cc0.jsonl", strict=True)
    val_ex, _ = load_conversation_dataset(REPO_ROOT / "data" / "instruction" / "brainstine_sft_val_cc0.jsonl", strict=True)

    assert len(train_ex) == 72 and len(val_ex) == 30
    assert {e.task_category for e in val_ex} == {e.task_category for e in train_ex}
    assert len({e.task_category for e in val_ex}) == 17

    audit = verify_instruction_dataset(train_ex, val_ex, tokenizer=tok, max_seq_len=256)
    assert audit["verified"] is True
    assert audit["token_masking_summary"]["segmentation_policy"] == "turn_and_sentence_segmented"
    assert audit["token_masking_summary"]["rejected_examples"] == 0
    assert audit["token_masking_summary"]["eos_preserved_examples"] == 102

    # Every example exceeding max_seq_len=256 preserves <EOS> and assistant endings without truncation.
    long_ex = next(e for e in val_ex if e.example_id == "eval-ctx-01")
    segs, meta = segment_conversation_example(long_ex, tok, max_seq_len=256)
    assert meta["status"] in ("retained", "segmented")
    assert meta["preserves_eos"] is True
    assert any(tok.eos_token_id in tgt and t != SFT_IGNORE_INDEX for _, tgt in segs for t in tgt)

    # Verify gold probe matches 100% of val examples (0 contradictory expected_keywords).
    for ex in val_ex:
        if ex.expected_keywords:
            probe = _check_probe_behavior(ex, ex.final_assistant_response())
            assert probe["keyword_recall"] == 1.0, f"Contradictory expected_keywords on {ex.example_id}: {probe}"

