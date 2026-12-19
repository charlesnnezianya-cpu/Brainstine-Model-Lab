"""Tests for atomic checkpoint saving, compatibility checks, optimizer/RNG resume, and safe naming."""

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    CHECKPOINT_FORMAT_VERSION,
    CheckpointCompatibilityError,
    TrainingConfig,
    create_optimizer,
    create_scheduler,
    find_latest_checkpoint,
    list_checkpoints,
    load_checkpoint,
    load_model_from_checkpoint,
    prepare_causal_lm_batch,
    sanitize_checkpoint_name,
    save_checkpoint,
    train_step,
)


def test_sanitize_checkpoint_name_blocks_traversal():
    assert sanitize_checkpoint_name("../evil/path/my ckpt.pt") == "my_ckpt"
    assert sanitize_checkpoint_name("step_001") == "step_001"
    with pytest.raises(ValueError, match="Invalid"):
        sanitize_checkpoint_name("..")
    with pytest.raises(ValueError, match="no valid filename"):
        sanitize_checkpoint_name("///")


def test_save_and_restore_produces_identical_eval_logits(tmp_path):
    torch.manual_seed(17)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=2e-3)

    batch = prepare_causal_lm_batch([[2, 4, 8, 12, 3], [2, 6, 9, 3]], pad_token_id=0)
    metrics = train_step(model, optimizer, batch.input_ids, batch.targets, batch.attention_mask)

    ckpt_path = save_checkpoint(
        checkpoint_dir=tmp_path,
        model=model,
        optimizer=optimizer,
        step=7,
        epoch=1,
        metrics={"loss": metrics.loss},
        name="brainstine_test_step_7",
    )

    assert ckpt_path.is_file()
    assert (tmp_path / "brainstine_test_step_7.config.json").is_file()
    assert list_checkpoints(tmp_path) == [ckpt_path]
    assert find_latest_checkpoint(tmp_path) == ckpt_path

    model.eval()
    with torch.no_grad():
        expected_logits = model(batch.input_ids).logits

    restored_model, ckpt = load_model_from_checkpoint(ckpt_path, device="cpu")
    restored_model.eval()
    with torch.no_grad():
        actual_logits = restored_model(batch.input_ids).logits

    assert ckpt["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert ckpt["step"] == 7
    assert ckpt["epoch"] == 1
    assert restored_model.lm_head.weight is restored_model.token_emb.weight
    assert torch.equal(expected_logits, actual_logits)


def test_optimizer_scheduler_and_rng_resume_equivalence(tmp_path):
    import random

    torch.manual_seed(31)
    random.seed(31)
    cfg = BrainstineConfig.tiny_debug(vocab_size=48)
    tcfg = TrainingConfig(
        batch_size=1,
        seq_len=8,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=2,
        max_steps=6,
    )
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=tcfg.learning_rate)
    scheduler = create_scheduler(optimizer, tcfg)
    batch = prepare_causal_lm_batch([[2, 5, 7, 9, 11, 3]], pad_token_id=0)

    train_step(model, optimizer, batch.input_ids, batch.targets, batch.attention_mask, scheduler=scheduler)
    ckpt_path = save_checkpoint(
        tmp_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=1,
        name="resume_v2_ckpt",
    )
    expected_next_lr = scheduler.get_last_lr()[0]
    expected_next_py_rand = random.random()

    # Continue original run for one more step.
    train_step(model, optimizer, batch.input_ids, batch.targets, batch.attention_mask, scheduler=scheduler)
    model.eval()
    with torch.no_grad():
        continued_logits = model(batch.input_ids).logits

    # Restore into brand new model + optimizer + scheduler and run the same second step.
    resumed_model = BrainstineLM(cfg)
    resumed_opt = create_optimizer(resumed_model, learning_rate=tcfg.learning_rate)
    resumed_sched = create_scheduler(resumed_opt, tcfg)
    meta = load_checkpoint(
        ckpt_path,
        map_location="cpu",
        model=resumed_model,
        optimizer=resumed_opt,
        scheduler=resumed_sched,
        restore_rng=True,
    )
    assert meta["step"] == 1
    assert len(resumed_opt.state) > 0
    assert resumed_sched.current_step == 1
    assert resumed_sched.get_last_lr()[0] == pytest.approx(expected_next_lr)
    assert random.random() == expected_next_py_rand

    train_step(
        resumed_model,
        resumed_opt,
        batch.input_ids,
        batch.targets,
        batch.attention_mask,
        scheduler=resumed_sched,
    )
    resumed_model.eval()
    with torch.no_grad():
        resumed_logits = resumed_model(batch.input_ids).logits

    assert torch.allclose(continued_logits, resumed_logits, atol=1e-6)


def test_legacy_v1_checkpoint_migrates_cleanly(tmp_path):
    cfg = BrainstineConfig.tiny_debug(vocab_size=48)
    model = BrainstineLM(cfg)
    legacy_path = tmp_path / "legacy_v1.pt"
    legacy_payload = {
        "format_version": 1,
        "architecture": "brainstine_decoder_lm",
        "step": 4,
        "epoch": 0,
        "model_config": cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None,
    }
    torch.save(legacy_payload, legacy_path)

    target_model = BrainstineLM(cfg)
    loaded = load_checkpoint(legacy_path, model=target_model)
    assert loaded["format_version"] == 2
    assert loaded["migrated_from_version"] == 1
    assert loaded["scheduler_state_dict"] is None
    assert loaded["step"] == 4

    opt = create_optimizer(target_model)
    sched = create_scheduler(opt, TrainingConfig(batch_size=1, seq_len=8, max_steps=5))
    with pytest.raises(CheckpointCompatibilityError, match="without scheduler_state_dict"):
        load_checkpoint(legacy_path, model=target_model, scheduler=sched)


def test_incompatible_checkpoint_raises_clear_error(tmp_path):
    cfg_a = BrainstineConfig.tiny_debug(vocab_size=64)
    cfg_b = BrainstineConfig(
        vocab_size=64,
        context_length=32,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
    )
    model_a = BrainstineLM(cfg_a)
    model_b = BrainstineLM(cfg_b)

    ckpt_path = save_checkpoint(tmp_path, model=model_a, step=0, name="model_a")
    with pytest.raises(CheckpointCompatibilityError, match="incompatible"):
        load_checkpoint(ckpt_path, model=model_b)

    opt_a = create_optimizer(model_a)
    with pytest.raises(CheckpointCompatibilityError, match="without optimizer_state_dict"):
        load_checkpoint(ckpt_path, model=model_a, optimizer=opt_a)


def test_checkpoint_enforces_v3_tokenizer_specials_and_vocab_hash(tmp_path):
    from brainstine import BrainstineTokenizer
    from brainstine.checkpoint import build_tokenizer_metadata, validate_checkpoint_compatibility

    tok = BrainstineTokenizer.train(
        ["Quantum mechanics describes wavefunctions and energy quantization."],
        vocab_size=320,
        min_pair_freq=1,
    )
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    model = BrainstineLM(cfg)
    tok_meta = build_tokenizer_metadata(tok)
    assert tok_meta["format_version"] == 3
    assert tok_meta["vocab_sha256"] == tok.vocab_sha256
    assert tok_meta["assistant_token_id"] == 6

    ckpt_path = save_checkpoint(
        tmp_path,
        model=model,
        step=1,
        name="v3_tok_ckpt",
        tokenizer_metadata=tok_meta,
    )
    meta = load_checkpoint(ckpt_path, model=model, expected_tokenizer_metadata=tok_meta)
    assert meta["tokenizer_metadata"]["vocab_sha256"] == tok.vocab_sha256

    # Reject legacy v2 metadata without conversation special tokens against v3 expected metadata.
    legacy_ckpt = dict(meta)
    legacy_ckpt["tokenizer_metadata"] = {
        "vocab_size": tok.vocab_size,
        "format_version": 2,
        "special_tokens": {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3},
        "pad_token_id": 0,
        "unk_token_id": 1,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }
    with pytest.raises(CheckpointCompatibilityError, match="special_tokens"):
        validate_checkpoint_compatibility(
            legacy_ckpt,
            model=model,
            expected_tokenizer_metadata=tok_meta,
        )

    # Reject mismatched vocab_sha256 cleanly.
    bad_hash_ckpt = dict(meta)
    bad_hash_ckpt["tokenizer_metadata"] = {**tok_meta, "vocab_sha256": "0" * 64}
    with pytest.raises(CheckpointCompatibilityError, match="vocab_sha256"):
        validate_checkpoint_compatibility(
            bad_hash_ckpt,
            model=model,
            expected_tokenizer_metadata=tok_meta,
        )
