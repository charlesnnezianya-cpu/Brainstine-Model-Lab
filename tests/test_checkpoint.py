"""Tests for atomic checkpoint saving, compatibility checks, optimizer/RNG resume, and safe naming."""

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    CheckpointCompatibilityError,
    create_optimizer,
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

    assert ckpt["step"] == 7
    assert ckpt["epoch"] == 1
    assert restored_model.lm_head.weight is restored_model.token_emb.weight
    assert torch.equal(expected_logits, actual_logits)


def test_optimizer_state_restoration_and_resume_equivalence(tmp_path):
    torch.manual_seed(31)
    cfg = BrainstineConfig.tiny_debug(vocab_size=48)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=3e-3)
    batch = prepare_causal_lm_batch([[2, 5, 7, 9, 11, 3]], pad_token_id=0)

    train_step(model, optimizer, batch.input_ids, batch.targets, batch.attention_mask)
    ckpt_path = save_checkpoint(tmp_path, model=model, optimizer=optimizer, step=1, name="resume_ckpt")

    # Continue original run for one more step.
    train_step(model, optimizer, batch.input_ids, batch.targets, batch.attention_mask)
    model.eval()
    with torch.no_grad():
        continued_logits = model(batch.input_ids).logits

    # Restore into brand new model + optimizer and run the same second step.
    resumed_model = BrainstineLM(cfg)
    resumed_opt = create_optimizer(resumed_model, learning_rate=3e-3)
    meta = load_checkpoint(
        ckpt_path,
        map_location="cpu",
        model=resumed_model,
        optimizer=resumed_opt,
        restore_rng=True,
    )
    assert meta["step"] == 1
    assert len(resumed_opt.state) > 0

    train_step(resumed_model, resumed_opt, batch.input_ids, batch.targets, batch.attention_mask)
    resumed_model.eval()
    with torch.no_grad():
        resumed_logits = resumed_model(batch.input_ids).logits

    assert torch.allclose(continued_logits, resumed_logits, atol=1e-6)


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

    # Loading optimizer state when checkpoint saved none must also fail clearly.
    opt_a = create_optimizer(model_a)
    with pytest.raises(CheckpointCompatibilityError, match="without optimizer_state_dict"):
        load_checkpoint(ckpt_path, model=model_a, optimizer=opt_a)
