"""Tests for batch shifting, optimizer setup, weight updates, eval immutability, and device selection."""

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    TrainingConfig,
    create_optimizer,
    evaluate_batches,
    evaluate_step,
    get_device_info,
    prepare_causal_lm_batch,
    run_training_loop,
    select_device,
    train_step,
)


def test_prepare_causal_lm_batch_shifts_targets_and_pads():
    sequences = [
        [2, 10, 11, 12, 3],
        [2, 20, 3],
    ]
    batch = prepare_causal_lm_batch(sequences, pad_token_id=0)

    assert batch.input_ids.tolist() == [
        [2, 10, 11, 12],
        [2, 20, 0, 0],
    ]
    assert batch.targets.tolist() == [
        [10, 11, 12, 3],
        [20, 3, 0, 0],
    ]
    assert batch.attention_mask.tolist() == [
        [1, 1, 1, 1],
        [1, 1, 0, 0],
    ]

    truncated = prepare_causal_lm_batch([[2, 4, 5, 6, 7, 8]], pad_token_id=0, max_seq_len=3)
    assert truncated.input_ids.tolist() == [[2, 4, 5]]
    assert truncated.targets.tolist() == [[4, 5, 6]]

    with pytest.raises(ValueError, match="at least 2 tokens"):
        prepare_causal_lm_batch([[2]], pad_token_id=0)


def test_optimizer_excludes_1d_parameters_from_weight_decay():
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=1e-3, weight_decay=0.1)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert optimizer.param_groups[1]["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in optimizer.param_groups[0]["params"])
    assert all(p.ndim < 2 for p in optimizer.param_groups[1]["params"])


def test_train_step_computes_gradients_and_updates_weights():
    torch.manual_seed(123)
    cfg = BrainstineConfig.tiny_debug(vocab_size=48)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=5e-3)

    batch = prepare_causal_lm_batch(
        [
            [2, 5, 6, 7, 8, 9, 3],
            [2, 10, 11, 12, 3],
        ],
        pad_token_id=0,
    )

    before_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    metrics = train_step(
        model,
        optimizer,
        batch.input_ids,
        batch.targets,
        attention_mask=batch.attention_mask,
        max_grad_norm=1.0,
    )

    assert metrics.loss > 0.0
    assert metrics.perplexity > 1.0
    assert metrics.grad_norm > 0.0
    assert metrics.num_non_pad_tokens == 10

    changed_count = sum(
        1 for name, p in model.named_parameters() if not torch.equal(p.detach(), before_params[name])
    )
    assert changed_count > 0

    # Multiple tiny steps on the same synthetic batch should reduce loss.
    last_loss = metrics.loss
    for _ in range(15):
        step_metrics = train_step(
            model,
            optimizer,
            batch.input_ids,
            batch.targets,
            attention_mask=batch.attention_mask,
            max_grad_norm=1.0,
        )
        last_loss = step_metrics.loss
    assert last_loss < metrics.loss


def test_evaluate_does_not_update_weights_or_leave_gradients():
    torch.manual_seed(55)
    cfg = BrainstineConfig.tiny_debug(vocab_size=48)
    model = BrainstineLM(cfg)
    model.zero_grad(set_to_none=True)

    batch = prepare_causal_lm_batch([[2, 4, 5, 6, 3]], pad_token_id=0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    metrics = evaluate_step(model, batch.input_ids, batch.targets, batch.attention_mask)
    batch_metrics = evaluate_batches(model, [batch, batch])

    assert metrics.loss > 0.0
    assert batch_metrics.loss == pytest.approx(metrics.loss, abs=1e-6)
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), before[name])
        assert p.grad is None


def test_run_training_loop_invokes_checkpoint_callback():
    torch.manual_seed(99)
    cfg = BrainstineConfig.tiny_debug(vocab_size=32)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=1e-3)
    batch = prepare_causal_lm_batch([[2, 4, 5, 6, 3]], pad_token_id=0)

    saved_steps = []
    history = run_training_loop(
        model=model,
        optimizer=optimizer,
        batch_provider=lambda _step: batch,
        config=TrainingConfig(batch_size=1, seq_len=8, max_steps=4, eval_interval=2, checkpoint_interval=2),
        eval_batches=[batch],
        on_checkpoint=lambda step, _m: saved_steps.append(step),
    )

    assert len(history) == 4
    assert saved_steps == [2, 4]


def test_device_detection_and_selection():
    auto_device = select_device("auto")
    cpu_device = select_device("cpu")
    assert cpu_device == torch.device("cpu")
    assert auto_device.type in ("cpu", "cuda", "mps")

    info = get_device_info("cpu")
    assert info["device"] == "cpu"
    assert "torch_version" in info
    assert isinstance(info["cuda_available"], bool)

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            select_device("cuda")
