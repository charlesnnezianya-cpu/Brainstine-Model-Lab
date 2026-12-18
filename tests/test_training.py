"""Tests for batch shifting, optimizer setup, weight updates, eval immutability, and device selection."""

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    CosineWarmupScheduler,
    TrainingConfig,
    create_optimizer,
    create_scheduler,
    evaluate_batches,
    evaluate_step,
    get_device_info,
    prepare_causal_lm_batch,
    run_training_loop,
    select_device,
    train_accumulation_step,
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


def test_cosine_warmup_scheduler_boundaries_and_state_dict():
    cfg = BrainstineConfig.tiny_debug(vocab_size=32)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=1.0)
    scheduler = CosineWarmupScheduler(
        optimizer, max_steps=10, warmup_steps=4, min_learning_rate=0.1, schedule="cosine"
    )

    lrs = []
    for _ in range(12):  # Intentionally exceed max_steps to test floor clamping.
        lrs.append(optimizer.param_groups[0]["lr"])
        scheduler.step()

    # Warmup steps 0..3: 0.25, 0.50, 0.75, 1.00
    assert lrs[:4] == [pytest.approx(0.25), pytest.approx(0.50), pytest.approx(0.75), pytest.approx(1.00)]
    # Cosine decay decreases monotonically to exact min_lr=0.1 at step 9 and clamps afterward.
    for a, b in zip(lrs[3:9], lrs[4:10]):
        assert b < a
    assert lrs[9] == pytest.approx(0.1)
    assert lrs[10] == pytest.approx(0.1)
    assert lrs[11] == pytest.approx(0.1)

    # Zero-warmup starts directly at max_lr and ends at min_lr.
    opt_no_warmup = create_optimizer(model, learning_rate=0.5)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=8,
        learning_rate=0.5,
        min_learning_rate=0.05,
        warmup_steps=0,
        max_steps=5,
    )
    sched2 = create_scheduler(opt_no_warmup, tcfg)
    assert sched2.get_last_lr()[0] == pytest.approx(0.5)
    for _ in range(4):
        sched2.step()
    assert sched2.get_last_lr()[0] == pytest.approx(0.05)

    # Restore state dict midway and verify exact LR continuity.
    saved = sched2.state_dict()
    opt_restore = create_optimizer(model, learning_rate=0.5)
    sched_restore = create_scheduler(opt_restore, tcfg)
    sched_restore.load_state_dict(saved)
    assert sched_restore.current_step == sched2.current_step
    assert opt_restore.param_groups[0]["lr"] == pytest.approx(0.05)


def test_gradient_accumulation_matches_combined_batch_and_steps_at_interval():
    torch.manual_seed(77)
    cfg = BrainstineConfig.tiny_debug(vocab_size=48)

    model_full = BrainstineLM(cfg)
    model_acc = BrainstineLM(cfg)
    model_acc.load_state_dict(model_full.state_dict())

    opt_full = create_optimizer(model_full, learning_rate=2e-3, weight_decay=0.0)
    opt_acc = create_optimizer(model_acc, learning_rate=2e-3, weight_decay=0.0)

    seq_a = [2, 5, 6, 7, 8, 3]
    seq_b = [2, 9, 10, 11, 3]
    seq_c = [2, 12, 13, 14, 15, 3]

    combined = prepare_causal_lm_batch([seq_a, seq_b, seq_c], pad_token_id=0)
    mb_1 = prepare_causal_lm_batch([seq_a, seq_b], pad_token_id=0)
    mb_2 = prepare_causal_lm_batch([seq_c], pad_token_id=0)  # Uneven final micro-batch!

    step_count = {"calls": 0}
    orig_step = opt_acc.step

    def counting_step(*args, **kwargs):
        step_count["calls"] += 1
        return orig_step(*args, **kwargs)

    opt_acc.step = counting_step  # type: ignore[method-assign]

    m_full = train_step(model_full, opt_full, combined.input_ids, combined.targets, combined.attention_mask)
    m_acc = train_accumulation_step(model_acc, opt_acc, [mb_1, mb_2])

    assert step_count["calls"] == 1
    assert m_acc.num_micro_batches == 2
    assert m_acc.optimizer_stepped is True
    assert m_acc.loss == pytest.approx(m_full.loss, abs=1e-5)

    for (name, p_full), (_, p_acc) in zip(model_full.named_parameters(), model_acc.named_parameters()):
        assert torch.allclose(p_full, p_acc, atol=1e-5), f"Parameter mismatch in {name}"


def test_run_training_loop_with_grad_accum_and_scheduler():
    torch.manual_seed(99)
    cfg = BrainstineConfig.tiny_debug(vocab_size=32)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=1e-3)
    tcfg = TrainingConfig(
        batch_size=1,
        seq_len=8,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=2,
        grad_accum_steps=3,
        max_steps=4,
        eval_interval=2,
        checkpoint_interval=2,
    )
    scheduler = create_scheduler(optimizer, tcfg)
    batch = prepare_causal_lm_batch([[2, 4, 5, 6, 3]], pad_token_id=0)

    provider_calls = []
    saved_steps = []
    history = run_training_loop(
        model=model,
        optimizer=optimizer,
        batch_provider=lambda i: (provider_calls.append(i), batch)[1],
        config=tcfg,
        scheduler=scheduler,
        eval_batches=[batch],
        on_checkpoint=lambda step, _m: saved_steps.append(step),
    )

    assert len(history) == 4
    assert len(provider_calls) == 12  # 4 optimizer steps * 3 grad_accum_steps
    assert saved_steps == [2, 4]
    assert history[0].learning_rate == pytest.approx(5e-4)  # warmup step 1/2
    assert history[1].learning_rate == pytest.approx(1e-3)  # warmup peak 2/2
    assert history[3].learning_rate == pytest.approx(1e-4)  # final decay step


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


def test_run_training_loop_flushes_incomplete_final_group_and_calls_on_eval():
    torch.manual_seed(41)
    cfg = BrainstineConfig.tiny_debug(vocab_size=32)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=1e-3)
    tcfg = TrainingConfig(
        batch_size=1,
        seq_len=8,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=1,
        grad_accum_steps=3,
        max_steps=5,
        eval_interval=1,
        checkpoint_interval=10,
    )
    batch = prepare_causal_lm_batch([[2, 4, 5, 6, 3]], pad_token_id=0)
    # 5 total micro-batches with grad_accum_steps=3 => 2 optimizer steps (groups of 3 and 2!).
    feed = [batch, batch, batch, batch, batch]

    eval_records = []
    ckpt_steps = []
    history = run_training_loop(
        model=model,
        optimizer=optimizer,
        batch_provider=lambda idx: feed[idx - 1] if idx <= len(feed) else None,
        config=tcfg,
        eval_batches=[batch],
        on_eval=lambda step, m: eval_records.append((step, m.loss)),
        on_checkpoint=lambda step, _m: ckpt_steps.append(step),
        isolate_documents=True,
    )

    assert len(history) == 2
    assert history[0].num_micro_batches == 3
    assert history[1].num_micro_batches == 2
    assert len(eval_records) == 2
    assert [step for step, _ in eval_records] == [1, 2]
    assert eval_records[1][1] < eval_records[0][1]
    assert ckpt_steps == [2]

