"""Tests for BrainstineConfig validation, serialization, parameter counting, and memory estimation."""

import pytest

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    TrainingConfig,
    estimate_memory_bytes,
    estimate_parameter_count,
)


def test_default_config_is_reasonable_and_valid():
    cfg = BrainstineConfig()
    assert cfg.vocab_size == 4096
    assert cfg.context_length == 256
    assert cfg.d_model == 256
    assert cfg.n_layers == 6
    assert cfg.n_heads == 8
    assert cfg.d_model % cfg.n_heads == 0
    assert cfg.d_head == 32
    assert cfg.tie_weights is True


def test_config_validation_rejects_invalid_values():
    with pytest.raises(ValueError, match="divisible"):
        BrainstineConfig(d_model=65, n_heads=4)

    with pytest.raises(ValueError, match="at least 4"):
        BrainstineConfig(vocab_size=3)

    with pytest.raises(ValueError, match="positive"):
        BrainstineConfig(n_layers=0)

    with pytest.raises(ValueError, match="dropout"):
        BrainstineConfig(dropout=1.0)

    with pytest.raises(ValueError, match="even"):
        BrainstineConfig(d_model=63, n_heads=3, pos_encoding="sinusoidal")

    with pytest.raises(ValueError, match="pad_token_id"):
        BrainstineConfig(vocab_size=16, pad_token_id=16)

    with pytest.raises(ValueError, match="pos_encoding"):
        BrainstineConfig(pos_encoding="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="integer"):
        BrainstineConfig(n_layers=True)  # type: ignore[arg-type]


def test_config_json_roundtrip(tmp_path):
    cfg = BrainstineConfig.colab_starter(vocab_size=2048)
    path = cfg.save(tmp_path / "config.json")
    loaded = BrainstineConfig.load(path)
    assert loaded == cfg

    with pytest.raises(ValueError, match="Unknown configuration fields"):
        BrainstineConfig.from_dict({"vocab_size": 128, "unexpected_key": 1})


@pytest.mark.parametrize(
    "cfg",
    [
        BrainstineConfig.tiny_debug(),
        BrainstineConfig(
            vocab_size=128,
            context_length=16,
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            bias=False,
            tie_weights=False,
            pos_encoding="sinusoidal",
        ),
        BrainstineConfig.colab_starter(),
    ],
)
def test_analytic_parameter_count_matches_actual_model(cfg):
    model = BrainstineLM(cfg)
    est = estimate_parameter_count(cfg)
    assert model.num_parameters == est["total"]


def test_memory_estimate_scales_with_batch_and_sequence_length():
    cfg = BrainstineConfig.colab_starter()
    mem_small = estimate_memory_bytes(cfg, batch_size=4, seq_len=64)
    mem_double_batch = estimate_memory_bytes(cfg, batch_size=8, seq_len=64)
    mem_double_seq = estimate_memory_bytes(cfg, batch_size=4, seq_len=128)

    assert mem_double_batch["activations_mib"] == pytest.approx(2.0 * mem_small["activations_mib"])
    assert mem_double_batch["logits_fp32_mib"] == pytest.approx(2.0 * mem_small["logits_fp32_mib"])
    assert mem_double_seq["activations_mib"] > 2.0 * mem_small["activations_mib"]
    assert mem_double_batch["params_mib"] == pytest.approx(mem_small["params_mib"])


def test_training_config_validation():
    tcfg = TrainingConfig(batch_size=8, seq_len=64, learning_rate=1e-3, max_steps=10)
    assert tcfg.to_dict()["betas"] == [0.9, 0.95]

    with pytest.raises(ValueError, match="batch_size"):
        TrainingConfig(batch_size=0)
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(learning_rate=-1e-4)
