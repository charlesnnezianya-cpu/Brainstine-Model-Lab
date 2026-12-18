"""Tests for BrainstineLM initialization, dimensions, weight tying, and loss calculation."""

import math

import pytest
import torch
import torch.nn.functional as F

from brainstine import BrainstineConfig, BrainstineLM, LearnedPositionalEmbedding, SinusoidalPositionalEncoding


def test_model_random_initialization_and_different_seeds():
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)

    torch.manual_seed(101)
    model_a = BrainstineLM(cfg)

    torch.manual_seed(202)
    model_b = BrainstineLM(cfg)

    assert not torch.equal(model_a.token_emb.weight, model_b.token_emb.weight)
    assert not torch.equal(
        model_a.blocks[0].attn.q_proj.weight,
        model_b.blocks[0].attn.q_proj.weight,
    )
    # Weights should be finite and non-constant (randomly initialized).
    assert torch.isfinite(model_a.token_emb.weight).all()
    assert model_a.token_emb.weight.std().item() > 0.005


def test_weight_tying_enabled_and_disabled():
    tied = BrainstineLM(BrainstineConfig.tiny_debug(vocab_size=64))
    assert tied.lm_head.weight is tied.token_emb.weight

    untied_cfg = BrainstineConfig(
        vocab_size=64,
        context_length=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        tie_weights=False,
    )
    untied = BrainstineLM(untied_cfg)
    tied_same_cfg = BrainstineLM(BrainstineConfig(**{**untied_cfg.to_dict(), "tie_weights": True}))
    assert untied.lm_head.weight is not untied.token_emb.weight
    assert untied.num_parameters == tied_same_cfg.num_parameters + (
        untied_cfg.vocab_size * untied_cfg.d_model
    )


def test_positional_encoding_variants_and_block_shape_preservation():
    for encoding, expected_cls in [
        ("learned", LearnedPositionalEmbedding),
        ("sinusoidal", SinusoidalPositionalEncoding),
    ]:
        cfg = BrainstineConfig(
            vocab_size=64,
            context_length=16,
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            dropout=0.0,
            pos_encoding=encoding,  # type: ignore[arg-type]
        )
        model = BrainstineLM(cfg)
        assert isinstance(model.pos_emb, expected_cls)

        x = torch.randn(3, 10, cfg.d_model)
        out_block, _ = model.blocks[0](x)
        assert out_block.shape == x.shape

        ids = torch.randint(0, cfg.vocab_size, (3, 10))
        output = model(ids)
        assert output.logits.shape == (3, 10, cfg.vocab_size)
        assert output.loss is None


def test_variable_batch_sizes_and_context_length_enforcement():
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    for batch_size in (1, 2, 5):
        for seq_len in (1, 7, cfg.context_length):
            ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
            out = model(ids)
            assert out.logits.shape == (batch_size, seq_len, cfg.vocab_size)
            assert torch.isfinite(out.logits).all()

    too_long = torch.randint(0, cfg.vocab_size, (1, cfg.context_length + 1))
    with pytest.raises(ValueError, match="exceeds configured context_length"):
        model(too_long)

    out_of_range = torch.tensor([[0, cfg.vocab_size]], dtype=torch.long)
    with pytest.raises(ValueError, match="vocab_size"):
        model(out_of_range)


def test_cross_entropy_loss_matches_manual_calculation_and_ignores_padding():
    torch.manual_seed(7)
    cfg = BrainstineConfig.tiny_debug(vocab_size=50, )
    cfg = BrainstineConfig(**{**cfg.to_dict(), "pad_token_id": 0})
    model = BrainstineLM(cfg)
    model.eval()

    input_ids = torch.tensor([[2, 5, 9, 0, 0]], dtype=torch.long)
    targets = torch.tensor([[5, 9, 3, 0, 0]], dtype=torch.long)

    out = model(input_ids, targets=targets, ignore_index=0)
    expected = F.cross_entropy(
        out.logits.float().reshape(-1, cfg.vocab_size),
        targets.reshape(-1),
        ignore_index=0,
    )
    assert out.loss is not None
    assert torch.allclose(out.loss, expected, atol=1e-6)

    # Changing padded target positions to other values? No, changing masked padding
    # positions where target is PAD must not affect loss at all.
    out_unpadded = model(input_ids[:, :3], targets=targets[:, :3], ignore_index=0)
    assert out_unpadded.loss is not None
    assert torch.allclose(out.loss, out_unpadded.loss, atol=1e-5)

    # Fresh random init loss should be in the ballpark of ln(vocab_size).
    uniform_loss = math.log(cfg.vocab_size)
    assert 0.5 * uniform_loss < out.loss.item() < 1.5 * uniform_loss


def test_shift_targets_option_matches_explicit_shifting():
    torch.manual_seed(11)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    full_seq = torch.tensor([[2, 10, 11, 12, 3], [2, 20, 21, 3, 0]], dtype=torch.long)
    shifted_out = model(full_seq, targets=full_seq, shift_targets=True, ignore_index=0)
    manual_out = model(full_seq[:, :-1], targets=full_seq[:, 1:], shift_targets=False, ignore_index=0)

    assert shifted_out.loss is not None and manual_out.loss is not None
    assert torch.allclose(shifted_out.loss, manual_out.loss, atol=1e-6)


def test_all_ignored_targets_raises_clean_error():
    cfg = BrainstineConfig.tiny_debug(vocab_size=32)
    model = BrainstineLM(cfg)
    ids = torch.zeros((2, 4), dtype=torch.long)
    with pytest.raises(ValueError, match="ignore_index"):
        model(ids, targets=ids, ignore_index=0)
