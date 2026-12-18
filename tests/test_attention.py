"""Mathematical tests for causal self-attention masking, future-token isolation, and padding stability."""

import torch

from brainstine import BrainstineConfig, BrainstineLM


def test_upper_triangular_attention_weights_are_strictly_zero():
    torch.manual_seed(0)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    ids = torch.randint(1, cfg.vocab_size, (2, 12))
    out = model(ids, return_attentions=True)

    assert out.attentions is not None
    assert len(out.attentions) == cfg.n_layers

    seq_len = ids.shape[1]
    upper_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)

    for layer_attn in out.attentions:
        assert layer_attn.shape == (2, cfg.n_heads, seq_len, seq_len)
        # Every future attention weight must be strictly 0.0.
        assert torch.all(layer_attn[:, :, upper_mask] == 0.0)
        # Every row must form a valid probability distribution summing to 1.0.
        row_sums = layer_attn.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)


def test_modifying_future_tokens_does_not_change_past_logits():
    torch.manual_seed(42)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    seq_a = torch.tensor([[2, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
    seq_b = torch.tensor([[2, 5, 6, 7, 40, 41, 42, 43]], dtype=torch.long)

    with torch.no_grad():
        logits_a = model(seq_a).logits
        logits_b = model(seq_b).logits

    # Positions 0..3 have identical prefixes; future changes at 4..7 must not leak backward.
    assert torch.allclose(logits_a[:, :4, :], logits_b[:, :4, :], atol=1e-6)
    # Later positions (4..7) MUST differ because the inputs differ.
    assert not torch.allclose(logits_a[:, 4:, :], logits_b[:, 4:, :], atol=1e-4)


def test_padding_mask_prevents_attention_to_pad_and_avoids_nans():
    torch.manual_seed(9)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    input_ids = torch.tensor(
        [
            [2, 5, 6, 0, 0, 0],
            [0, 0, 2, 7, 8, 9],  # Leading padding tests all-masked query rows (no NaN)
        ],
        dtype=torch.long,
    )
    attn_mask = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    out = model(input_ids, attention_mask=attn_mask, return_attentions=True)
    assert torch.isfinite(out.logits).all()
    assert out.attentions is not None

    for layer_attn in out.attentions:
        assert torch.isfinite(layer_attn).all()
        # No valid query may attend to padded key positions (cols 0, 1 in row 1; cols 3..5 in row 0).
        assert torch.all(layer_attn[0, :, :3, 3:] == 0.0)
        assert torch.all(layer_attn[1, :, 2:, :2] == 0.0)


def test_positional_information_distinguishes_reordered_tokens():
    torch.manual_seed(3)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    seq_a = torch.tensor([[5, 12, 19]], dtype=torch.long)
    seq_b = torch.tensor([[12, 5, 19]], dtype=torch.long)

    with torch.no_grad():
        logits_a = model(seq_a).logits
        logits_b = model(seq_b).logits

    # Last token sees the exact same multiset of prior tokens, so only position differs.
    assert not torch.allclose(logits_a[:, -1, :], logits_b[:, -1, :], atol=1e-4)


def test_build_document_ids_assigns_eos_to_ending_document():
    from brainstine import build_document_ids

    ids = torch.tensor([[2, 10, 11, 3, 2, 20, 3, 2, 30]], dtype=torch.long)
    doc_ids = build_document_ids(ids, eos_token_id=3)
    assert doc_ids.tolist() == [[0, 0, 0, 0, 1, 1, 1, 2, 2]]


def test_isolate_documents_blocks_cross_document_attention_and_leakage():
    torch.manual_seed(19)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    # Two packed sequences sharing identical Document 2 (positions 4..7) but different Document 1 (positions 0..3).
    seq_a = torch.tensor([[2, 10, 11, cfg.eos_token_id, 2, 30, 31, 32]], dtype=torch.long)
    seq_b = torch.tensor([[2, 50, 51, cfg.eos_token_id, 2, 30, 31, 32]], dtype=torch.long)

    with torch.no_grad():
        # Ordinary causal attention DOES allow Doc 2 to see Doc 1.
        plain_a = model(seq_a, isolate_documents=False).logits
        plain_b = model(seq_b, isolate_documents=False).logits
        assert not torch.allclose(plain_a[:, 4:, :], plain_b[:, 4:, :], atol=1e-4)

        # Document-isolated attention MUST strictly block Doc 1 -> Doc 2 leakage.
        iso_a = model(seq_a, isolate_documents=True, return_attentions=True)
        iso_b = model(seq_b, isolate_documents=True)
        assert torch.allclose(iso_a.logits[:, 4:, :], iso_b.logits[:, 4:, :], atol=1e-6)
        assert iso_a.attentions is not None
        for layer_attn in iso_a.attentions:
            assert torch.all(layer_attn[:, :, 4:, :4] == 0.0)

