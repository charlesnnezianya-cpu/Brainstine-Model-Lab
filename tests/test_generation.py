"""Tests for greedy decoding, temperature, top-k sampling, EOS stopping, and context-window cropping."""

import pytest
import torch

from brainstine import BrainstineConfig, BrainstineLM, BrainstineTokenizer, generate_text, generate_tokens


def test_greedy_decoding_is_deterministic_and_matches_argmax():
    torch.manual_seed(21)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    prompt = torch.tensor([[2, 5, 10]], dtype=torch.long)
    out_a = generate_tokens(model, prompt, max_new_tokens=5, do_sample=False, stop_on_eos=False)
    out_b = generate_tokens(model, prompt, max_new_tokens=5, temperature=0.0, stop_on_eos=False)

    assert out_a.shape == (1, 8)
    assert torch.equal(out_a, out_b)

    # Verify the first generated token equals argmax of the final prompt logit.
    with torch.no_grad():
        expected_first = int(torch.argmax(model(prompt).logits[0, -1]).item())
    assert int(out_a[0, 3].item()) == expected_first


def test_temperature_and_top_k_sampling():
    torch.manual_seed(77)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()

    prompt = torch.tensor([2, 8, 9], dtype=torch.long)
    with torch.no_grad():
        logits = model(prompt.unsqueeze(0)).logits[0, -1]
        allowed_top3 = set(torch.topk(logits, k=3).indices.tolist())

    seen_first_tokens = set()
    for seed in range(25):
        gen = torch.Generator().manual_seed(seed)
        out = generate_tokens(
            model,
            prompt,
            max_new_tokens=1,
            temperature=1.5,
            top_k=3,
            do_sample=True,
            stop_on_eos=False,
            generator=gen,
        )
        seen_first_tokens.add(int(out[-1].item()))

    # Every sampled token MUST lie inside top-3, and sampling should explore >1 candidate.
    assert seen_first_tokens.issubset(allowed_top3)
    assert len(seen_first_tokens) > 1


def test_context_window_cropping_allows_generating_beyond_context_length():
    torch.manual_seed(5)
    cfg = BrainstineConfig(
        vocab_size=32,
        context_length=8,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model = BrainstineLM(cfg)

    prompt = torch.tensor([[2, 4, 5, 6, 7, 8, 9]], dtype=torch.long)  # length 7
    out = generate_tokens(model, prompt, max_new_tokens=6, do_sample=False, stop_on_eos=False)
    assert out.shape == (1, 13)  # exceeds context_length=8 without crashing


def test_eos_stopping_halts_early(monkeypatch):
    cfg = BrainstineConfig.tiny_debug(vocab_size=32)
    model = BrainstineLM(cfg)
    prompt = torch.tensor([[2, 4, 5]], dtype=torch.long)

    # Bias lm_head so the model always strongly prefers EOS token ID 3.
    orig_forward = model.forward

    def eos_forward(input_ids, *args, **kwargs):
        out = orig_forward(input_ids, *args, **kwargs)
        forced = torch.full_like(out.logits, -20.0)
        forced[:, :, cfg.eos_token_id] = 20.0
        out.logits = forced
        return out

    monkeypatch.setattr(model, "forward", eos_forward)

    out = generate_tokens(
        model,
        prompt,
        max_new_tokens=10,
        do_sample=False,
        eos_token_id=cfg.eos_token_id,
        stop_on_eos=True,
    )
    assert out.shape == (1, 4)
    assert int(out[0, -1].item()) == cfg.eos_token_id


def test_generate_text_wrapper_and_invalid_args():
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    tok = BrainstineTokenizer.train(["hello brainstine model"], vocab_size=64, min_pair_freq=1)

    text = generate_text(model, tok, prompt="hello", max_new_tokens=4, do_sample=False)
    assert isinstance(text, str)

    with pytest.raises(ValueError, match="temperature"):
        generate_tokens(model, torch.tensor([2, 4]), temperature=-0.5)
    with pytest.raises(ValueError, match="top_k"):
        generate_tokens(model, torch.tensor([2, 4]), top_k=0)
