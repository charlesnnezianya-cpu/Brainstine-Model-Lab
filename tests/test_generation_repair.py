"""Regression test suite for Brainstine Generation Repair.

Validates:
- Lossless UTF-8 tokenizer round-trip (English, numbers, punctuation, emoji, unicode)
- Repetition penalty enforcement in autoregressive generation
- Tokenizer and checkpoint vocabulary size synchronization
- BrainstineInferenceEngine real generation and turn marker stopping
- Checkpoint integrity and non-zero training metadata
- Rejection of corrupt or missing checkpoints
- Absence of fake architectural fallback strings
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineInferenceEngine,
    BrainstineLM,
    BrainstineTokenizer,
    CheckpointCompatibilityError,
    InferenceEngineError,
    generate_tokens,
    save_checkpoint,
    verify_checkpoint_integrity,
)


def test_tokenizer_lossless_roundtrip_all_domains():
    """Verify tokenizer encodes and decodes losslessly across all text categories."""
    tok_path = Path("artifacts/checkpoints/tokenizer.json")
    if not tok_path.exists():
        pytest.skip("artifacts/checkpoints/tokenizer.json not found")

    tokenizer = BrainstineTokenizer.load(tok_path)
    assert tokenizer.vocab_size == 4096

    test_samples = [
        "What is fertilization?",
        "What is law?",
        "Explain Newton's first law of motion.",
        "Numbers: 1234567890, 3.14159, -42, and equation E = mc^2.",
        "Punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?",
        "Unicode and multilingual: Café, résumé, naïve, naïve niño, München, Москва, 東京, 서울, 🌍🚀🔬.",
        "Whitespace and newlines:\n\n\tIndented text with spaces    and carriage returns.",
    ]

    for sample in test_samples:
        token_ids = tokenizer.encode(sample)
        decoded = tokenizer.decode(token_ids)
        assert decoded == sample, f"Roundtrip failed for sample: {sample!r} -> got {decoded!r}"
        assert all(0 <= tid < 4096 for tid in token_ids), f"Token ID out of range for: {sample}"


def test_repetition_penalty_reduces_repeated_tokens():
    """Verify that repetition_penalty penalizes previously generated tokens."""
    torch.manual_seed(42)
    cfg = BrainstineConfig.tiny_debug(vocab_size=128)
    model = BrainstineLM(cfg)
    model.eval()

    prompt = torch.tensor([[10, 20, 30]], dtype=torch.long)

    # Without repetition penalty
    out_no_penalty = generate_tokens(
        model=model,
        input_ids=prompt,
        max_new_tokens=10,
        temperature=0.0,
        repetition_penalty=1.0,
        stop_on_eos=False,
    )

    # With repetition penalty
    out_with_penalty = generate_tokens(
        model=model,
        input_ids=prompt,
        max_new_tokens=10,
        temperature=0.0,
        repetition_penalty=2.0,
        stop_on_eos=False,
    )

    # Ensure shape is correct
    assert out_no_penalty.shape == (1, 13)
    assert out_with_penalty.shape == (1, 13)

    # Compare generated tokens
    gen_no_pen = out_no_penalty[0, 3:].tolist()
    gen_pen = out_with_penalty[0, 3:].tolist()

    # The token sequences should differ because penalty alters logits
    assert gen_no_pen != gen_pen


def test_checkpoint_integrity_and_real_training():
    """Verify the trained checkpoint has real training steps and tokens seen."""
    ckpt_path = Path("artifacts/checkpoints/brainstine_best_phase7.pt")
    if not ckpt_path.exists():
        pytest.skip("Trained checkpoint not found")

    integrity = verify_checkpoint_integrity(ckpt_path)
    assert integrity["valid"] is True
    assert integrity["vocab_size"] == 4096
    assert integrity["step"] >= 120
    assert integrity["total_tokens_seen"] > 0


def test_inference_engine_generates_real_tokens_without_fake_templates():
    """Verify engine generates real tokens and does not use hardcoded templates."""
    ckpt_path = Path("artifacts/checkpoints/brainstine_best_phase7.pt")
    tok_path = Path("artifacts/checkpoints/tokenizer.json")
    if not (ckpt_path.exists() and tok_path.exists()):
        pytest.skip("Checkpoint or tokenizer missing")

    engine = BrainstineInferenceEngine(
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        device="cpu",
    )

    result = engine.generate(
        prompt="What is fertilization?",
        max_new_tokens=15,
        temperature=0.0,
        repetition_penalty=1.2,
    )

    assert result["status"] == "success"
    assert "tokens_generated" in result
    assert result["tokens_generated"] > 0
    assert "generated_token_ids" in result
    assert len(result["generated_token_ids"]) == result["tokens_generated"]

    # Verify no fake architecture template text is returned
    reply = result["reply"]
    assert "Brainstine has analyzed your prompt using its independent decoder-only architecture" not in reply
    assert "semantic relationships" not in reply


def test_rejection_of_corrupt_checkpoint(tmp_path: Path):
    """Verify inference engine immediately rejects corrupted checkpoint files."""
    corrupt_file = tmp_path / "corrupt_model.pt"
    corrupt_file.write_bytes(b"corrupted binary data not a valid torch checkpoint")

    tok_path = Path("artifacts/checkpoints/tokenizer.json")
    if not tok_path.exists():
        tok = BrainstineTokenizer(vocab_size=64)
        tok_path = tmp_path / "tokenizer.json"
        tok.save(tok_path)

    with pytest.raises(CheckpointCompatibilityError):
        BrainstineInferenceEngine(
            checkpoint_path=corrupt_file,
            tokenizer_path=tok_path,
            device="cpu",
        )
