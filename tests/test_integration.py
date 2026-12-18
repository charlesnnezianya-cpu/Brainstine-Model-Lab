"""End-to-end integration test uniting tokenizer, model, training, checkpointing, and generation."""

import json
from pathlib import Path

import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    create_optimizer,
    evaluate_step,
    generate_text,
    load_model_from_checkpoint,
    prepare_causal_lm_batch,
    save_checkpoint,
    train_step,
)


def test_full_phase2_pipeline_end_to_end(tmp_path):
    torch.manual_seed(2026)
    corpus = [
        "Brainstine learns from scratch with its own weights.",
        "Causal self-attention hides future tokens during training.",
        "Checkpoints store weights, config, and optimizer state safely.",
    ]

    # 1. Train and reload tokenizer.
    tok = BrainstineTokenizer.train(corpus, vocab_size=128, min_pair_freq=2)
    tok_path = tok.save(tmp_path / "tokenizer.json")
    tok_reloaded = BrainstineTokenizer.load(tok_path)
    assert tok_reloaded.vocab_size == tok.vocab_size

    # 2. Initialize model from random weights.
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok_reloaded.vocab_size)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=5e-3)

    # 3. Prepare shifted next-token batch and evaluate initial loss.
    seqs = [tok_reloaded.encode(line, add_bos=True, add_eos=True) for line in corpus]
    batch = prepare_causal_lm_batch(
        seqs,
        pad_token_id=tok_reloaded.pad_token_id,
        max_seq_len=cfg.context_length,
    )
    initial_eval = evaluate_step(model, batch.input_ids, batch.targets, batch.attention_mask)

    # 4. Run tiny training steps and confirm loss drops.
    for _ in range(12):
        step_metrics = train_step(
            model, optimizer, batch.input_ids, batch.targets, batch.attention_mask
        )
    after_eval = evaluate_step(model, batch.input_ids, batch.targets, batch.attention_mask)
    assert step_metrics.loss >= 0.0
    assert after_eval.loss < initial_eval.loss

    # 5. Save checkpoint and reload into a fresh instance.
    ckpt_path = save_checkpoint(
        checkpoint_dir=tmp_path / "ckpts",
        model=model,
        optimizer=optimizer,
        step=12,
        metrics={"eval_loss": after_eval.loss},
        name="integration_step_12",
    )
    restored, meta = load_model_from_checkpoint(ckpt_path, device="cpu")
    assert meta["step"] == 12

    # 6. Verify identical logits & identical greedy text generation.
    model.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.equal(model(batch.input_ids).logits, restored(batch.input_ids).logits)

    gen_orig = generate_text(model, tok_reloaded, "Brainstine", max_new_tokens=8, do_sample=False)
    gen_restored = generate_text(
        restored, tok_reloaded, "Brainstine", max_new_tokens=8, do_sample=False
    )
    assert gen_orig == gen_restored


def test_colab_notebook_is_valid_json_and_references_no_external_apis():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "brainstine_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
    all_source = "\n".join("".join(cell["source"]) for cell in data["cells"])
    assert "drive.mount" in all_source
    assert "google.colab" in all_source
    assert "API_KEY" not in all_source
    assert "openai" not in all_source.lower()
    assert "gemini" not in all_source.lower()
