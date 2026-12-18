"""End-to-end integration test uniting tokenizer, model, training, checkpointing, and generation."""

import json
from pathlib import Path

import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    ShardedTokenDataset,
    TrainingConfig,
    create_optimizer,
    create_scheduler,
    evaluate_batches,
    generate_text,
    load_checkpoint,
    load_model_from_checkpoint,
    prepare_sharded_dataset,
    save_checkpoint,
    train_accumulation_step,
)


def test_full_phase2_1_pipeline_end_to_end(tmp_path):
    torch.manual_seed(2026)
    corpus = [
        "Brainstine learns from scratch with its own weights.",
        "Causal self-attention hides future tokens during training.",
        "Checkpoints store weights, config, optimizer, and scheduler state safely.",
        "Unicode café, numbers 2026, and symbols! stay lossless.",
        "Sharded binary datasets stream directly from disk.",
    ]

    # 1. Train lossless byte-fallback tokenizer and reload.
    tok = BrainstineTokenizer.train(corpus, vocab_size=320, min_pair_freq=2)
    assert tok.byte_fallback is True
    tok_path = tok.save(tmp_path / "tokenizer.json")
    tok_reloaded = BrainstineTokenizer.load(tok_path)
    assert tok_reloaded.vocab_size == tok.vocab_size
    assert tok_reloaded.decode(tok_reloaded.encode("Unseen 🚀 日本語")) == "Unseen 🚀 日本語"

    # 2. Prepare sharded binary dataset and open via mmap.
    ds_dir = tmp_path / "dataset"
    prepare_sharded_dataset(
        corpus, tok_reloaded, ds_dir, tokens_per_shard=24, val_fraction=0.2, shuffle_docs=False
    )

    cfg = BrainstineConfig.tiny_debug(vocab_size=tok_reloaded.vocab_size)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=5e-3,
        min_learning_rate=5e-4,
        warmup_steps=2,
        grad_accum_steps=2,
        max_steps=6,
    )
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=tcfg.learning_rate)
    scheduler = create_scheduler(optimizer, tcfg)

    with ShardedTokenDataset(ds_dir, split="train", seq_len=tcfg.seq_len, expected_vocab_size=tok_reloaded.vocab_size) as train_ds:
        train_batches = list(train_ds.iter_batches(batch_size=tcfg.batch_size, shuffle=False))
    with ShardedTokenDataset(ds_dir, split="val", seq_len=tcfg.seq_len, expected_vocab_size=tok_reloaded.vocab_size) as val_ds:
        val_batches = list(val_ds.iter_batches(batch_size=tcfg.batch_size, shuffle=False))

    initial_val = evaluate_batches(model, val_batches)
    groups = [
        train_batches[i : i + tcfg.grad_accum_steps]
        for i in range(0, len(train_batches), tcfg.grad_accum_steps)
    ]

    # 3. Train 3 steps with warmup + cosine + grad accumulation, save v2 checkpoint.
    for step in range(3):
        train_accumulation_step(model, optimizer, groups[step % len(groups)], scheduler=scheduler)

    ckpt_path = save_checkpoint(
        checkpoint_dir=tmp_path / "ckpts",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=3,
        metrics={"val_loss": evaluate_batches(model, val_batches).loss},
        training_config=tcfg.to_dict(),
        name="integration_v2_step_3",
    )

    # 4. Resume into a fresh model + optimizer + scheduler and complete remaining steps.
    resumed = BrainstineLM(cfg)
    resumed_opt = create_optimizer(resumed, learning_rate=tcfg.learning_rate)
    resumed_sched = create_scheduler(resumed_opt, tcfg)
    meta = load_checkpoint(
        ckpt_path,
        model=resumed,
        optimizer=resumed_opt,
        scheduler=resumed_sched,
        restore_rng=True,
    )
    assert meta["format_version"] == 2
    assert meta["step"] == 3
    assert resumed_sched.current_step == 3

    for step in range(3, 6):
        train_accumulation_step(
            resumed, resumed_opt, groups[step % len(groups)], scheduler=resumed_sched
        )

    final_val = evaluate_batches(resumed, val_batches)
    assert final_val.loss < initial_val.loss

    # 5. Reload standalone for inference and confirm identical greedy output.
    final_ckpt = save_checkpoint(tmp_path / "ckpts", resumed, name="integration_v2_final", step=6)
    reloaded, _ = load_model_from_checkpoint(final_ckpt, device="cpu")
    resumed.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.equal(resumed(val_batches[0].input_ids).logits, reloaded(val_batches[0].input_ids).logits)

    gen_a = generate_text(resumed, tok_reloaded, "Brainstine", max_new_tokens=8, do_sample=False)
    gen_b = generate_text(reloaded, tok_reloaded, "Brainstine", max_new_tokens=8, do_sample=False)
    assert gen_a == gen_b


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
