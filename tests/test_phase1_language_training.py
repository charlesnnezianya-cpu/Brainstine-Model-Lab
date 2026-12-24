"""Phase 1 Foundational Language Model Neural Training Verification Tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    EpochBatchCursor,
    ShardedTokenDataset,
    TrainingConfig,
    build_document_ids,
    create_optimizer,
    create_scheduler,
    generate_tokens,
    load_model_from_checkpoint,
    prepare_causal_lm_batch,
    run_training_pipeline,
    save_checkpoint,
    train_step,
    validate_dataset_dir,
    verify_checkpoint_integrity,
)
from brainstine.generation_quality import analyze_generation_quality


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_forward_shapes_and_strict_causal_mask_isolation():
    torch.manual_seed(7)
    cfg = BrainstineConfig.tiny_debug(vocab_size=128)
    model = BrainstineLM(cfg)
    model.eval()

    x_a = torch.tensor([[2, 10, 20, 30, 40, 50, 3]], dtype=torch.long)
    x_b = torch.tensor([[2, 10, 20, 99, 88, 77, 3]], dtype=torch.long)

    with torch.no_grad():
        out_a = model(x_a)
        out_b = model(x_b)

    assert out_a.logits.shape == (1, 7, 128)
    assert torch.isfinite(out_a.logits).all()
    # Positions 0..2 cannot see future tokens at indices >= 3.
    assert torch.allclose(out_a.logits[:, :3, :], out_b.logits[:, :3, :], atol=1e-6)


def test_document_isolation_and_next_token_shift_masking():
    # Two documents in one sequence separated by EOS=3:
    # Tokens: [2, 10, 11, 3, 2, 20, 21, 3]
    seq = [[2, 10, 11, 3, 2, 20, 21, 3]]
    batch = prepare_causal_lm_batch(
        seq,
        pad_token_id=0,
        eos_token_id=3,
        mask_cross_document_targets=True,
    )
    assert batch.input_ids.tolist() == [[2, 10, 11, 3, 2, 20, 21]]
    assert batch.targets.tolist() == [[10, 11, 3, 0, 20, 21, 3]]
    doc_ids = build_document_ids(batch.input_ids, eos_token_id=3)
    assert doc_ids.tolist() == [[0, 0, 0, 0, 1, 1, 1]]


def test_real_gradient_backprop_weight_mutation_and_clipping():
    torch.manual_seed(19)
    cfg = BrainstineConfig.tiny_debug(vocab_size=96)
    model = BrainstineLM(cfg)
    optimizer = create_optimizer(model, learning_rate=2e-3, weight_decay=0.1)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    batch = prepare_causal_lm_batch(
        [[2, 12, 18, 25, 31, 44, 3], [2, 15, 22, 33, 41, 55, 3]],
        pad_token_id=0,
        eos_token_id=3,
        mask_cross_document_targets=True,
    )
    m1 = train_step(
        model,
        optimizer,
        batch.input_ids,
        batch.targets,
        batch.attention_mask,
        max_grad_norm=0.5,
        isolate_documents=True,
    )
    assert torch.isfinite(torch.tensor(m1.loss))
    assert torch.isfinite(torch.tensor(m1.grad_norm))
    assert m1.grad_norm > 0.0

    mutated = [k for k, v in model.state_dict().items() if not torch.equal(before[k], v)]
    assert len(mutated) > 0
    assert any("token_emb" in k for k in mutated)
    assert any(".attn." in k for k in mutated)
    assert any(".ffn." in k for k in mutated)


def test_checkpoint_strict_reload_parity_and_resume_determinism(tmp_path: Path):
    torch.manual_seed(23)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=10,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=1,
        max_steps=4,
    )
    model = BrainstineLM(cfg)
    opt = create_optimizer(model, learning_rate=tcfg.learning_rate)
    sched = create_scheduler(opt, tcfg)
    batch = prepare_causal_lm_batch([[2, 10, 12, 14, 16, 18, 3]], pad_token_id=0)

    train_step(model, opt, batch.input_ids, batch.targets, batch.attention_mask, scheduler=sched)
    ckpt = save_checkpoint(
        tmp_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        step=1,
        metrics={"train_loss": 4.0},
        name="phase1_test_ckpt",
    )
    integrity = verify_checkpoint_integrity(ckpt)
    assert integrity["valid"] is True

    reloaded, meta = load_model_from_checkpoint(ckpt, device="cpu")
    assert meta["step"] == 1
    model.eval()
    reloaded.eval()
    for (k1, p1), (k2, p2) in zip(model.named_parameters(), reloaded.named_parameters()):
        assert k1 == k2
        assert torch.equal(p1, p2)

    with torch.no_grad():
        l1 = model(batch.input_ids).logits
        l2 = reloaded(batch.input_ids).logits
    assert float((l1 - l2).abs().max().item()) == 0.0


def test_eos_generation_termination_and_repetition_controls():
    torch.manual_seed(11)
    cfg = BrainstineConfig.tiny_debug(vocab_size=64)
    model = BrainstineLM(cfg)
    model.eval()
    # Bias token_emb[3] (EOS) logits overwhelmingly high via final_norm bias:
    with torch.no_grad():
        model.token_emb.weight.zero_()
        model.token_emb.weight[3].fill_(5.0)
        model.final_norm.bias.fill_(1.0)
    out = generate_tokens(
        model,
        torch.tensor([[2, 10, 11]], dtype=torch.long),
        max_new_tokens=16,
        do_sample=False,
        eos_token_id=3,
        stop_on_eos=True,
    )
    assert out[0, -1].item() == 3
    assert out.shape[1] < 3 + 16

    gq = analyze_generation_quality("Water boils at 100 degrees Celsius at standard atmospheric pressure.")
    assert gq["has_repetition_loop"] is False
    assert gq["glued_long_word_count"] == 0


def test_curated_v3_corpus_tokenizer_and_zero_leakage_if_present():
    tok_path = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    shards_dir = REPO_ROOT / "data" / "corpus_v3_curated" / "shards"
    splits_dir = REPO_ROOT / "data" / "corpus_v3_curated" / "splits"
    if not (tok_path.is_file() and shards_dir.is_dir() and splits_dir.is_dir()):
        pytest.skip("corpus_v3_curated shards/splits not present on disk")

    tok = BrainstineTokenizer.load(tok_path)
    assert tok.vocab_size == 4096
    sample = "Conservation of energy: E = mc^2; UTF-8 test café 🌍."
    assert tok.decode(tok.encode(sample)) == sample

    val_rep = validate_dataset_dir(shards_dir, expected_vocab_size=tok.vocab_size, verify_checksums=False)
    assert val_rep["valid"] is True
    assert val_rep["splits"]["train"]["num_tokens"] > 1_000_000

    with ShardedTokenDataset(shards_dir, split="train", seq_len=64, expected_vocab_size=tok.vocab_size) as ds:
        cursor = EpochBatchCursor(ds, batch_size=2, seed=42, shuffle=True, mask_cross_document_targets=True)
        b = cursor.get_batch(1)
        assert b.input_ids.shape == (2, 64)
        assert b.targets.shape == (2, 64)

    split_hashes = {}
    for split in ("train", "val", "test"):
        fp = splits_dir / f"{split}_docs.jsonl"
        s = set()
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                txt = json.loads(ln).get("text", "")
                s.add(hashlib.sha256(" ".join(txt.lower().split()).encode("utf-8")).hexdigest())
        split_hashes[split] = s
    assert len(split_hashes["train"] & split_hashes["val"]) == 0
    assert len(split_hashes["train"] & split_hashes["test"]) == 0
    assert len(split_hashes["val"] & split_hashes["test"]) == 0


def test_phase1_runner_pipeline_end_to_end_resumption(tmp_path: Path):
    from brainstine import build_shards_from_doc_jsonl

    docs = [
        "Physics investigates matter, motion, forces, work, and conservation laws in physical systems.",
        "Mathematics develops proofs using algebra, geometry, calculus, and probability theory.",
        "Chemistry examines atoms, molecules, covalent bonds, reaction rates, and chemical equilibrium.",
        "Biology explores cellular respiration, photosynthesis, enzymes, genetics, and ecosystems.",
        "Computer science analyzes algorithms, complexity bounds, trees, graphs, and sorting methods.",
        "Astronomy observes stars, planets, orbits, galaxies, and electromagnetic radiation spectra.",
    ]
    tok = BrainstineTokenizer.train(docs, vocab_size=320, min_pair_freq=1)
    tok_path = tok.save(tmp_path / "tok.json")
    docs_jsonl = tmp_path / "docs.jsonl"
    docs_jsonl.write_text(
        "\n".join(json.dumps({"doc_id": f"d{i}", "source": "cc0", "license": "CC0-1.0", "language": "en", "text": t}) for i, t in enumerate(docs)) + "\n",
        encoding="utf-8",
    )
    shard_dir = tmp_path / "shards"
    build_shards_from_doc_jsonl(docs_jsonl, tok, shard_dir, tokens_per_shard=64, val_fraction=0.34, seed=42)

    mcfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=1,
        grad_accum_steps=1,
        max_steps=4,
        eval_interval=2,
        checkpoint_interval=2,
        log_interval=1,
        seed=42,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(tmp_path / "ckpts"),
        device="cpu",
        isolate_documents=True,
    )
    r1 = run_training_pipeline(mcfg, tcfg, stop_after_step=2)
    r2 = run_training_pipeline(mcfg, tcfg, resume_from="latest")
    assert r1.final_step == 2
    assert r2.start_step == 2
    assert r2.final_step == 4
    assert r2.final_val_metrics is not None
    assert r2.final_val_metrics["val_loss"] < r1.initial_val_metrics["val_loss"]


def test_continuation_reset_scheduler_preserves_weights_and_optimizer(tmp_path: Path):
    from brainstine import build_shards_from_doc_jsonl, find_latest_checkpoint, load_checkpoint

    docs = [
        "Thermodynamics studies heat, temperature, entropy, work, and energy transfer in closed systems.",
        "Linear algebra operates on vectors, matrices, eigenvalues, inner products, and orthogonal bases.",
        "Organic chemistry describes carbon chains, functional groups, stereochemistry, and synthesis routes.",
        "Genetics tracks DNA replication, transcription, translation, alleles, and Mendelian inheritance.",
        "Operating systems manage processes, threads, virtual memory, file systems, and scheduling queues.",
        "Economics evaluates supply, demand, elasticity, market equilibrium, and monetary policy effects.",
    ]
    tok = BrainstineTokenizer.train(docs, vocab_size=320, min_pair_freq=1)
    tok_path = tok.save(tmp_path / "tok_cont.json")
    docs_jsonl = tmp_path / "docs_cont.jsonl"
    docs_jsonl.write_text(
        "\n".join(
            json.dumps(
                {"doc_id": f"c{i}", "source": "cc0", "license": "CC0-1.0", "language": "en", "text": t}
            )
            for i, t in enumerate(docs)
        )
        + "\n",
        encoding="utf-8",
    )
    shard_dir = tmp_path / "shards_cont"
    build_shards_from_doc_jsonl(docs_jsonl, tok, shard_dir, tokens_per_shard=64, val_fraction=0.34, seed=42)

    mcfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    ckpt_dir = tmp_path / "ckpts_cont"
    tcfg_phase_a = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=1,
        grad_accum_steps=1,
        max_steps=2,
        eval_interval=2,
        checkpoint_interval=2,
        log_interval=1,
        seed=42,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(ckpt_dir),
        device="cpu",
        isolate_documents=True,
    )
    r_a = run_training_pipeline(mcfg, tcfg_phase_a)
    assert r_a.final_step == 2
    ckpt_a = find_latest_checkpoint(ckpt_dir)
    assert ckpt_a is not None
    model_a, _ = load_model_from_checkpoint(ckpt_a, device="cpu")
    params_a = {k: v.detach().clone() for k, v in model_a.named_parameters()}
    raw_a = load_checkpoint(ckpt_a, map_location="cpu")
    assert len(raw_a.get("optimizer_state_dict", {}).get("state", {})) > 0

    tcfg_phase_b = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=1,
        grad_accum_steps=1,
        max_steps=5,
        eval_interval=3,
        checkpoint_interval=3,
        log_interval=1,
        seed=42,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(ckpt_dir),
        device="cpu",
        isolate_documents=True,
    )
    r_b = run_training_pipeline(
        mcfg,
        tcfg_phase_b,
        resume_from=str(ckpt_a),
        reset_scheduler_on_resume=True,
    )
    assert r_b.start_step == 2
    assert r_b.final_step == 5
    ckpt_b = find_latest_checkpoint(ckpt_dir)
    assert ckpt_b is not None
    model_b, _ = load_model_from_checkpoint(ckpt_b, device="cpu")
    mutated = [k for k, v in model_b.named_parameters() if not torch.equal(params_a[k], v)]
    assert len(mutated) > 0
    raw_b = load_checkpoint(ckpt_b, map_location="cpu")
    sched_state = raw_b.get("scheduler_state_dict", {})
    assert sched_state.get("max_steps") == 3
    assert sched_state.get("current_step") == 3
    assert len(raw_b.get("optimizer_state_dict", {}).get("state", {})) > 0


def test_compute_corpus_coverage_unique_windows_epoch0(tmp_path: Path):
    from brainstine import build_shards_from_doc_jsonl
    from scripts.run_phase1_language_training import compute_corpus_coverage

    docs = [
        f"Subject {i}: neural language modeling studies token prediction, entropy, cross entropy loss, gradients, and generalization across unseen text."
        for i in range(12)
    ]
    tok = BrainstineTokenizer.train(docs, vocab_size=320, min_pair_freq=1)
    docs_jsonl = tmp_path / "train_docs.jsonl"
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    # Use all docs in train_docs.jsonl matching a single shard split.
    lines = [
        json.dumps(
            {
                "doc_id": f"d{i}",
                "source": "cc0_test",
                "subject": f"subj_{i % 3}",
                "license": "CC0-1.0",
                "language": "en",
                "text": t,
            }
        )
        for i, t in enumerate(docs)
    ]
    docs_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shard_dir = tmp_path / "shards"
    build_shards_from_doc_jsonl(docs_jsonl, tok, shard_dir, tokens_per_shard=128, val_fraction=0.25, seed=42)

    cov = compute_corpus_coverage(
        shard_dir,
        shard_dir / "splits",
        tok,
        max_micro_step=2,
        batch_size=2,
        seq_len=16,
        seed=42,
    )
    assert cov["micro_steps_executed"] == 2
    assert cov["epochs_started"] == 1
    assert cov["repeated_window_tokens"] == 0
    assert cov["unique_windows_seen"] == cov["window_draws"]
    assert cov["unique_documents_touched"] >= 1
    assert 1 <= cov["total_subjects"] <= 3


def test_evaluate_strided_split_bpb_deterministic(tmp_path: Path):
    from brainstine import build_shards_from_doc_jsonl
    from scripts.run_phase1_language_training import evaluate_strided_split_bpb

    docs = [
        "Astronomy tracks planetary orbits, ellipses, Kepler laws, gravity, stars, and nebulae across galaxies.",
        "Botany analyzes vascular tissue, xylem, phloem, stomata, chlorophyll, and cellular photosynthesis.",
        "History examines primary sources, chronology, trade routes, governance, diplomacy, and cultural change.",
        "Music theory covers scales, intervals, chords, counterpoint, cadence, rhythm, and harmonic progression.",
    ]
    tok = BrainstineTokenizer.train(docs, vocab_size=320, min_pair_freq=1)
    docs_jsonl = tmp_path / "docs_eval.jsonl"
    docs_jsonl.write_text(
        "\n".join(
            json.dumps(
                {"doc_id": f"e{i}", "source": "cc0", "license": "CC0-1.0", "language": "en", "text": t}
            )
            for i, t in enumerate(docs)
        )
        + "\n",
        encoding="utf-8",
    )
    shard_dir = tmp_path / "shards_eval"
    build_shards_from_doc_jsonl(docs_jsonl, tok, shard_dir, tokens_per_shard=128, val_fraction=0.5, seed=42)

    torch.manual_seed(5)
    model = BrainstineLM(BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size))
    r1 = evaluate_strided_split_bpb(model, shard_dir, "val", tok, seq_len=16, batch_size=2, max_batches=2)
    r2 = evaluate_strided_split_bpb(model, shard_dir, "val", tok, seq_len=16, batch_size=2, max_batches=2)
    assert r1 == r2
    assert r1["split"] == "val_strided"
    assert r1["tokens_evaluated"] > 0
    assert r1["bits_per_byte"] > 0.0
    assert r1["loss_nats"] > 0.0
    assert r1["perplexity"] > 1.0


def test_live_phase1_checkpoints_integrity_and_parity_if_present():
    ckpt_dir = REPO_ROOT / "checkpoints" / "phase1_lm"
    p400 = ckpt_dir / "step_000400_baseline.pt"
    pbest = ckpt_dir / "best_val.pt"
    pfinal = ckpt_dir / "final_phase1.pt"
    if not (p400.is_file() and pbest.is_file() and pfinal.is_file()):
        pytest.skip("live phase1_lm checkpoints not present on disk")

    i400 = verify_checkpoint_integrity(p400)
    ibest = verify_checkpoint_integrity(pbest)
    ifinal = verify_checkpoint_integrity(pfinal)
    assert i400["valid"] is True
    assert ibest["valid"] is True
    assert ifinal["valid"] is True

    m400, meta400 = load_model_from_checkpoint(p400, device="cpu")
    mbest, metabest = load_model_from_checkpoint(pbest, device="cpu")
    mbest_reload, _ = load_model_from_checkpoint(pbest, device="cpu")

    assert meta400["step"] == 400
    assert metabest["step"] > 400
    # Tied embeddings preserved
    assert mbest.lm_head.weight.data_ptr() == mbest.token_emb.weight.data_ptr()
    # Best val loss strictly improves over Step 400 baseline on the same eval protocol
    v400 = float(meta400["metrics"]["val_loss"])
    vbest = float(metabest["metrics"]["val_loss"])
    assert vbest < v400
    # Exact parameter and logit reload parity
    for (k1, t1), (k2, t2) in zip(mbest.named_parameters(), mbest_reload.named_parameters()):
        assert k1 == k2
        assert torch.equal(t1, t2)
    probe = torch.tensor([[2, 10, 20, 30, 40, 50]], dtype=torch.long)
    mbest.eval()
    mbest_reload.eval()
    with torch.no_grad():
        l1 = mbest(probe).logits
        l2 = mbest_reload(probe).logits
    assert float((l1 - l2).abs().max().item()) == 0.0
    # Step 400 -> Best actually mutated weights
    changed = sum(
        1 for (_, t1), (_, t2) in zip(m400.named_parameters(), mbest.named_parameters()) if not torch.equal(t1, t2)
    )
    assert changed == sum(1 for _ in mbest.named_parameters())

