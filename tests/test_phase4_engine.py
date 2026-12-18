"""Comprehensive Phase 4 tests for training engine, AMP fallback, evaluation, leakage checks, recovery, CLI, and CC0 pilot."""

import json
from pathlib import Path

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    CheckpointCompatibilityError,
    CleaningConfig,
    DatasetError,
    DatasetRegistry,
    DatasetSource,
    DeduplicationConfig,
    EpochBatchCursor,
    ShardedTokenDataset,
    TrainingConfig,
    build_shards_from_doc_jsonl,
    build_tokenizer_metadata,
    check_split_leakage,
    clean_corpus_stream,
    create_optimizer,
    create_scheduler,
    deduplicate_corpus_stream,
    evaluate_batches,
    evaluate_dataset_quality,
    evaluate_step,
    get_memory_stats,
    import_dataset_file,
    iter_jsonl_records,
    load_checkpoint,
    prepare_causal_lm_batch,
    prepare_sharded_dataset_from_splits,
    resolve_amp_settings,
    run_training_loop,
    run_training_pipeline,
    save_checkpoint,
    save_quality_report,
    train_accumulation_step,
    validate_dataset_dir,
    verify_checkpoint_integrity,
)
from brainstine.train_cli import main as train_cli_main


def _build_small_dataset(tmp_path: Path, vocab_size: int = 320):
    docs = [
        "Linear algebra uses matrices and eigenvalues for transformations.",
        "Calculus computes derivatives and integrals of continuous functions.",
        "Probability measures uncertainty with values between zero and one.",
        "Classical mechanics relates force, mass, and acceleration clearly.",
        "Thermodynamics tracks heat, work, temperature, and system entropy.",
        "Chemistry studies atoms, molecules, bonding, and reactions cleanly.",
        "Biology explores cells, DNA, genetics, and photosynthesis cycles.",
        "Algorithms analyze time complexity and space usage carefully.",
    ]
    tok = BrainstineTokenizer.train(docs, vocab_size=vocab_size, min_pair_freq=2)
    src_jsonl = tmp_path / "docs.jsonl"
    src_jsonl.write_text(
        "\n".join(json.dumps({"doc_id": f"d{i}", "source": "test_cc0", "license": "CC0-1.0", "language": "en", "text": t}) for i, t in enumerate(docs)) + "\n",
        encoding="utf-8",
    )
    shard_dir = tmp_path / "shards"
    build_shards_from_doc_jsonl(src_jsonl, tok, shard_dir, tokens_per_shard=48, val_fraction=0.25, seed=42)
    tok_path = tok.save(tmp_path / "tokenizer.json")
    return tok, tok_path, shard_dir


def test_training_config_phase4_fields_validation_and_json_roundtrip(tmp_path):
    cfg = TrainingConfig(
        batch_size=4,
        seq_len=32,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=2,
        grad_accum_steps=2,
        max_steps=10,
        eval_interval=5,
        checkpoint_interval=5,
        log_interval=2,
        device="cpu",
        mixed_precision="auto",
        isolate_documents=True,
        dataset_dir="./shards",
        train_manifest="./shards/manifest_train.json",
        val_manifest="./shards/manifest_val.json",
        tokenizer_path="./tokenizer.json",
        checkpoint_dir="./ckpts",
    )
    saved = cfg.save(tmp_path / "tcfg.json")
    loaded = TrainingConfig.load(saved)
    assert loaded == cfg

    with pytest.raises(ValueError, match="mixed_precision"):
        TrainingConfig(mixed_precision="fp8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="log_interval"):
        TrainingConfig(log_interval=-1)
    with pytest.raises(ValueError, match="eval_interval"):
        TrainingConfig(eval_interval=-1)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        TrainingConfig(checkpoint_interval=-1)
    with pytest.raises(ValueError, match="betas"):
        TrainingConfig(betas=(1.2, 0.9))


def test_resolve_amp_settings_and_memory_stats_cpu_fallback():
    for mode in ("none", "auto", "fp16", "bf16"):
        amp = resolve_amp_settings("cpu", mode)
        assert amp.resolved_mode == "fp32"
        assert amp.enabled is False
        assert amp.use_scaler is False
        if mode != "none":
            assert amp.fallback_reason is not None

    mem = get_memory_stats("cpu")
    assert mem["device"] == "cpu"
    assert mem["allocated_mib"] is None
    assert mem["peak_allocated_mib"] is None


def test_evaluate_accuracy_and_isolate_documents_through_training_loop():
    torch.manual_seed(101)
    cfg = BrainstineConfig.tiny_debug(vocab_size=48)
    model = BrainstineLM(cfg)
    # Two concatenated documents separated by EOS=3 inside a single sequence.
    batch = prepare_causal_lm_batch([[2, 10, 11, 3, 2, 20, 21, 3]], pad_token_id=0)

    ev_plain = evaluate_step(model, batch.input_ids, batch.targets, batch.attention_mask, isolate_documents=False)
    ev_iso = evaluate_step(model, batch.input_ids, batch.targets, batch.attention_mask, isolate_documents=True)
    assert 0.0 <= ev_plain.accuracy <= 1.0
    assert 0.0 <= ev_iso.accuracy <= 1.0
    assert ev_iso.loss != pytest.approx(ev_plain.loss, abs=1e-6)
    assert ev_iso.tokens_per_sec > 0.0

    # Verify run_training_loop passes isolate_documents=True into evaluate_batches!
    opt = create_optimizer(model, learning_rate=1e-3)
    tcfg = TrainingConfig(batch_size=1, seq_len=8, max_steps=1, eval_interval=1, log_interval=1, isolate_documents=True)
    logged = []
    evals = []
    history = run_training_loop(
        model=model,
        optimizer=opt,
        batch_provider=lambda _i: batch,
        config=tcfg,
        eval_batches=[batch],
        on_log=lambda step, m: logged.append((step, m.tokens_per_sec, m.precision)),
        on_eval=lambda step, m: evals.append((step, m.loss, m.accuracy)),
    )
    assert len(history) == 1
    assert history[0].step_time_sec > 0.0
    assert history[0].tokens_per_sec > 0.0
    assert logged[0][0] == 1 and logged[0][2] == "fp32"
    # Eval right after step 1 must match evaluate_batches(..., isolate_documents=True).
    expected_after = evaluate_batches(model, [batch], isolate_documents=True)
    assert evals[0][1] == pytest.approx(expected_after.loss, abs=1e-6)
    assert evals[0][2] == pytest.approx(expected_after.accuracy, abs=1e-6)


class _DummyScaler:
    """Minimal stateful scaler double to verify checkpoint save/restore without requiring CUDA."""

    def __init__(self, scale: float = 1024.0) -> None:
        self._scale = scale

    def is_enabled(self) -> bool:
        return True

    def state_dict(self):
        return {"scale": self._scale, "growth_factor": 2.0}

    def load_state_dict(self, state):
        self._scale = float(state["scale"])


def test_checkpoint_saves_scaler_tokenizer_dataset_metadata_and_verifies_integrity(tmp_path):
    cfg = BrainstineConfig.tiny_debug(vocab_size=320)
    model = BrainstineLM(cfg)
    tok = BrainstineTokenizer(vocab_size=320, byte_fallback=True)
    tok_meta = build_tokenizer_metadata(tok)
    scaler = _DummyScaler(scale=2048.0)

    ckpt_path = save_checkpoint(
        tmp_path,
        model=model,
        scaler=scaler,
        step=2,
        tokenizer_metadata=tok_meta,
        dataset_metadata={"dataset_dir": "shards"},
        name="meta_ckpt",
    )
    integrity = verify_checkpoint_integrity(ckpt_path)
    assert integrity["valid"] is True
    assert integrity["has_scaler_state"] is True
    assert integrity["has_tokenizer_metadata"] is True
    assert integrity["has_dataset_metadata"] is True

    restored_scaler = _DummyScaler(scale=1.0)
    load_checkpoint(ckpt_path, model=model, scaler=restored_scaler, expected_tokenizer_metadata=tok_meta)
    assert restored_scaler._scale == 2048.0

    # Reject tokenizer mismatch cleanly.
    bad_tok = {**tok_meta, "vocab_size": 300}
    with pytest.raises(CheckpointCompatibilityError, match="tokenizer metadata"):
        load_checkpoint(ckpt_path, model=model, expected_tokenizer_metadata=bad_tok)

    # Detect non-finite NaN weights cleanly.
    with torch.no_grad():
        model.token_emb.weight[0, 0] = float("nan")
    nan_ckpt = save_checkpoint(tmp_path, model=model, step=3, name="nan_ckpt")
    with pytest.raises(CheckpointCompatibilityError, match="non-finite"):
        verify_checkpoint_integrity(nan_ckpt)


def test_check_split_leakage_passes_clean_and_catches_duplicates(tmp_path):
    _, _, shard_dir = _build_small_dataset(tmp_path)
    clean_rep = check_split_leakage(shard_dir, ngram_size=8, fail_on_doc_overlap=True)
    assert clean_rep["doc_hash_check_performed"] is True
    assert clean_rep["doc_overlap_count"] == 0
    assert clean_rep["leakage_detected"] is False

    # Inject duplicate doc into val_docs.jsonl to confirm leakage detector catches it.
    train_docs = (shard_dir / "splits" / "train_docs.jsonl").read_text(encoding="utf-8").splitlines()
    val_path = shard_dir / "splits" / "val_docs.jsonl"
    val_path.write_text(val_path.read_text(encoding="utf-8") + train_docs[0] + "\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="Data leakage detected"):
        check_split_leakage(shard_dir, ngram_size=8, fail_on_doc_overlap=True)

    soft_rep = check_split_leakage(shard_dir, ngram_size=8, fail_on_doc_overlap=False)
    assert soft_rep["leakage_detected"] is True
    assert soft_rep["doc_overlap_count"] == 1


def test_epoch_batch_cursor_deterministic_random_access(tmp_path):
    tok, _, shard_dir = _build_small_dataset(tmp_path)
    with ShardedTokenDataset(shard_dir, split="train", seq_len=12, expected_vocab_size=tok.vocab_size) as ds:
        cursor_a = EpochBatchCursor(ds, batch_size=2, seed=7, shuffle=True)
        cursor_b = EpochBatchCursor(ds, batch_size=2, seed=7, shuffle=True)
        seq_batches = [cursor_a.get_batch(i) for i in range(1, 6)]
        # Jumping straight to step 4 and 5 must match sequential traversal identically.
        assert torch.equal(cursor_b.get_batch(4).input_ids, seq_batches[3].input_ids)
        assert torch.equal(cursor_b.get_batch(5).targets, seq_batches[4].targets)
        assert cursor_b.epoch_for_micro_step(1) == 0


def test_resumed_pipeline_matches_uninterrupted_run(tmp_path):
    tok, tok_path, shard_dir = _build_small_dataset(tmp_path)
    model_cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)

    uninterrupted_dir = tmp_path / "run_full"
    resumed_dir = tmp_path / "run_resumed"

    base_tcfg = dict(
        batch_size=2,
        seq_len=16,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=2,
        grad_accum_steps=2,
        max_steps=6,
        eval_interval=3,
        checkpoint_interval=3,
        log_interval=1,
        seed=99,
        dataset_dir=str(shard_dir),
        train_manifest=str(shard_dir / "manifest_train.json"),
        val_manifest=str(shard_dir / "manifest_val.json"),
        tokenizer_path=str(tok_path),
        device="cpu",
        mixed_precision="auto",
        isolate_documents=True,
    )

    full_res = run_training_pipeline(
        model_cfg,
        TrainingConfig(**base_tcfg, checkpoint_dir=str(uninterrupted_dir)),
    )
    assert full_res.resolved_precision == "fp32"
    assert full_res.fallback_reason is not None
    assert full_res.final_step == 6
    assert full_res.final_val_metrics is not None
    assert full_res.final_val_metrics["val_loss"] < full_res.initial_val_metrics["val_loss"]

    # Split run: pause cleanly after step 3 of the 6-step schedule, then resume 4..6 from 'latest'.
    part1_res = run_training_pipeline(
        model_cfg,
        TrainingConfig(**base_tcfg, checkpoint_dir=str(resumed_dir)),
        stop_after_step=3,
    )
    assert part1_res.final_step == 3

    part2_res = run_training_pipeline(
        model_cfg,
        TrainingConfig(**base_tcfg, checkpoint_dir=str(resumed_dir)),
        resume_from="latest",
    )
    assert part2_res.start_step == 3
    assert part2_res.final_step == 6
    assert part2_res.total_micro_steps == full_res.total_micro_steps
    assert part2_res.final_epoch == full_res.final_epoch
    assert part2_res.total_non_pad_tokens_seen == full_res.total_non_pad_tokens_seen

    m_full = BrainstineLM(model_cfg)
    m_resumed = BrainstineLM(model_cfg)
    load_checkpoint(full_res.latest_checkpoint, model=m_full)
    load_checkpoint(part2_res.latest_checkpoint, model=m_resumed)

    for (name, p1), (_, p2) in zip(m_full.named_parameters(), m_resumed.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-5), f"Mismatch in {name} after resume"


def test_train_cli_commands_end_to_end(tmp_path):
    tok, tok_path, shard_dir = _build_small_dataset(tmp_path)
    ckpt_dir = tmp_path / "cli_ckpts"

    assert train_cli_main(["check-device", "--device", "cpu"]) == 0
    assert train_cli_main(["check-leakage", "--dataset-dir", str(shard_dir), "--ngram-size", "8"]) == 0
    assert (
        train_cli_main(
            [
                "train",
                "--preset",
                "tiny_debug",
                "--vocab-size",
                str(tok.vocab_size),
                "--dataset-dir",
                str(shard_dir),
                "--tokenizer",
                str(tok_path),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--batch-size",
                "2",
                "--seq-len",
                "16",
                "--max-steps",
                "2",
                "--eval-interval",
                "2",
                "--checkpoint-interval",
                "2",
                "--log-interval",
                "1",
                "--device",
                "cpu",
                "--isolate-documents",
            ]
        )
        == 0
    )
    ckpt = ckpt_dir / "brainstine_step_000002.pt"
    assert ckpt.is_file()
    assert train_cli_main(["verify-checkpoint", "--checkpoint", str(ckpt)]) == 0


def test_real_cc0_pilot_corpus_12_stage_end_to_end(tmp_path):
    pilot_path = Path(__file__).resolve().parent.parent / "data" / "pilot" / "brainstine_edu_pilot_cc0.jsonl"
    assert pilot_path.is_file()

    reg = DatasetRegistry()
    src = DatasetSource(
        name="brainstine_edu_pilot_cc0",
        source_url="file://data/pilot/brainstine_edu_pilot_cc0.jsonl",
        license="CC0-1.0",
        attribution="Original CC0-1.0 educational pilot corpus authored for Brainstine Model Lab.",
        language="en",
        download_date="2026-12-18",
        version="1.0",
        source_type="public_domain",
        local_path=str(pilot_path),
    )
    reg.register(src)
    reg.save(tmp_path / "registry.json")

    staged = tmp_path / "staged.jsonl"
    cleaned = tmp_path / "cleaned.jsonl"
    deduped = tmp_path / "deduped.jsonl"
    imp = import_dataset_file(pilot_path, staged, source=src)
    cln = clean_corpus_stream(staged, cleaned, config=CleaningConfig())
    dup = deduplicate_corpus_stream(cleaned, deduped, config=DeduplicationConfig())
    assert imp.records_read == 48
    assert imp.empty_records == 1
    assert dup.exact_duplicates == 1
    assert dup.kept == 46

    tok = BrainstineTokenizer.train((r["text"] for r in iter_jsonl_records(deduped)), vocab_size=512, min_pair_freq=2)
    tok_path = tok.save(tmp_path / "tokenizer.json")
    rep = evaluate_dataset_quality(deduped, tokenizer=tok, import_stats=imp, cleaning_stats=cln, dedup_stats=dup)
    save_quality_report(rep, tmp_path / "reports")

    shard_dir = tmp_path / "shards"
    info = build_shards_from_doc_jsonl(deduped, tok, shard_dir, tokens_per_shard=256, val_fraction=0.2, seed=42, registry=reg)
    assert info["overlap_documents"] == 0
    val_rep = validate_dataset_dir(shard_dir, expected_vocab_size=tok.vocab_size)
    assert val_rep["valid"] is True

    mcfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=24,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=1,
        grad_accum_steps=2,
        max_steps=4,
        eval_interval=2,
        checkpoint_interval=2,
        log_interval=1,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(tmp_path / "ckpts"),
        device="cpu",
        mixed_precision="none",
        isolate_documents=True,
    )
    res1 = run_training_pipeline(mcfg, TrainingConfig.from_dict({**tcfg.to_dict(), "max_steps": 2}))
    res2 = run_training_pipeline(mcfg, tcfg, resume_from="latest")
    assert res2.start_step == 2 and res2.final_step == 4
    assert res2.final_val_metrics["val_loss"] < res1.initial_val_metrics["val_loss"]


def test_phase4_colab_notebook_has_all_13_sections():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "brainstine_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell["source"]) for cell in data["cells"])
    assert "Phase 4 Training & GPU Pilot Workbench" in source
    for num in range(1, 14):
        assert f"# Section {num}:" in source
