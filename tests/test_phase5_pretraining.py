"""Phase 5 automated tests for base-model pretraining, integrity checks, recovery, metrics, and gating.

CPU tests run unconditionally; real CUDA GPU verification tests are strictly
separated with ``skipif(not torch.cuda.is_available())`` so GPU behavior is never
fabricated on CPU.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    CleaningConfig,
    DatasetError,
    DatasetRegistry,
    DatasetSource,
    DeduplicationConfig,
    LicensingError,
    PretrainingStageSpec,
    TrainingConfig,
    TrainingInstabilityError,
    analyze_training_health,
    build_shards_from_doc_jsonl,
    clean_corpus_stream,
    deduplicate_corpus_stream,
    evaluate_stage_c_readiness,
    generate_synthetic_dataset,
    import_dataset_file,
    iter_jsonl_records,
    load_checkpoint,
    run_pretraining_stage,
    run_staged_pretraining,
    run_training_pipeline,
    verify_checkpoint_integrity,
    verify_pretraining_dataset,
)
from brainstine.train_cli import main as train_cli_main


def _prepare_licensed_corpus(tmp_path: Path, vocab_size: int = 360):
    docs = [
        "Astronomy investigates stars, planets, galaxies, orbits, and gravitational motion across spacetime.",
        "Ecology examines food webs, nutrient cycles, biodiversity, and interactions inside ecosystems.",
        "Geology studies plate tectonics, minerals, sedimentary rocks, volcanoes, and Earth history.",
        "Microbiology explores bacteria, archaea, fungi, cellular membranes, and metabolic pathways.",
        "Optics analyzes reflection, refraction, diffraction, lenses, and electromagnetic wave propagation.",
        "Statistics quantifies distributions, variance, sampling error, confidence intervals, and hypothesis tests.",
        "Economics evaluates supply, demand, opportunity cost, productivity, and price stability.",
        "Thermodynamics governs energy conservation, heat transfer, entropy growth, and thermal equilibrium.",
        "Botany studies roots, stems, photosynthesis in chloroplasts, vascular tissues, and seed dispersal.",
        "Geometry formalizes points, lines, angles, triangles, circles, areas, and spatial transformations.",
    ]
    raw_jsonl = tmp_path / "licensed_edu.jsonl"
    raw_jsonl.write_text(
        "\n".join(json.dumps({"text": t}) for t in docs) + "\n",
        encoding="utf-8",
    )

    reg = DatasetRegistry()
    src = DatasetSource(
        name="phase5_test_cc0",
        source_url="file://tests/licensed_edu.jsonl",
        license="CC0-1.0",
        attribution="Test-only CC0-1.0 educational sentences authored for Brainstine Phase 5 verification.",
        language="en",
        download_date="2026-12-18",
        version="1.0",
        source_type="public_domain",
        local_path=str(raw_jsonl),
    )
    reg.register(src)
    reg_path = reg.save(tmp_path / "registry.json")

    staged = tmp_path / "staged.jsonl"
    cleaned = tmp_path / "cleaned.jsonl"
    deduped = tmp_path / "deduped.jsonl"
    import_dataset_file(raw_jsonl, staged, source=src)
    clean_corpus_stream(staged, cleaned, config=CleaningConfig())
    deduplicate_corpus_stream(cleaned, deduped, config=DeduplicationConfig())

    tok = BrainstineTokenizer.train(
        (r["text"] for r in iter_jsonl_records(deduped)),
        vocab_size=vocab_size,
        min_pair_freq=2,
    )
    tok_path = tok.save(tmp_path / "tokenizer.json")
    shard_dir = tmp_path / "shards"
    build_shards_from_doc_jsonl(
        deduped,
        tok,
        shard_dir,
        tokens_per_shard=64,
        val_fraction=0.2,
        seed=42,
        registry=reg,
    )
    return tok, tok_path, reg, reg_path, shard_dir


def test_pretraining_dataset_verification_and_invalid_dataset_rejection(tmp_path):
    tok, _, reg, _, shard_dir = _prepare_licensed_corpus(tmp_path)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)

    audit = verify_pretraining_dataset(
        dataset_dir=shard_dir,
        tokenizer=tok,
        model_config=cfg,
        registry=reg,
        require_documented_permissions=True,
    )
    assert audit["verified"] is True
    assert audit["train_tokens"] > 0 and audit["val_tokens"] > 0
    assert audit["document_isolation_ready"] is True
    assert audit["permissions"]["licenses"] == ["CC0-1.0"]

    # Reject vocab mismatch cleanly.
    wrong_cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size + 10)
    with pytest.raises(DatasetError, match="vocab_size"):
        verify_pretraining_dataset(shard_dir, tokenizer=tok, model_config=wrong_cfg)

    # Reject undocumented dataset licenses when strict permissions are required.
    synth_dir = tmp_path / "synth_undocumented"
    generate_synthetic_dataset(synth_dir, vocab_size=64, num_train_tokens=64, num_val_tokens=32)
    with pytest.raises((LicensingError, DatasetError)):
        verify_pretraining_dataset(
            synth_dir,
            require_documented_permissions=True,
            require_eos_boundaries=False,
        )

    # Reject stale v2 or mismatched vocab_sha256 shard manifests cleanly.
    manifest_file = shard_dir / "manifest.json"
    orig_manifest = manifest_file.read_text(encoding="utf-8")
    stale_payload = json.loads(orig_manifest)
    stale_payload["tokenizer"]["format_version"] = 2
    stale_payload["tokenizer"]["special_tokens"] = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
    manifest_file.write_text(json.dumps(stale_payload, indent=2), encoding="utf-8")
    with pytest.raises(DatasetError, match="format_version|special_tokens"):
        verify_pretraining_dataset(shard_dir, tokenizer=tok, model_config=cfg, verify_checksums=False)

    bad_sha_payload = json.loads(orig_manifest)
    bad_sha_payload["tokenizer"]["vocab_sha256"] = "f" * 64
    manifest_file.write_text(json.dumps(bad_sha_payload, indent=2), encoding="utf-8")
    with pytest.raises(DatasetError, match="vocab_sha256"):
        verify_pretraining_dataset(shard_dir, tokenizer=tok, model_config=cfg, verify_checksums=False)
    manifest_file.write_text(orig_manifest, encoding="utf-8")

    # Reject corrupt / checksum-mismatched shard cleanly.
    shard_file = shard_dir / "train_0000.bin"
    raw = bytearray(shard_file.read_bytes())
    raw[-1] ^= 0xFF
    shard_file.write_bytes(bytes(raw))
    with pytest.raises(DatasetError, match="Checksum mismatch|Corrupt token ID"):
        verify_pretraining_dataset(shard_dir, tokenizer=tok, model_config=cfg, verify_checksums=True)


def test_pretraining_initialization_step_gradients_validation_and_metric_logging(tmp_path):
    tok, tok_path, reg, _, shard_dir = _prepare_licensed_corpus(tmp_path)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    ckpt_dir = tmp_path / "ckpts"

    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=4e-3,
        min_learning_rate=4e-4,
        warmup_steps=2,
        grad_accum_steps=2,
        max_steps=6,
        eval_interval=3,
        checkpoint_interval=3,
        log_interval=1,
        seed=123,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(ckpt_dir),
        device="cpu",
        mixed_precision="none",
        isolate_documents=True,
    )

    res = run_training_pipeline(cfg, tcfg, tokenizer=tok)
    assert res.final_step == 6
    assert res.stop_reason == "max_steps_reached"
    assert res.total_non_pad_tokens_seen > 0
    assert len(res.train_history) == 6
    assert all("tokens_processed" in rec for rec in res.train_history)
    assert res.train_history[-1]["tokens_processed"] == res.total_non_pad_tokens_seen
    assert res.final_val_metrics is not None
    assert res.final_val_metrics["val_loss"] < res.initial_val_metrics["val_loss"]
    assert res.health_report["stable"] is True
    assert len(res.checkpoint_history) == 2

    # Confirm metrics JSONL and summary JSON exist and parse cleanly.
    log_lines = Path(res.metrics_log_path).read_text(encoding="utf-8").splitlines()
    assert len(log_lines) >= 6
    events = [json.loads(line) for line in log_lines]
    assert any(e["event"] == "train_step" for e in events)
    assert any(e["event"] == "eval" for e in events)
    assert Path(res.summary_path).is_file()


def test_token_budget_stopping_and_health_diagnostics(tmp_path):
    tok, tok_path, _, _, shard_dir = _prepare_licensed_corpus(tmp_path)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    ckpt_dir = tmp_path / "budget_ckpts"

    # With batch_size=2, seq_len=16 -> <= 32 non-pad tokens/step; max_tokens=50 must stop around step 2.
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=1,
        grad_accum_steps=1,
        max_steps=20,
        max_tokens=50,
        eval_interval=10,
        checkpoint_interval=10,
        log_interval=1,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(ckpt_dir),
        device="cpu",
        isolate_documents=True,
    )
    res = run_training_pipeline(cfg, tcfg, tokenizer=tok)
    assert res.stop_reason == "token_budget_reached"
    assert res.final_step < 20
    assert res.total_non_pad_tokens_seen == 50
    assert res.latest_checkpoint is not None
    integrity = verify_checkpoint_integrity(res.latest_checkpoint)
    assert integrity["valid"] is True
    assert integrity["total_tokens_seen"] == 50

    ckpt_meta = load_checkpoint(res.latest_checkpoint)
    ds_meta = ckpt_meta.get("dataset_metadata", {})
    assert ds_meta.get("manifest_sha256")
    assert ds_meta.get("shard_sha256s", {}).get("train")

    # Health monitor detects NaN and consecutive val_loss overfitting cleanly.
    nan_health = analyze_training_health(
        [{"step": 1, "loss": float("nan"), "grad_norm": 1.0}],
        [],
        {"leakage_detected": False},
    )
    assert nan_health["non_finite_detected"] is True
    assert nan_health["stable"] is False

    overfit_health = analyze_training_health(
        [{"step": 1, "loss": 5.0, "grad_norm": 1.0}, {"step": 2, "loss": 3.0, "grad_norm": 1.0}],
        [{"step": 0, "val_loss": 4.0}, {"step": 1, "val_loss": 4.3}, {"step": 2, "val_loss": 4.7}],
        {"leakage_detected": False},
    )
    assert overfit_health["overfitting_detected"] is True
    assert overfit_health["stable"] is False


def test_interrupted_pretraining_checkpoint_restoration_matches_exact_step_and_tokens(tmp_path):
    tok, tok_path, reg, _, shard_dir = _prepare_licensed_corpus(tmp_path)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)

    spec_p1 = PretrainingStageSpec(
        stage_id="stage_b_pilot",
        description="Part 1",
        max_steps=6,
        batch_size=2,
        seq_len=16,
        grad_accum_steps=1,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=2,
        eval_interval=3,
        checkpoint_interval=3,
        log_interval=1,
        stop_after_step=3,
    )
    ckpt_dir = tmp_path / "recover_ckpts"
    rep1, _ = run_pretraining_stage(
        spec_p1, cfg, shard_dir, ckpt_dir, tokenizer=tok, tokenizer_path=tok_path, registry=reg
    )
    assert rep1.status == "paused"
    assert rep1.final_step == 3
    assert rep1.checkpoint_integrity is not None
    assert rep1.checkpoint_integrity["has_optimizer_state"] is True
    assert rep1.checkpoint_integrity["has_scheduler_state"] is True
    assert rep1.checkpoint_integrity["has_rng_state"] is True

    spec_p2 = PretrainingStageSpec(**{**spec_p1.to_dict(), "stop_after_step": None, "resume_from": "latest"})
    rep2, _ = run_pretraining_stage(
        spec_p2, cfg, shard_dir, ckpt_dir, tokenizer=tok, tokenizer_path=tok_path, registry=reg
    )
    assert rep2.status == "completed"
    assert rep2.start_step == 3
    assert rep2.final_step == 6
    assert rep2.tokens_processed_total > rep1.tokens_processed_total
    assert len(rep2.checkpoint_history) == 2

    m_loaded = BrainstineLM(cfg)
    meta = load_checkpoint(rep2.latest_checkpoint, model=m_loaded)
    assert meta["step"] == 6
    assert meta["total_tokens_seen"] == rep2.tokens_processed_total


def test_controlled_staged_pretraining_gate_and_cli_execution(tmp_path):
    tok, tok_path, reg, reg_path, shard_dir = _prepare_licensed_corpus(tmp_path)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    work_dir = tmp_path / "staged_run"

    report = run_staged_pretraining(
        model_config=cfg,
        dataset_dir=shard_dir,
        work_dir=work_dir,
        tokenizer=tok,
        tokenizer_path=tok_path,
        registry=reg,
        device="cpu",
        stage_a=PretrainingStageSpec(
            stage_id="stage_a_smoke",
            description="Smoke",
            max_steps=2,
            batch_size=2,
            seq_len=16,
            eval_interval=2,
            checkpoint_interval=2,
        ),
        stage_b=PretrainingStageSpec(
            stage_id="stage_b_pilot",
            description="Pilot",
            max_steps=6,
            max_tokens=400,
            batch_size=2,
            seq_len=16,
            eval_interval=3,
            checkpoint_interval=3,
        ),
        run_stage_c_if_ready=False,
        verify_pilot_resume=True,
    )
    assert Path(report["report_json_path"]).is_file()
    assert Path(report["report_md_path"]).is_file()
    stage_ids = [s["stage_id"] for s in report["stages"]]
    assert stage_ids == ["stage_a_smoke", "stage_b_pilot_part1_pause", "stage_b_pilot", "stage_c_scale"]
    assert report["stages"][-1]["status"] == "blocked"
    # Both missing GPU and insufficient corpus tokens must be reported honestly on CPU small-corpus run.
    assert report["stage_c_readiness"]["ready"] is False
    assert any("GPU" in b or "Corpus volume" in b for b in report["stage_c_readiness"]["blockers"])

    # CLI commands verify cleanly.
    assert (
        train_cli_main(
            [
                "pretrain-audit",
                "--dataset-dir",
                str(shard_dir),
                "--registry",
                str(reg_path),
                "--preset",
                "tiny_debug",
                "--vocab-size",
                str(tok.vocab_size),
                "--preset-check",
            ]
        )
        == 0
    )
    assert (
        train_cli_main(
            [
                "pretrain-stages",
                "--preset",
                "tiny_debug",
                "--vocab-size",
                str(tok.vocab_size),
                "--dataset-dir",
                str(shard_dir),
                "--tokenizer",
                str(tok_path),
                "--registry",
                str(reg_path),
                "--work-dir",
                str(tmp_path / "cli_staged"),
                "--batch-size",
                "2",
                "--seq-len",
                "16",
                "--grad-accum-steps",
                "1",
                "--stage-b-steps",
                "4",
                "--stage-b-max-tokens",
                "400",
                "--device",
                "cpu",
            ]
        )
        == 0
    )


def test_phase5_colab_notebook_has_all_11_ordered_sections():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "brainstine_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell["source"]) for cell in data["cells"])
    assert "Phase 5 Base Model Pretraining Workbench" in source
    expected_headings = [
        "# Section 1: Connect Google Drive",
        "# Section 2: Detect available hardware",
        "# Section 3: Install project dependencies",
        "# Section 4: Load and validate the prepared dataset",
        "# Section 5: Configure the Brainstine model",
        "# Section 6: Initialize training",
        "# Section 7: Run the controlled pretraining stages",
        "# Section 8: Evaluate progress",
        "# Section 9: Save checkpoints to Google Drive",
        "# Section 10: Resume from a saved checkpoint",
        "# Section 11: Export a final training report",
    ]
    for heading in expected_headings:
        assert heading in source


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU not available in this CPU container; GPU pretraining verification skipped.",
)
def test_cuda_gpu_mixed_precision_pretraining_step_and_memory(tmp_path):
    """Real CUDA GPU mixed-precision pretraining verification (skipped unless CUDA exists)."""
    tok, tok_path, reg, _, shard_dir = _prepare_licensed_corpus(tmp_path)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        max_steps=2,
        eval_interval=2,
        checkpoint_interval=2,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(tmp_path / "gpu_ckpts"),
        device="cuda",
        mixed_precision="auto",
        isolate_documents=True,
    )
    res = run_training_pipeline(cfg, tcfg, tokenizer=tok)
    assert res.resolved_device.startswith("cuda")
    assert res.resolved_precision in ("bf16", "fp16")
    assert res.peak_memory_mib is not None and res.peak_memory_mib > 0.0
    assert math.isfinite(res.final_val_metrics["val_loss"])


def test_stage_c_budget_reconciliation_and_grad_accum_exact_token_stop(tmp_path):
    from brainstine import default_stage_c_scale

    spec_c = default_stage_c_scale()
    tokens_per_step = spec_c.batch_size * spec_c.seq_len * spec_c.grad_accum_steps
    assert tokens_per_step == 8192
    assert spec_c.max_steps == 2442
    assert spec_c.max_tokens == 20_000_000
    assert (spec_c.max_steps - 1) * tokens_per_step < spec_c.max_tokens <= spec_c.max_steps * tokens_per_step

    tok, tok_path, _, _, shard_dir = _prepare_licensed_corpus(tmp_path)
    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        grad_accum_steps=3,
        max_steps=10,
        max_tokens=70,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=1,
        eval_interval=5,
        checkpoint_interval=5,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(tmp_path / "accum_budget_ckpts"),
        device="cpu",
    )
    res = run_training_pipeline(cfg, tcfg, tokenizer=tok)
    assert res.stop_reason == "token_budget_reached"
    assert res.total_non_pad_tokens_seen == 70
