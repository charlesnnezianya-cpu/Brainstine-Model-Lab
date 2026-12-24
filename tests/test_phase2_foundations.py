"""Brainstine Model Lab — Phase 2 Neural Intelligence & Multimodal Foundations Tests."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import wave

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstineTokenizer,
    TrainingConfig,
    build_shards_from_doc_jsonl,
    compute_file_sha256,
    find_latest_checkpoint,
    load_checkpoint,
)
from brainstine.modality_validator import (
    inspect_audio_file,
    inspect_image_file,
    inspect_video_file,
    validate_media_manifest_records,
)
from brainstine.phase2_intelligence_eval import (
    PHASE2_GENERALIZATION_CASES,
    PHASE2_INTELLIGENCE_DOMAINS,
    evaluate_phase2_intelligence,
    verify_generalization_cases_clean,
)
from brainstine.phase2_training import (
    Phase2ValidationError,
    run_phase2_preflight,
    run_phase2_training,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_tiny_corpus(tmp_path: Path):
    docs = [
        "Physics investigates energy, momentum, gravity, thermodynamics, waves, and electromagnetic fields.",
        "Mathematics develops proofs in algebra, geometry, calculus, topology, and probability theory.",
        "Chemistry studies atoms, molecules, bonding, acids, bases, reaction kinetics, and equilibrium.",
        "Biology explores cells, proteins, DNA transcription, photosynthesis, immunity, and ecosystems.",
        "Computer science analyzes algorithms, complexity, graphs, trees, compilers, and operating systems.",
        "History examines civilizations, primary sources, diplomacy, trade networks, and cultural change.",
    ]
    tok = BrainstineTokenizer.train(docs, vocab_size=320, min_pair_freq=1)
    tok_path = tok.save(tmp_path / "tok.json")
    docs_jsonl = tmp_path / "docs.jsonl"
    docs_jsonl.write_text(
        "\n".join(
            json.dumps(
                {
                    "doc_id": f"d{i}",
                    "source": "cc0",
                    "subject": f"subj_{i}",
                    "license": "CC0-1.0",
                    "language": "en",
                    "text": t,
                }
            )
            for i, t in enumerate(docs)
        )
        + "\n",
        encoding="utf-8",
    )
    shard_dir = tmp_path / "shards"
    build_shards_from_doc_jsonl(docs_jsonl, tok, shard_dir, tokens_per_shard=64, val_fraction=0.34, seed=42)
    return tok, tok_path, shard_dir


def test_phase1_checkpoints_and_hashes_preserved_read_only():
    ckpt_dir = REPO_ROOT / "checkpoints" / "phase1_lm"
    tok_path = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    manifest_path = REPO_ROOT / "data" / "corpus_v3_curated" / "shards" / "manifest.json"
    if not (ckpt_dir.is_dir() and tok_path.is_file() and manifest_path.is_file()):
        pytest.skip("Phase 1 live artifacts not present on disk")

    expected = {
        "step_000000_baseline.pt": "981bdcb0f1d3ccd63a239635612aa68acc6cec8b44fe09df84a0d6e3de264b43",
        "step_000400_baseline.pt": "505e5e01c039d7e29fc940f06a9ba2505089c6d21f9a9bc24b2393464f58fd59",
        "best_val.pt": "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d",
        "final_phase1.pt": "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d",
    }
    for name, sha in expected.items():
        p = ckpt_dir / name
        assert p.is_file(), f"Missing preserved Phase 1 checkpoint: {p}"
        assert compute_file_sha256(p) == sha

    tok = BrainstineTokenizer.load(tok_path)
    assert tok.vocab_sha256 == "4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7"
    assert compute_file_sha256(manifest_path) == "848354fab4e46acb652cf567175387716ca3001e37fd9dd24edcdad4955bff8c"


def test_phase2_preflight_rejects_hash_mismatch_and_incompatible_ckpt(tmp_path: Path):
    tok, tok_path, shard_dir = _make_tiny_corpus(tmp_path)
    mcfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        max_steps=2,
        eval_interval=2,
        checkpoint_interval=2,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(tmp_path / "ckpts"),
        device="cpu",
    )

    with pytest.raises(Phase2ValidationError, match="manifest SHA-256 mismatch"):
        run_phase2_preflight(mcfg, tcfg, tok, expected_manifest_sha256="0" * 64)

    with pytest.raises(Phase2ValidationError, match="Tokenizer vocab_sha256 mismatch"):
        run_phase2_preflight(mcfg, tcfg, tok, expected_tokenizer_vocab_sha256="0" * 64)

    # First run creates compatible checkpoint
    out1 = run_phase2_training(mcfg, tcfg, tok)
    ckpt1 = Path(out1["run_result"].latest_checkpoint)
    assert out1["preflight"]["run_mode"] == "fresh_init"

    # Incompatible target architecture fails closed when allow_transfer=False
    bigger_cfg = BrainstineConfig(
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
    )
    with pytest.raises(Phase2ValidationError, match="allow_transfer=False"):
        run_phase2_preflight(bigger_cfg, tcfg, tok, resume_from=ckpt1, allow_transfer=False)

    # With allow_transfer=True, labels transfer_or_reinit & uses fresh optimizer
    pf_xfer = run_phase2_preflight(bigger_cfg, tcfg, tok, resume_from=ckpt1, allow_transfer=True)
    assert pf_xfer.run_mode == "transfer_or_reinit"
    assert pf_xfer.use_fresh_optimizer is True
    assert len(pf_xfer.incompatibility_reasons) >= 1


def test_phase2_exact_continuation_interruption_recovery_and_transfer_run(tmp_path: Path):
    tok, tok_path, shard_dir = _make_tiny_corpus(tmp_path)
    mcfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    ckpt_dir = tmp_path / "ckpts_rec"
    tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=1,
        max_steps=4,
        eval_interval=2,
        checkpoint_interval=2,
        log_interval=1,
        seed=42,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(ckpt_dir),
        device="cpu",
    )

    # Simulated interruption at step 2
    r1 = run_phase2_training(mcfg, tcfg, tok, stop_after_step=2)
    assert r1["run_result"].final_step == 2
    ckpt_mid = find_latest_checkpoint(ckpt_dir)
    assert ckpt_mid is not None

    # Safe exact continuation recovery to step 4
    r2 = run_phase2_training(mcfg, tcfg, tok, resume_from=ckpt_mid)
    assert r2["preflight"]["run_mode"] == "exact_continuation"
    assert r2["preflight"]["use_fresh_optimizer"] is False
    assert r2["run_result"].start_step == 2
    assert r2["run_result"].final_step == 4

    prov = json.loads((ckpt_dir / "phase2_provenance.json").read_text(encoding="utf-8"))
    assert prov["status"] == "completed"
    assert prov["preflight"]["manifest_sha256"]
    assert prov["result"]["final_step"] == 4

    # Transfer run into a different-width model uses a fresh optimizer cleanly
    xfer_dir = tmp_path / "ckpts_xfer"
    xfer_mcfg = BrainstineConfig(
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
    )
    xfer_tcfg = TrainingConfig(
        batch_size=2,
        seq_len=16,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=1,
        max_steps=2,
        eval_interval=2,
        checkpoint_interval=2,
        dataset_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        checkpoint_dir=str(xfer_dir),
        device="cpu",
    )
    rx = run_phase2_training(xfer_mcfg, xfer_tcfg, tok, resume_from=ckpt_mid, allow_transfer=True)
    assert rx["preflight"]["run_mode"] == "transfer_or_reinit"
    assert rx["provenance"]["transfer_details"]["applied"] is True
    assert rx["provenance"]["transfer_details"]["fresh_optimizer_used"] is True
    assert rx["run_result"].final_step == 2
    raw_xfer = load_checkpoint(Path(rx["run_result"].latest_checkpoint), map_location="cpu")
    assert raw_xfer["step"] == 2


def test_phase2_intelligence_eval_10_domains_and_zero_train_leakage(tmp_path: Path):
    domains = {c.domain for c in PHASE2_GENERALIZATION_CASES}
    assert domains == set(PHASE2_INTELLIGENCE_DOMAINS)
    assert len(domains) == 10
    assert all(c.split_kind == "generalization_test" for c in PHASE2_GENERALIZATION_CASES)

    train_docs = REPO_ROOT / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl"
    if train_docs.is_file():
        clean = verify_generalization_cases_clean(PHASE2_GENERALIZATION_CASES, train_docs)
        assert clean["clean"] is True
        assert clean["leaked_ids"] == []

    # Tiny smoke evaluation on randomly initialized model
    tok = BrainstineTokenizer.train(["hello world physics math science code"], vocab_size=300, min_pair_freq=1)
    torch.manual_seed(3)
    model = BrainstineLM(BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size))
    rep = evaluate_phase2_intelligence(
        model,
        tok,
        label="smoke_tiny",
        generalization_cases=PHASE2_GENERALIZATION_CASES[:4],
        num_memorization_probes=0,
        max_new_tokens=6,
    )
    assert rep["generalization_summary"]["count"] == 4
    assert rep["generalization_summary"]["mean_loss_nats"] > 0.0
    assert 0.0 <= rep["generalization_summary"]["mcq_accuracy"] <= 1.0


def test_modality_validator_headers_licenses_dedup_and_leakage(tmp_path: Path):
    # Create tiny valid WAV file via stdlib wave
    wav_path = tmp_path / "tone.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        samples = [int(1000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(1600)]
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    wav_insp = inspect_audio_file(wav_path)
    assert wav_insp.valid is True
    assert wav_insp.format_detected == "wav"
    assert wav_insp.sample_rate_hz == 16000
    assert wav_insp.channels == 1
    assert abs((wav_insp.duration_seconds or 0.0) - 0.1) < 1e-3

    # Create tiny valid PPM image (24x24 RGB)
    ppm_path = tmp_path / "sample.ppm"
    ppm_path.write_bytes(b"P6\n24 24\n255\n" + (b"\x40\x80\xc0" * (24 * 24)))
    img_insp = inspect_image_file(ppm_path)
    assert img_insp.valid is True
    assert img_insp.format_detected == "ppm"
    assert img_insp.resolution_wh == (24, 24)

    # Create invalid video file -> rejected
    bad_vid = tmp_path / "bad.mp4"
    bad_vid.write_bytes(b"not a valid video file contents here")
    assert inspect_video_file(bad_vid).valid is False

    # Validate records: valid audio + duplicate + disallowed license + SHA mismatch + cross-split leakage
    records = [
        {
            "sample_id": "a1",
            "modality_type": "speech_transcripts",
            "source_name": "test_cc0",
            "source_url": "https://example.org/a1",
            "license": "CC0-1.0",
            "content_sha256": wav_insp.sha256,
            "split": "train",
            "storage_bytes": wav_insp.size_bytes,
            "file_path": "tone.wav",
            "caption_or_transcript": "spoken test tone sample",
        },
        {
            "sample_id": "a1_dup",
            "modality_type": "speech_transcripts",
            "source_name": "test_cc0",
            "source_url": "https://example.org/a1",
            "license": "CC0-1.0",
            "content_sha256": wav_insp.sha256,
            "split": "train",
            "storage_bytes": wav_insp.size_bytes,
            "caption_or_transcript": "spoken test tone sample",
        },
        {
            "sample_id": "bad_lic",
            "modality_type": "images",
            "source_name": "unknown",
            "source_url": "https://example.org/img",
            "license": "All Rights Reserved",
            "content_sha256": img_insp.sha256,
            "split": "train",
            "storage_bytes": img_insp.size_bytes,
        },
        {
            "sample_id": "bad_sha",
            "modality_type": "images",
            "source_name": "test_cc0",
            "source_url": "https://example.org/img",
            "license": "CC0-1.0",
            "content_sha256": "deadbeef" * 8,
            "split": "train",
            "storage_bytes": img_insp.size_bytes,
            "file_path": "sample.ppm",
        },
        {
            "sample_id": "leak_val",
            "modality_type": "speech_transcripts",
            "source_name": "test_cc0",
            "source_url": "https://example.org/a1",
            "license": "CC0-1.0",
            "content_sha256": wav_insp.sha256,
            "split": "val",
            "storage_bytes": wav_insp.size_bytes,
            "caption_or_transcript": "spoken test tone sample",
        },
    ]
    res = validate_media_manifest_records(records, base_dir=tmp_path, registry_out_dir=tmp_path / "reg")
    assert res["accepted_unique_records"] == 1
    assert res["duplicates_skipped"] == 1
    assert res["error_count"] == 3  # bad_lic, bad_sha, leak_val
    assert res["valid"] is False
    assert res["text_token_accounting_isolated"] is True
    assert res["registry_summary"]["modalities"]["speech_transcripts"]["counted_as_text_tokens"] is False


def test_multimodal_foundations_estimators_smoke_only():
    """SMOKE_TEST_ONLY: confirms exact estimator consistency for all 7 foundation specs."""
    from brainstine.audio_models import (
        AudioEncoderConfig,
        AudioGeneratorConfig,
        estimate_audio_encoder_params,
        estimate_audio_gen_params,
    )
    from brainstine.image_dit import ImageDiTConfig, estimate_image_dit_params
    from brainstine.video_dit import VideoDiTConfig, estimate_video_dit_params
    from brainstine.video_understanding import VideoUnderstandingConfig, estimate_video_understanding_params
    from brainstine.vision_encoder import BrainstineViTConfig, estimate_vit_params

    assert estimate_vit_params(BrainstineViTConfig.vit_630m())["total"] == 633_304_320
    assert estimate_image_dit_params(ImageDiTConfig.dit_1b())["total"] == 1_227_588_160
    assert estimate_audio_encoder_params(AudioEncoderConfig.audio_300m())["total"] == 310_944_000
    assert estimate_audio_gen_params(AudioGeneratorConfig.audio_1b())["total"] == 908_683_856
    assert (
        estimate_video_understanding_params(VideoUnderstandingConfig.video_full(), BrainstineViTConfig.vit_630m())[
            "total_combined"
        ]
        == 941_966_656
    )
    assert estimate_video_dit_params(VideoDiTConfig.vdit_2b())["total"] == 2_693_818_432
