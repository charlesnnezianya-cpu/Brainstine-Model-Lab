"""Focused verification tests for Brainstine AI — Training Track 01."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import AUTHORITATIVE_CORPUS_TARGET_TOKENS
from brainstine.model import BrainstineLM
from brainstine.training import evaluate_step, prepare_causal_lm_batch
from scripts import run_track01_pretraining as track01


def test_assert_safe_output_dir_blocks_protected_dirs() -> None:
    for bad in (
        "data/corpus_phase10/foo",
        "data/corpus_phase11/pilot_test_ckpt",
        "data/corpus_phase13/progress_pilot_ckpt",
        "data/corpus_phase14/shards",
        "data/corpus_phase14",
    ):
        with pytest.raises(ValueError, match="protected path"):
            track01.assert_safe_output_dir(Path(bad))

    # Safe separate artifact directory must pass
    track01.assert_safe_output_dir(Path("artifacts/runs/track01_unit_test"))


def test_track01_profiles_enforce_document_isolation() -> None:
    for name, prof in track01.TRACK01_PROFILES.items():
        assert prof["isolate_documents"] is True, f"Profile {name} must enforce isolate_documents=True"
        assert prof["seed"] == 42
        assert prof["lr_schedule"] == "cosine"


def test_verify_resume_compatibility_rejects_mismatches() -> None:
    base_cfg = BrainstineConfig.colab_starter(vocab_size=4096).to_dict()
    base_shards = {"train_0000.bin": "aaa", "val_0000.bin": "bbb"}
    manifest = {
        "snapshot_id": "corpus_phase14_v1",
        "manifest_sha256": "mhash123",
        "shard_sha256s": base_shards,
        "model_config": base_cfg,
        "tokenizer_vocab_sha256": "thash456",
    }

    # Exact match succeeds
    track01.verify_resume_compatibility(
        manifest,
        snapshot_id="corpus_phase14_v1",
        manifest_sha256="mhash123",
        shard_sha256s=base_shards,
        model_config_dict=base_cfg,
        tokenizer_vocab_sha256="thash456",
    )

    # Snapshot ID mismatch fails
    with pytest.raises(RuntimeError, match="snapshot_id"):
        track01.verify_resume_compatibility(
            manifest,
            snapshot_id="corpus_phase16_v1",
            manifest_sha256="mhash123",
            shard_sha256s=base_shards,
            model_config_dict=base_cfg,
            tokenizer_vocab_sha256="thash456",
        )

    # Manifest SHA-256 mismatch fails
    with pytest.raises(RuntimeError, match="manifest_sha256"):
        track01.verify_resume_compatibility(
            manifest,
            snapshot_id="corpus_phase14_v1",
            manifest_sha256="tampered",
            shard_sha256s=base_shards,
            model_config_dict=base_cfg,
            tokenizer_vocab_sha256="thash456",
        )

    # Tokenizer SHA-256 mismatch fails
    with pytest.raises(RuntimeError, match="tokenizer_vocab_sha256"):
        track01.verify_resume_compatibility(
            manifest,
            snapshot_id="corpus_phase14_v1",
            manifest_sha256="mhash123",
            shard_sha256s=base_shards,
            model_config_dict=base_cfg,
            tokenizer_vocab_sha256="wrong_tok",
        )

    # Model config mismatch fails
    alt_cfg = dict(base_cfg, d_model=512)
    with pytest.raises(RuntimeError, match="model_config"):
        track01.verify_resume_compatibility(
            manifest,
            snapshot_id="corpus_phase14_v1",
            manifest_sha256="mhash123",
            shard_sha256s=base_shards,
            model_config_dict=alt_cfg,
            tokenizer_vocab_sha256="thash456",
        )


def test_refuses_resume_from_pilot_checkpoint() -> None:
    with pytest.raises(ValueError, match="pilot checkpoint"):
        track01.main(
            [
                "--profile",
                "cpu_controlled",
                "--output-dir",
                "artifacts/runs/track01_should_fail",
                "--resume",
                "data/corpus_phase13/progress_pilot_ckpt/brainstine_step_000010.pt",
            ]
        )


def test_causal_isolation_pad_exclusion_and_val_nograd() -> None:
    cfg = BrainstineConfig(
        vocab_size=64,
        context_length=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    torch.manual_seed(7)
    model = BrainstineLM(cfg)
    seqs = [
        [2, 10, 11, 3, 2, 12, 13],
        [2, 20, 21, 22, 3, 2, 23, 24, 25],
    ]
    batch = prepare_causal_lm_batch(seqs, pad_token_id=0)
    inp, tgt, mask = batch.input_ids, batch.targets, batch.attention_mask

    # Shift check
    assert inp[0, 1:6].tolist() == tgt[0, 0:5].tolist()
    assert int(tgt[0, 5]) == 13
    assert bool((tgt[0, 6:] == 0).all())
    assert torch.equal(mask, (inp != 0).long())

    model.eval()
    with torch.no_grad():
        # Pad input invariance
        loss1 = model(
            inp,
            targets=tgt,
            attention_mask=mask,
            shift_targets=False,
            ignore_index=0,
            isolate_documents=True,
        ).loss.item()
        inp_pad_mut = inp.clone()
        inp_pad_mut[inp == 0] = 55
        loss2 = model(
            inp_pad_mut,
            targets=tgt,
            attention_mask=mask,
            shift_targets=False,
            ignore_index=0,
            isolate_documents=True,
        ).loss.item()
        assert abs(loss1 - loss2) < 1e-6

        # Document-boundary isolation across EOS
        inp_doc1_mut = inp.clone()
        inp_doc1_mut[0, 1] = 44
        base_iso = model(inp, attention_mask=mask, shift_targets=False, isolate_documents=True).logits
        mut_iso = model(inp_doc1_mut, attention_mask=mask, shift_targets=False, isolate_documents=True).logits
        assert float((base_iso[0, 4:6] - mut_iso[0, 4:6]).abs().max().item()) == 0.0

    # Validation step leaves zero gradients
    model.zero_grad(set_to_none=True)
    evaluate_step(model, inp, tgt, attention_mask=mask, ignore_index=0, isolate_documents=True)
    assert not any(p.grad is not None for p in model.parameters())


def test_assess_overfitting_supports_engine_eval_keys() -> None:
    train_hist = [{"step": 10, "loss": 5.0}, {"step": 20, "loss": 3.0}]
    eval_improving = [{"step": 10, "val_loss": 6.0}, {"step": 20, "val_loss": 5.5}]
    rep_ok = track01.assess_overfitting(train_hist, eval_improving)
    assert rep_ok["status"] == "improving"
    assert rep_ok["val_loss_worsened"] is False

    eval_worse = [{"step": 10, "val_loss": 5.2}, {"step": 20, "val_loss": 5.8}]
    rep_bad = track01.assess_overfitting(train_hist, eval_worse)
    assert rep_bad["status"] == "worsened"
    assert rep_bad["val_loss_worsened"] is True


def test_track01_colab_notebook_valid_and_safe() -> None:
    nb_path = Path("notebooks/brainstine_track01_pretraining_colab.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "START_FRESH_RUN = False" in joined
    assert "RESUME_RUN = False" in joined
    assert "--require-cuda" in joined
    assert "corpus_phase14_v1" in joined
    assert "corpus_phase16_v1" in joined


def test_authoritative_target_preserved() -> None:
    assert AUTHORITATIVE_CORPUS_TARGET_TOKENS == 10_000_000_000


def test_track01_executed_run_manifest_complete_if_present() -> None:
    manifest_path = Path("artifacts/runs/track01_p14_cpu_initial/run_manifest.json")
    if not manifest_path.is_file():
        pytest.skip("Controlled CPU run artifact not present.")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_keys = (
        "run_id",
        "execution_mode",
        "model_config",
        "exact_trainable_params",
        "tokenizer_vocab_sha256",
        "snapshot_id",
        "manifest_sha256",
        "shard_sha256s",
        "train_tokens",
        "val_tokens",
        "compatibility_fingerprint",
        "checkpoint_history",
        "overfitting_assessment",
    )
    for k in required_keys:
        assert k in m, f"Missing provenance key {k}"
    assert m["execution_mode"] == "cpu_only_controlled"
    assert m["training_config"]["isolate_documents"] is True
    assert m["exact_trainable_params"] == 5_853_184
    assert m["train_tokens"] == 304_032
    assert m["val_tokens"] == 32_775
    assert m["authoritative_corpus_target_tokens"] == AUTHORITATIVE_CORPUS_TARGET_TOKENS
    assert len(m["checkpoint_history"]) >= 1
    for ck in m["checkpoint_history"]:
        assert ck["integrity"]["valid"] is True
        assert len(ck["sha256"]) == 64
