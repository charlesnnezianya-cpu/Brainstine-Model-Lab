"""Regression tests for Major Training Execution engine hardening & corpus integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from brainstine.domain_registry import ALL_CANONICAL_SUBJECTS, normalize_canonical_subject
from brainstine.frontier_distributed import (
    load_sharded_state_dict,
    run_single_process_distributed_smoke_test,
    save_sharded_state_dict,
)
from brainstine.frontier_lm import FrontierDenseConfig, FrontierDenseLM
from brainstine.frontier_train import FrontierTrainConfig, train_frontier_lm

ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_windows(n: int = 12, seq_len: int = 24, vocab: int = 256, pad_id: int = 0):
    g = torch.Generator().manual_seed(123)
    wins = []
    for i in range(n):
        valid_len = seq_len if i % 3 != 0 else seq_len - 5
        toks = torch.randint(4, vocab, (valid_len,), generator=g)
        if valid_len < seq_len:
            toks = torch.cat([toks, torch.full((seq_len - valid_len,), pad_id, dtype=torch.long)])
        wins.append(toks)
    return wins


def test_exact_pad_masking_and_causal_shift_invariance():
    torch.manual_seed(7)
    cfg = FrontierDenseConfig.tiny_debug(vocab_size=256)
    model = FrontierDenseLM(cfg).eval()
    prefix = torch.tensor([[2, 10, 11, 12, 13, 14, 3]])
    padded = torch.tensor([[2, 10, 11, 12, 13, 14, 3, 0, 0, 0, 0]])
    with torch.no_grad():
        out_clean = model(prefix, targets=prefix)
        out_padded = model(padded, targets=padded)
    # Causal logits at valid positions must match bit-closely regardless of trailing PAD
    assert torch.allclose(out_clean["logits"], out_padded["logits"][:, : prefix.shape[1], :], atol=1e-5)
    # Cross-entropy with ignore_index=0 must ignore all trailing PAD tokens completely
    assert torch.allclose(out_clean["loss"], out_padded["loss"], atol=1e-5)


def test_grad_accum_matches_full_batch_loss():
    torch.manual_seed(19)
    cfg = FrontierDenseConfig.tiny_debug(vocab_size=256)
    model = FrontierDenseLM(cfg)
    wins = _make_synthetic_windows(4, seq_len=16, vocab=256)
    full = torch.stack(wins)

    model.zero_grad(set_to_none=True)
    out_full = model(full, targets=full)
    out_full["loss"].backward()
    grads_full = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    # Use unpadded subset so microbatch token-weights match exactly
    unpadded = torch.stack([torch.randint(4, 256, (16,)) for _ in range(4)])
    model.zero_grad(set_to_none=True)
    out_f = model(unpadded, targets=unpadded)
    out_f["loss"].backward()
    g_f = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    for s in (0, 2):
        (model(unpadded[s : s + 2], targets=unpadded[s : s + 2])["loss"] / 2.0).backward()
    for k, gf in g_f.items():
        ga = dict(model.named_parameters())[k].grad
        assert ga is not None
        assert torch.allclose(gf, ga, atol=1e-5), f"Grad mismatch on {k}"


def test_deterministic_non_balanced_resume_exact_trajectory(tmp_path: Path):
    wins = _make_synthetic_windows(12, seq_len=16, vocab=256)
    train_w, val_w, test_w = wins[:8], wins[8:10], wins[10:12]
    mcfg = FrontierDenseConfig.tiny_debug(vocab_size=256)

    # Full run: 0 -> 6
    torch.manual_seed(42)
    m_full = FrontierDenseLM(mcfg)
    c_full = FrontierTrainConfig(
        run_name="full_0_6",
        model_kind="dense",
        max_steps=6,
        eval_every=3,
        save_every=3,
        micro_batch_size=2,
        grad_accum_steps=1,
        seq_len=16,
        lr=1e-3,
        warmup_steps=1,
        use_amp=False,
        seed=42,
        balance_subjects=False,
        output_dir=str(tmp_path),
    )
    res_full = train_frontier_lm(m_full, train_w, val_w, test_w, c_full)

    # Split run: full schedule max_steps=6 saved at step 3, then resume 3 -> 6
    torch.manual_seed(42)
    m_part1 = FrontierDenseLM(mcfg)
    c_p1 = FrontierTrainConfig(
        **{**c_full.to_dict(), "run_name": "split_run", "max_steps": 6, "save_every": 3}
    )
    train_frontier_lm(m_part1, train_w, val_w, test_w, c_p1)
    ckpt3 = tmp_path / "split_run" / "dense_step_000003.pt"

    m_part2 = FrontierDenseLM(mcfg)
    c_p2 = FrontierTrainConfig(
        **{**c_full.to_dict(), "run_name": "split_run_resumed", "max_steps": 6, "save_every": 3}
    )
    res_p2 = train_frontier_lm(m_part2, train_w, val_w, test_w, c_p2, resume_from=ckpt3)

    assert res_p2["resumed_from_step"] == 3
    assert res_p2["steps_completed"] == 6
    assert res_p2["non_finite_skips"] == 0
    assert res_p2["final_train_loss"] == pytest.approx(res_full["final_train_loss"], abs=1e-4)
    assert res_p2["val_metrics"]["loss"] == pytest.approx(res_full["val_metrics"]["loss"], abs=1e-4)
    for k in m_full.state_dict():
        assert torch.allclose(m_full.state_dict()[k], m_part2.state_dict()[k], atol=1e-5), f"Weight drift on {k}"


def test_sharded_checkpoint_and_distributed_smoke(tmp_path: Path):
    torch.manual_seed(5)
    mcfg = FrontierDenseConfig.tiny_debug(vocab_size=256)
    m1 = FrontierDenseLM(mcfg)
    idx = save_sharded_state_dict(m1, tmp_path / "shards", max_shard_bytes=128 * 1024)
    assert idx["num_shards"] >= 2
    m2 = FrontierDenseLM(mcfg)
    loaded = load_sharded_state_dict(m2, tmp_path / "shards")
    assert loaded["verified_shards"] == idx["num_shards"]
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k])
    smoke = run_single_process_distributed_smoke_test()
    assert smoke["init_ok"] and smoke["all_reduce_ok"]


def test_corpus_1b_stream_49_subjects_clean_and_licensed():
    stream = ROOT / "data" / "corpus_1b_v1" / "fetched" / "wikimedia_1b_stream.jsonl"
    if not stream.is_file():
        pytest.skip("corpus_1b_v1 stream not mounted")
    allowed = {"CC-BY-SA-4.0", "CC-BY-4.0", "CC0-1.0", "Public Domain"}
    by_split = {"train": set(), "val": set(), "test": set()}
    subj_train = set()
    with stream.open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            assert r["license"] in allowed, f"Disallowed license: {r['license']}"
            assert r.get("source_url", "").startswith("https://")
            sp = r["split"]
            sha = r["content_sha256"]
            assert sha not in by_split[sp], f"Duplicate in {sp}: {sha}"
            by_split[sp].add(sha)
            if sp == "train":
                subj_train.add(normalize_canonical_subject(r["subject"], r.get("title", "")))
    assert len(by_split["train"] & by_split["val"]) == 0
    assert len(by_split["train"] & by_split["test"]) == 0
    assert len(by_split["val"] & by_split["test"]) == 0
    assert set(ALL_CANONICAL_SUBJECTS).issubset(subj_train)


def test_sequence_length_warmup_and_wsd_schedule(tmp_path: Path) -> None:
    wins = _make_synthetic_windows(10, seq_len=32, vocab=256)
    mcfg = FrontierDenseConfig.tiny_debug(vocab_size=256)
    model = FrontierDenseLM(mcfg)
    tcfg = FrontierTrainConfig(
        run_name="seq_wsd_test",
        model_kind="dense",
        max_steps=6,
        eval_every=3,
        micro_batch_size=2,
        grad_accum_steps=1,
        seq_len=32,
        initial_seq_len=16,
        seq_len_warmup_steps=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        lr_schedule="wsd",
        use_amp=False,
        balance_subjects=False,
        output_dir=str(tmp_path),
    )
    res = train_frontier_lm(model, wins[:6], wins[6:8], wins[8:10], tcfg)
    assert res["lr_schedule"] == "wsd"
    seq_lens = [r["seq_len"] for r in res["history"]]
    assert seq_lens[0] < seq_lens[-1]
    assert seq_lens[-1] == 32
    assert res["history"][2]["lr"] == pytest.approx(1e-3, abs=1e-6)
    assert res["history"][-1]["lr"] < res["history"][2]["lr"]


def test_load_verified_checkpoint_rejects_tamper_and_mismatch(tmp_path: Path) -> None:
    from brainstine.frontier_train import load_verified_checkpoint

    wins = _make_synthetic_windows(8, seq_len=16, vocab=256)
    mcfg = FrontierDenseConfig.tiny_debug(vocab_size=256)
    model = FrontierDenseLM(mcfg)
    tcfg = FrontierTrainConfig(
        run_name="ckpt_guard_test",
        model_kind="dense",
        max_steps=2,
        eval_every=2,
        micro_batch_size=2,
        grad_accum_steps=1,
        seq_len=16,
        use_amp=False,
        balance_subjects=False,
        output_dir=str(tmp_path),
    )
    res = train_frontier_lm(model, wins[:4], wins[4:6], wins[6:8], tcfg)
    ckpt = Path(res["checkpoint"]["checkpoint_path"])

    # Valid load succeeds
    fresh = FrontierDenseLM(mcfg)
    loaded = load_verified_checkpoint(ckpt, fresh, expected_vocab_size=256, expected_model_kind="dense")
    assert loaded["integrity"]["valid"] is True

    # Model kind mismatch fails
    with pytest.raises(ValueError, match="Model kind mismatch"):
        load_verified_checkpoint(ckpt, expected_model_kind="moe")

    # Tampered weights file fails SHA-256 verification
    ckpt.write_bytes(ckpt.read_bytes() + b"CORRUPT")
    with pytest.raises(RuntimeError, match="integrity check failed"):
        load_verified_checkpoint(ckpt)


def test_activation_checkpointing_dense_and_moe_and_safe_batch_probe(tmp_path: Path) -> None:
    from brainstine.frontier_lm import FrontierMoEConfig, FrontierMoELM
    from brainstine.frontier_train import find_max_safe_micro_batch

    wins = _make_synthetic_windows(8, seq_len=16, vocab=256)
    d_model = FrontierDenseLM(FrontierDenseConfig.tiny_debug(vocab_size=256))
    probe = find_max_safe_micro_batch(d_model, 16, candidates=(1, 2), use_amp=False)
    assert probe["max_safe_micro_batch_size"] >= 1

    m_cfg = FrontierMoEConfig.tiny_debug(vocab_size=256)
    moe = FrontierMoELM(m_cfg)
    res = train_frontier_lm(
        moe,
        wins[:4],
        wins[4:6],
        wins[6:8],
        FrontierTrainConfig(
            run_name="moe_act_ckpt_test",
            model_kind="moe",
            max_steps=2,
            eval_every=2,
            micro_batch_size=2,
            grad_accum_steps=1,
            seq_len=16,
            use_amp=False,
            activation_checkpointing=True,
            balance_subjects=False,
            output_dir=str(tmp_path),
        ),
    )
    assert res["activation_checkpointing"] is True
    assert res["steps_completed"] == 2
    assert FrontierDenseConfig.dev_medium().n_layers == 8
    assert FrontierMoEConfig.dev_medium().n_experts == 16

