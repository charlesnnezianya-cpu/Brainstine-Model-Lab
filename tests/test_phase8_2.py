"""Phase 8.2 executable behavioral & integration tests."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch

from brainstine.config import BrainstineConfig
from brainstine.lm_v2 import BrainstineLMv2
from brainstine.model import BrainstineLM
from brainstine.phase8_2_corpus import SimHashLSHIndex, compute_simhash64, hamming_distance64
from brainstine.phase8_2_intelligence import CAPABILITIES_16, evaluate_model_on_intelligence_suite
from brainstine.phase8_2_model import (
    EXPECTED_V1_PARAMS, EXPECTED_V1_TENSORS, EXPECTED_V2_100M_PARAMS,
    get_v1_authoritative_config, get_v2_100m_config, get_v2_tiny_test_config,
    load_full_checkpoint, save_full_checkpoint,
)
from brainstine.phase8_2_multimodal import (
    audit_all_frontier_multimodal_specs, decode_audio_pcm, decode_image_tensor,
    decode_video_frames, scan_real_media_on_disk, waveform_to_log_mel_with_deltas,
)
from brainstine.phase8_2_tokenizer import assert_model_tokenizer_compatible, verify_tokenizer_v2_roundtrip
from brainstine.phase8_2_trainer import (
    Phase82TrainConfig, ShardStreamDataset, build_cosine_scheduler, build_optimizer, run_training,
)
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_01_v1_architecture_integrity():
    m = BrainstineLM(get_v1_authoritative_config())
    assert m.num_parameters == EXPECTED_V1_PARAMS and len(m.state_dict()) == EXPECTED_V1_TENSORS


def test_02_v2_100m_exact_parameter_count_meta():
    cfg = get_v2_100m_config()
    with torch.device("meta"):
        n_params = BrainstineLMv2(cfg).count_parameters(trainable_only=False)
    assert n_params == EXPECTED_V2_100M_PARAMS
    assert cfg.n_layers == 12 and cfg.d_model == 768 and cfg.n_heads == 8 and cfg.n_kv_heads == 4


def test_03_v2_forward_backward_param_update():
    m = BrainstineLMv2(get_v2_tiny_test_config(vocab_size=256, context_length=32))
    before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    opt = build_optimizer(m, lr=1e-2, weight_decay=0.01)
    x = torch.arange(0, 16, dtype=torch.long).unsqueeze(0)
    y = torch.arange(1, 17, dtype=torch.long).unsqueeze(0)
    out = m(x, targets=y, isolate_documents=False)
    assert out.logits.shape == (1, 16, 256) and torch.isfinite(out.loss)
    out.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in m.parameters())
    opt.step()
    assert sum(1 for k, v in m.state_dict().items() if not torch.equal(v, before[k])) > 0


def test_04_causal_and_padding_masks_v2():
    m = BrainstineLMv2(get_v2_tiny_test_config(vocab_size=128, context_length=16))
    m.eval()
    x1 = torch.tensor([[2, 5, 6, 7, 8, 9]], dtype=torch.long)
    x2 = torch.tensor([[2, 5, 6, 99, 100, 101]], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(m(x1).logits[:, :3, :], m(x2).logits[:, :3, :], atol=1e-5)
    out = m(x1, targets=torch.tensor([[5, 6, 7, 0, 0, 0]]), attention_mask=torch.tensor([[1, 1, 1, 0, 0, 0]]))
    assert torch.isfinite(out.loss)


def test_05_tokenizer_v2_roundtrip_and_v3_incompatibility():
    tok_v2_p = REPO_ROOT / "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json"
    if not tok_v2_p.is_file():
        pytest.skip("Tokenizer V2 not yet generated")
    tok_v2 = BrainstineTokenizerV4.load(tok_v2_p)
    tok_v3 = BrainstineTokenizer.load(REPO_ROOT / "data/corpus_phase10/tokenizer_v3.json")
    rt = verify_tokenizer_v2_roundtrip(tok_v2)
    assert rt["all_passed"] is True and tok_v2.vocab_size == 16384
    with torch.device("meta"):
        m_v2 = BrainstineLMv2(get_v2_100m_config())
    with pytest.raises(ValueError, match="TOKENIZER_MODEL_INCOMPATIBLE"):
        assert_model_tokenizer_compatible(m_v2, tok_v3)


def test_06_real_corpus_shard_loading_and_manifest_accuracy():
    m_path = REPO_ROOT / "data/phase8_2/shards_v3_4k/train/manifest.json"
    if not m_path.is_file():
        pytest.skip("Shards not yet materialized")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    ds = ShardStreamDataset(m_path, seq_len=64, seed=7)
    x, y = ds.sample_batch(2)
    assert x.shape == (2, 64) and y.shape == (2, 64) and int(x.max().item()) < 4096
    assert sum(s["num_tokens"] for s in manifest["shards"]) == manifest["total_tokens"]


def test_07_checkpoint_save_reload_optimizer_scheduler_and_mismatch(tmp_path: Path):
    cfg = get_v2_tiny_test_config(vocab_size=128, context_length=16)
    m = BrainstineLMv2(cfg)
    opt = build_optimizer(m, lr=1e-3, weight_decay=0.05)
    sched = build_cosine_scheduler(opt, max_steps=10, warmup_steps=2, learning_rate=1e-3, min_learning_rate=1e-4)
    loss = m(torch.arange(0, 8).unsqueeze(0), targets=torch.arange(1, 9).unsqueeze(0)).loss
    loss.backward(); opt.step(); sched.step()
    lr_before = opt.param_groups[0]["lr"]
    p = tmp_path / "tiny_v2.pt"
    save_full_checkpoint(
        p, family="v2", model=m, optimizer=opt, scheduler=sched, scaler=None,
        global_step=1, tokens_seen=8, best_val_loss=float(loss.item()),
        tokenizer_version="test", tokenizer_sha256="abc123", dataset_manifest_sha256="def456",
        training_config={"max_steps": 10}, run_mode="fresh",
    )
    m2 = BrainstineLMv2(cfg)
    opt2 = build_optimizer(m2, lr=1e-3, weight_decay=0.05)
    sched2 = build_cosine_scheduler(opt2, max_steps=10, warmup_steps=2, learning_rate=1e-3, min_learning_rate=1e-4)
    loaded, meta = load_full_checkpoint(p, expected_family="v2", expected_config=cfg, expected_tokenizer_sha256="abc123", optimizer=opt2, scheduler=sched2, require_optimizer_state=True)
    assert meta["optimizer_restored"] and meta["scheduler_restored"] and meta["rng_restored"]
    assert abs(opt2.param_groups[0]["lr"] - lr_before) < 1e-12
    assert all(torch.equal(v1, v2) for (_, v1), (_, v2) in zip(m.state_dict().items(), loaded.state_dict().items()))
    with pytest.raises(ValueError, match="ARCHITECTURE_MISMATCH"):
        load_full_checkpoint(p, expected_family="v1")
    with pytest.raises(ValueError, match="TOKENIZER_MISMATCH"):
        load_full_checkpoint(p, expected_family="v2", expected_tokenizer_sha256="wrong")
    with pytest.raises(FileNotFoundError, match="CHECKPOINT_MISSING"):
        load_full_checkpoint(tmp_path / "missing.pt", expected_family="v2")


def test_08_fresh_vs_resume_and_interrupted_recovery(tmp_path: Path):
    tr_m = REPO_ROOT / "data/phase8_2/shards_v3_4k/train/manifest.json"
    va_m = REPO_ROOT / "data/phase8_2/shards_v3_4k/val/manifest.json"
    if not tr_m.is_file():
        pytest.skip("Shards not yet materialized")
    cfg_m = BrainstineConfig(vocab_size=4096, context_length=64, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0)
    with pytest.raises(ValueError, match="MODE_CONFLICT"):
        run_training(Phase82TrainConfig(model_family="v1", run_mode="fresh", resume_checkpoint="x.pt"), cfg_m)
    with pytest.raises(ValueError, match="RESUME_CHECKPOINT_REQUIRED"):
        run_training(Phase82TrainConfig(model_family="v1", run_mode="resume", resume_checkpoint=None), cfg_m)
    r1 = run_training(Phase82TrainConfig(model_family="v1", run_mode="fresh", output_dir=str(tmp_path / "r"), checkpoint_prefix="rec", train_manifest=str(tr_m), val_manifest=str(va_m), seq_len=32, batch_size=2, max_steps=4, warmup_steps=1, eval_interval=2, eval_batches=1, checkpoint_interval=2, log_interval=1, seed=123), cfg_m, interrupt_at_step=2)
    assert r1["interrupted"] is True and r1["end_step"] == 2
    r2 = run_training(Phase82TrainConfig(model_family="v1", run_mode="resume", resume_checkpoint=r1["latest_checkpoint"]["path"], output_dir=str(tmp_path / "r"), checkpoint_prefix="rec", train_manifest=str(tr_m), val_manifest=str(va_m), seq_len=32, batch_size=2, max_steps=4, warmup_steps=1, eval_interval=2, eval_batches=1, checkpoint_interval=2, log_interval=1, seed=123), cfg_m)
    assert r2["start_step"] == 2 and r2["end_step"] == 4 and r2["continuation_type"] == "exact_continuation"


def test_09_dedup_and_simhash_near_dup():
    h1 = compute_simhash64("The quick brown fox jumps over the lazy dog in the meadow.")
    h2 = compute_simhash64("The quick brown fox jumps over the lazy dog in the meadow.")
    h3 = compute_simhash64("Quantum mechanics describes energy levels of bound atomic electrons.")
    assert hamming_distance64(h1, h2) == 0 and hamming_distance64(h1, h3) > 3
    idx = SimHashLSHIndex(max_distance=3); idx.add(h1)
    assert idx.has_near_duplicate(h2) and not idx.has_near_duplicate(h3)


def test_10_real_media_decoding_and_frontier_meta_audit():
    media = scan_real_media_on_disk(REPO_ROOT)
    assert media["counts"]["images"] >= 1
    assert decode_image_tensor(media["images"][0]["abs_path"], size=64).shape == (3, 64, 64)
    if media["audio"]:
        mel = waveform_to_log_mel_with_deltas(decode_audio_pcm(media["audio"][0]["abs_path"]), n_mels=64)
        assert mel.shape[1] == 192
    if media["videos"]:
        vid = decode_video_frames(media["videos"][0]["abs_path"], num_frames=4, size=32)
        assert vid is not None and vid.shape == (4, 3, 32, 32)
    specs = audit_all_frontier_multimodal_specs()
    assert len(specs) == 6 and all(v["exact_match"] for v in specs.values())


def test_11_inference_and_16_capability_suite():
    test_j = REPO_ROOT / "data/phase8_2/intelligence/test.jsonl"
    if not test_j.is_file():
        pytest.skip("Intelligence suite not yet built")
    tok_v3 = BrainstineTokenizer.load(REPO_ROOT / "data/corpus_phase10/tokenizer_v3.json")
    m = BrainstineLM(BrainstineConfig(vocab_size=4096, context_length=128, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0))
    res = evaluate_model_on_intelligence_suite(m, tok_v3, test_j, max_items=8, max_generation_probes=2, max_new_tokens=6)
    assert res["evaluated_mcq_items"] > 0 and not res["external_llm_api_used"]
    assert set(res["per_capability"].keys()) == set(CAPABILITIES_16)
