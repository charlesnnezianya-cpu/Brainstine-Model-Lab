"""Comprehensive test suite for Brainstine Frontier Suite (70B Dense, 200B MoE,
2B Vision, 5B Image DiT, 3B Video Understanding, 10B Video DiT, 1.5B Audio
Conformer, 3B Audio Generator, Multimodal Bridge, Trainers & Corpus Pipeline).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.frontier_audio import (
    FrontierAudioEncoder,
    FrontierAudioEncoderConfig,
    FrontierAudioGenerator,
    FrontierAudioGeneratorConfig,
    estimate_frontier_audio_encoder_params,
    estimate_frontier_audio_gen_params,
)
from brainstine.frontier_lm import (
    FrontierDenseConfig,
    FrontierDenseLM,
    FrontierMoEConfig,
    FrontierMoELM,
    estimate_frontier_dense_params,
    estimate_frontier_moe_params,
)
from brainstine.frontier_multimodal_core import (
    BrainstineFrontierMultimodalBridge,
    BrainstineFrontierMultimodalCore,
)
from brainstine.frontier_multimodal_train import (
    MULTIMODAL_TRAINING_SPECS,
    train_step_audio_encoder,
    train_step_audio_generator,
    train_step_image_dit,
    train_step_video_dit,
    train_step_vision_contrastive,
)
from brainstine.frontier_train import (
    FrontierTrainConfig,
    train_frontier_lm,
)
from brainstine.frontier_video import (
    FrontierVideoDiT,
    FrontierVideoDiTConfig,
    FrontierVideoUnderstanding,
    FrontierVideoUnderstandingConfig,
    estimate_frontier_video_dit_params,
    estimate_frontier_video_understanding_params,
)
from brainstine.frontier_vision import (
    FrontierImageDiT,
    FrontierImageDiTConfig,
    FrontierVisionConfig,
    FrontierVisionEncoder,
    estimate_frontier_image_dit_params,
    estimate_frontier_vision_params,
)
from brainstine.tokenizer import BrainstineTokenizer


def test_frontier_dense_70b_meta_exact_params() -> None:
    cfg = FrontierDenseConfig.dense_70b()
    with torch.device("meta"):
        model = FrontierDenseLM(cfg)
    meta_params = sum(p.numel() for p in model.parameters())
    est = estimate_frontier_dense_params(cfg)["total"]
    assert meta_params == est
    assert 69_000_000_000 <= meta_params <= 72_000_000_000
    assert cfg.n_layers == 80 and cfg.d_model == 8192 and cfg.n_heads == 64 and cfg.n_kv_heads == 8
    assert cfg.d_head == 128 and cfg.vocab_size == 131_072 and cfg.context_length == 131_072


def test_frontier_moe_200b_meta_exact_and_math_accounting() -> None:
    cfg8 = FrontierMoEConfig.moe_200b_64e_8a()
    with torch.device("meta"):
        m8 = FrontierMoELM(cfg8)
    meta_total = sum(p.numel() for p in m8.parameters())
    est8 = estimate_frontier_moe_params(cfg8)
    assert meta_total == est8["total_params"]
    assert 195_000_000_000 <= meta_total <= 205_000_000_000
    assert cfg8.n_layers == 80 and cfg8.n_experts == 64 and cfg8.n_active_experts == 8
    assert est8["active_params_per_token"] > est8["mathematical_routed_active_floor"]
    # Also verify exact ~20B-active variant (5/64)
    cfg5 = FrontierMoEConfig.moe_200b_top5_20b_active()
    est5 = estimate_frontier_moe_params(cfg5)
    assert 18_000_000_000 <= est5["active_params_per_token"] <= 21_000_000_000


def test_frontier_multimodal_all_6_meta_exact_params() -> None:
    v_cfg = FrontierVisionConfig.vision_2b()
    with torch.device("meta"):
        vm = FrontierVisionEncoder(v_cfg)
    assert sum(p.numel() for p in vm.parameters()) == estimate_frontier_vision_params(v_cfg)["total"]

    i_cfg = FrontierImageDiTConfig.image_dit_5b()
    with torch.device("meta"):
        im = FrontierImageDiT(i_cfg)
    assert sum(p.numel() for p in im.parameters()) == estimate_frontier_image_dit_params(i_cfg)["total"]

    vu_cfg = FrontierVideoUnderstandingConfig.video_understanding_3b()
    with torch.device("meta"):
        vum = FrontierVideoUnderstanding(vu_cfg)
    assert sum(p.numel() for p in vum.parameters()) == estimate_frontier_video_understanding_params(vu_cfg)["total_temporal_only"]

    vd_cfg = FrontierVideoDiTConfig.video_dit_10b()
    with torch.device("meta"):
        vdm = FrontierVideoDiT(vd_cfg)
    assert sum(p.numel() for p in vdm.parameters()) == estimate_frontier_video_dit_params(vd_cfg)["total"]

    ae_cfg = FrontierAudioEncoderConfig.audio_understanding_1_5b()
    with torch.device("meta"):
        aem = FrontierAudioEncoder(ae_cfg)
    assert sum(p.numel() for p in aem.parameters()) == estimate_frontier_audio_encoder_params(ae_cfg)["total"]

    ag_cfg = FrontierAudioGeneratorConfig.audio_generator_3b()
    with torch.device("meta"):
        agm = FrontierAudioGenerator(ag_cfg)
    assert sum(p.numel() for p in agm.parameters()) == estimate_frontier_audio_gen_params(ag_cfg)["total"]


def test_dense_tiny_forward_generate_tokenizer_and_train_resume(tmp_path: Path) -> None:
    tok = BrainstineTokenizer.load(ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json")
    cfg = FrontierDenseConfig.tiny_debug(vocab_size=tok.vocab_size)
    m = FrontierDenseLM(cfg)
    ids = m.encode_compat(tok, "Physics studies matter and energy.")
    inp = torch.tensor([ids], dtype=torch.long)
    gen = m.generate(inp, max_new_tokens=4, temperature=0.0)
    assert gen.shape[1] == inp.shape[1] + 4

    windows = [torch.randint(1, cfg.vocab_size, (32,)) for _ in range(12)]
    tcfg = FrontierTrainConfig(
        run_name="dense_test", model_kind="dense", max_steps=3, eval_every=3,
        micro_batch_size=2, grad_accum_steps=1, seq_len=32, output_dir=str(tmp_path),
    )
    res1 = train_frontier_lm(m, windows[:8], windows[8:10], windows[10:], tcfg)
    assert res1["steps_completed"] == 3
    assert Path(res1["checkpoint"]["checkpoint_path"]).is_file()

    # Resume to step 5
    tcfg2 = FrontierTrainConfig(
        run_name="dense_test", model_kind="dense", max_steps=5, eval_every=5,
        micro_batch_size=2, grad_accum_steps=1, seq_len=32, output_dir=str(tmp_path),
    )
    m2 = FrontierDenseLM(cfg)
    res2 = train_frontier_lm(m2, windows[:8], windows[8:10], windows[10:], tcfg2, resume_from=res1["checkpoint"]["checkpoint_path"])
    assert res2["resumed_from_step"] == 3 and res2["steps_completed"] == 5
    assert res2["tokens_processed"] > res1["tokens_processed"]


def test_moe_tiny_real_sparse_routing_and_train(tmp_path: Path) -> None:
    cfg = FrontierMoEConfig.tiny_debug(vocab_size=256)
    m = FrontierMoELM(cfg)
    x = torch.randint(1, 256, (2, 16))
    out = m(x, targets=x)
    assert out["lm_loss"].item() > 0.0 and out["aux_loss"].item() > 0.0
    assert len(out["routing_stats"]) == cfg.n_layers
    assert out["routing_stats"][0]["executed_experts"] >= 1

    windows = [torch.randint(1, 256, (16,)) for _ in range(8)]
    tcfg = FrontierTrainConfig(
        run_name="moe_test", model_kind="moe", max_steps=2, eval_every=2,
        micro_batch_size=2, grad_accum_steps=1, seq_len=16, output_dir=str(tmp_path),
    )
    res = train_frontier_lm(m, windows[:4], windows[4:6], windows[6:], tcfg)
    assert res["steps_completed"] == 2
    assert res["history"][-1]["aux_loss"] > 0.0


def test_multimodal_bridge_and_all_modality_training_steps() -> None:
    # Shared bridge fusion + contrastive alignment
    bridge = BrainstineFrontierMultimodalBridge(
        d_shared=64, n_heads=4, n_fusion_layers=2,
        text_dim=64, vision_dim=64, video_dim=64, audio_dim=64,
        image_gen_dim=64, video_gen_dim=64, audio_gen_dim=64,
    )
    ve = FrontierVisionEncoder(FrontierVisionConfig.tiny_debug())
    opt_v = torch.optim.AdamW(list(ve.parameters()) + list(bridge.parameters()), lr=1e-3)
    loss_v = train_step_vision_contrastive(ve, bridge, torch.randn(2, 3, 56, 56), torch.randn(2, 4, 64), opt_v)
    assert torch.isfinite(torch.tensor(loss_v))

    fused = bridge.fuse({"text": torch.randn(2, 4, 64), "vision": torch.randn(2, 2, 64), "audio": torch.randn(2, 3, 64)})
    assert fused["shared_representation"].shape == (2, 64)
    assert set(fused["decoded_conditions"].keys()) == {"to_text_lm", "to_image_dit", "to_video_dit", "to_audio_gen"}

    # Image DiT step
    im = FrontierImageDiT(FrontierImageDiTConfig.tiny_debug())
    loss_i = train_step_image_dit(im, torch.randn(1, 4, 8, 8), torch.randn(1, 4, 64), torch.optim.AdamW(im.parameters(), lr=1e-3))
    assert loss_i >= 0.0

    # Video understanding forward w/ audio fusion
    vu = FrontierVideoUnderstanding(FrontierVideoUnderstandingConfig.tiny_debug())
    vu_out = vu(torch.randn(1, 6, 64), audio_features=torch.randn(1, 8, 64))
    assert vu_out["motion_scores"].shape == (1, 6)

    # Video DiT step
    vd = FrontierVideoDiT(FrontierVideoDiTConfig.tiny_debug())
    loss_vd = train_step_video_dit(vd, torch.randn(1, 4, 3, 4, 4), torch.randn(1, 4, 64), torch.optim.AdamW(vd.parameters(), lr=1e-3))
    assert loss_vd >= 0.0

    # Audio Encoder step
    ae = FrontierAudioEncoder(FrontierAudioEncoderConfig.tiny_debug())
    loss_ae = train_step_audio_encoder(ae, torch.randn(2, 12, 32), torch.zeros(2, 16), torch.optim.AdamW(ae.parameters(), lr=1e-3))
    assert loss_ae >= 0.0

    # Audio Generator step
    ag = FrontierAudioGenerator(FrontierAudioGeneratorConfig.tiny_debug())
    ag_res = train_step_audio_generator(
        ag, torch.randn(1, 8, 32), torch.randn(1, 8, 32), torch.randint(0, 64, (1, 8)),
        torch.randn(1, 3, 64), torch.optim.AdamW(ag.parameters(), lr=1e-3),
    )
    assert ag_res["total_loss"] > 0.0

    # Verify strict text-token isolation
    assert all(not spec.counted_as_text_tokens for spec in MULTIMODAL_TRAINING_SPECS.values())

    # Verify registry exports honest statuses
    core = BrainstineFrontierMultimodalCore()
    assert len(core.registry) == 8
    assert core.total_unique_parameters() > 280_000_000_000
    assert all(m.status == "implemented" for m in core.registry.values())


def test_corpus_simhash_and_license_provenance_integrity() -> None:
    from scripts.acquire_1b_corpus import _is_near_duplicate, _simhash64

    t1 = "Quantum mechanics describes the behavior of matter and light at atomic and subatomic scales with extraordinary precision."
    t2 = "Quantum mechanics describes the behavior of matter and light at atomic and subatomic scales with extraordinary precision!"
    t3 = "Constitutional law establishes the structure of government, separation of powers, and fundamental civil rights for citizens."
    buckets: dict[int, list[int]] = {}
    assert not _is_near_duplicate(_simhash64(t1), buckets)
    assert _is_near_duplicate(_simhash64(t2), buckets)
    assert not _is_near_duplicate(_simhash64(t3), buckets)

    manifest = json.loads((ROOT / "data" / "corpus_1b_v1" / "manifest_1b_progress.json").read_text(encoding="utf-8"))
    assert manifest["license_audit"]["disallowed_accepted"] == 0
    assert manifest["total_verified_unique_train_tokens"] >= 22_802_436
    assert manifest["one_billion_achieved"] is (manifest["total_verified_unique_train_tokens"] >= 1_000_000_000)
