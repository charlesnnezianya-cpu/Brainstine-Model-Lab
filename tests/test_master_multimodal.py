"""Master Multimodal & 4B LM Verification Tests (Phases 1-20 preserved)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from brainstine.audio_models import (
    AudioEncoderConfig,
    AudioGeneratorConfig,
    BrainstineAudioEncoder,
    BrainstineAudioGenerator,
    compute_log_mel_spectrogram,
    estimate_audio_encoder_params,
    estimate_audio_gen_params,
    export_waveform_wav,
    vocode_mel_to_waveform,
)
from brainstine.image_dit import (
    BrainstineImageDiT,
    ImageDiTConfig,
    SimpleLatentAutoencoder,
    estimate_image_dit_params,
    export_rgb_tensor_ppm,
)
from brainstine.intelligence_program import INTELLIGENCE_PILLARS_14, build_14pillar_evaluation_report
from brainstine.lm_v2 import (
    BrainstineLMv2,
    BrainstineLMv2Config,
    estimate_lm_v2_memory_gib,
    estimate_lm_v2_params,
    evaluate_gqa_vs_mha,
)
from brainstine.multimodal_core import BrainstineMultimodalCore, detect_modalities
from brainstine.multimodal_data import (
    MultimodalDatasetRegistry,
    MultimodalSampleRecord,
    bootstrap_default_multimodal_data_manifest,
)
from brainstine.video_dit import (
    BrainstineVideoDiT,
    VideoDiTConfig,
    estimate_video_dit_params,
    verify_non_static_video,
)
from brainstine.video_understanding import (
    AudioFingerprintIndex,
    BrainstineVideoUnderstanding,
    VideoUnderstandingConfig,
    detect_scenes_and_motion,
    estimate_video_understanding_params,
    sample_frame_indices,
)
from brainstine.vision_encoder import (
    BrainstineViTConfig,
    BrainstineVisionEncoder,
    contrastive_image_text_loss,
    estimate_vit_params,
    preprocess_image_tensor,
    tile_high_resolution_image,
)


def test_lm_v2_4b_meta_exact_params_and_gqa_comparison() -> None:
    cfg = BrainstineLMv2Config.brainstine_4b()
    assert cfg.vocab_size == 65_536
    assert cfg.n_layers == 48
    assert cfg.n_heads == 40
    assert cfg.n_kv_heads == 40
    assert cfg.d_model == 2_560
    assert cfg.d_head == 64
    assert cfg.d_ff == 10_240
    assert cfg.context_length == 32_768
    assert cfg.tie_weights is True

    with torch.device("meta"):
        m = BrainstineLMv2(cfg)
    exact = m.num_parameters
    analytical = estimate_lm_v2_params(cfg)["total"]
    assert exact == analytical
    assert 3_900_000_000 < exact < 4_100_000_000

    mem = estimate_lm_v2_memory_gib(cfg, seq_len=2048)
    assert mem["kv_cache_at_max_ctx_gib"] > 0
    gqa_rows = evaluate_gqa_vs_mha()
    assert gqa_rows[0]["mode"] == "MHA_specified_default"
    assert any(r["kv_cache_reduction_pct"] > 70.0 for r in gqa_rows)


def test_lm_v2_tiny_forward_backward_causal_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = BrainstineLMv2Config.tiny_debug(vocab_size=128)
    model = BrainstineLMv2(cfg)
    x = torch.randint(0, 128, (2, 16))
    out = model(x, targets=x, shift_targets=True)
    assert out.logits.shape == (2, 16, 128)
    assert out.loss is not None and math.isfinite(float(out.loss.item()))
    out.loss.backward()

    # Check causal invariance: modifying token t+1 cannot change logits at <= t
    model.eval()
    with torch.no_grad():
        x2 = x.clone()
        x2[:, 10:] = (x2[:, 10:] + 1) % 128
        o1 = model(x).logits[:, :10]
        o2 = model(x2).logits[:, :10]
        assert torch.allclose(o1, o2, atol=1e-5)

    meta = model.save_v2_checkpoint(tmp_path / "lm_v2_tiny.pt", step=1, tokens_seen=32, training_status="smoke_test")
    assert Path(meta["path"]).is_file()
    assert len(meta["sha256"]) == 64
    reloaded, rmeta = BrainstineLMv2.load_v2_checkpoint(meta["path"])
    assert rmeta["step"] == 1
    assert reloaded.num_parameters == model.num_parameters


def test_vision_encoder_630m_meta_and_tiny_execution() -> None:
    cfg_full = BrainstineViTConfig.vit_630m()
    with torch.device("meta"):
        m_full = BrainstineVisionEncoder(cfg_full)
    assert m_full.num_parameters == estimate_vit_params(cfg_full)["total"]
    assert 600_000_000 < m_full.num_parameters < 670_000_000

    vit = BrainstineVisionEncoder(BrainstineViTConfig.tiny_debug())
    raw = torch.rand(2, 3, 80, 100)
    pre = preprocess_image_tensor(raw, target_size=56)
    tiles, coords = tile_high_resolution_image(raw[0], tile_size=56, max_tiles=4)
    assert len(coords) >= 1 and tiles.shape[-2:] == (56, 56)
    out = vit(pre)
    assert out["patch_tokens"].shape == (2, 16, 64)
    loss = contrastive_image_text_loss(out["aligned_embedding"], torch.randn(2, 64))
    assert math.isfinite(float(loss.item()))
    loss.backward()


def test_image_dit_1b_meta_and_tiny_sample_ppm_export(tmp_path: Path) -> None:
    cfg_full = ImageDiTConfig.dit_1b()
    with torch.device("meta"):
        m_full = BrainstineImageDiT(cfg_full)
    assert m_full.num_parameters == estimate_image_dit_params(cfg_full)["total"]
    assert 1_100_000_000 < m_full.num_parameters < 1_300_000_000

    dit = BrainstineImageDiT(ImageDiTConfig.tiny_debug())
    ae = SimpleLatentAutoencoder(latent_channels=4)
    lat = torch.randn(1, 4, 8, 8)
    txt = torch.randn(1, 4, 64)
    loss = dit.flow_matching_loss(lat, txt)
    loss.backward()
    sampled = dit.sample_euler(txt, latent_shape=(1, 4, 8, 8), num_steps=2, cfg_scale=1.5, seed=7)
    rgb = ae.decode(sampled)
    out_ppm = export_rgb_tensor_ppm(rgb, tmp_path / "test_out.ppm")
    assert out_ppm.is_file() and out_ppm.stat().st_size > 100


def test_video_understanding_and_audio_fingerprinting() -> None:
    vcfg_full = VideoUnderstandingConfig.video_full()
    vit_full = BrainstineViTConfig.vit_630m()
    est = estimate_video_understanding_params(vcfg_full, vit_full)
    with torch.device("meta"):
        shared_vit = BrainstineVisionEncoder(vit_full)
        v_full = BrainstineVideoUnderstanding(vcfg_full, shared_vit)
    assert v_full.count_parameters(include_shared_vision=True) == est["total_combined"]

    vit = BrainstineVisionEncoder(BrainstineViTConfig.tiny_debug())
    vund = BrainstineVideoUnderstanding(VideoUnderstandingConfig.tiny_debug(), vit)
    frames = torch.randn(1, 4, 3, 56, 56)
    out = vund(frames, audio_features=torch.randn(1, 6, 64))
    assert out["temporal_tokens"].shape == (1, 4, 64)
    assert bool(out["av_aligned"]) is True
    assert len(sample_frame_indices(100, 16)) == 16

    scenes = detect_scenes_and_motion(
        torch.cat([torch.zeros(3, 3, 16, 16), torch.ones(3, 3, 16, 16)], dim=0)
    )
    assert scenes["num_scenes"] >= 2 and not scenes["is_static"]

    # Audio music fingerprint verification using real synthesized harmonic tone sequence
    sr = 16_000
    t = torch.arange(0, sr * 2, dtype=torch.float32) / sr
    sig_a = (
        torch.sin(2 * math.pi * 440.0 * t) * (t < 0.7).float()
        + torch.sin(2 * math.pi * 660.0 * t) * ((t >= 0.7) & (t < 1.4)).float()
        + torch.sin(2 * math.pi * 880.0 * t) * (t >= 1.4).float()
    )
    idx = AudioFingerprintIndex(sample_rate=sr)
    n_hashes = idx.register_track("trk_01", sig_a, title="Harmonic Test", artist="Synth", license_id="CC0-1.0")
    assert n_hashes > 10
    clip = sig_a[int(0.25 * sr) : int(1.8 * sr)]
    m = idx.match(clip)
    assert m["matched"] is True and m["track"]["track_id"] == "trk_01"


def test_video_dit_2b_meta_and_tiny_non_static_sampling() -> None:
    cfg_full = VideoDiTConfig.vdit_2b()
    with torch.device("meta"):
        m_full = BrainstineVideoDiT(cfg_full)
    assert m_full.num_parameters == estimate_video_dit_params(cfg_full)["total"]
    assert 2_000_000_000 < m_full.num_parameters < 2_800_000_000

    vdit = BrainstineVideoDiT(VideoDiTConfig.tiny_debug())
    clean = torch.randn(1, 4, 4, 8, 8)
    txt = torch.randn(1, 64)
    loss = vdit.flow_matching_video_loss(clean, txt, camera_motion_id=torch.tensor([2]))
    loss.backward()
    vid = vdit.sample_video(txt, latent_shape=(1, 4, 4, 8, 8), num_steps=2, seed=11)
    assert verify_non_static_video(vid)["valid_temporal_motion"] is True
    static_clone = vid[:, :, :1].repeat(1, 1, 4, 1, 1)
    assert verify_non_static_video(static_clone)["valid_temporal_motion"] is False


def test_audio_encoder_300m_and_generator_1b_meta_and_wav_export(tmp_path: Path) -> None:
    enc_cfg = AudioEncoderConfig.audio_300m()
    gen_cfg = AudioGeneratorConfig.audio_1b()
    with torch.device("meta"):
        enc_full = BrainstineAudioEncoder(enc_cfg)
        gen_full = BrainstineAudioGenerator(gen_cfg)
    assert enc_full.num_parameters == estimate_audio_encoder_params(enc_cfg)["total"]
    assert gen_full.num_parameters == estimate_audio_gen_params(gen_cfg)["total"]
    assert 290_000_000 < enc_full.num_parameters < 350_000_000
    assert 880_000_000 < gen_full.num_parameters < 1_100_000_000

    enc = BrainstineAudioEncoder(AudioEncoderConfig.tiny_debug())
    gen = BrainstineAudioGenerator(AudioGeneratorConfig.tiny_debug())
    wav_in = torch.sin(2 * math.pi * 440.0 * torch.arange(0, 8000, dtype=torch.float32) / 16000.0)
    mel = compute_log_mel_spectrogram(wav_in, n_mels=32)
    eout = enc(mel)
    assert eout["ctc_logits"].ndim == 3 and eout["sound_logits"].shape == (1, 16)
    gmel = gen.generate_mel(torch.randn(1, 64), num_frames=16, mode="music")
    wav_out = vocode_mel_to_waveform(gmel, n_iter=4)
    wav_file = export_waveform_wav(wav_out, tmp_path / "gen.wav")
    assert wav_file.is_file() and wav_file.stat().st_size > 100


def test_multimodal_core_data_isolation_and_14pillars(tmp_path: Path) -> None:
    core = BrainstineMultimodalCore()
    manifest = core.export_manifest(tmp_path / "mm_core.json")
    assert manifest["total_registered_models"] == 7
    assert manifest["operational_model_count"] == 0
    assert manifest["paid_external_apis"] is False

    routed = core.route_request(text="Analyze this video and generate image", attachments=["demo.mp4"])
    assert routed["can_execute_trained_inference"] is False
    assert routed["honest_disclosure"] is not None
    assert detect_modalities(text="Speak this", attachments=["a.wav"])["requested_operation"] == "generation"

    # Dataset isolation: reject cross-split duplicate & keep text tokens isolated
    reg = MultimodalDatasetRegistry(tmp_path / "mm_data")
    assert reg.add_sample(
        MultimodalSampleRecord(
            sample_id="img1",
            modality_type="images",
            source_name="wikimedia_commons",
            source_url="https://commons.wikimedia.org/wiki/File:Test.png",
            license="CC0-1.0",
            content_sha256="a" * 64,
            split="train",
            storage_bytes=1024,
            resolution_wh=(448, 448),
        )
    )
    with pytest.raises(ValueError):
        reg.add_sample(
            MultimodalSampleRecord(
                sample_id="img1_leak",
                modality_type="images",
                source_name="wikimedia_commons",
                source_url="https://commons.wikimedia.org/wiki/File:Test.png",
                license="CC0-1.0",
                content_sha256="a" * 64,
                split="val",
                storage_bytes=1024,
            )
        )
    assert reg.summary()["text_token_accounting_isolated"] is True
    assert reg.summary()["modalities"]["images"]["counted_as_text_tokens"] is False

    pillars = build_14pillar_evaluation_report(core)
    assert pillars["total_pillars"] == 14
    assert {p["pillar_id"] for p in pillars["pillars"]} == set("ABCDEFGHIJKLMN")
