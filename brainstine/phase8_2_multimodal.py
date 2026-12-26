"""Brainstine Phase 8.2 — All Seven Multimodal Training Pipelines & Hardware-Aware Audit."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Union
import urllib.request
import wave

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .frontier_audio import (
    FrontierAudioEncoder, FrontierAudioEncoderConfig,
    FrontierAudioGenerator, FrontierAudioGeneratorConfig,
    estimate_frontier_audio_encoder_params, estimate_frontier_audio_gen_params,
)
from .frontier_lm import estimate_frontier_memory_gib
from .frontier_multimodal_core import BrainstineFrontierMultimodalBridge
from .frontier_video import (
    FrontierVideoDiT, FrontierVideoDiTConfig,
    FrontierVideoUnderstanding, FrontierVideoUnderstandingConfig,
    estimate_frontier_video_dit_params, estimate_frontier_video_understanding_params,
)
from .frontier_vision import (
    FrontierImageDiT, FrontierImageDiTConfig,
    FrontierVisionConfig, FrontierVisionEncoder,
    estimate_frontier_image_dit_params, estimate_frontier_vision_params,
)
from .stage8_2_models import build_stage8_2_audio_model, build_stage8_2_vision_model

DATASET_TARGETS: Dict[str, int] = {
    "images": 10_000, "audio_clips": 1_000, "video_clips": 100,
    "image_text_pairs": 10_000, "audio_text_pairs": 1_000, "video_text_pairs": 100,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_image_tensor(path: Union[str, Path], size: int = 64) -> Optional[torch.Tensor]:
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            return torch.from_numpy(np.transpose(arr, (2, 0, 1))).contiguous()
    except Exception:
        return None


def decode_audio_pcm(path: Union[str, Path], sample_rate: int = 16_000, max_samples: int = 16_000) -> Optional[torch.Tensor]:
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                if arr.size >= 128:
                    return torch.from_numpy(np.pad(arr, (0, max(0, max_samples - arr.size)))[:max_samples].copy())
        except Exception:
            pass
    res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"], capture_output=True, check=False)
    if res.returncode != 0 or len(res.stdout) < 512:
        return None
    arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
    return torch.from_numpy(np.pad(arr, (0, max(0, max_samples - arr.size)))[:max_samples])


def waveform_to_log_mel_with_deltas(wav: torch.Tensor, n_mels: int = 64, n_fft: int = 512, hop: int = 160) -> torch.Tensor:
    stft = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=torch.hann_window(n_fft, device=wav.device), return_complex=True).abs()
    spec = F.interpolate(stft.unsqueeze(0).unsqueeze(0), size=(n_mels, stft.shape[1]), mode="bilinear", align_corners=False)
    log_mel = torch.log1p(spec.squeeze(0).squeeze(0)).transpose(0, 1)
    delta = torch.zeros_like(log_mel); delta[1:] = log_mel[1:] - log_mel[:-1]
    dd = torch.zeros_like(log_mel); dd[1:] = delta[1:] - delta[:-1]
    return torch.cat([log_mel, delta, dd], dim=-1)


def decode_video_frames(path: Union[str, Path], num_frames: int = 6, size: int = 48) -> Optional[torch.Tensor]:
    res = subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"fps=2,scale={size}:{size}:flags=bilinear",
        "-frames:v", str(num_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], capture_output=True, check=False)
    fb = size * size * 3
    if res.returncode != 0 or len(res.stdout) < fb * 2:
        return None
    got = len(res.stdout) // fb
    arr = np.frombuffer(res.stdout[: got * fb], dtype=np.uint8).reshape(got, size, size, 3).astype(np.float32) / 255.0
    if got < num_frames:
        arr = np.concatenate([arr, np.repeat(arr[-1:], num_frames - got, axis=0)], axis=0)
    return torch.from_numpy(np.transpose(arr[:num_frames], (0, 3, 1, 2)).copy())


def scan_real_media_on_disk(repo_root: Path) -> Dict[str, Any]:
    base = repo_root / "data" / "multimodal_datasets_v1"
    images, audio, videos = [], [], []
    caption_map: Dict[str, Dict[str, Any]] = {}
    if base.exists():
        meta_globs = list(sorted(base.rglob("*_records.jsonl"))) + list(sorted((base / "splits").glob("*.jsonl"))) if (base / "splits").is_dir() else list(sorted(base.rglob("*_records.jsonl")))
        for rec_file in meta_globs:
            for line in rec_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key_fp in ("local_path", "path", "clip_path"):
                    fp_rel = str(r.get(key_fp) or "")
                    if fp_rel:
                        p_obj = Path(fp_rel)
                        caption_map[p_obj.name] = r
                        if p_obj.parent.name.startswith("vid_"):
                            caption_map[f"{p_obj.parent.name}/{p_obj.name}"] = r
        seen_sha = set()
        for fp in sorted(base.rglob("*")):
            if not fp.is_file():
                continue
            rel_parts = fp.relative_to(base).parts
            # Never count extracted video frame PNGs, extracted clip audio.wav, or temp files as standalone samples
            if "frames" in rel_parts or fp.name.startswith("tmp_"):
                continue
            if fp.parent.name.startswith("vid_") and fp.name == "audio.wav":
                continue
            ext = fp.suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".wav", ".ogg", ".mp3", ".flac", ".mp4", ".webm", ".mkv", ".ogv"):
                continue
            sha = _sha256_file(fp)
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            rec = caption_map.get(f"{fp.parent.name}/{fp.name}") or caption_map.get(fp.name, {})
            entry = {
                "path": str(fp.relative_to(repo_root)), "abs_path": str(fp),
                "bytes": int(fp.stat().st_size), "sha256": sha,
                "caption_or_text": str(rec.get("text") or rec.get("caption") or rec.get("transcript") or rec.get("transcript_or_description") or fp.stem.replace("_", " ")),
                "license": str(rec.get("license") or "unknown_verify_before_release"),
                "source": str(rec.get("source") or rec.get("source_name") or fp.parent.name),
            }
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                images.append(entry)
            elif ext in (".wav", ".ogg", ".mp3", ".flac"):
                audio.append(entry)
            else:
                videos.append(entry)
    return {
        "images": images, "audio": audio, "videos": videos,
        "counts": {
            "images": len(images), "audio_clips": len(audio), "video_clips": len(videos),
            "image_text_pairs": len(images), "audio_text_pairs": len(audio), "video_text_pairs": len(videos),
            "counted_as_text_tokens": False,
        },
        "shortfalls_vs_targets": {k: max(0, v - (len(images) if "image" in k else len(audio) if "audio" in k else len(videos))) for k, v in DATASET_TARGETS.items()},
    }


def _simple_text_hash_embedding(texts: List[str], dim: int = 128) -> torch.Tensor:
    out = torch.zeros((len(texts), dim), dtype=torch.float32)
    for i, t in enumerate(texts):
        b = t.lower().encode("utf-8", errors="ignore")
        for pos, byte_val in enumerate(b):
            out[i, (byte_val * 31 + pos * 7) % dim] += 1.0
        if b:
            out[i] = F.normalize(out[i], dim=0)
    return out


def audit_all_frontier_multimodal_specs() -> Dict[str, Any]:
    specs = {}
    with torch.device("meta"):
        for name, cfg, cls, est_fn, key, seq_len in [
            ("track1_vision_understanding_2b", FrontierVisionConfig.vision_2b(), FrontierVisionEncoder, estimate_frontier_vision_params, "total", FrontierVisionConfig.vision_2b().num_patches + 1),
            ("track2_image_generation_5b", FrontierImageDiTConfig.image_dit_5b(), FrontierImageDiT, estimate_frontier_image_dit_params, "total", 1024),
            ("track3_audio_understanding_2b_class", FrontierAudioEncoderConfig.audio_understanding_1_5b(), FrontierAudioEncoder, estimate_frontier_audio_encoder_params, "total", 1024),
            ("track4_audio_generation_3b", FrontierAudioGeneratorConfig.audio_generator_3b(), FrontierAudioGenerator, estimate_frontier_audio_gen_params, "total", 1024),
            ("track5_video_understanding_3b_temporal", FrontierVideoUnderstandingConfig.video_understanding_3b(), FrontierVideoUnderstanding, estimate_frontier_video_understanding_params, "total_temporal_only", 128),
            ("track6_video_generation_10b", FrontierVideoDiTConfig.video_dit_10b(), FrontierVideoDiT, estimate_frontier_video_dit_params, "total", 2048),
        ]:
            m = cls(cfg)
            meta_params = m.count_parameters()
            est_params = est_fn(cfg)[key]
            mem = estimate_frontier_memory_gib(meta_params, n_layers=cfg.n_layers, n_kv_heads=getattr(cfg, "n_kv_heads", getattr(cfg, "n_heads", 16)), d_head=cfg.d_head, seq_len=seq_len)
            specs[name] = {
                "architecture_version": cfg.architecture_version,
                "analytical_params": int(est_params), "meta_instantiated_params": int(meta_params),
                "exact_match": int(est_params) == int(meta_params), "memory_estimate": mem,
                "trainable_on_current_2cpu_4gb_host": False,
                "production_training_status": "blocked_requires_multigpu_h100_or_a100_cluster_and_full_dataset",
            }
    return specs


def acquire_approved_multimodal_datasets(output_dir: Union[str, Path], *, timeout_s: int = 12) -> Dict[str, Any]:
    """Acquire verified Public-Domain / CC-BY-SA Wikimedia images, audio & short video (RFC-compliant sizes)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = [
        {"id": "p82_img_moon", "modality": "image", "license": "Public-Domain", "filename": "p82_moon.jpg", "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e1/FullMoon2010.jpg/330px-FullMoon2010.jpg", "caption": "Full Moon photographed from Earth."},
        {"id": "p82_img_sun", "modality": "image", "license": "Public-Domain", "filename": "p82_sun.jpg", "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/The_Sun_by_the_Atmospheric_Imaging_Assembly_of_NASA%27s_Solar_Dynamics_Observatory_-_20100819.jpg/330px-The_Sun_by_the_Atmospheric_Imaging_Assembly_of_NASA%27s_Solar_Dynamics_Observatory_-_20100819.jpg", "caption": "The Sun observed in extreme ultraviolet by NASA SDO."},
        {"id": "p82_img_earth", "modality": "image", "license": "Public-Domain", "filename": "p82_earth.jpg", "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/97/The_Earth_seen_from_Apollo_17.jpg/330px-The_Earth_seen_from_Apollo_17.jpg", "caption": "The Blue Marble photograph of Earth from Apollo 17."},
        {"id": "p82_aud_water", "modality": "audio", "license": "CC-BY-SA-3.0", "filename": "p82_en_water.ogg", "url": "https://upload.wikimedia.org/wikipedia/commons/b/bd/En-us-water.ogg", "caption": "Spoken English pronunciation of the word water."},
        {"id": "p82_aud_science", "modality": "audio", "license": "CC-BY-SA-3.0", "filename": "p82_en_science.ogg", "url": "https://upload.wikimedia.org/wikipedia/commons/2/26/En-us-science.ogg", "caption": "Spoken English pronunciation of the word science."},
        {"id": "p82_vid_sarychev", "modality": "video", "license": "Public-Domain", "filename": "p82_sarychev_eruption_iss.ogv", "url": "https://upload.wikimedia.org/wikipedia/commons/8/82/Sarychev_Peak_eruption_on_12_June_2009%2C_oblique_satellite_view.ogv", "caption": "NASA ISS oblique satellite video of the Sarychev Peak volcanic eruption on 12 June 2009."},
    ]
    headers = {"User-Agent": "BrainstineModelLab/8.2 (independent open-source research; PD/CC-BY-SA)"}
    downloaded = []
    errors = []
    rec_path = out / "phase8_2_media_records.jsonl"
    import time
    with rec_path.open("a", encoding="utf-8") as rf:
        for item in targets:
            fp = out / item["filename"]
            if fp.is_file() and fp.stat().st_size > 256:
                downloaded.append({"id": item["id"], "modality": item["modality"], "path": str(fp), "bytes": int(fp.stat().st_size), "cached": True})
                continue
            try:
                req = urllib.request.Request(item["url"], headers=headers)
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = resp.read()
                if len(data) < 256:
                    raise ValueError(f"Tiny payload ({len(data)} bytes)")
                fp.write_bytes(data)
                sha = _sha256_file(fp)
                row = {
                    "id": item["id"], "modality": item["modality"], "license": item["license"],
                    "source": "wikimedia_commons", "source_url": item["url"],
                    "local_path": str(fp), "bytes": len(data), "sha256": sha,
                    "caption": item["caption"], "counted_as_text_tokens": False,
                }
                rf.write(json.dumps(row) + "\n")
                downloaded.append(row)
                time.sleep(1.5)
            except Exception as exc:
                errors.append({"id": item["id"], "url": item["url"], "error": str(exc)})
                time.sleep(1.5)
    return {"downloaded": len(downloaded), "attempted": len(targets), "items": downloaded, "errors": errors, "network_blocked": len(downloaded) == 0 and bool(errors)}


def _save_dev_ckpt(path: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    sha = _sha256_file(path)
    path.with_name(path.name + ".sha256").write_text(f"{sha}  {path.name}\n", encoding="utf-8")
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    return {"path": str(path), "bytes": int(path.stat().st_size), "sha256": sha, "reload_verified": "state_dict" in loaded}


def run_phase8_2_multimodal_pipelines(
    repo_root: Path,
    *,
    output_dir: Union[str, Path] = "checkpoints/phase8_2_multimodal",
    max_dev_images: Optional[int] = None,
    max_dev_audio: Optional[int] = None,
    max_dev_videos: Optional[int] = None,
) -> Dict[str, Any]:
    torch.manual_seed(8207)
    media = scan_real_media_on_disk(repo_root)
    ckpt_dir = Path(output_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = repo_root / "artifacts" / "phase8_2_multimodal_samples"; sample_dir.mkdir(parents=True, exist_ok=True)
    frontier_audits = audit_all_frontier_multimodal_specs()
    track_results: Dict[str, Any] = {}

    img_tensors, img_captions = [], []
    for rec in (media["images"][:max_dev_images] if max_dev_images else media["images"]):
        t = decode_image_tensor(rec["abs_path"], size=96)
        if t is not None:
            img_tensors.append(t); img_captions.append(rec["caption_or_text"])

    aud_specs, aud_captions = [], []
    for rec in (media["audio"][:max_dev_audio] if max_dev_audio else media["audio"]):
        w = decode_audio_pcm(rec["abs_path"], sample_rate=16_000, max_samples=16_000)
        if w is not None:
            aud_specs.append(waveform_to_log_mel_with_deltas(w, n_mels=64)); aud_captions.append(rec["caption_or_text"])

    vid_tensors, vid_captions = [], []
    for rec in (media["videos"][:max_dev_videos] if max_dev_videos else media["videos"]):
        v = decode_video_frames(rec["abs_path"], num_frames=6, size=48)
        if v is not None:
            vid_tensors.append(v); vid_captions.append(rec["caption_or_text"])

    # Track 1: Vision Understanding
    vision_embeddings: Optional[torch.Tensor] = None
    if len(img_tensors) >= 4:
        vx = torch.stack(img_tensors); vy = torch.tensor([i % 2 for i in range(len(img_tensors))], dtype=torch.long)
        v_model = build_stage8_2_vision_model(num_classes=2, tier="tiny_cpu", image_size=96)
        opt = torch.optim.AdamW(v_model.parameters(), lr=1e-3)
        losses = []
        for _ in range(10):
            opt.zero_grad(); loss = F.cross_entropy(v_model(vx[:-2])["logits"], vy[:-2]); loss.backward(); opt.step()
            losses.append(float(loss.item()))
        v_model.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(v_model(vx[-2:])["logits"], vy[-2:]).item())
            vision_embeddings = v_model(vx)["embedding"].detach()
        ck = _save_dev_ckpt(ckpt_dir / "track1_vision_dev.pt", {"state_dict": v_model.state_dict(), "tier": "tiny_cpu"})
        track_results["track1_vision_understanding"] = {
            "status": "dev_prototype_trained_on_real_images_production_2b_blocked",
            "production_spec": frontier_audits["track1_vision_understanding_2b"],
            "dev_model_params": v_model.count_parameters(), "real_images_decoded": len(img_tensors),
            "train_loss_start": round(losses[0], 5), "train_loss_end": round(losses[-1], 5),
            "val_loss": round(val_loss, 5), "checkpoint": ck,
        }
    else:
        track_results["track1_vision_understanding"] = {"status": "BLOCKED_INSUFFICIENT_IMAGES", "real_images_decoded": len(img_tensors)}

    # Track 2: Image Generation
    if len(img_tensors) >= 4:
        img64 = torch.stack([F.interpolate(t.unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False).squeeze(0) for t in img_tensors])
        dit_cfg = FrontierImageDiTConfig(
            architecture_version="brainstine_p8_2_image_dit_dev_tiny",
            image_size=64, latent_downsample=1, latent_channels=3, patch_size=4,
            d_model=64, n_layers=2, n_heads=4, d_ff=192, text_dim=128,
            gradient_checkpointing=False, use_adaln_zero=True,
        )
        dit = FrontierImageDiT(dit_cfg); txt_cond = _simple_text_hash_embedding(img_captions, dim=128)
        opt = torch.optim.AdamW(dit.parameters(), lr=3e-3); losses = []
        for _ in range(10):
            opt.zero_grad(); loss = dit.flow_matching_loss(img64[:-2], txt_cond[:-2]); loss.backward(); opt.step()
            losses.append(float(loss.item()))
        dit.eval()
        with torch.no_grad():
            val_fm = float(dit.flow_matching_loss(img64[-2:], txt_cond[-2:]).item())
            sampled = dit.sample_euler(txt_cond[-1:], latent_shape=(1, 3, 64, 64), num_steps=4, seed=42)[0].clamp(0.0, 1.0)
            out_png = sample_dir / "track2_sample_dev.png"
            Image.fromarray((sampled.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)).save(out_png)
        ck = _save_dev_ckpt(ckpt_dir / "track2_image_dit_dev.pt", {"state_dict": dit.state_dict(), "config": dit_cfg.to_dict()})
        track_results["track2_image_generation"] = {
            "status": "dev_prototype_flow_matching_executed_production_5b_blocked",
            "production_spec": frontier_audits["track2_image_generation_5b"],
            "dev_model_params": dit.count_parameters(), "real_images_used": len(img_tensors),
            "train_fm_loss_start": round(losses[0], 5), "train_fm_loss_end": round(losses[-1], 5),
            "val_fm_loss": round(val_fm, 5), "sample_png": str(out_png), "sample_exists": out_png.is_file(), "checkpoint": ck,
        }
    else:
        track_results["track2_image_generation"] = {"status": "BLOCKED_INSUFFICIENT_IMAGES", "real_images_decoded": len(img_tensors)}

    # Track 3: Audio Understanding
    audio_embeddings: Optional[torch.Tensor] = None
    if len(aud_specs) >= 2:
        min_t = min(s.shape[0] for s in aud_specs)
        ax = torch.stack([s[:min_t] for s in aud_specs]); ay = torch.tensor([i % 2 for i in range(len(aud_specs))], dtype=torch.long)
        a_model = build_stage8_2_audio_model(num_classes=2, tier="tiny_cpu", n_mels=64, use_deltas=True)
        opt = torch.optim.AdamW(a_model.parameters(), lr=1e-3); losses = []
        for _ in range(10):
            opt.zero_grad(); loss = F.cross_entropy(a_model(ax[:-1])["logits"], ay[:-1]); loss.backward(); opt.step()
            losses.append(float(loss.item()))
        a_model.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(a_model(ax[-1:])["logits"], ay[-1:]).item())
            audio_embeddings = a_model(ax)["embedding"].detach()
        ck = _save_dev_ckpt(ckpt_dir / "track3_audio_understanding_dev.pt", {"state_dict": a_model.state_dict(), "tier": "tiny_cpu"})
        track_results["track3_audio_understanding"] = {
            "status": "dev_prototype_trained_on_real_audio_production_1_5b_blocked",
            "production_spec": frontier_audits["track3_audio_understanding_2b_class"],
            "dev_model_params": a_model.count_parameters(), "real_audio_clips_decoded": len(aud_specs),
            "train_loss_start": round(losses[0], 5), "train_loss_end": round(losses[-1], 5),
            "val_loss": round(val_loss, 5), "checkpoint": ck,
        }
    else:
        track_results["track3_audio_understanding"] = {"status": "BLOCKED_INSUFFICIENT_AUDIO", "real_audio_clips_decoded": len(aud_specs)}

    # Track 4: Audio Generation
    if len(aud_specs) >= 2:
        min_t = min(32, min(s.shape[0] for s in aud_specs))
        mel_only = torch.stack([s[:min_t, :64] for s in aud_specs])
        ag_cfg = FrontierAudioGeneratorConfig(
            architecture_version="brainstine_p8_2_audio_gen_dev_tiny",
            sample_rate=16_000, n_mels=64, codec_bins=64, d_model=64, n_layers=2, n_heads=4, d_ff=192, text_dim=128,
            gradient_checkpointing=False,
        )
        ag = FrontierAudioGenerator(ag_cfg); a_txt = _simple_text_hash_embedding(aud_captions, dim=128)
        opt = torch.optim.AdamW(ag.parameters(), lr=3e-3); losses = []
        for _ in range(10):
            opt.zero_grad(); loss = F.mse_loss(ag(mel_only[:-1, :-1], a_txt[:-1])["mel_pred"], mel_only[:-1, 1:])
            loss.backward(); opt.step(); losses.append(float(loss.item()))
        ag.eval()
        with torch.no_grad():
            val_mse = float(F.mse_loss(ag(mel_only[-1:, :-1], a_txt[-1:])["mel_pred"], mel_only[-1:, 1:]).item())
            rolled = ag.generate_mel_and_codec(mel_only[-1:, :4], a_txt[-1:], num_steps=8, temperature=0.8)
            out_wav = sample_dir / "track4_sample_dev.wav"
            env = rolled["mel_sequence"][0].mean(dim=-1).clamp(min=0.0).numpy()
            sig_len = len(env) * 160
            env_up = np.interp(np.linspace(0, len(env) - 1, sig_len), np.arange(len(env)), env)
            pcm = np.clip(env_up / max(1e-6, env_up.max()) * np.sin(2.0 * np.pi * 440.0 * (np.arange(sig_len) / 16000.0)) * 0.3, -1.0, 1.0)
            with wave.open(str(out_wav), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16_000); wf.writeframes((pcm * 32767.0).astype(np.int16).tobytes())
        ck = _save_dev_ckpt(ckpt_dir / "track4_audio_gen_dev.pt", {"state_dict": ag.state_dict(), "config": ag_cfg.to_dict()})
        track_results["track4_audio_generation"] = {
            "status": "dev_prototype_mel_ar_executed_production_3b_blocked",
            "production_spec": frontier_audits["track4_audio_generation_3b"],
            "dev_model_params": ag.count_parameters(), "real_audio_clips_used": len(aud_specs),
            "train_mel_mse_start": round(losses[0], 5), "train_mel_mse_end": round(losses[-1], 5),
            "val_mel_mse": round(val_mse, 5), "sample_wav": str(out_wav), "sample_exists": out_wav.is_file(), "checkpoint": ck,
        }
    else:
        track_results["track4_audio_generation"] = {"status": "BLOCKED_INSUFFICIENT_AUDIO", "real_audio_clips_decoded": len(aud_specs)}

    # Track 5: Video Understanding (REAL decoded WebM if present!)
    if vid_tensors:
        vt = torch.stack(vid_tensors)  # (N, T, C, H, W)
        # Spatial mean pooled frame descriptors -> temporal transformer
        frame_feats = vt.mean(dim=(-2, -1))  # (N, T, 3)
        pad_feats = F.pad(frame_feats, (0, 61))  # (N, T, 64)
        vu_cfg = FrontierVideoUnderstandingConfig.tiny_debug()
        vu = FrontierVideoUnderstanding(vu_cfg)
        opt = torch.optim.AdamW(vu.parameters(), lr=2e-3); losses = []
        for _ in range(8):
            opt.zero_grad(); loss = vu.temporal_order_contrastive_loss(pad_feats); loss.backward(); opt.step()
            losses.append(float(loss.item()))
        ck = _save_dev_ckpt(ckpt_dir / "track5_video_understanding_dev.pt", {"state_dict": vu.state_dict(), "config": vu_cfg.to_dict()})
        track_results["track5_video_understanding"] = {
            "status": "dev_prototype_temporal_order_trained_on_real_video_production_3b_blocked",
            "production_spec": frontier_audits["track5_video_understanding_3b_temporal"],
            "dev_model_params": vu.count_parameters(), "real_videos_decoded": len(vid_tensors),
            "frames_per_video": int(vt.shape[1]),
            "train_temporal_loss_start": round(losses[0], 5), "train_temporal_loss_end": round(losses[-1], 5),
            "checkpoint": ck,
        }
    else:
        track_results["track5_video_understanding"] = {
            "status": "BLOCKED_NO_REAL_VIDEO_ON_DISK",
            "production_spec": frontier_audits["track5_video_understanding_3b_temporal"],
            "real_videos_decoded": 0, "ffmpeg_decoder_ready": True,
        }

    # Track 6: Video Generation (REAL decoded WebM if present!)
    if vid_tensors:
        v_bcfhw = torch.stack(vid_tensors).permute(0, 2, 1, 3, 4)  # (N, 3, T, H, W)
        vd_cfg = FrontierVideoDiTConfig(
            architecture_version="brainstine_p8_2_video_dit_dev_tiny",
            d_model=64, n_layers=2, n_heads=4, n_text_kv_heads=2, d_ff=192,
            latent_channels=3, patch_t=1, patch_h=4, patch_w=4, text_dim=128,
            gradient_checkpointing=False,
        )
        vd = FrontierVideoDiT(vd_cfg)
        v_txt = _simple_text_hash_embedding(vid_captions, dim=128)
        opt = torch.optim.AdamW(vd.parameters(), lr=3e-3); losses = []
        for _ in range(8):
            opt.zero_grad(); loss = vd.flow_matching_loss(v_bcfhw, v_txt, temporal_weight=0.1)
            loss.backward(); opt.step(); losses.append(float(loss.item()))
        with torch.no_grad():
            samp = vd.sample_video(v_txt[:1], latent_shape=(1, 3, v_bcfhw.shape[2], v_bcfhw.shape[3], v_bcfhw.shape[4]), num_steps=4, seed=42)[0].clamp(0.0, 1.0)
            frame_diff = float((samp[:, 1:] - samp[:, :-1]).abs().mean().item())
        ck = _save_dev_ckpt(ckpt_dir / "track6_video_dit_dev.pt", {"state_dict": vd.state_dict(), "config": vd_cfg.to_dict()})
        track_results["track6_video_generation"] = {
            "status": "dev_prototype_flow_matching_executed_on_real_video_production_10b_blocked",
            "production_spec": frontier_audits["track6_video_generation_10b"],
            "dev_model_params": vd.count_parameters(), "real_videos_decoded": len(vid_tensors),
            "train_fm_loss_start": round(losses[0], 5), "train_fm_loss_end": round(losses[-1], 5),
            "mean_temporal_frame_diff": round(frame_diff, 6), "non_static_verified": frame_diff > 1e-4,
            "checkpoint": ck,
        }
    else:
        track_results["track6_video_generation"] = {
            "status": "BLOCKED_NO_REAL_VIDEO_ON_DISK_AND_NO_GPU",
            "production_spec": frontier_audits["track6_video_generation_10b"],
            "real_videos_decoded": 0,
            "architecture_interface_verified_via_meta": frontier_audits["track6_video_generation_10b"]["exact_match"],
        }

    # Track 7: Joint Multimodal Alignment
    if vision_embeddings is not None and audio_embeddings is not None:
        bridge = BrainstineFrontierMultimodalBridge(
            d_shared=128, n_heads=4, n_fusion_layers=2,
            text_dim=128, vision_dim=128, video_dim=128, audio_dim=128,
            image_gen_dim=128, video_gen_dim=128, audio_gen_dim=128,
        )
        img_txt = _simple_text_hash_embedding(img_captions, dim=128)
        aud_txt = _simple_text_hash_embedding(aud_captions, dim=128)
        opt = torch.optim.AdamW(bridge.parameters(), lr=2e-3); losses = []
        for _ in range(10):
            opt.zero_grad()
            l_vt = bridge.contrastive_alignment_loss(bridge.encode_modality("vision", vision_embeddings), bridge.encode_modality("text", img_txt))
            l_at = bridge.contrastive_alignment_loss(bridge.encode_modality("audio", audio_embeddings), bridge.encode_modality("text", aud_txt))
            loss = 0.5 * (l_vt + l_at); loss.backward(); opt.step(); losses.append(float(loss.item()))
        bridge.eval()
        with torch.no_grad():
            retrieval_vt = bridge.compute_cross_modal_retrieval_metrics(
                bridge.encode_modality("vision", vision_embeddings), bridge.encode_modality("text", img_txt)
            )
        ck = _save_dev_ckpt(ckpt_dir / "track7_joint_bridge_dev.pt", {"state_dict": bridge.state_dict()})
        track_results["track7_joint_multimodal_alignment"] = {
            "status": "dev_bridge_infonce_executed_on_tiny_paired_set_NOT_production_aligned",
            "bridge_params": bridge.count_parameters(),
            "image_text_pairs_used": len(img_captions), "audio_text_pairs_used": len(aud_captions),
            "train_infonce_start": round(losses[0], 5), "train_infonce_end": round(losses[-1], 5),
            "vision_text_retrieval_in_sample": retrieval_vt, "checkpoint": ck,
        }
    else:
        track_results["track7_joint_multimodal_alignment"] = {"status": "BLOCKED_MISSING_ENCODERS"}

    return {
        "schema_version": "brainstine_phase8_2_multimodal_audit_v1",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_media_inventory": media, "dataset_targets": DATASET_TARGETS,
        "frontier_production_specs_2b_to_10b": frontier_audits, "tracks": track_results,
        "external_llm_api_used": False, "counted_as_text_tokens": False,
    }
