#!/usr/bin/env python3
"""Stage 7: Real Development Training & Evaluation Across Vision, Image DiT, Audio, Video & Fusion.

Strictly uses genuine open-licensed media acquired into `data/multimodal_datasets_v1/`
(images, 16kHz mono WAV audio, extracted non-static video frames + AV audio tracks).
Zero fake telemetry, zero external LLM/media APIs, zero pretrained weights.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import wave

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)

from brainstine.audio_models import (
    AudioEncoderConfig,
    AudioGeneratorConfig,
    BrainstineAudioEncoder,
    BrainstineAudioGenerator,
    compute_log_mel_spectrogram,
    export_waveform_wav,
    vocode_mel_to_waveform,
)
from brainstine.frontier_audio import (
    FrontierAudioEncoder,
    FrontierAudioEncoderConfig,
    FrontierAudioGenerator,
    FrontierAudioGeneratorConfig,
)
from brainstine.frontier_multimodal_core import BrainstineFrontierMultimodalBridge
from brainstine.frontier_multimodal_train import (
    train_step_audio_encoder,
    train_step_audio_generator,
    train_step_image_dit,
    train_step_video_dit,
)
from brainstine.frontier_video import (
    FrontierVideoDiT,
    FrontierVideoDiTConfig,
    FrontierVideoUnderstanding,
    FrontierVideoUnderstandingConfig,
)
from brainstine.frontier_vision import (
    FrontierImageDiT,
    FrontierImageDiTConfig,
    FrontierVisionConfig,
    FrontierVisionEncoder,
)
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.video_dit import verify_non_static_video

DATA_DIR = ROOT / "data" / "multimodal_datasets_v1"
SPLITS_DIR = DATA_DIR / "splits"
OUT_DIR = ROOT / "artifacts" / "major_execution_v2"
CKPT_DIR = OUT_DIR / "multimodal_checkpoints"
SAMPLE_DIR = OUT_DIR / "multimodal_samples"
TOK_V3_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _save_mm_checkpoint(name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    p = CKPT_DIR / f"{name}.pt"
    tmp = p.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    sha = _sha256_file(p)
    meta = {"path": str(p), "sha256": sha, "size_bytes": p.stat().st_size, "saved_at_utc": datetime.now(timezone.utc).isoformat()}
    p.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _load_jsonl_split(prefix: str, split: str) -> List[Dict[str, Any]]:
    p = SPLITS_DIR / f"{prefix}_{split}.jsonl"
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_image_tensor(path: str, size: int = 56) -> torch.Tensor:
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _load_wav_tensor(path: str, max_samples: int = 48_000) -> torch.Tensor:
    with wave.open(path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if len(arr) > max_samples:
        arr = arr[:max_samples]
    elif len(arr) < 4096:
        arr = np.pad(arr, (0, 4096 - len(arr)))
    return torch.from_numpy(arr)


def _tensor_to_png(t_chw: torch.Tensor, out_path: Path) -> None:
    x = ((t_chw.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    arr = x.permute(1, 2, 0).numpy()
    Image.fromarray(arr, mode="RGB").save(out_path, format="PNG")


class TextCaptionEmbedder(nn.Module):
    """Lightweight Brainstine-tokenizer caption encoder (no external LLM/weights)."""

    def __init__(self, tok: BrainstineTokenizer, d_model: int = 64) -> None:
        super().__init__()
        self.tok = tok
        self.emb = nn.Embedding(tok.vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.emb.weight, std=0.05)

    def encode_texts(self, texts: List[str], max_len: int = 24) -> torch.Tensor:
        rows = []
        for t in texts:
            ids = self.tok.encode(t or "sample", add_bos=True, add_eos=True)[:max_len]
            if len(ids) < max_len:
                ids = ids + [self.tok.pad_token_id] * (max_len - len(ids))
            rows.append(ids)
        t_ids = torch.tensor(rows, dtype=torch.long)
        mask = (t_ids != self.tok.pad_token_id).float().unsqueeze(-1)
        h = self.emb(t_ids)
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.proj(pooled), dim=-1)


class TinyLatentPatchCodec(nn.Module):
    """Small learned 56x56 <-> 4x8x8 image latent codec for DiT & VDiT real-pixel decoding."""

    def __init__(self, latent_ch: int = 4) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, latent_ch, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 16
            nn.Conv2d(latent_ch, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Upsample(size=(56, 56), mode="bilinear", align_corners=False),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)


def main() -> None:
    t0 = time.perf_counter()
    random.seed(42)
    torch.manual_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    tok = BrainstineTokenizer.load(TOK_V3_PATH)
    cap_enc = TextCaptionEmbedder(tok, d_model=64)

    img_train = _load_jsonl_split("images", "train")
    img_eval = _load_jsonl_split("images", "val") + _load_jsonl_split("images", "test")
    if not img_eval and len(img_train) > 4:
        img_eval = img_train[-4:]
        img_train = img_train[:-4]

    aud_train = _load_jsonl_split("audio", "train")
    aud_eval = _load_jsonl_split("audio", "val") + _load_jsonl_split("audio", "test")
    if not aud_eval and len(aud_train) > 3:
        aud_eval = aud_train[-3:]
        aud_train = aud_train[:-3]

    vid_train = _load_jsonl_split("video", "train")
    vid_eval = _load_jsonl_split("video", "val") + _load_jsonl_split("video", "test")
    if not vid_eval and len(vid_train) > 2:
        vid_eval = vid_train[-2:]
        vid_train = vid_train[:-2]

    print(
        f"[Stage7] Loaded real open-licensed media -> images(tr={len(img_train)}, ev={len(img_eval)}), "
        f"audio(tr={len(aud_train)}, ev={len(aud_eval)}), video(tr={len(vid_train)}, ev={len(vid_eval)})",
        flush=True,
    )

    results: Dict[str, Any] = {
        "schema_version": "brainstine_stage7_multimodal_dev_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "honest_scale_note": "All trained models use tiny_debug dev configurations on real open-licensed Wikimedia Commons media; 1.5B-10B frontier configs are architecture-verified separately.",
        "data_counts": {
            "images_train": len(img_train), "images_eval": len(img_eval),
            "audio_train": len(aud_train), "audio_eval": len(aud_eval),
            "video_train": len(vid_train), "video_eval": len(vid_eval),
        },
        "models": {},
        "generated_samples": {},
    }

    # Preload tensors once cleanly
    tr_imgs = torch.stack([_load_image_tensor(r["local_path"], 56) for r in img_train])
    tr_img_caps = [r["caption"] for r in img_train]
    img_domains = sorted({r["domain"] for r in img_train + img_eval})
    dom_to_id = {d: i for i, d in enumerate(img_domains)}
    tr_img_y = torch.tensor([dom_to_id[r["domain"]] for r in img_train], dtype=torch.long)

    ev_imgs = torch.stack([_load_image_tensor(r["local_path"], 56) for r in img_eval])
    ev_img_caps = [r["caption"] for r in img_eval]
    ev_img_y = torch.tensor([dom_to_id[r["domain"]] for r in img_eval], dtype=torch.long)

    # =========================================================================
    # 1. VISION UNDERSTANDING (FrontierVisionEncoder tiny_debug)
    # =========================================================================
    vit = FrontierVisionEncoder(FrontierVisionConfig.tiny_debug())
    vis_cls_head = nn.Linear(64, max(2, len(img_domains)))
    opt_vis = torch.optim.AdamW(list(vit.parameters()) + list(vis_cls_head.parameters()) + list(cap_enc.parameters()), lr=1.2e-3)

    def _eval_vision() -> Dict[str, float]:
        vit.eval(); vis_cls_head.eval(); cap_enc.eval()
        with torch.no_grad():
            vo = vit(ev_imgs)
            t_emb = cap_enc.encode_texts(ev_img_caps)
            v_n = vo["pooled_normalized"]
            sim = v_n @ t_emb.t()
            labels = torch.arange(len(ev_img_caps))
            align_loss = float(F.cross_entropy(sim * 10.0, labels).item())
            r_at_1 = float((sim.argmax(dim=-1) == labels).float().mean().item())
            logits = vis_cls_head(vo["pooled"])
            cls_acc = float((logits.argmax(dim=-1) == ev_img_y).float().mean().item())
        return {"val_align_loss": round(align_loss, 4), "val_r_at_1": round(r_at_1, 4), "val_domain_acc": round(cls_acc, 4)}

    vis_before = _eval_vision()
    vis_losses: List[float] = []
    for step in range(40):
        vit.train(); vis_cls_head.train(); cap_enc.train()
        idx = torch.randperm(len(tr_imgs))[: min(8, len(tr_imgs))]
        bx = tr_imgs[idx]
        by = tr_img_y[idx]
        bcaps = [tr_img_caps[int(i)] for i in idx]
        opt_vis.zero_grad(set_to_none=True)
        vo = vit(bx)
        t_emb = cap_enc.encode_texts(bcaps)
        logits_align = 10.0 * (vo["pooled_normalized"] @ t_emb.t())
        labels = torch.arange(len(bcaps))
        loss_align = 0.5 * (F.cross_entropy(logits_align, labels) + F.cross_entropy(logits_align.t(), labels))
        loss_cls = F.cross_entropy(vis_cls_head(vo["pooled"]), by)
        loss = loss_align + loss_cls
        loss.backward()
        opt_vis.step()
        vis_losses.append(float(loss.item()))
    vis_after = _eval_vision()
    ckpt_vis = _save_mm_checkpoint("frontier_vision_dev", {"vit": vit.state_dict(), "cls_head": vis_cls_head.state_dict(), "cap_enc": cap_enc.state_dict()})
    results["models"]["vision_understanding_dev"] = {
        "architecture_spec": "FrontierVisionEncoder.tiny_debug (stand-in for vision_2b)",
        "params": vit.count_parameters(),
        "steps": 40,
        "train_loss_first": round(vis_losses[0], 4),
        "train_loss_final": round(vis_losses[-1], 4),
        "eval_before": vis_before,
        "eval_after": vis_after,
        "checkpoint": ckpt_vis,
    }
    print(f"[Stage7][Vision] train {vis_losses[0]:.3f}->{vis_losses[-1]:.3f} | val_acc {vis_before['val_domain_acc']}->{vis_after['val_domain_acc']} | R@1 {vis_before['val_r_at_1']}->{vis_after['val_r_at_1']}", flush=True)

    # =========================================================================
    # 2. IMAGE GENERATION DiT (FrontierImageDiT tiny_debug + Pixel Codec)
    # =========================================================================
    codec = TinyLatentPatchCodec(latent_ch=4)
    img_dit = FrontierImageDiT(FrontierImageDiTConfig.tiny_debug())
    opt_codec = torch.optim.AdamW(codec.parameters(), lr=2e-3)
    codec_losses: List[float] = []
    for _ in range(30):
        idx = torch.randperm(len(tr_imgs))[: min(8, len(tr_imgs))]
        bx = tr_imgs[idx]
        opt_codec.zero_grad(set_to_none=True)
        recon = codec.decode(codec.encode(bx))
        l_rec = F.mse_loss(recon, bx)
        l_rec.backward()
        opt_codec.step()
        codec_losses.append(float(l_rec.item()))

    with torch.no_grad():
        tr_latents = codec.encode(tr_imgs).detach()
        ev_latents = codec.encode(ev_imgs).detach()
        tr_cap_frozen = cap_enc.encode_texts(tr_img_caps).detach()
        ev_cap_frozen = cap_enc.encode_texts(ev_img_caps).detach()

    img_dit.eval()
    with torch.no_grad():
        torch.manual_seed(42)
        dit_val_before = float(img_dit.flow_matching_loss(ev_latents, ev_cap_frozen).item())
    opt_dit = torch.optim.AdamW(img_dit.parameters(), lr=1.5e-3)
    dit_losses: List[float] = []
    for _ in range(45):
        idx = torch.randperm(len(tr_latents))[: min(8, len(tr_latents))]
        loss = train_step_image_dit(img_dit, tr_latents[idx], tr_cap_frozen[idx], opt_dit)
        dit_losses.append(loss)
    img_dit.eval()
    with torch.no_grad():
        torch.manual_seed(42)
        dit_val_after = float(img_dit.flow_matching_loss(ev_latents, ev_cap_frozen).item())
        gen_lat = img_dit.sample_euler(ev_cap_frozen[:2], latent_shape=(2, 4, 8, 8), num_steps=8, seed=123)
        gen_imgs = codec.decode(gen_lat)
        p1 = SAMPLE_DIR / "generated_image_sample_1.png"
        p2 = SAMPLE_DIR / "generated_image_sample_2.png"
        _tensor_to_png(gen_imgs[0], p1)
        _tensor_to_png(gen_imgs[1], p2)
    ckpt_dit = _save_mm_checkpoint("frontier_image_dit_dev", {"img_dit": img_dit.state_dict(), "codec": codec.state_dict()})
    results["models"]["image_generation_dit_dev"] = {
        "architecture_spec": "FrontierImageDiT.tiny_debug + TinyLatentPatchCodec (stand-in for image_dit_5b)",
        "params": img_dit.count_parameters(),
        "codec_recon_mse_final": round(codec_losses[-1], 4),
        "steps": 45,
        "train_flow_loss_first": round(dit_losses[0], 4),
        "train_flow_loss_final": round(dit_losses[-1], 4),
        "val_flow_loss_before": round(dit_val_before, 4),
        "val_flow_loss_after": round(dit_val_after, 4),
        "checkpoint": ckpt_dit,
    }
    results["generated_samples"]["images"] = [str(p1), str(p2)]
    print(f"[Stage7][ImageDiT] train_flow {dit_losses[0]:.3f}->{dit_losses[-1]:.3f} | val_flow {dit_val_before:.3f}->{dit_val_after:.3f}", flush=True)

    # =========================================================================
    # 3. AUDIO UNDERSTANDING (FrontierAudioEncoder + BrainstineAudioEncoder)
    # =========================================================================
    def _prep_audio_mels(rows: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        wavs = torch.stack([_load_wav_tensor(r["local_path"], max_samples=20_480) for r in rows])
        mels = compute_log_mel_spectrogram(wavs, sample_rate=16000, n_fft=512, hop_length=160, n_mels=32)[:, :96, :]
        kind_map = {"speech_transcripts": 0, "music": 1, "audio": 2}
        ys = torch.zeros((len(rows), 16), dtype=torch.float32)
        for i, r in enumerate(rows):
            ys[i, kind_map.get(r["audio_kind"], 2)] = 1.0
        caps = [r["transcript_or_description"] for r in rows]
        return mels, ys, caps

    tr_mels, tr_aud_y, tr_aud_caps = _prep_audio_mels(aud_train)
    ev_mels, ev_aud_y, ev_aud_caps = _prep_audio_mels(aud_eval)

    f_aud_enc = FrontierAudioEncoder(FrontierAudioEncoderConfig.tiny_debug())
    b_aud_enc = BrainstineAudioEncoder(AudioEncoderConfig.tiny_debug())
    opt_fa = torch.optim.AdamW(f_aud_enc.parameters(), lr=1.2e-3)
    opt_ba = torch.optim.AdamW(b_aud_enc.parameters(), lr=1.2e-3)

    def _eval_aud_enc(mod: nn.Module) -> Dict[str, float]:
        mod.eval()
        with torch.no_grad():
            o = mod(ev_mels)
            bce = float(F.binary_cross_entropy_with_logits(o["sound_logits"].float(), ev_aud_y).item())
            acc = float((o["sound_logits"][:, :3].argmax(dim=-1) == ev_aud_y[:, :3].argmax(dim=-1)).float().mean().item())
        return {"val_bce_loss": round(bce, 4), "val_3class_acc": round(acc, 4)}

    fa_before = _eval_aud_enc(f_aud_enc)
    ba_before = _eval_aud_enc(b_aud_enc)
    fa_losses: List[float] = []
    ba_losses: List[float] = []
    for _ in range(45):
        idx = torch.randperm(len(tr_mels))[: min(6, len(tr_mels))]
        fa_losses.append(train_step_audio_encoder(f_aud_enc, tr_mels[idx], tr_aud_y[idx], opt_fa))
        ba_losses.append(train_step_audio_encoder(b_aud_enc, tr_mels[idx], tr_aud_y[idx], opt_ba))
    fa_after = _eval_aud_enc(f_aud_enc)
    ba_after = _eval_aud_enc(b_aud_enc)
    ckpt_aud_enc = _save_mm_checkpoint("audio_encoders_dev", {"frontier_audio_encoder": f_aud_enc.state_dict(), "brainstine_audio_encoder": b_aud_enc.state_dict()})
    results["models"]["audio_understanding_dev"] = {
        "frontier_1_5b_standin_params": f_aud_enc.count_parameters(),
        "audio_300m_standin_params": b_aud_enc.count_parameters(),
        "steps": 45,
        "frontier_train_bce": [round(fa_losses[0], 4), round(fa_losses[-1], 4)],
        "frontier_eval_before": fa_before,
        "frontier_eval_after": fa_after,
        "audio_300m_eval_before": ba_before,
        "audio_300m_eval_after": ba_after,
        "checkpoint": ckpt_aud_enc,
    }
    print(f"[Stage7][AudioEnc] Frontier val_bce {fa_before['val_bce_loss']}->{fa_after['val_bce_loss']} | acc {fa_before['val_3class_acc']}->{fa_after['val_3class_acc']}", flush=True)

    # =========================================================================
    # 4. AUDIO GENERATION (FrontierAudioGenerator + BrainstineAudioGenerator -> WAV)
    # =========================================================================
    f_aud_gen = FrontierAudioGenerator(FrontierAudioGeneratorConfig.tiny_debug())
    b_aud_gen = BrainstineAudioGenerator(AudioGeneratorConfig.tiny_debug())
    opt_fg = torch.optim.AdamW(f_aud_gen.parameters(), lr=1.2e-3)
    opt_bg = torch.optim.AdamW(b_aud_gen.parameters(), lr=1.2e-3)
    tr_acaps = cap_enc.encode_texts(tr_aud_caps).detach()
    ev_acaps = cap_enc.encode_texts(ev_aud_caps).detach()

    def _quantize_mel(m: torch.Tensor) -> torch.Tensor:
        return (m.mean(dim=-1).clamp(0.0, 6.0) / 6.0 * 63.0).long().clamp(0, 63)

    f_aud_gen.eval()
    with torch.no_grad():
        fg_before = float(F.l1_loss(f_aud_gen(ev_mels[:, :-1], ev_acaps)["mel_pred"], ev_mels[:, 1:]).item())
        bg_before = float(F.l1_loss(b_aud_gen(ev_mels[:, :-1], ev_acaps), ev_mels[:, 1:]).item())

    fg_losses: List[float] = []
    bg_losses: List[float] = []
    for _ in range(45):
        idx = torch.randperm(len(tr_mels))[: min(6, len(tr_mels))]
        m_in = tr_mels[idx, :-1]
        m_tg = tr_mels[idx, 1:]
        c_tg = _quantize_mel(m_tg)
        res_fg = train_step_audio_generator(f_aud_gen, m_in, m_tg, c_tg, tr_acaps[idx], opt_fg)
        fg_losses.append(res_fg["mel_loss"])
        b_aud_gen.train()
        opt_bg.zero_grad(set_to_none=True)
        bl = F.l1_loss(b_aud_gen(m_in, tr_acaps[idx]), m_tg)
        bl.backward()
        opt_bg.step()
        bg_losses.append(float(bl.item()))

    f_aud_gen.eval(); b_aud_gen.eval()
    with torch.no_grad():
        fg_after = float(F.l1_loss(f_aud_gen(ev_mels[:, :-1], ev_acaps)["mel_pred"], ev_mels[:, 1:]).item())
        bg_after = float(F.l1_loss(b_aud_gen(ev_mels[:, :-1], ev_acaps), ev_mels[:, 1:]).item())
        gen_mel = b_aud_gen.generate_mel(ev_acaps[:1], num_frames=80, mode="music")
        wav_gen = vocode_mel_to_waveform(gen_mel, sample_rate=16000, n_fft=512, hop_length=160, n_iter=12)
        wav_out_path = SAMPLE_DIR / "generated_audio_sample.wav"
        export_waveform_wav(wav_gen, wav_out_path, sample_rate=16000)

    ckpt_aud_gen = _save_mm_checkpoint("audio_generators_dev", {"frontier_audio_gen": f_aud_gen.state_dict(), "brainstine_audio_gen": b_aud_gen.state_dict()})
    results["models"]["audio_generation_dev"] = {
        "frontier_3b_standin_params": f_aud_gen.count_parameters(),
        "audio_1b_standin_params": b_aud_gen.count_parameters(),
        "steps": 45,
        "frontier_val_mel_l1": [round(fg_before, 4), round(fg_after, 4)],
        "audio_1b_val_mel_l1": [round(bg_before, 4), round(bg_after, 4)],
        "generated_wav_bytes": wav_out_path.stat().st_size,
        "checkpoint": ckpt_aud_gen,
    }
    results["generated_samples"]["audio_wav"] = str(wav_out_path)
    print(f"[Stage7][AudioGen] Frontier val_mel_L1 {fg_before:.3f}->{fg_after:.3f} | WAV bytes={wav_out_path.stat().st_size}", flush=True)

    # =========================================================================
    # 5. VIDEO UNDERSTANDING & VIDEO DiT (Real extracted frames + motion check)
    # =========================================================================
    def _load_video_frames(row: Dict[str, Any], n_frames: int = 6) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        fps = [Path(p) for p in row["frame_paths"][:n_frames]]
        while len(fps) < n_frames:
            fps.append(fps[-1])
        frames = torch.stack([_load_image_tensor(str(p), 56) for p in fps])  # (T, C, H, W)
        aud_m: Optional[torch.Tensor] = None
        if row.get("audio_wav_path") and Path(row["audio_wav_path"]).is_file():
            w = _load_wav_tensor(row["audio_wav_path"], max_samples=16_000)
            aud_m = compute_log_mel_spectrogram(w.unsqueeze(0), sample_rate=16000, n_fft=512, hop_length=160, n_mels=32)[0, :32, :]
        return frames, aud_m

    tr_vid_items = [_load_video_frames(r, 6) for r in vid_train]
    ev_vid_items = [_load_video_frames(r, 6) for r in vid_eval]
    tr_vids = torch.stack([it[0] for it in tr_vid_items])  # (B, T, C, H, W)
    ev_vids = torch.stack([it[0] for it in ev_vid_items])
    tr_vid_caps = cap_enc.encode_texts([r["caption"] for r in vid_train]).detach()
    ev_vid_caps = cap_enc.encode_texts([r["caption"] for r in vid_eval]).detach()

    # Encode video frames through shared VisionEncoder -> (B, T, 64)
    vit.eval()
    with torch.no_grad():
        b_tr, t_v, c_v, h_v, w_v = tr_vids.shape
        tr_vfeats = vit(tr_vids.view(b_tr * t_v, c_v, h_v, w_v))["pooled"].view(b_tr, t_v, 64)
        b_ev = ev_vids.shape[0]
        ev_vfeats = vit(ev_vids.view(b_ev * t_v, c_v, h_v, w_v))["pooled"].view(b_ev, t_v, 64)
        tr_vlat = codec.encode(tr_vids.view(b_tr * t_v, c_v, h_v, w_v)).view(b_tr, t_v, 4, 8, 8).permute(0, 2, 1, 3, 4).contiguous()
        ev_vlat = codec.encode(ev_vids.view(b_ev * t_v, c_v, h_v, w_v)).view(b_ev, t_v, 4, 8, 8).permute(0, 2, 1, 3, 4).contiguous()

    vund = FrontierVideoUnderstanding(FrontierVideoUnderstandingConfig.tiny_debug())
    opt_vu = torch.optim.AdamW(vund.parameters(), lr=1.5e-3)

    def _eval_vund() -> Dict[str, float]:
        vund.eval()
        with torch.no_grad():
            real_scores = vund(ev_vfeats)["motion_scores"].mean(dim=1)
            static_feats = ev_vfeats[:, :1, :].expand_as(ev_vfeats)
            stat_scores = vund(static_feats)["motion_scores"].mean(dim=1)
            acc = float(((real_scores > 0.5).float().sum() + (stat_scores < 0.5).float().sum()) / float(2 * len(real_scores)))
            gap = float((real_scores.mean() - stat_scores.mean()).item())
        return {"val_motion_acc": round(acc, 4), "real_vs_static_score_gap": round(gap, 4)}

    vu_before = _eval_vund()
    vu_losses: List[float] = []
    for _ in range(35):
        vund.train()
        opt_vu.zero_grad(set_to_none=True)
        static_in = tr_vfeats[:, :1, :].expand_as(tr_vfeats)
        s_real = vund(tr_vfeats)["motion_scores"]
        s_stat = vund(static_in)["motion_scores"]
        loss_vu = F.binary_cross_entropy(s_real.clamp(1e-4, 1 - 1e-4), torch.ones_like(s_real)) + \
                  F.binary_cross_entropy(s_stat.clamp(1e-4, 1 - 1e-4), torch.zeros_like(s_stat))
        loss_vu.backward()
        opt_vu.step()
        vu_losses.append(float(loss_vu.item()))
    vu_after = _eval_vund()
    ckpt_vu = _save_mm_checkpoint("frontier_video_understanding_dev", {"vund": vund.state_dict()})

    vdit = FrontierVideoDiT(FrontierVideoDiTConfig.tiny_debug())
    opt_vd = torch.optim.AdamW(vdit.parameters(), lr=1.5e-3)
    vdit.eval()
    with torch.no_grad():
        torch.manual_seed(42)
        vd_before = float(vdit.flow_matching_loss(ev_vlat, ev_vid_caps, temporal_weight=0.1).item())
    vd_losses: List[float] = []
    for _ in range(40):
        vd_losses.append(train_step_video_dit(vdit, tr_vlat, tr_vid_caps, opt_vd))
    vdit.eval()
    with torch.no_grad():
        torch.manual_seed(42)
        vd_after = float(vdit.flow_matching_loss(ev_vlat, ev_vid_caps, temporal_weight=0.1).item())
        # Euler sample 1 video clip (B=1, C=4, T=6, H=8, W=8)
        x_vid = torch.randn((1, 4, 6, 8, 8))
        dt = 1.0 / 6.0
        for i in range(6):
            tv = torch.full((1,), i * dt * 1000.0)
            x_vid = x_vid + dt * vdit(x_vid, tv, ev_vid_caps[:1])
        motion_chk = verify_non_static_video(x_vid)
        dec_frames = codec.decode(x_vid[0].permute(1, 0, 2, 3))  # (6, 3, 56, 56)
        strip = torch.cat([dec_frames[i] for i in range(6)], dim=2)  # (3, 56, 336)
        vstrip_path = SAMPLE_DIR / "generated_video_frames.png"
        _tensor_to_png(strip, vstrip_path)
    ckpt_vd = _save_mm_checkpoint("frontier_video_dit_dev", {"vdit": vdit.state_dict()})

    results["models"]["video_understanding_dev"] = {
        "architecture_spec": "FrontierVideoUnderstanding.tiny_debug (stand-in for video_understanding_3b)",
        "params": vund.count_parameters(),
        "steps": 35,
        "train_bce": [round(vu_losses[0], 4), round(vu_losses[-1], 4)],
        "eval_before": vu_before,
        "eval_after": vu_after,
        "checkpoint": ckpt_vu,
    }
    results["models"]["video_generation_vdit_dev"] = {
        "architecture_spec": "FrontierVideoDiT.tiny_debug (stand-in for video_dit_10b)",
        "params": vdit.count_parameters(),
        "steps": 40,
        "train_flow_loss": [round(vd_losses[0], 4), round(vd_losses[-1], 4)],
        "val_flow_loss": [round(vd_before, 4), round(vd_after, 4)],
        "non_static_verification": motion_chk,
        "checkpoint": ckpt_vd,
    }
    results["generated_samples"]["video_strip_png"] = str(vstrip_path)
    print(f"[Stage7][Video] Und motion_acc {vu_before['val_motion_acc']}->{vu_after['val_motion_acc']} | VDiT val_flow {vd_before:.3f}->{vd_after:.3f} | non_static={motion_chk['valid_temporal_motion']}", flush=True)

    # =========================================================================
    # 6. UNIFIED MULTIMODAL BRIDGE FUSION (Text + Vision + Audio + Video)
    # =========================================================================
    bridge = BrainstineFrontierMultimodalBridge(
        d_shared=64, n_heads=4, n_fusion_layers=2,
        text_dim=64, vision_dim=64, video_dim=64, audio_dim=64,
        image_gen_dim=64, video_gen_dim=64, audio_gen_dim=64,
    )
    opt_br = torch.optim.AdamW(bridge.parameters(), lr=1.5e-3)
    vit.eval(); f_aud_enc.eval()
    with torch.no_grad():
        tr_v_pool = vit(tr_imgs)["pooled"]
        ev_v_pool = vit(ev_imgs)["pooled"]
        tr_a_pool = f_aud_enc(tr_mels)["pooled"]
        ev_a_pool = f_aud_enc(ev_mels)["pooled"]

    def _eval_bridge() -> Dict[str, float]:
        bridge.eval()
        with torch.no_grad():
            ev = bridge.encode_modality("vision", ev_v_pool)
            et = bridge.encode_modality("text", ev_cap_frozen)
            loss_va = float(bridge.contrastive_alignment_loss(ev, et).item())
            ea = bridge.encode_modality("audio", ev_a_pool)
            eta = bridge.encode_modality("text", ev_acaps)
            loss_aa = float(bridge.contrastive_alignment_loss(ea, eta).item())
            fused = bridge.fuse({"text": ev_cap_frozen[:2], "vision": ev_v_pool[:2], "audio": ev_a_pool[:2], "video": ev_vfeats.mean(dim=1)[:2]})
        return {
            "val_vision_text_loss": round(loss_va, 4),
            "val_audio_text_loss": round(loss_aa, 4),
            "fused_tokens_shape": list(fused["fused_tokens"].shape),
        }

    br_before = _eval_bridge()
    br_losses: List[float] = []
    for _ in range(40):
        bridge.train()
        opt_br.zero_grad(set_to_none=True)
        iv = torch.randperm(len(tr_v_pool))[: min(8, len(tr_v_pool))]
        ia = torch.randperm(len(tr_a_pool))[: min(6, len(tr_a_pool))]
        l_vt = bridge.contrastive_alignment_loss(bridge.encode_modality("vision", tr_v_pool[iv]), bridge.encode_modality("text", tr_cap_frozen[iv]))
        l_at = bridge.contrastive_alignment_loss(bridge.encode_modality("audio", tr_a_pool[ia]), bridge.encode_modality("text", tr_acaps[ia]))
        fused = bridge.fuse({"text": tr_cap_frozen[:2], "vision": tr_v_pool[:2], "audio": tr_a_pool[:2], "video": tr_vfeats.mean(dim=1)[:2]})
        l_dec = F.mse_loss(fused["decoded_conditions"]["to_image_dit"], tr_cap_frozen[:2])
        loss = l_vt + l_at + 0.25 * l_dec
        loss.backward()
        opt_br.step()
        br_losses.append(float(loss.item()))
    br_after = _eval_bridge()
    ckpt_br = _save_mm_checkpoint("frontier_multimodal_bridge_dev", {"bridge": bridge.state_dict()})
    results["models"]["multimodal_bridge_dev"] = {
        "architecture_spec": "BrainstineFrontierMultimodalBridge (d_shared=64)",
        "params": bridge.count_parameters(),
        "steps": 40,
        "train_loss": [round(br_losses[0], 4), round(br_losses[-1], 4)],
        "eval_before": br_before,
        "eval_after": br_after,
        "checkpoint": ckpt_br,
    }
    print(f"[Stage7][Bridge] val_vision_text {br_before['val_vision_text_loss']}->{br_after['val_vision_text_loss']} | val_audio_text {br_before['val_audio_text_loss']}->{br_after['val_audio_text_loss']}", flush=True)

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_json = OUT_DIR / "stage7_multimodal_training.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage7] Complete in {results['elapsed_seconds']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
