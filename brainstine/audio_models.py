"""Brainstine Audio Understanding (~300M) & Audio Generation (~1B) Models.

Required specifications:
  Audio Understanding (``AudioEncoderConfig.audio_300m()``):
    - Transformer layers: 24
    - Attention heads:    16
    - Hidden dimension:   1,024
    - Head dimension:     64
    - Feed-forward dim:   4,096
    - Approx. parameters: ~300 million
    - Capabilities: ASR/CTC head, sound recognition, music analysis, audio QA,
      audio-text contrastive alignment, pure PyTorch log-mel frontend.

  Audio Generation (``AudioGeneratorConfig.audio_1b()``):
    - Transformer layers: 32
    - Attention heads:    24
    - Hidden dimension:   1,536
    - Head dimension:     64
    - Feed-forward dim:   6,144
    - Approx. parameters: ~1 billion
    - Capabilities: TTS/speech, music, and sound-effect mode conditioning,
      continuous mel-spectrogram generation + Griffin-Lim waveform vocoder +
      pure-Python WAV file export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import wave

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .lm_v2 import RMSNorm, _compute_rope_cos_sin, apply_rope


@dataclass
class AudioEncoderConfig:
    architecture_version: str = "brainstine_audio_encoder_v1"
    sample_rate: int = 16_000
    n_mels: int = 80
    d_model: int = 1_024
    n_layers: int = 24
    n_heads: int = 16
    d_ff: int = 4_096
    vocab_size: int = 4096  # CTC / transcription head
    num_sound_classes: int = 256
    embed_dim: int = 1_024
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = False

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def audio_300m(cls, *, gradient_checkpointing: bool = True) -> "AudioEncoderConfig":
        """Exact required ~300M audio understanding Transformer (24L, 16H, 1024D, 4096 FFN)."""
        return cls(
            architecture_version="brainstine_audio_encoder_300m",
            d_model=1_024,
            n_layers=24,
            n_heads=16,
            d_ff=4_096,
            embed_dim=1_024,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def tiny_debug(cls) -> "AudioEncoderConfig":
        return cls(
            architecture_version="brainstine_audio_encoder_tiny_debug",
            n_mels=32,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            vocab_size=128,
            num_sound_classes=16,
            embed_dim=64,
            gradient_checkpointing=False,
        )


@dataclass
class AudioGeneratorConfig:
    architecture_version: str = "brainstine_audio_gen_v1"
    sample_rate: int = 16_000
    n_mels: int = 80
    d_model: int = 1_536
    n_layers: int = 32
    n_heads: int = 24
    d_ff: int = 6_144
    text_dim: int = 1_536
    max_frames: int = 1024
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = False

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def audio_1b(cls, *, gradient_checkpointing: bool = True) -> "AudioGeneratorConfig":
        """Exact required ~1B audio generation Transformer (32L, 24H, 1536D, 6144 FFN)."""
        return cls(
            architecture_version="brainstine_audio_gen_1b",
            d_model=1_536,
            n_layers=32,
            n_heads=24,
            d_ff=6_144,
            text_dim=1_536,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def tiny_debug(cls) -> "AudioGeneratorConfig":
        return cls(
            architecture_version="brainstine_audio_gen_tiny_debug",
            n_mels=32,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
            text_dim=64,
            max_frames=128,
            gradient_checkpointing=False,
        )


def estimate_audio_encoder_params(config: AudioEncoderConfig) -> Dict[str, int]:
    d, f = config.d_model, config.d_ff
    frontend = (config.n_mels * d * 3 + d) + (d * d * 3 + d)
    per_blk = 2 * d + 4 * d * d + 2 * d * f
    heads = (d * config.vocab_size + config.vocab_size) + (d * config.num_sound_classes + config.num_sound_classes) + (d * config.embed_dim + config.embed_dim)
    total = frontend + config.n_layers * per_blk + d + heads
    return {"frontend": frontend, "transformer_blocks": config.n_layers * per_blk, "heads": heads, "total": total}


def estimate_audio_gen_params(config: AudioGeneratorConfig) -> Dict[str, int]:
    d, f = config.d_model, config.d_ff
    io_p = (config.n_mels * d + d) + (d * config.n_mels + config.n_mels) + (config.text_dim * d + d) + (4 * d)
    per_blk = 2 * d + 4 * d * d + 2 * d * f
    total = io_p + config.n_layers * per_blk + d
    return {"io_and_cond": io_p, "transformer_blocks": config.n_layers * per_blk, "total": total}


class _RoPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, eps: float = 1e-6, causal: bool = False) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model
        self.causal = causal
        self.norm1 = RMSNorm(d_model, eps=eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model, eps=eps)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(b, t, self.d_model))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


def compute_log_mel_spectrogram(
    waveform: torch.Tensor,
    *,
    sample_rate: int = 16_000,
    n_fft: int = 512,
    hop_length: int = 160,
    n_mels: int = 80,
) -> torch.Tensor:
    """Pure PyTorch log-mel filterbank frontend: (B, L) -> (B, T, n_mels)."""
    x = waveform.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    win = torch.hann_window(n_fft, device=x.device)
    stft = torch.stft(x, n_fft=n_fft, hop_length=hop_length, window=win, return_complex=True)
    mag = stft.abs() ** 2  # (B, n_fft//2+1, T)

    # Triangular mel filterbank
    n_freqs = n_fft // 2 + 1
    f_min, f_max = 0.0, float(sample_rate) / 2.0
    m_min = 2595.0 * math.log10(1.0 + f_min / 700.0)
    m_max = 2595.0 * math.log10(1.0 + f_max / 700.0)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, device=x.device)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    bins = torch.floor((n_fft + 1) * hz_pts / sample_rate).long().clamp(0, n_freqs - 1)
    fb = torch.zeros((n_mels, n_freqs), device=x.device, dtype=mag.dtype)
    for m in range(1, n_mels + 1):
        fl, fc, fr = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if fc > fl:
            fb[m - 1, fl:fc] = torch.linspace(0.0, 1.0, fc - fl, device=x.device)
        if fr > fc:
            fb[m - 1, fc:fr] = torch.linspace(1.0, 0.0, fr - fc, device=x.device)
    mel = torch.matmul(fb.unsqueeze(0), mag)  # (B, n_mels, T)
    return torch.log1p(mel).transpose(1, 2).contiguous()


class BrainstineAudioEncoder(nn.Module):
    """~300M Audio Understanding model (ASR/CTC, sound tagging, music analysis, audio-text)."""

    def __init__(self, config: AudioEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.conv1 = nn.Conv1d(config.n_mels, config.d_model, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(config.d_model, config.d_model, kernel_size=3, stride=2, padding=1)
        self.blocks = nn.ModuleList(
            [_RoPEBlock(config.d_model, config.n_heads, config.d_ff, config.norm_eps, causal=False) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ctc_head = nn.Linear(config.d_model, config.vocab_size)
        self.sound_head = nn.Linear(config.d_model, config.num_sound_classes)
        self.align_proj = nn.Linear(config.d_model, config.embed_dim)

    def forward(self, log_mel_btm: torch.Tensor) -> Dict[str, torch.Tensor]:
        """log_mel_btm shape: (B, T, n_mels)."""
        x = F.gelu(self.conv1(log_mel_btm.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)  # (B, T/2, D)
        cos, sin = _compute_rope_cos_sin(x.shape[1], self.config.d_head, 10_000.0, x.device, x.dtype)
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: _RoPEBlock = blk) -> torch.Tensor:
                    return _b(h, cos, sin)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        return {
            "hidden_states": x,
            "ctc_logits": self.ctc_head(x),
            "sound_logits": self.sound_head(pooled),
            "aligned_embedding": F.normalize(self.align_proj(pooled), dim=-1),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_parameters(self) -> int:
        return self.count_parameters()


class BrainstineAudioGenerator(nn.Module):
    """~1B Conditional Audio Generation Transformer (TTS / speech / music / SFX)."""

    MODE_IDS = {"tts": 0, "speech": 1, "music": 2, "sfx": 3}

    def __init__(self, config: AudioGeneratorConfig) -> None:
        super().__init__()
        self.config = config
        self.mel_in = nn.Linear(config.n_mels, config.d_model)
        self.text_proj = nn.Linear(config.text_dim, config.d_model)
        self.mode_emb = nn.Embedding(4, config.d_model)
        self.blocks = nn.ModuleList(
            [_RoPEBlock(config.d_model, config.n_heads, config.d_ff, config.norm_eps, causal=True) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mel_out = nn.Linear(config.d_model, config.n_mels)

    def forward(
        self,
        mel_frames: torch.Tensor,
        text_embedding: torch.Tensor,
        *,
        mode_id: int = 0,
    ) -> torch.Tensor:
        """Autoregressively predict next log-mel frames (B, T, n_mels)."""
        x = self.mel_in(mel_frames)
        cond = self.text_proj(text_embedding.to(dtype=x.dtype))
        if cond.ndim == 3:
            cond = cond.mean(dim=1)
        m_emb = self.mode_emb(torch.tensor(mode_id, device=x.device).clamp(0, 3))
        x = x + (cond + m_emb).unsqueeze(1)
        cos, sin = _compute_rope_cos_sin(x.shape[1], self.config.d_head, 10_000.0, x.device, x.dtype)
        use_ckpt = self.config.gradient_checkpointing and self.training
        for blk in self.blocks:
            if use_ckpt:
                def _fn(h: torch.Tensor, _b: _RoPEBlock = blk) -> torch.Tensor:
                    return _b(h, cos, sin)
                x = grad_checkpoint(_fn, x, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        return self.mel_out(self.final_norm(x))

    @torch.no_grad()
    def generate_mel(
        self,
        text_embedding: torch.Tensor,
        *,
        num_frames: int = 64,
        mode: str = "tts",
    ) -> torch.Tensor:
        mode_id = self.MODE_IDS.get(mode.lower(), 0)
        b = text_embedding.shape[0]
        seq = torch.zeros((b, 1, self.config.n_mels), device=text_embedding.device, dtype=text_embedding.dtype)
        for _ in range(num_frames):
            pred = self.forward(seq, text_embedding, mode_id=mode_id)
            seq = torch.cat([seq, pred[:, -1:, :]], dim=1)
        return seq[:, 1:, :]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_parameters(self) -> int:
        return self.count_parameters()


def vocode_mel_to_waveform(
    log_mel_btm: torch.Tensor,
    *,
    sample_rate: int = 16_000,
    n_fft: int = 512,
    hop_length: int = 160,
    n_iter: int = 12,
) -> torch.Tensor:
    """Simple pure-PyTorch inverse-mel + Griffin-Lim waveform reconstruction (no external codec)."""
    mel = torch.expm1(log_mel_btm.detach().float().clamp(min=0.0, max=10.0))
    if mel.ndim == 3:
        mel = mel[0]
    t_frames, n_mels = mel.shape
    n_freqs = n_fft // 2 + 1
    # Upsample mel bins to linear FFT bins
    mag = F.interpolate(mel.transpose(0, 1).unsqueeze(0), size=(t_frames,), mode="linear", align_corners=False)
    mag = F.interpolate(mag.transpose(1, 2).unsqueeze(1), size=(t_frames, n_freqs), mode="bilinear", align_corners=False)
    mag = mag.squeeze(0).squeeze(0).transpose(0, 1).clamp(min=1e-5)  # (F, T)
    window = torch.hann_window(n_fft, device=mag.device)
    phase = torch.zeros_like(mag)
    for _ in range(n_iter):
        spec = torch.polar(mag, phase)
        wav = torch.istft(spec, n_fft=n_fft, hop_length=hop_length, window=window)
        re = torch.stft(wav, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
        phase = torch.angle(re[:, :t_frames])
    wav = torch.istft(torch.polar(mag, phase), n_fft=n_fft, hop_length=hop_length, window=window)
    peak = wav.abs().max()
    if float(peak) > 1e-6:
        wav = wav / peak * 0.85
    return wav


def export_waveform_wav(waveform_1d: torch.Tensor, output_path: Union[str, Path], sample_rate: int = 16_000) -> Path:
    """Zero-dependency 16-bit PCM mono WAV writer."""
    import struct

    w = waveform_1d.detach().float().clamp(-1.0, 1.0).cpu().flatten()
    pcm = (w * 32767.0).round().to(torch.int16).tolist()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * len(pcm), *pcm))
    return target
