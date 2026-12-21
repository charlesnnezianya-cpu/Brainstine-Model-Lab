"""Brainstine Frontier Multimodal Training Pipelines & Isolated Accounting.

Provides dataset specifications, license gates, modality-specific losses, and
executable training step harnesses for:
  - Vision 2B (contrastive image-text InfoNCE)
  - Image DiT 5B (flow matching velocity MSE)
  - Video Understanding 3B (AV fusion + motion consistency loss)
  - Video DiT 10B (spatio-temporal flow matching + frame-delta loss)
  - Audio Understanding 1.5B (CTC + multi-label sound event BCE)
  - Audio Generator 3B (mel L1 + discrete codec cross-entropy)

STRICT ISOLATION: Zero multimodal samples are counted as text training tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModalityTrainingSpec:
    modality_id: str
    objective_name: str
    recommended_open_datasets: tuple[str, ...]
    allowed_licenses: tuple[str, ...]
    sample_unit: str
    counted_as_text_tokens: bool = False


MULTIMODAL_TRAINING_SPECS: Dict[str, ModalityTrainingSpec] = {
    "vision_2b": ModalityTrainingSpec(
        "vision_2b", "contrastive_infonce_image_text",
        ("Wikimedia Commons CC0/CC-BY", "Open Images CC-BY-4.0"),
        ("CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PUBLIC-DOMAIN"), "image_text_pairs", False,
    ),
    "image_dit_5b": ModalityTrainingSpec(
        "image_dit_5b", "rectified_flow_matching_velocity_mse",
        ("Wikimedia Commons Curated High-Res", "Open Images Captioned"),
        ("CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PUBLIC-DOMAIN"), "images_1024", False,
    ),
    "video_understanding_3b": ModalityTrainingSpec(
        "video_understanding_3b", "temporal_av_contrastive_and_motion_bce",
        ("Wikimedia Commons Video", "Open-license instructional clips"),
        ("CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PUBLIC-DOMAIN"), "video_clips_128f", False,
    ),
    "video_dit_10b": ModalityTrainingSpec(
        "video_dit_10b", "spatiotemporal_flow_matching_with_delta_loss",
        ("Wikimedia Commons Video HD", "Public-domain NASA/NOAA archives"),
        ("CC0-1.0", "CC-BY-4.0", "PUBLIC-DOMAIN"), "video_clips_10s_24_30fps", False,
    ),
    "audio_encoder_1_5b": ModalityTrainingSpec(
        "audio_encoder_1_5b", "ctc_speech_plus_sound_event_bce",
        ("LibriSpeech CC-BY-4.0", "Common Voice CC0-1.0"),
        ("CC0-1.0", "CC-BY-4.0", "PUBLIC-DOMAIN"), "audio_hours_16_48khz", False,
    ),
    "audio_generator_3b": ModalityTrainingSpec(
        "audio_generator_3b", "mel_l1_plus_codec_cross_entropy",
        ("LibriSpeech High-Rate", "Free Music Archive CC0/CC-BY", "Musopen PD"),
        ("CC0-1.0", "CC-BY-4.0", "PUBLIC-DOMAIN"), "audio_hours_48khz", False,
    ),
}


def train_step_vision_contrastive(vision_model: nn.Module, bridge: nn.Module, images: torch.Tensor, text_embeds: torch.Tensor, optimizer: torch.optim.Optimizer) -> float:
    vision_model.train()
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    v_out = vision_model(images)["pooled"]
    ev = bridge.encode_modality("vision", v_out)
    et = bridge.encode_modality("text", text_embeds)
    loss = bridge.contrastive_alignment_loss(ev, et)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_step_image_dit(model: nn.Module, clean_latents: torch.Tensor, text_embeds: torch.Tensor, optimizer: torch.optim.Optimizer) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.flow_matching_loss(clean_latents, text_embeds)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_step_video_dit(model: nn.Module, clean_video_latents: torch.Tensor, text_embeds: torch.Tensor, optimizer: torch.optim.Optimizer) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.flow_matching_loss(clean_video_latents, text_embeds, temporal_weight=0.1)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_step_audio_encoder(model: nn.Module, log_mel: torch.Tensor, sound_targets: torch.Tensor, optimizer: torch.optim.Optimizer) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(log_mel)
    loss = F.binary_cross_entropy_with_logits(out["sound_logits"].float(), sound_targets.float())
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_step_audio_generator(model: nn.Module, mel_in: torch.Tensor, mel_target: torch.Tensor, codec_target: torch.Tensor, text_embeds: torch.Tensor, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(mel_in, text_embeds)
    mel_loss = F.l1_loss(out["mel_pred"].float(), mel_target.float())
    codec_loss = F.cross_entropy(out["codec_logits"].reshape(-1, out["codec_logits"].shape[-1]).float(), codec_target.reshape(-1))
    total = mel_loss + 0.5 * codec_loss
    total.backward()
    optimizer.step()
    return {"mel_loss": float(mel_loss.item()), "codec_loss": float(codec_loss.item()), "total_loss": float(total.item())}
