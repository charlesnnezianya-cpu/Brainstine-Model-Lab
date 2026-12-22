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

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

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


def _amp_context(device: torch.device, use_amp: bool, amp_dtype: torch.dtype):
    if use_amp and device.type in ("cuda", "cpu"):
        return torch.autocast(device_type=device.type, dtype=amp_dtype)
    return nullcontext()


def _safe_backward_step(
    loss: torch.Tensor,
    models: Sequence[nn.Module],
    optimizer: torch.optim.Optimizer,
    *,
    max_grad_norm: float = 1.0,
) -> Dict[str, Any]:
    """Skip optimizer step on non-finite loss/grads and clip global gradient norm."""
    loss_val = float(loss.detach().float().item())
    if not torch.isfinite(loss.detach()).all().item():
        optimizer.zero_grad(set_to_none=True)
        return {"loss": loss_val, "stepped": False, "skipped_non_finite": True, "grad_norm": float("nan")}

    loss.backward()
    params = [p for m in models for p in m.parameters() if p.grad is not None]
    grad_norm = 0.0
    if params and max_grad_norm > 0.0:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item())
        if not torch.isfinite(torch.tensor(grad_norm)).item():
            optimizer.zero_grad(set_to_none=True)
            return {"loss": loss_val, "stepped": False, "skipped_non_finite": True, "grad_norm": grad_norm}
    optimizer.step()
    return {"loss": loss_val, "stepped": True, "skipped_non_finite": False, "grad_norm": grad_norm}


def train_step_vision_contrastive(
    vision_model: nn.Module,
    bridge: nn.Module,
    images: torch.Tensor,
    text_embeds: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    vision_model.train()
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    with _amp_context(images.device, use_amp, amp_dtype):
        v_out = vision_model(images)["pooled"]
        ev = bridge.encode_modality("vision", v_out)
        et = bridge.encode_modality("text", text_embeds)
        loss = bridge.contrastive_alignment_loss(ev, et)
    info = _safe_backward_step(loss, (vision_model, bridge), optimizer, max_grad_norm=max_grad_norm)
    return float(info["loss"])


def train_step_image_dit(
    model: nn.Module,
    clean_latents: torch.Tensor,
    text_embeds: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    cond_drop_prob: float = 0.1,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _amp_context(clean_latents.device, use_amp, amp_dtype):
        loss = model.flow_matching_loss(clean_latents, text_embeds, cond_drop_prob=cond_drop_prob)
    info = _safe_backward_step(loss, (model,), optimizer, max_grad_norm=max_grad_norm)
    return float(info["loss"])


def train_step_video_understanding(
    model: nn.Module,
    frame_features: torch.Tensor,
    audio_features: Optional[torch.Tensor],
    motion_targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    frame_mask: Optional[torch.Tensor] = None,
    temporal_order_weight: float = 0.5,
    temporal_margin: float = 0.1,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    """Train video temporal understanding with motion BCE + temporal-order contrastive loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _amp_context(frame_features.device, use_amp, amp_dtype):
        out = model(frame_features, audio_features, frame_mask=frame_mask)
        probs = out["motion_scores"].float().clamp(min=1e-6, max=1.0 - 1e-6)
        targets = motion_targets.float()
        if frame_mask is not None:
            m = frame_mask.float()
            bce_raw = F.binary_cross_entropy(probs, targets, reduction="none")
            motion_loss = (bce_raw * m).sum() / m.sum().clamp(min=1.0)
        else:
            motion_loss = F.binary_cross_entropy(probs, targets)
        order_loss = (
            model.temporal_order_contrastive_loss(frame_features, audio_features, margin=temporal_margin)
            if temporal_order_weight > 0.0
            else frame_features.new_zeros(())
        )
        total = motion_loss + temporal_order_weight * order_loss
    info = _safe_backward_step(total, (model,), optimizer, max_grad_norm=max_grad_norm)
    return {
        "motion_loss": float(motion_loss.detach().item()),
        "temporal_order_loss": float(order_loss.detach().item()),
        "total_loss": float(info["loss"]),
        "stepped": float(1.0 if info["stepped"] else 0.0),
    }


def train_step_video_dit(
    model: nn.Module,
    clean_video_latents: torch.Tensor,
    text_embeds: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    temporal_weight: float = 0.1,
    cond_drop_prob: float = 0.1,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _amp_context(clean_video_latents.device, use_amp, amp_dtype):
        loss = model.flow_matching_loss(
            clean_video_latents,
            text_embeds,
            temporal_weight=temporal_weight,
            cond_drop_prob=cond_drop_prob,
        )
    info = _safe_backward_step(loss, (model,), optimizer, max_grad_norm=max_grad_norm)
    return float(info["loss"])


def train_step_audio_encoder(
    model: nn.Module,
    log_mel: torch.Tensor,
    sound_targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    frame_mask: Optional[torch.Tensor] = None,
    ctc_targets: Optional[torch.Tensor] = None,
    ctc_input_lengths: Optional[torch.Tensor] = None,
    ctc_target_lengths: Optional[torch.Tensor] = None,
    ctc_weight: float = 0.5,
    blank_id: int = 0,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    """Train Conformer audio encoder with sound-event BCE and optional joint CTC speech loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _amp_context(log_mel.device, use_amp, amp_dtype):
        out = model(log_mel, frame_mask=frame_mask)
        sound_loss = F.binary_cross_entropy_with_logits(out["sound_logits"].float(), sound_targets.float())
        if ctc_targets is not None and ctc_input_lengths is not None and ctc_target_lengths is not None:
            ctc_loss = model.compute_ctc_loss(
                out["ctc_logits"],
                ctc_targets,
                ctc_input_lengths,
                ctc_target_lengths,
                blank_id=blank_id,
            )
            total = sound_loss + ctc_weight * ctc_loss
        else:
            ctc_loss = log_mel.new_zeros(())
            total = sound_loss
    info = _safe_backward_step(total, (model,), optimizer, max_grad_norm=max_grad_norm)
    return {
        "sound_loss": float(sound_loss.detach().item()),
        "ctc_loss": float(ctc_loss.detach().item()),
        "total_loss": float(info["loss"]),
        "stepped": float(1.0 if info["stepped"] else 0.0),
    }


def train_step_audio_generator(
    model: nn.Module,
    mel_in: torch.Tensor,
    mel_target: torch.Tensor,
    codec_target: torch.Tensor,
    text_embeds: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    codec_weight: float = 0.5,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _amp_context(mel_in.device, use_amp, amp_dtype):
        out = model(mel_in, text_embeds)
        mel_loss = F.l1_loss(out["mel_pred"].float(), mel_target.float())
        codec_loss = F.cross_entropy(
            out["codec_logits"].reshape(-1, out["codec_logits"].shape[-1]).float(),
            codec_target.reshape(-1),
        )
        total = mel_loss + codec_weight * codec_loss
    info = _safe_backward_step(total, (model,), optimizer, max_grad_norm=max_grad_norm)
    return {
        "mel_loss": float(mel_loss.detach().item()),
        "codec_loss": float(codec_loss.detach().item()),
        "total_loss": float(info["loss"]),
        "stepped": float(1.0 if info["stepped"] else 0.0),
    }


def train_step_multimodal_alignment(
    bridge: nn.Module,
    modality_features: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    modality_dropout_p: float = 0.15,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Train cross-modal bridge with symmetric multi-pair InfoNCE and missing-modality fusion dropout."""
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    first_tensor = next(iter(modality_features.values()))
    with _amp_context(first_tensor.device, use_amp, amp_dtype):
        encoded = {m: bridge.encode_modality(m, feat) for m, feat in modality_features.items()}
        ctr = bridge.multi_modal_contrastive_loss(encoded)
        fused = bridge.fuse(
            modality_features,
            include_missing_tokens=True,
            modality_dropout_p=modality_dropout_p,
        )
        # Small L2 norm regularizer encourages stable shared representations across dropped modalities.
        reg = 1e-4 * (fused["shared_representation"].float() ** 2).mean()
        total = ctr["loss"] + reg
    info = _safe_backward_step(total, (bridge,), optimizer, max_grad_norm=max_grad_norm)
    return {
        "contrastive_loss": float(ctr["loss"].detach().item()),
        "pair_losses": {k: float(v.detach().item()) for k, v in ctr["pair_losses"].items()},
        "present_modalities": fused["present_modalities"],
        "missing_modalities": fused["missing_modalities"],
        "total_loss": float(info["loss"]),
        "stepped": bool(info["stepped"]),
    }

