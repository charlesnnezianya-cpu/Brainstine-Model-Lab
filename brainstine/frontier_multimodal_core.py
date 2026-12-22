"""Brainstine Frontier Multimodal Core — Shared Trainable Alignment & Fusion System.

Connects ALL 8 frontier architectures into a unified executable backbone:
  - Language Dense (70B) & Language MoE (200B)
  - Vision Encoder (2B) & Image Generator DiT (5B)
  - Video Understanding (3B temporal + shared Vision 2B) & Video Generator VDiT (10B)
  - Audio Understanding (1.5B Conformer) & Audio Generator (3B, 48 kHz)

Implements real modality projection encoders, contrastive InfoNCE alignment,
cross-modal Transformer fusion over shared representations, and task-specific
decoder heads — while strictly preserving honest lifecycle statuses (untrained
components never report fake operational answers).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontier_audio import (
    FrontierAudioEncoderConfig,
    FrontierAudioGeneratorConfig,
    estimate_frontier_audio_encoder_params,
    estimate_frontier_audio_gen_params,
)
from .frontier_lm import (
    FrontierDenseConfig,
    FrontierMoEConfig,
    SwiGLU,
    estimate_frontier_dense_params,
    estimate_frontier_memory_gib,
    estimate_frontier_moe_params,
)
from .frontier_video import (
    FrontierVideoDiTConfig,
    FrontierVideoUnderstandingConfig,
    estimate_frontier_video_dit_params,
    estimate_frontier_video_understanding_params,
)
from .frontier_vision import (
    FrontierImageDiTConfig,
    FrontierVisionConfig,
    estimate_frontier_image_dit_params,
    estimate_frontier_vision_params,
)
from .lm_v2 import RMSNorm


@dataclass
class FrontierModelStatus:
    model_id: str
    display_name: str
    modality: str
    operation: str
    architecture_version: str
    total_params: int
    active_params: int
    shared_component_note: str
    status: str  # implemented | tested_tiny | training | trained | evaluated
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None


class _FusionBlock(nn.Module):
    def __init__(self, d_shared: int, n_heads: int, d_ff: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_shared // n_heads
        self.norm1 = RMSNorm(d_shared, eps=eps)
        self.qkv = nn.Linear(d_shared, 3 * d_shared, bias=False)
        self.o = nn.Linear(d_shared, d_shared, bias=False)
        self.norm2 = RMSNorm(d_shared, eps=eps)
        self.ffn = SwiGLU(d_shared, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=False)
        x = x + self.o(y.transpose(1, 2).contiguous().view(b, t, d))
        x = x + self.ffn(self.norm2(x))
        return x


class BrainstineFrontierMultimodalBridge(nn.Module):
    """Real trainable cross-modal alignment, fusion, and task-decoder bridge."""

    def __init__(
        self,
        *,
        d_shared: int = 256,
        n_heads: int = 8,
        n_fusion_layers: int = 2,
        text_dim: int = 8_192,
        vision_dim: int = 2_048,
        video_dim: int = 2_048,
        audio_dim: int = 1_536,
        image_gen_dim: int = 2_560,
        video_gen_dim: int = 3_072,
        audio_gen_dim: int = 2_048,
    ) -> None:
        super().__init__()
        self.d_shared = d_shared
        self.modality_encoders = nn.ModuleDict(
            {
                "text": nn.Sequential(RMSNorm(text_dim), nn.Linear(text_dim, d_shared, bias=False)),
                "vision": nn.Sequential(RMSNorm(vision_dim), nn.Linear(vision_dim, d_shared, bias=False)),
                "video": nn.Sequential(RMSNorm(video_dim), nn.Linear(video_dim, d_shared, bias=False)),
                "audio": nn.Sequential(RMSNorm(audio_dim), nn.Linear(audio_dim, d_shared, bias=False)),
            }
        )
        self.modality_type_emb = nn.Embedding(4, d_shared)
        self.missing_modality_emb = nn.Embedding(4, d_shared)
        self.modality_order = ("text", "vision", "video", "audio")
        self.fusion_layers = nn.ModuleList([_FusionBlock(d_shared, n_heads, d_shared * 3) for _ in range(n_fusion_layers)])
        self.final_norm = RMSNorm(d_shared)
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))  # ln(1/0.07)

        # Task-specific conditioning decoders into generation backbones
        self.task_decoders = nn.ModuleDict(
            {
                "to_text_lm": nn.Linear(d_shared, text_dim, bias=False),
                "to_image_dit": nn.Linear(d_shared, image_gen_dim, bias=False),
                "to_video_dit": nn.Linear(d_shared, video_gen_dim, bias=False),
                "to_audio_gen": nn.Linear(d_shared, audio_gen_dim, bias=False),
            }
        )

    def _modality_idx(self, modality: str) -> int:
        return {"text": 0, "vision": 1, "video": 2, "audio": 3}[modality]

    def encode_modality(self, modality: str, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(1)
        idx = self._modality_idx(modality)
        proj = self.modality_encoders[modality](features)
        return proj + self.modality_type_emb.weight[idx].view(1, 1, -1)

    def contrastive_alignment_loss(self, emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
        a = F.normalize(emb_a.mean(dim=1).float(), dim=-1)
        b = F.normalize(emb_b.mean(dim=1).float(), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (a @ b.t())
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

    def multi_modal_contrastive_loss(
        self,
        encoded_modalities: Dict[str, torch.Tensor],
        pair_weights: Optional[Dict[Tuple[str, str], float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute symmetric InfoNCE across every ordered pair of present modalities."""
        names = [m for m in self.modality_order if m in encoded_modalities]
        if len(names) < 2:
            raise ValueError("At least two modalities are required for cross-modal contrastive loss.")
        total = torch.zeros((), device=encoded_modalities[names[0]].device, dtype=torch.float32)
        total_w = 0.0
        per_pair: Dict[str, torch.Tensor] = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ma, mb = names[i], names[j]
                w = 1.0
                if pair_weights is not None:
                    w = float(pair_weights.get((ma, mb), pair_weights.get((mb, ma), 1.0)))
                pair_loss = self.contrastive_alignment_loss(encoded_modalities[ma], encoded_modalities[mb])
                per_pair[f"{ma}_{mb}"] = pair_loss
                total = total + w * pair_loss
                total_w += w
        mean_loss = total / max(total_w, 1e-8)
        return {"loss": mean_loss, "pair_losses": per_pair}

    @staticmethod
    def compute_cross_modal_retrieval_metrics(emb_a: torch.Tensor, emb_b: torch.Tensor) -> Dict[str, float]:
        """Compute bidirectional Recall@1, Recall@5, and MRR for aligned batches."""
        if emb_a.ndim == 3:
            emb_a = emb_a.mean(dim=1)
        if emb_b.ndim == 3:
            emb_b = emb_b.mean(dim=1)
        a = F.normalize(emb_a.float(), dim=-1)
        b = F.normalize(emb_b.float(), dim=-1)
        n = a.shape[0]
        if n == 0:
            raise ValueError("Batch must be non-empty for retrieval metrics.")
        sim = a @ b.t()

        def _dir_metrics(scores: torch.Tensor) -> Dict[str, float]:
            order = torch.argsort(scores, dim=-1, descending=True)
            targets = torch.arange(scores.shape[0], device=scores.device).unsqueeze(1)
            ranks = (order == targets).nonzero(as_tuple=False)[:, 1] + 1
            r1 = float((ranks <= 1).float().mean().item())
            r5 = float((ranks <= min(5, scores.shape[1])).float().mean().item())
            mrr = float((1.0 / ranks.float()).mean().item())
            return {"recall_at_1": r1, "recall_at_5": r5, "mrr": mrr}

        a2b = _dir_metrics(sim)
        b2a = _dir_metrics(sim.t())
        return {
            "a_to_b_recall_at_1": a2b["recall_at_1"],
            "a_to_b_recall_at_5": a2b["recall_at_5"],
            "a_to_b_mrr": a2b["mrr"],
            "b_to_a_recall_at_1": b2a["recall_at_1"],
            "b_to_a_recall_at_5": b2a["recall_at_5"],
            "b_to_a_mrr": b2a["mrr"],
            "mean_recall_at_1": 0.5 * (a2b["recall_at_1"] + b2a["recall_at_1"]),
            "mean_recall_at_5": 0.5 * (a2b["recall_at_5"] + b2a["recall_at_5"]),
            "mean_mrr": 0.5 * (a2b["mrr"] + b2a["mrr"]),
        }

    def fuse(
        self,
        modality_inputs: Dict[str, Optional[torch.Tensor]],
        *,
        include_missing_tokens: bool = False,
        modality_dropout_p: float = 0.0,
    ) -> Dict[str, Any]:
        present_items = {k: v for k, v in modality_inputs.items() if v is not None}
        if not present_items:
            raise ValueError("At least one modality tensor is required.")
        if not (0.0 <= modality_dropout_p < 1.0):
            raise ValueError("modality_dropout_p must be in [0.0, 1.0).")

        first_tensor = next(iter(present_items.values()))
        batch_size = first_tensor.shape[0]
        device = first_tensor.device
        dtype = first_tensor.dtype

        dropped: List[str] = []
        active_names = list(present_items.keys())
        if self.training and modality_dropout_p > 0.0 and len(active_names) > 1:
            keep_mask = [bool(torch.rand(1, device=device).item() >= modality_dropout_p) for _ in active_names]
            if not any(keep_mask):
                keep_idx = int(torch.randint(0, len(active_names), (1,), device=device).item())
                keep_mask[keep_idx] = True
            for name, keep in zip(active_names, keep_mask):
                if not keep:
                    dropped.append(name)

        seqs: List[torch.Tensor] = []
        slices: Dict[str, Tuple[int, int]] = {}
        present_modalities: List[str] = []
        missing_modalities: List[str] = []
        cursor = 0

        iter_order = self.modality_order if include_missing_tokens else tuple(present_items.keys())
        for mod in iter_order:
            feat = present_items.get(mod)
            if feat is not None and mod not in dropped:
                encoded = self.encode_modality(mod, feat)
                present_modalities.append(mod)
            elif include_missing_tokens:
                idx = self._modality_idx(mod)
                token = (self.missing_modality_emb.weight[idx] + self.modality_type_emb.weight[idx]).to(
                    device=device, dtype=dtype
                )
                encoded = token.view(1, 1, -1).expand(batch_size, 1, -1)
                missing_modalities.append(mod)
            else:
                missing_modalities.append(mod)
                continue
            seqs.append(encoded)
            slices[mod] = (cursor, cursor + encoded.shape[1])
            cursor += encoded.shape[1]

        x = torch.cat(seqs, dim=1)
        for blk in self.fusion_layers:
            x = blk(x)
        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        return {
            "fused_tokens": x,
            "shared_representation": pooled,
            "modality_slices": slices,
            "present_modalities": present_modalities,
            "missing_modalities": missing_modalities,
            "decoded_conditions": {k: dec(pooled) for k, dec in self.task_decoders.items()},
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class BrainstineFrontierMultimodalCore:
    """Honest registry & coordinator for all 8 frontier architectures + bridge."""

    def __init__(self) -> None:
        d70 = FrontierDenseConfig.dense_70b()
        m200 = FrontierMoEConfig.moe_200b_64e_8a()
        vis2 = FrontierVisionConfig.vision_2b()
        img5 = FrontierImageDiTConfig.image_dit_5b()
        vid3 = FrontierVideoUnderstandingConfig.video_understanding_3b()
        vgen10 = FrontierVideoDiTConfig.video_dit_10b()
        aud15 = FrontierAudioEncoderConfig.audio_understanding_1_5b()
        agen3 = FrontierAudioGeneratorConfig.audio_generator_3b()

        p_d70 = estimate_frontier_dense_params(d70)["total"]
        p_m200 = estimate_frontier_moe_params(m200)
        p_vis2 = estimate_frontier_vision_params(vis2)["total"]
        p_img5 = estimate_frontier_image_dit_params(img5)["total"]
        p_vid3 = estimate_frontier_video_understanding_params(vid3)["total_temporal_only"]
        p_vgen10 = estimate_frontier_video_dit_params(vgen10)["total"]
        p_aud15 = estimate_frontier_audio_encoder_params(aud15)["total"]
        p_agen3 = estimate_frontier_audio_gen_params(agen3)["total"]

        self.registry: Dict[str, FrontierModelStatus] = {
            "dense_70b": FrontierModelStatus(
                "dense_70b", "Brainstine Dense LM (70B)", "text", "understanding_and_generation",
                d70.architecture_version, p_d70, p_d70, "Standalone untied dense backbone (80L, 64Q/8KV GQA, SwiGLU).", "implemented",
            ),
            "moe_200b": FrontierModelStatus(
                "moe_200b", "Brainstine Sparse MoE LM (200B total / 64E / 8A)", "text", "understanding_and_generation",
                m200.architecture_version, int(p_m200["total_params"]), int(p_m200["active_params_per_token"]),
                str(p_m200["math_note"]), "implemented",
            ),
            "vision_2b": FrontierModelStatus(
                "vision_2b", "Brainstine Vision Encoder (2B)", "image", "understanding",
                vis2.architecture_version, p_vis2, p_vis2, "Shared spatial encoder reused by Video Understanding 3B.", "implemented",
            ),
            "image_dit_5b": FrontierModelStatus(
                "image_dit_5b", "Brainstine Image Generator DiT (5B)", "image", "generation",
                img5.architecture_version, p_img5, p_img5, "Receives conditioning from Frontier Multimodal Bridge.", "implemented",
            ),
            "video_understanding_3b": FrontierModelStatus(
                "video_understanding_3b", "Brainstine Video Understanding (3B temporal)", "video", "understanding",
                vid3.architecture_version, p_vid3, p_vid3,
                f"Temporal+AV fusion only ({p_vid3:,}); shared Vision 2B ({p_vis2:,}) & Audio 1.5B accounted separately.", "implemented",
            ),
            "video_dit_10b": FrontierModelStatus(
                "video_dit_10b", "Brainstine Video Generator VDiT (10B)", "video", "generation",
                vgen10.architecture_version, p_vgen10, p_vgen10, "10s @ 24-30 FPS spatio-temporal DiT.", "implemented",
            ),
            "audio_encoder_1_5b": FrontierModelStatus(
                "audio_encoder_1_5b", "Brainstine Audio Understanding Conformer (1.5B)", "audio", "understanding",
                aud15.architecture_version, p_aud15, p_aud15, "16-48 kHz Conformer; shared with Video Understanding AV fusion.", "implemented",
            ),
            "audio_generator_3b": FrontierModelStatus(
                "audio_generator_3b", "Brainstine Audio Generator (3B, 48 kHz)", "audio", "generation",
                agen3.architecture_version, p_agen3, p_agen3, "48 kHz mel + discrete codec generator.", "implemented",
            ),
        }

        self.memory_estimates = {
            "dense_70b": estimate_frontier_memory_gib(p_d70, n_layers=80, n_kv_heads=8, d_head=128, seq_len=4096),
            "moe_200b": estimate_frontier_memory_gib(
                int(p_m200["total_params"]), n_layers=80, n_kv_heads=8, d_head=128, seq_len=4096, active_params=int(p_m200["active_params_per_token"])
            ),
        }

    def total_unique_parameters(self) -> int:
        return sum(m.total_params for m in self.registry.values())

    def export_manifest(self, output_path: Union[str, Path]) -> Dict[str, Any]:
        payload = {
            "manifest_version": "brainstine_frontier_multimodal_registry_v1",
            "total_unique_parameters_across_8_models": self.total_unique_parameters(),
            "shared_components_double_counted": False,
            "any_frontier_model_trained": any(m.status in ("trained", "evaluated") for m in self.registry.values()),
            "models": {k: asdict(v) for k, v in self.registry.items()},
            "memory_estimates_4k_ctx": self.memory_estimates,
        }
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
