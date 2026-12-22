"""Brainstine Neural Intelligence Advancement Pipeline (Pure Python, zero torch).

Coordinates:
  1. Stage A–H multimodal training progression with strict promotion gates.
  2. Modality-specific benchmark schemas across all 7 capability domains.
  3. Honest capability matrix construction distinguishing neural weights from
     verified retrieval-grounded systems.
  4. Pure-Python reference helpers for cross-modal retrieval metrics (R@1/R@5/MRR)
     and document-packed sequence efficiency measurement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


STAGE_ORDER: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    title: str
    modalities: Tuple[str, ...]
    depends_on: Tuple[str, ...]
    primary_objective: str
    requires_gpu: bool
    requires_real_media: bool
    required_artifacts: Tuple[str, ...]
    promotion_thresholds: Dict[str, float]


STAGE_SPECS: Dict[str, StageSpec] = {
    "A": StageSpec(
        stage_id="A",
        title="Data Validation and Preprocessing",
        modalities=("language", "reasoning", "vision", "audio", "video"),
        depends_on=(),
        primary_objective="sha256_manifest_dedup_split_isolation_and_license_audit",
        requires_gpu=False,
        requires_real_media=False,
        required_artifacts=(
            "corpus_shards_ready",
            "tokenizer_verified",
            "reasoning_suite_verified",
            "kb_integrity_verified",
        ),
        promotion_thresholds={"cross_split_leakage": 0.0, "min_unique_train_tokens": 10_000_000.0},
    ),
    "B": StageSpec(
        stage_id="B",
        title="Modality-Specific Representation Learning",
        modalities=("language", "vision", "audio", "video"),
        depends_on=("A",),
        primary_objective="causal_lm_pretrain_vision_infonce_audio_conformer_temporal_video",
        requires_gpu=True,
        requires_real_media=True,
        required_artifacts=(
            "lm_checkpoint_present",
            "real_image_text_pairs",
            "vision_checkpoint_present",
            "real_audio_dataset",
            "audio_encoder_checkpoint_present",
        ),
        promotion_thresholds={"val_ppl_below": 45.0, "mean_recall_at_1": 0.35},
    ),
    "C": StageSpec(
        stage_id="C",
        title="Modality-Specific Supervised or Self-Supervised Training",
        modalities=("language", "reasoning", "image_generation", "audio", "video"),
        depends_on=("B",),
        primary_objective="sft_13_domain_reasoning_adaln_dit_ctc_codec_temporal_order",
        requires_gpu=True,
        requires_real_media=True,
        required_artifacts=(
            "lm_checkpoint_present",
            "reasoning_suite_verified",
            "real_video_dataset",
            "video_understanding_checkpoint_present",
            "generative_checkpoints_present",
        ),
        promotion_thresholds={"ood_exact_accuracy": 0.65, "wer_below": 0.25, "temporal_order_accuracy": 0.70},
    ),
    "D": StageSpec(
        stage_id="D",
        title="Modality-Specific Held-Out Evaluation",
        modalities=("language", "reasoning", "vision", "image_generation", "audio", "video"),
        depends_on=("C",),
        primary_objective="isolated_held_out_ood_modality_benchmarks",
        requires_gpu=True,
        requires_real_media=True,
        required_artifacts=("all_modality_benchmarks_executed",),
        promotion_thresholds={"invalid_json_rate_below": 0.05, "sound_event_map": 0.35, "action_top1_accuracy": 0.50},
    ),
    "E": StageSpec(
        stage_id="E",
        title="Cross-Modal Representation Alignment",
        modalities=("cross_modal", "language", "vision", "audio", "video"),
        depends_on=("D",),
        primary_objective="multi_modal_infonce_and_missing_modality_dropout_fusion",
        requires_gpu=True,
        requires_real_media=True,
        required_artifacts=("bridge_checkpoint_present", "real_image_text_pairs", "real_audio_dataset"),
        promotion_thresholds={"mean_recall_at_1": 0.45, "mean_mrr": 0.55},
    ),
    "F": StageSpec(
        stage_id="F",
        title="Joint Multimodal Training (Compute-Feasible)",
        modalities=("cross_modal", "language", "vision", "image_generation", "audio", "video"),
        depends_on=("E",),
        primary_objective="coordinated_multimodal_bridge_and_decoder_conditioning",
        requires_gpu=True,
        requires_real_media=True,
        required_artifacts=("bridge_checkpoint_present", "generative_checkpoints_present"),
        promotion_thresholds={"image_text_alignment_cosine": 0.28, "audio_codec_ppl_below": 64.0},
    ),
    "G": StageSpec(
        stage_id="G",
        title="Independent Capability Evaluation",
        modalities=("language", "reasoning", "vision", "image_generation", "audio", "video", "cross_modal"),
        depends_on=("F",),
        primary_objective="cross_modal_retrieval_missing_modality_robustness_and_regression",
        requires_gpu=True,
        requires_real_media=True,
        required_artifacts=("all_modality_benchmarks_executed", "no_regression_verified"),
        promotion_thresholds={"missing_modality_drop_below": 0.15, "cross_split_leakage": 0.0},
    ),
    "H": StageSpec(
        stage_id="H",
        title="Checkpoint Release and Application Integration",
        modalities=("language", "reasoning", "vision", "image_generation", "audio", "video", "cross_modal"),
        depends_on=("G",),
        primary_objective="sha256_integrity_verified_promotion_and_truthful_app_routing",
        requires_gpu=False,
        requires_real_media=False,
        required_artifacts=("checkpoint_release_manifest_verified", "no_regression_verified"),
        promotion_thresholds={"integrity_pass_rate": 1.0, "external_ai_apis_used": 0.0},
    ),
}


@dataclass(frozen=True)
class ModalityBenchmarkSpec:
    modality: str
    benchmark_id: str
    metrics: Tuple[str, ...]
    data_status_required: str
    dataset_location: str
    zero_leakage_enforced: bool = True


MODALITY_BENCHMARK_SPECS: Dict[str, ModalityBenchmarkSpec] = {
    "language": ModalityBenchmarkSpec(
        modality="language",
        benchmark_id="brainstine_49subject_55probe_v1",
        metrics=("val_loss", "val_perplexity", "probe_pass_rate", "subject_coverage"),
        data_status_required="real_text_corpus",
        dataset_location="data/corpus_v2_20m/shards/",
    ),
    "reasoning": ModalityBenchmarkSpec(
        modality="reasoning",
        benchmark_id="brainstine_reasoning_13domain_ood_v1",
        metrics=("exact_accuracy", "numeric_accuracy", "json_validity_rate", "ood_accuracy"),
        data_status_required="procedural_disjoint_ood_splits",
        dataset_location="data/reasoning_suite_v1/",
    ),
    "vision": ModalityBenchmarkSpec(
        modality="vision",
        benchmark_id="brainstine_vision_retrieval_v1",
        metrics=("image_to_text_r1", "image_to_text_r5", "text_to_image_r1", "mean_mrr"),
        data_status_required="real_licensed_images",
        dataset_location="data/multimodal_datasets_v1/vision/",
    ),
    "image_generation": ModalityBenchmarkSpec(
        modality="image_generation",
        benchmark_id="brainstine_image_dit_flow_v1",
        metrics=("flow_matching_val_mse", "cfg_text_image_cosine", "heun_vs_euler_delta", "sample_diversity"),
        data_status_required="real_licensed_highres_images",
        dataset_location="data/multimodal_datasets_v1/image_gen/",
    ),
    "audio": ModalityBenchmarkSpec(
        modality="audio",
        benchmark_id="brainstine_audio_asr_events_codec_v1",
        metrics=("wer", "cer", "sound_event_map", "mel_l1", "codec_ce_ppl"),
        data_status_required="real_licensed_audio_16_48khz",
        dataset_location="data/multimodal_datasets_v1/audio/",
    ),
    "video": ModalityBenchmarkSpec(
        modality="video",
        benchmark_id="brainstine_video_temporal_av_v1",
        metrics=("temporal_order_accuracy", "motion_bce", "av_sync_r1", "vdit_temporal_delta_mse"),
        data_status_required="real_licensed_video_clips",
        dataset_location="data/multimodal_datasets_v1/video/",
    ),
    "cross_modal": ModalityBenchmarkSpec(
        modality="cross_modal",
        benchmark_id="brainstine_cross_modal_bridge_v1",
        metrics=("mean_recall_at_1", "mean_recall_at_5", "mean_mrr", "missing_modality_degradation"),
        data_status_required="real_aligned_multimodal_pairs",
        dataset_location="data/multimodal_datasets_v1/cross_modal/",
    ),
}


def evaluate_stage_gates(
    artifacts: Mapping[str, bool],
    metrics_by_stage: Optional[Mapping[str, Mapping[str, float]]] = None,
) -> Dict[str, Any]:
    """Evaluate Stage A–H progression strictly from verified evidence (zero optimism)."""
    metrics_by_stage = metrics_by_stage or {}
    results: Dict[str, Dict[str, Any]] = {}
    passed_stages: set[str] = set()

    for sid in STAGE_ORDER:
        spec = STAGE_SPECS[sid]
        missing_artifacts = [a for a in spec.required_artifacts if not bool(artifacts.get(a, False))]
        unmet_deps = [d for d in spec.depends_on if d not in passed_stages]
        stage_metrics = metrics_by_stage.get(sid, {})
        failed_thresholds: List[str] = []

        for key, threshold in spec.promotion_thresholds.items():
            if key not in stage_metrics:
                failed_thresholds.append(f"missing_metric:{key}")
                continue
            val = float(stage_metrics[key])
            if key.endswith("_below"):
                if not (val < threshold):
                    failed_thresholds.append(f"{key}({val:.4f}>={threshold:.4f})")
            elif key == "cross_split_leakage":
                if val != threshold:
                    failed_thresholds.append(f"{key}({val}!={threshold})")
            else:
                if not (val >= threshold):
                    failed_thresholds.append(f"{key}({val:.4f}<{threshold:.4f})")

        if not missing_artifacts and not unmet_deps and not failed_thresholds:
            status = "passed"
            passed_stages.add(sid)
        elif missing_artifacts or unmet_deps:
            status = "blocked"
        else:
            status = "awaiting_metrics"

        results[sid] = {
            "stage_id": sid,
            "title": spec.title,
            "modalities": list(spec.modalities),
            "depends_on": list(spec.depends_on),
            "primary_objective": spec.primary_objective,
            "requires_gpu": spec.requires_gpu,
            "requires_real_media": spec.requires_real_media,
            "status": status,
            "missing_artifacts": missing_artifacts,
            "unmet_dependencies": unmet_deps,
            "failed_thresholds": failed_thresholds,
            "promotion_thresholds": dict(spec.promotion_thresholds),
        }

    return {
        "stage_order": list(STAGE_ORDER),
        "stages": results,
        "passed_count": len(passed_stages),
        "blocked_count": sum(1 for v in results.values() if v["status"] == "blocked"),
        "next_runnable_stage": next(
            (sid for sid in STAGE_ORDER if results[sid]["status"] != "passed" and not results[sid]["unmet_dependencies"]),
            None,
        ),
    }


def compute_packing_efficiency_py(
    doc_lengths: Sequence[int],
    seq_len: int,
    *,
    eos_overhead: int = 1,
) -> Dict[str, Any]:
    """Pure-Python mirror of frontier_train.pack_doc_sequences packing stats."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")
    total_tokens = 0
    num_chunks = 0
    cursor = 0
    docs_used = 0
    for length in doc_lengths:
        if length <= 0:
            continue
        docs_used += 1
        span = int(length) + int(eos_overhead)
        total_tokens += span
        remaining = span
        while remaining > 0:
            if cursor == 0:
                num_chunks += 1
            take = min(remaining, seq_len - cursor)
            cursor += take
            remaining -= take
            if cursor >= seq_len:
                cursor = 0
    capacity = num_chunks * seq_len
    efficiency = (total_tokens / capacity) if capacity > 0 else 0.0
    # Naive 1-doc-per-chunk padding comparison
    naive_chunks = sum(max(1, math.ceil((int(l) + int(eos_overhead)) / seq_len)) for l in doc_lengths if l > 0)
    naive_capacity = naive_chunks * seq_len
    naive_efficiency = (total_tokens / naive_capacity) if naive_capacity > 0 else 0.0
    return {
        "seq_len": seq_len,
        "docs_packed": docs_used,
        "total_tokens_with_eos": total_tokens,
        "packed_chunks": num_chunks,
        "packed_capacity": capacity,
        "packing_efficiency": round(efficiency, 6),
        "naive_chunks": naive_chunks,
        "naive_efficiency": round(naive_efficiency, 6),
        "chunk_reduction_pct": round(((naive_chunks - num_chunks) / naive_chunks * 100.0) if naive_chunks > 0 else 0.0, 2),
    }


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def compute_retrieval_metrics_py(
    emb_a: Sequence[Sequence[float]],
    emb_b: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Pure-Python bidirectional Recall@1, Recall@5, and MRR evaluator."""
    n = len(emb_a)
    if n == 0 or n != len(emb_b):
        raise ValueError("emb_a and emb_b must be non-empty and have matching lengths.")
    sim = [[_cosine(a, b) for b in emb_b] for a in emb_a]

    def _dir(mat: List[List[float]]) -> Dict[str, float]:
        r1_hits = 0
        r5_hits = 0
        rr_sum = 0.0
        k5 = min(5, len(mat[0]))
        for i, row in enumerate(mat):
            order = sorted(range(len(row)), key=lambda j: row[j], reverse=True)
            rank = order.index(i) + 1
            if rank <= 1:
                r1_hits += 1
            if rank <= k5:
                r5_hits += 1
            rr_sum += 1.0 / rank
        return {
            "recall_at_1": round(r1_hits / len(mat), 6),
            "recall_at_5": round(r5_hits / len(mat), 6),
            "mrr": round(rr_sum / len(mat), 6),
        }

    sim_t = [[sim[i][j] for i in range(n)] for j in range(n)]
    a2b = _dir(sim)
    b2a = _dir(sim_t)
    return {
        "a_to_b_recall_at_1": a2b["recall_at_1"],
        "a_to_b_recall_at_5": a2b["recall_at_5"],
        "a_to_b_mrr": a2b["mrr"],
        "b_to_a_recall_at_1": b2a["recall_at_1"],
        "b_to_a_recall_at_5": b2a["recall_at_5"],
        "b_to_a_mrr": b2a["mrr"],
        "mean_recall_at_1": round(0.5 * (a2b["recall_at_1"] + b2a["recall_at_1"]), 6),
        "mean_recall_at_5": round(0.5 * (a2b["recall_at_5"] + b2a["recall_at_5"]), 6),
        "mean_mrr": round(0.5 * (a2b["mrr"] + b2a["mrr"]), 6),
    }


def compute_exact_v1_param_totals() -> Dict[str, int]:
    """Pure-Python analytical parameter counts matching the 8 v1 frontier configs."""
    # Dense 70B: vocab=131072, d=8192, L=80, H=64, KV=8, dh=128, ff=28672, untied
    dense = 2 * 131_072 * 8_192 + 80 * (
        8_192 * 8_192 + 2 * 8_192 * (8 * 128) + 8_192 * 8_192 + 3 * 8_192 * 28_672 + 2 * 8_192
    ) + 8_192
    # MoE 200B: vocab=131072, d=4096, L=80, H=32, KV=8, dh=128, E=64, d_ff_expert=3120, n_shared=0, tie_weights=True
    moe_attn = 4_096 * 4_096 + 2 * 4_096 * (8 * 128) + 4_096 * 4_096
    moe_router = 4_096 * 64
    moe_experts = 64 * (3 * 4_096 * 3_120)
    moe = 131_072 * 4_096 + 80 * (moe_attn + moe_router + moe_experts + 2 * 4_096) + 4_096
    # Vision 2B: image_size=1024, patch=14 -> (1024//14)^2=5329 patches, c=3, d=2048, L=40, ff=8192, embed=2048
    n_vis_patches = (1024 // 14) ** 2
    vis_patch = (3 * 14 * 14 * 2_048 + 2_048) + 2_048 + (1 + n_vis_patches) * 2_048
    vis_blk = 4 * 2_048 * 2_048 + 2 * 2_048 * 8_192 + 2 * 2_048
    vis_head = 2_048 + 2_048 * 2_048
    vision = vis_patch + 40 * vis_blk + vis_head
    # Image DiT 5B (v1, use_adaln_zero=False): d=2560, L=48, ff=10240, c=16, p=2, text=2560
    img_io = (16 * 4 * 2_560 + 2_560) + (2_560 * 64 + 64)
    img_cond = (256 * 2_560 + 2_560 + 2_560 * 2_560 + 2_560) + 2_560 * 2_560
    img_blk = 4 * 2_560 * 2_560 + 4 * 2_560 * 2_560 + 2 * 2_560 * 10_240 + 3 * 2_560
    image_dit = img_io + img_cond + 48 * img_blk + 2_560
    # Video Understanding 3B temporal: d=2048, L=36, ff=8192, vis=2048, aud=1536
    vid_proj = 2_048 * 2_048 + 1_536 * 2_048
    vid_blk = 4 * 2_048 * 2_048 + 4 * 2_048 * 2_048 + 3 * 2_048 * 8_192 + 3 * 2_048
    vid_und = vid_proj + 36 * vid_blk + 2_048 + (2_048 + 1)
    # Video DiT 10B: d=3072, L=48, ff=12288, c=16, pv=4, text=3072, kv=12, dh=64
    vg_io = (16 * 4 * 3_072 + 3_072) + (3_072 * 64 + 64)
    vg_cond = (256 * 3_072 + 3_072 + 3_072 * 3_072 + 3_072) + 3_072 * 3_072
    vg_cross = 2 * 3_072 * 3_072 + 2 * 3_072 * (12 * 64)
    vg_blk = 4 * 3_072 * 3_072 + 4 * 3_072 * 3_072 + vg_cross + 3 * 3_072 * 12_288 + 4 * 3_072
    video_dit = vg_io + vg_cond + 48 * vg_blk + 3_072
    # Audio Encoder 1.5B: n_mels=128, d=1536, L=32, ff=6144, k=31, vocab=131072, classes=527
    aud_in = 128 * 1_536
    aud_blk = 2 * (2 * 1_536 * 6_144) + 4 * 1_536 * 1_536 + (3 * 1_536 * 1_536 + 1_536 * 31) + 4 * 1_536
    aud_heads = 1_536 + 1_536 * 131_072 + (1_536 * 527 + 527)
    audio_enc = aud_in + 32 * aud_blk + aud_heads
    # Audio Generator 3B: n_mels=128, codec=1024, d=2048, L=40, ff=8192, text=2048
    ag_io = 128 * 2_048 + 2_048 * 2_048
    ag_blk = 4 * 2_048 * 2_048 + 4 * 2_048 * 2_048 + 3 * 2_048 * 8_192 + 3 * 2_048
    ag_heads = 2_048 + (2_048 * 128 + 128) + (2_048 * 1_024)
    audio_gen = ag_io + 40 * ag_blk + ag_heads

    return {
        "dense_70b": dense,
        "moe_200b": moe,
        "vision_2b": vision,
        "image_dit_5b": image_dit,
        "video_understanding_3b": vid_und,
        "video_dit_10b": video_dit,
        "audio_encoder_1_5b": audio_enc,
        "audio_generator_3b": audio_gen,
    }


def build_honest_capability_matrix(
    *,
    kb_docs: int,
    reasoning_suite_counts: Optional[Mapping[str, int]] = None,
    checkpoints_present: bool = False,
    trained_modalities: Optional[Mapping[str, bool]] = None,
    stage_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build truthful per-modality capability matrix for Brainstine API & UI."""
    trained_modalities = trained_modalities or {}
    kb_ready = kb_docs > 0
    r_counts = dict(reasoning_suite_counts or {})
    r_ready = sum(int(v) for v in r_counts.values()) > 0

    def _entry(
        modality: str,
        display_name: str,
        neural_id: str,
        neural_trained: bool,
        grounded_mode: str,
        current_status: str,
        honest_note: str,
        benchmark_id: str,
    ) -> Dict[str, Any]:
        return {
            "modality": modality,
            "display_name": display_name,
            "neural_model_id": neural_id,
            "neural_trained": bool(neural_trained),
            "mode": "neural_trained" if neural_trained else grounded_mode,
            "status": "ready" if neural_trained else current_status,
            "benchmark_id": benchmark_id,
            "honest_note": honest_note,
        }

    modalities = [
        _entry(
            "language",
            "Language Understanding & Generation",
            "dense_70b / moe_200b",
            bool(trained_modalities.get("language", False)),
            "retrieval_grounded" if kb_ready else "unavailable",
            "hybrid_kb_only" if kb_ready else "untrained_unavailable",
            f"Neural LM weights not yet trained ({kb_docs} verified KB docs serve grounded retrieval answers)."
            if kb_ready
            else "No trained LM weights or KB documents available.",
            MODALITY_BENCHMARK_SPECS["language"].benchmark_id,
        ),
        _entry(
            "reasoning",
            "13-Domain Reasoning & Task Solving",
            "dense_70b (post-train Stage B)",
            bool(trained_modalities.get("reasoning", False)),
            "symbolic_and_suite_ready" if r_ready else "unavailable",
            "benchmark_ready_neural_untrained" if r_ready else "untrained_unavailable",
            "Zero-leakage 13-domain OOD suite generated & strict grader verified; awaiting trained LM weights for Stage B."
            if r_ready
            else "Reasoning suite not generated yet.",
            MODALITY_BENCHMARK_SPECS["reasoning"].benchmark_id,
        ),
        _entry(
            "vision",
            "Vision Understanding",
            "vision_2b",
            bool(trained_modalities.get("vision", False)),
            "untrained_unavailable",
            "untrained_unavailable",
            "Architecture upgraded (normalized patch tokens); blocked pending real licensed image-text dataset & GPU.",
            MODALITY_BENCHMARK_SPECS["vision"].benchmark_id,
        ),
        _entry(
            "image_generation",
            "Image Generation (DiT)",
            "image_dit_5b",
            bool(trained_modalities.get("image_generation", False)),
            "untrained_unavailable",
            "untrained_unavailable",
            "Upgraded with adaLN-Zero v2 preset, CFG & Heun/Euler sampler; blocked pending high-res images & GPU.",
            MODALITY_BENCHMARK_SPECS["image_generation"].benchmark_id,
        ),
        _entry(
            "audio",
            "Audio Understanding & Generation",
            "audio_encoder_1_5b / audio_generator_3b",
            bool(trained_modalities.get("audio", False)),
            "untrained_unavailable",
            "untrained_unavailable",
            "Upgraded with masked pooling, joint CTC+BCE loss & autoregressive mel/codec rollout; blocked pending real audio & GPU.",
            MODALITY_BENCHMARK_SPECS["audio"].benchmark_id,
        ),
        _entry(
            "video",
            "Video Understanding & Generation",
            "video_understanding_3b / video_dit_10b",
            bool(trained_modalities.get("video", False)),
            "untrained_unavailable",
            "untrained_unavailable",
            "Upgraded with temporal-order contrastive loss, missing video training step & VDiT CFG/Heun sampler; blocked pending real video & GPU.",
            MODALITY_BENCHMARK_SPECS["video"].benchmark_id,
        ),
        _entry(
            "cross_modal",
            "Cross-Modal Alignment & Fusion",
            "multimodal_bridge",
            bool(trained_modalities.get("cross_modal", False)),
            "untrained_unavailable",
            "untrained_unavailable",
            "Upgraded with missing-modality tokens, modality dropout, multi-pair InfoNCE & Recall@K/MRR metrics; awaiting Stage C/D/E checkpoints.",
            MODALITY_BENCHMARK_SPECS["cross_modal"].benchmark_id,
        ),
    ]

    return {
        "schema_version": "brainstine_capability_matrix_v1",
        "external_ai_apis_used": False,
        "checkpoints_present": bool(checkpoints_present),
        "kb_docs": int(kb_docs),
        "reasoning_suite_counts": r_counts,
        "neural_trained_count": sum(1 for m in modalities if m["neural_trained"]),
        "total_modalities": len(modalities),
        "modalities": modalities,
        "stage_pipeline": dict(stage_summary or {}),
    }


def export_benchmark_specs() -> Dict[str, Any]:
    return {k: asdict(v) for k, v in MODALITY_BENCHMARK_SPECS.items()}
