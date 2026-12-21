"""Brainstine 14-Pillar Intelligence Development & Evaluation Suite (Part 10).

Covers every requested capability pillar (A through N) with strict separation
between:
  - ``neural_only`` (raw model weights, zero retrieval DB, zero symbolic helpers)
  - ``retrieval_only`` (SQLite KnowledgeEngine)
  - ``symbolic_only`` (deterministic math/logic solver)
  - ``multimodal_status`` (honest status gates: untrained modules NEVER fake scores)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .multimodal_core import BrainstineMultimodalCore
from .neural_eval_v2 import EXTENDED_NEURAL_COMPETENCE_SUITE, NeuralCompetenceCase


@dataclass(frozen=True)
class IntelligencePillarSpec:
    pillar_id: str
    name: str
    layer_policy: str
    required_model_ids: Tuple[str, ...]
    evaluation_metrics: Tuple[str, ...]
    description: str


INTELLIGENCE_PILLARS_14: Tuple[IntelligencePillarSpec, ...] = (
    IntelligencePillarSpec("A", "Language Intelligence", "neural_only", ("language_4b",), ("bpb", "non_ws_acc", "keyword_hit", "distinct_1"), "Understand questions, instructions, context, relationships, grammar, and meaning."),
    IntelligencePillarSpec("B", "Reasoning Intelligence", "neural_only", ("language_4b",), ("deduction_acc", "multistep_hit", "contradiction_hit"), "Multi-step deduction, assumption checking, comparisons, and explanations."),
    IntelligencePillarSpec("C", "Mathematical Intelligence", "neural_only", ("language_4b",), ("arith_acc", "algebra_acc", "word_problem_acc"), "Concepts, calculations, equations, proofs, and procedures (symbolic separate)."),
    IntelligencePillarSpec("D", "Scientific Intelligence", "neural_only", ("language_4b",), ("physics_hit", "chemistry_hit", "biology_hit", "earth_hit"), "Scientific principles, mechanisms, and cross-subject synthesis."),
    IntelligencePillarSpec("E", "Programming Intelligence", "neural_only", ("language_4b",), ("syntax_hit", "debug_hit", "algo_hit", "code_exec_pass"), "Code generation, debugging, explanation, and structured software tasks."),
    IntelligencePillarSpec("F", "Document Intelligence", "neural_plus_retrieval_separated", ("language_4b",), ("summary_grounding", "doc_qa_exact_citation"), "Read uploaded docs, summarize accurately, answer with verified citations."),
    IntelligencePillarSpec("G", "Learning & Tutoring Intelligence", "neural_plus_retrieval_separated", ("language_4b",), ("progressive_clarity", "quiz_validity"), "Adaptive multi-level explanations, misconceptions, and quiz exercises."),
    IntelligencePillarSpec("H", "Visual Intelligence", "multimodal_weights_only", ("vision_630m",), ("image_text_r@1", "vqa_acc", "ocr_cer"), "Interpret images, diagrams, charts, screenshots, and spatial relations."),
    IntelligencePillarSpec("I", "Temporal Intelligence", "multimodal_weights_only", ("video_understanding",), ("scene_f1", "event_order_acc", "temporal_qa"), "Video event sequence, motion, cause/effect, and audio-video alignment."),
    IntelligencePillarSpec("J", "Audio Intelligence", "multimodal_weights_only", ("audio_understanding",), ("asr_wer", "sound_top1", "fingerprint_precision"), "Speech transcription, sound tagging, music analysis, and fingerprinting."),
    IntelligencePillarSpec("K", "Generative Intelligence", "multimodal_weights_only", ("language_4b", "image_dit_1b", "video_dit_2b", "audio_generation"), ("distinct_1", "fid_or_flow_loss", "non_static_video_delta", "wav_snr"), "Coherent text, code, images, videos, speech, music, and SFX."),
    IntelligencePillarSpec("L", "Tool-Use & Planning Intelligence", "orchestration_plus_neural", ("language_4b",), ("plan_step_validity", "error_recovery_rate"), "Structured planning, tool selection, execution, and recovery."),
    IntelligencePillarSpec("M", "Memory & Context Intelligence", "neural_long_ctx_plus_kb", ("language_4b",), ("needle_in_haystack_32k", "multi_turn_retention"), "Long-context retention (up to 32K) and controlled memory retrieval."),
    IntelligencePillarSpec("N", "Generalization", "neural_only_heldout", ("language_4b",), ("ood_bpb", "unseen_problem_pass_rate"), "Solve unfamiliar held-out problems rather than memorize training text."),
)


def build_14pillar_evaluation_report(
    core: BrainstineMultimodalCore,
    *,
    neural_eval_result: Optional[Dict[str, Any]] = None,
    retrieval_15_result: Optional[Dict[str, Any]] = None,
    symbolic_15_result: Optional[Dict[str, Any]] = None,
    fingerprint_check: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble honest 14-pillar report keeping neural, retrieval, symbolic, and media separate."""
    pillars_out: List[Dict[str, Any]] = []
    by_cat = (neural_eval_result or {}).get("by_category") or {}
    for p in INTELLIGENCE_PILLARS_14:
        model_states = {
            mid: {
                "status": core.registry[mid].status,
                "operational": core.registry[mid].is_operational(),
            }
            for mid in p.required_model_ids
        }
        any_operational = any(v["operational"] for v in model_states.values())
        score_block: Dict[str, Any] = {}
        if p.pillar_id == "A" and "language_understanding_and_generation" in by_cat:
            score_block["neural_only"] = by_cat["language_understanding_and_generation"]
        elif p.pillar_id == "B" and "reasoning" in by_cat:
            score_block["neural_only"] = by_cat["reasoning"]
        elif p.pillar_id == "C":
            if "mathematics" in by_cat:
                score_block["neural_only"] = by_cat["mathematics"]
            if symbolic_15_result:
                score_block["symbolic_separate_NOT_neural"] = {
                    "passed": symbolic_15_result.get("passed"),
                    "total": symbolic_15_result.get("total"),
                }
        elif p.pillar_id == "D" and "science" in by_cat:
            score_block["neural_only"] = by_cat["science"]
        elif p.pillar_id == "E" and "programming" in by_cat:
            score_block["neural_only"] = by_cat["programming"]
        elif p.pillar_id == "F" and retrieval_15_result:
            score_block["retrieval_separate_NOT_neural"] = {
                "passed": retrieval_15_result.get("passed"),
                "total": retrieval_15_result.get("total"),
            }
        elif p.pillar_id == "J" and fingerprint_check:
            score_block["dsp_fingerprint_separate_NOT_neural"] = fingerprint_check
        elif p.pillar_id == "N" and neural_eval_result:
            score_block["neural_only_heldout"] = {
                "val_bpb": (neural_eval_result.get("val_metrics") or {}).get("bits_per_byte"),
                "accuracy_non_whitespace": (neural_eval_result.get("val_metrics") or {}).get("accuracy_non_whitespace"),
                "selection_score": (neural_eval_result.get("selection_score") or {}).get("composite_score"),
            }

        pillars_out.append(
            {
                "pillar_id": p.pillar_id,
                "name": p.name,
                "layer_policy": p.layer_policy,
                "required_models": model_states,
                "neural_model_operational": any_operational,
                "evaluation_metrics_defined": list(p.evaluation_metrics),
                "measured_scores": score_block,
                "honest_status": (
                    "evaluated_trained"
                    if any_operational and score_block
                    else ("baseline_harness_verified_untrained_weights" if score_block else "harness_ready_awaiting_trained_weights")
                ),
            }
        )

    return {
        "program_version": "brainstine_intelligence_14pillars_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_pillars": len(pillars_out),
        "strict_separation_policy": "Neural scores NEVER include retrieval, hardcoded answers, or symbolic solvers.",
        "extended_neural_suite_size": len(EXTENDED_NEURAL_COMPETENCE_SUITE),
        "pillars": pillars_out,
    }
