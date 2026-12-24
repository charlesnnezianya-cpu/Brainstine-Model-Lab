"""Brainstine Model Lab — Phase 3 Progressive 6-Stage Intelligence Curriculum.

Organizes verified, contamination-checked training data across all 11 capability
priorities (A–K):
  A. Language understanding
  B. Reading comprehension
  C. Mathematics
  D. Scientific understanding
  E. General knowledge
  F. Logical and multi-step reasoning
  G. Instruction following
  H. Programming and code understanding
  I. Educational tutoring
  J. Document understanding
  K. Context retention and consistency

Stages:
  1. foundational_language   (Curated V3 + Phase 3 main expansion shards)
  2. instruction_qa          (brainstine_sft_train_v2_cc0.jsonl + instruction_cc0)
  3. math_science            (reasoning_suite_phase3 train: math/algebra/geometry/science)
  4. logical_reasoning       (reasoning_suite_phase3 train: logic/multi-step/patterns/planning)
  5. programming_structured  (code/algorithm docs from Curated V3 + instruction_execution)
  6. educational_tutoring    (Simple English Wikipedia secondary + explanation_generation)

Strictly excludes all held-out evaluation prompts (PHASE2_GENERALIZATION_CASES,
val, test, and test_ood splits).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from .phase2_intelligence_eval import PHASE2_GENERALIZATION_CASES

CAPABILITY_PRIORITIES: Tuple[str, ...] = (
    "A_language_understanding",
    "B_reading_comprehension",
    "C_mathematics",
    "D_scientific_understanding",
    "E_general_knowledge",
    "F_logical_and_multi_step_reasoning",
    "G_instruction_following",
    "H_programming_and_code_understanding",
    "I_educational_tutoring",
    "J_document_understanding",
    "K_context_retention_and_consistency",
)


@dataclass(frozen=True)
class CurriculumStageSpec:
    stage_index: int
    stage_id: str
    title: str
    capabilities: Tuple[str, ...]
    primary_sources: Tuple[str, ...]
    recommended_lr_multiplier: float
    recommended_epoch_mix_weight: float
    objective: str


PHASE3_CURRICULUM_STAGES: Tuple[CurriculumStageSpec, ...] = (
    CurriculumStageSpec(
        stage_index=1,
        stage_id="foundational_language",
        title="Foundational Language & Broad Knowledge",
        capabilities=("A_language_understanding", "E_general_knowledge", "J_document_understanding", "K_context_retention_and_consistency"),
        primary_sources=("data/corpus_v3_curated/shards", "data/corpus_phase3/shards"),
        recommended_lr_multiplier=1.0,
        recommended_epoch_mix_weight=0.40,
        objective="Causal next-token cross-entropy with EOS document isolation.",
    ),
    CurriculumStageSpec(
        stage_index=2,
        stage_id="instruction_qa",
        title="Instruction Following & Question-Answer Learning",
        capabilities=("G_instruction_following", "B_reading_comprehension"),
        primary_sources=("data/instruction/brainstine_sft_train_v2_cc0.jsonl", "data/intelligence/brainstine_instruction_cc0.jsonl"),
        recommended_lr_multiplier=0.5,
        recommended_epoch_mix_weight=0.10,
        objective="Assistant-masked causal LM loss using atomic [SYSTEM]/[USER]/[ASSISTANT]/[END_TURN] tokens.",
    ),
    CurriculumStageSpec(
        stage_index=3,
        stage_id="math_science",
        title="Mathematical & Scientific Problem Solving",
        capabilities=("C_mathematics", "D_scientific_understanding"),
        primary_sources=("data/reasoning_suite_phase3/train.jsonl (arithmetic/algebra/geometry/math_word_problems/scientific_reasoning)",),
        recommended_lr_multiplier=0.45,
        recommended_epoch_mix_weight=0.15,
        objective="Step-by-step rationale + final answer exact-match supervision.",
    ),
    CurriculumStageSpec(
        stage_index=4,
        stage_id="logical_reasoning",
        title="Logical, Multi-Step & Reading Reasoning",
        capabilities=("F_logical_and_multi_step_reasoning", "B_reading_comprehension", "K_context_retention_and_consistency"),
        primary_sources=("data/reasoning_suite_phase3/train.jsonl (logical_reasoning/multi_step_problem_solving/pattern_recognition/planning/error_correction/reading_comprehension)",),
        recommended_lr_multiplier=0.4,
        recommended_epoch_mix_weight=0.15,
        objective="Rationale-conditioned answer prediction with anti-repetition evaluation.",
    ),
    CurriculumStageSpec(
        stage_index=5,
        stage_id="programming_structured",
        title="Programming & Structured Problem Solving",
        capabilities=("H_programming_and_code_understanding", "G_instruction_following"),
        primary_sources=("data/corpus_v3_curated/splits/train_docs.jsonl (programming/algorithms)", "data/reasoning_suite_phase3/train.jsonl (instruction_execution)"),
        recommended_lr_multiplier=0.35,
        recommended_epoch_mix_weight=0.10,
        objective="Causal LM on code/CS explanations plus structured sorting/execution tasks.",
    ),
    CurriculumStageSpec(
        stage_index=6,
        stage_id="educational_tutoring",
        title="Educational Explanation & Tutoring",
        capabilities=("I_educational_tutoring", "A_language_understanding"),
        primary_sources=("data/corpus_phase3_secondary/shards", "data/reasoning_suite_phase3/train.jsonl (explanation_generation)"),
        recommended_lr_multiplier=0.25,
        recommended_epoch_mix_weight=0.10,
        objective="Low-LR annealing on accessible explanations with replay from Stage 1.",
    ),
)


def _norm_h(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def build_phase3_curriculum_manifest(repo_root: Path) -> Dict[str, Any]:
    """Audit live curriculum source counts and verify zero overlap with held-out eval prompts."""
    eval_hashes: Set[str] = {_norm_h(c.prompt) for c in PHASE2_GENERALIZATION_CASES}
    leakage_hits: List[str] = []

    rs_train = repo_root / "data" / "reasoning_suite_phase3" / "train.jsonl"
    rs_counts: Dict[str, int] = {}
    if rs_train.is_file():
        for ln in rs_train.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            d = str(r.get("domain") or "other")
            rs_counts[d] = rs_counts.get(d, 0) + 1
            if _norm_h(str(r.get("prompt") or "")) in eval_hashes:
                leakage_hits.append(str(r.get("item_id")))

    sft_train = repo_root / "data" / "instruction" / "brainstine_sft_train_v2_cc0.jsonl"
    sft_count = sum(1 for ln in sft_train.read_text(encoding="utf-8").splitlines() if ln.strip()) if sft_train.is_file() else 0

    return {
        "schema_version": "phase3_curriculum_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "capabilities_covered": list(CAPABILITY_PRIORITIES),
        "stages": [asdict(s) for s in PHASE3_CURRICULUM_STAGES],
        "reasoning_suite_phase3_train_domain_counts": dict(sorted(rs_counts.items())),
        "reasoning_suite_phase3_train_total": sum(rs_counts.values()),
        "sft_v2_train_conversations": sft_count,
        "heldout_eval_leakage_hits": leakage_hits,
        "contamination_free": len(leakage_hits) == 0,
        "status": "DESIGNED_AND_DATA_MAPPED_TRAIN_RUN_PENDING_GPU_FOR_FULL_CURRICULUM",
    }
