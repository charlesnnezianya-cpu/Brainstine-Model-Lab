"""Brainstine Model Lab — Phase 5 Updated 6-Stage Curriculum, Unseen 11-Capability Eval & MCQ Diagnosis.

Preserves ``brainstine/phase3_curriculum.py`` and ``brainstine/phase2_intelligence_eval.py``
untouched while extending them for Phase 5:
  1. Updates the 6-stage progressive curriculum to map all 11 capability priorities (A–K)
     onto Phase 5's expanded Main Corpus, Secondary STEM Corpus, SFT v2, and 4,200-item
     Reasoning Suite.
  2. Adds 11 completely unseen evaluation cases (``PHASE5_UNSEEN_EVAL_CASES``) — one for
     every priority A–K including Educational Tutoring (``I_educational_tutoring``) —
     verified non-overlapping with all Stage 1–6 training splits.
  3. Provides ``diagnose_mcq_scoring()`` to empirically test hypotheses explaining the
     10% Phase 4 MCQ result by comparing length-normalized ``mean_nll``, unnormalized
     ``sum_nll``, and unconditioned-prior ``pmi_nll`` side-by-side without training on
     or tuning toward any test questions.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch

from .generation import generate_text
from .generation_quality import analyze_generation_quality
from .model import BrainstineLM
from .phase2_intelligence_eval import (
    PHASE2_GENERALIZATION_CASES,
    Phase2EvalCase,
    _continuation_nll,
)
from .phase3_curriculum import CAPABILITY_PRIORITIES, CurriculumStageSpec
from .tokenizer import BrainstineTokenizer

PHASE5_CURRICULUM_STAGES: Tuple[CurriculumStageSpec, ...] = (
    CurriculumStageSpec(
        stage_index=1,
        stage_id="foundational_language",
        title="Foundational Language, General Knowledge & Long-Document Coherence",
        capabilities=(
            "A_language_understanding",
            "E_general_knowledge",
            "J_document_understanding",
            "K_context_retention_and_consistency",
        ),
        primary_sources=("data/corpus_v3_curated/shards", "data/corpus_phase5/shards"),
        recommended_lr_multiplier=1.0,
        recommended_epoch_mix_weight=0.45,
        objective="Causal next-token prediction with EOS document boundary isolation and V3 anti-drift replay.",
    ),
    CurriculumStageSpec(
        stage_index=2,
        stage_id="instruction_qa",
        title="Instruction Following & Dialogue QA Calibration",
        capabilities=("G_instruction_following", "B_reading_comprehension"),
        primary_sources=(
            "data/instruction/brainstine_sft_train_v2_cc0.jsonl",
            "data/intelligence/brainstine_instruction_cc0.jsonl",
        ),
        recommended_lr_multiplier=0.5,
        recommended_epoch_mix_weight=0.15,
        objective="Role-delimited dialogue supervision using atomic [SYSTEM]/[USER]/[ASSISTANT]/[END_TURN] tokens.",
    ),
    CurriculumStageSpec(
        stage_index=3,
        stage_id="math_science",
        title="Mathematical & Scientific Problem Solving",
        capabilities=("C_mathematics", "D_scientific_understanding"),
        primary_sources=("data/reasoning_suite_phase5/train.jsonl (arithmetic/algebra/geometry/math_word_problems/scientific_reasoning)",),
        recommended_lr_multiplier=0.45,
        recommended_epoch_mix_weight=0.15,
        objective="Question -> step-by-step rationale -> final answer exact prediction.",
    ),
    CurriculumStageSpec(
        stage_index=4,
        stage_id="logical_reasoning",
        title="Logical Reasoning, Planning & Reading Comprehension",
        capabilities=("F_logical_and_multi_step_reasoning", "B_reading_comprehension", "K_context_retention_and_consistency"),
        primary_sources=("data/reasoning_suite_phase5/train.jsonl (logical_reasoning/multi_step_problem_solving/pattern_recognition/planning/error_correction/reading_comprehension)",),
        recommended_lr_multiplier=0.4,
        recommended_epoch_mix_weight=0.10,
        objective="Multi-premise deductive chain training and out-of-distribution generalization.",
    ),
    CurriculumStageSpec(
        stage_index=5,
        stage_id="programming_structured",
        title="Programming, Algorithms & Structured Execution",
        capabilities=("H_programming_and_code_understanding", "G_instruction_following"),
        primary_sources=(
            "data/corpus_phase5/shards (CS/algorithms/programming)",
            "data/reasoning_suite_phase5/train.jsonl (instruction_execution)",
        ),
        recommended_lr_multiplier=0.35,
        recommended_epoch_mix_weight=0.08,
        objective="Algorithmic exposition plus deterministic structured formatting and execution traces.",
    ),
    CurriculumStageSpec(
        stage_index=6,
        stage_id="educational_tutoring",
        title="Educational Explanation, STEM Primers & Clarity Annealing",
        capabilities=("I_educational_tutoring", "A_language_understanding", "E_general_knowledge"),
        primary_sources=(
            "data/corpus_phase3_secondary/shards",
            "data/corpus_phase3_secondary_ext/shards",
            "data/corpus_phase5_secondary/shards",
            "data/reasoning_suite_phase5/train.jsonl (explanation_generation)",
        ),
        recommended_lr_multiplier=0.25,
        recommended_epoch_mix_weight=0.07,
        objective="Low-LR annealing combining clear step-by-step tutoring explanations with prose replay.",
    ),
)

# 11 brand-new unseen cases covering all 11 capability priorities A–K (strictly disjoint from
# PHASE2_GENERALIZATION_CASES and all train splits).
PHASE5_UNSEEN_EVAL_CASES: Tuple[Phase2EvalCase, ...] = (
    Phase2EvalCase(
        case_id="p5_unseen_A_lang",
        domain="A_language_understanding",
        split_kind="generalization_test",
        prompt="In English usage, an antonym for the adjective 'scarce' is",
        reference_continuation=" abundant.",
        expected_keywords=("abundant", "plentiful"),
        choices=(" abundant", " hollow", " fragile", " bitter"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_B_readcomp",
        domain="B_reading_comprehension",
        split_kind="generalization_test",
        prompt="Passage: Before boarding the morning express, Samir stored his green notebook inside the upper locker and handed the locker key to Priya. Question: Who holds the locker key? Answer:",
        reference_continuation=" Priya.",
        expected_keywords=("priya",),
        choices=(" Priya", " Samir", " Omar", " Elena"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_C_math",
        domain="C_mathematics",
        split_kind="generalization_test",
        prompt="Question: What is the area of a rectangle with width 7 centimeters and height 5 centimeters? Answer:",
        reference_continuation=" 35 square centimeters.",
        expected_keywords=("35",),
        choices=(" 35 square centimeters", " 12 square centimeters", " 24 square centimeters", " 70 square centimeters"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_D_science",
        domain="D_scientific_understanding",
        split_kind="generalization_test",
        prompt="During photosynthesis, green plant cells use sunlight to convert carbon dioxide and water into glucose and",
        reference_continuation=" oxygen.",
        expected_keywords=("oxygen",),
        choices=(" oxygen", " nitrogen", " helium", " mercury"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_E_gk",
        domain="E_general_knowledge",
        split_kind="generalization_test",
        prompt="Question: Which planet in our Solar System is closest to the Sun? Answer:",
        reference_continuation=" Mercury.",
        expected_keywords=("mercury",),
        choices=(" Mercury", " Neptune", " Saturn", " Mars"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_F_logic",
        domain="F_logical_and_multi_step_reasoning",
        split_kind="generalization_test",
        prompt="Premise: Every prime number greater than 2 is odd. 17 is a prime number greater than 2. Conclusion: 17 is",
        reference_continuation=" odd.",
        expected_keywords=("odd",),
        choices=(" odd", " even", " negative", " composite"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_G_instruct",
        domain="G_instruction_following",
        split_kind="generalization_test",
        prompt="Instruction: Reply with only the single word FALSE if 9 is less than 4. Response:",
        reference_continuation=" FALSE",
        expected_keywords=("false",),
        choices=(" FALSE", " TRUE", " SEVEN", " APPLE"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_H_prog",
        domain="H_programming_and_code_understanding",
        split_kind="generalization_test",
        prompt="In Python, a dictionary maps each unique key to an associated",
        reference_continuation=" value.",
        expected_keywords=("value",),
        choices=(" value", " loop", " comment", " bracket"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_I_tutoring",
        domain="I_educational_tutoring",
        split_kind="generalization_test",
        prompt="Student asks: Why do we divide by 2 when computing the area of a triangle? Clear tutor reply: Because every triangle is exactly half of a matching",
        reference_continuation=" parallelogram or rectangle.",
        expected_keywords=("half", "rectangle", "parallelogram"),
        choices=(" parallelogram", " circle", " sphere", " pentagon"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_J_doc",
        domain="J_document_understanding",
        split_kind="generalization_test",
        prompt="Inspection Log — Unit: Pump-4. Status: Passed. Pressure: 62 psi. Next Service: May 14. Question: What is the logged pressure? Answer:",
        reference_continuation=" 62 psi.",
        expected_keywords=("62", "psi"),
        choices=(" 62 psi", " 14 psi", " 4 psi", " 99 psi"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="p5_unseen_K_context",
        domain="K_context_retention_and_consistency",
        split_kind="generalization_test",
        prompt="Badge log: Architect Mora entered Gate West carrying Calibration Box B-19. Two technicians checked the solar inverters and updated three sensor logs before noon. Question: Which calibration box did Mora carry? Answer:",
        reference_continuation=" B-19.",
        expected_keywords=("b-19", "19"),
        choices=(" B-19", " A-04", " C-77", " D-82"),
        correct_choice_index=0,
    ),
)


def _norm_h(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def audit_phase5_curriculum(repo_root: Path) -> Dict[str, Any]:
    """Audit all Stage 1–6 training sources and confirm zero eval contamination across A–K."""
    all_eval = list(PHASE2_GENERALIZATION_CASES) + list(PHASE5_UNSEEN_EVAL_CASES)
    eval_needles = [(c.case_id, " ".join(c.prompt.lower().split())) for c in all_eval]
    eval_hashes: Set[str] = {_norm_h(c.prompt) for c in all_eval}

    leakage_hits: List[Dict[str, str]] = []

    def _scan_jsonl(fp: Path, text_fields: Sequence[str], tag: str) -> int:
        if not fp.is_file():
            return 0
        cnt = 0
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            cnt += 1
            rec = json.loads(ln)
            joined = " ".join(str(rec.get(k) or "") for k in text_fields)
            if "messages" in rec and isinstance(rec["messages"], list):
                joined += " " + " ".join(str(m.get("content") or "") for m in rec["messages"])
            norm_body = " ".join(joined.lower().split())
            if _norm_h(joined) in eval_hashes:
                leakage_hits.append({"source": tag, "case_id": "exact_hash"})
            for cid, needle in eval_needles:
                if len(needle) >= 24 and needle in norm_body:
                    leakage_hits.append({"source": tag, "case_id": cid})
        return cnt

    v3_docs = _scan_jsonl(repo_root / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl", ("text",), "v3_train")
    p5_docs = _scan_jsonl(repo_root / "data" / "corpus_phase5" / "phase5_new_docs.jsonl", ("text",), "phase5_main")
    sec_docs = _scan_jsonl(repo_root / "data" / "corpus_phase5_secondary" / "secondary_phase5_docs.jsonl", ("text",), "phase5_secondary")
    sft_rows = _scan_jsonl(repo_root / "data" / "instruction" / "brainstine_sft_train_v2_cc0.jsonl", ("domain",), "sft_v2")
    inst_rows = _scan_jsonl(repo_root / "data" / "intelligence" / "brainstine_instruction_cc0.jsonl", ("instruction", "context", "response"), "instruction_cc0")
    rs_train_rows = _scan_jsonl(repo_root / "data" / "reasoning_suite_phase5" / "train.jsonl", ("prompt", "final_answer"), "reasoning_phase5_train")

    rs_counts: Dict[str, int] = {}
    rs_path = repo_root / "data" / "reasoning_suite_phase5" / "train.jsonl"
    if rs_path.is_file():
        for ln in rs_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = str(json.loads(ln).get("domain") or "other")
                rs_counts[d] = rs_counts.get(d, 0) + 1

    return {
        "schema_version": "phase5_curriculum_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "capabilities_covered": list(CAPABILITY_PRIORITIES),
        "capability_count": len(CAPABILITY_PRIORITIES),
        "stages": [asdict(s) for s in PHASE5_CURRICULUM_STAGES],
        "source_counts": {
            "v3_curated_train_docs": v3_docs,
            "phase5_main_docs": p5_docs,
            "phase5_secondary_docs": sec_docs,
            "sft_v2_conversations": sft_rows,
            "instruction_cc0_items": inst_rows,
            "reasoning_suite_phase5_train_items": rs_train_rows,
        },
        "reasoning_phase5_train_domain_counts": dict(sorted(rs_counts.items())),
        "unseen_eval_cases_count": len(PHASE5_UNSEEN_EVAL_CASES),
        "eval_prompts_audited": len(eval_needles),
        "heldout_eval_leakage_hits": leakage_hits,
        "contamination_free": len(leakage_hits) == 0,
    }


@torch.no_grad()
def diagnose_mcq_scoring(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    cases: Sequence[Phase2EvalCase],
    *,
    label: str,
) -> Dict[str, Any]:
    """Controlled comparison of MCQ scoring rules + subword length/prior bias diagnostics."""
    model.eval()
    max_ctx = int(model.config.context_length)
    baseline_ctx = "Answer:"

    mean_nll_hits = 0
    sum_nll_hits = 0
    pmi_nll_hits = 0
    total = 0

    correct_tok_lens: List[int] = []
    wrong_tok_lens: List[int] = []
    mean_nll_margins: List[float] = []
    case_details: List[Dict[str, Any]] = []

    for c in cases:
        if not c.choices or c.correct_choice_index is None:
            continue
        total += 1
        mean_scores: List[float] = []
        sum_scores: List[float] = []
        pmi_scores: List[float] = []
        tok_lens: List[int] = []

        for idx, ch in enumerate(c.choices):
            cnll, cnt = _continuation_nll(model, tokenizer, c.prompt, ch, max_context=max_ctx)
            prior_nll, _ = _continuation_nll(model, tokenizer, baseline_ctx, ch, max_context=max_ctx)
            n_t = max(1, cnt)
            mean_scores.append(cnll / n_t)
            sum_scores.append(cnll)
            pmi_scores.append(cnll - prior_nll)
            tok_lens.append(cnt)
            if idx == c.correct_choice_index:
                correct_tok_lens.append(cnt)
            else:
                wrong_tok_lens.append(cnt)

        p_mean = int(min(range(len(mean_scores)), key=lambda i: mean_scores[i]))
        p_sum = int(min(range(len(sum_scores)), key=lambda i: sum_scores[i]))
        p_pmi = int(min(range(len(pmi_scores)), key=lambda i: pmi_scores[i]))

        if p_mean == c.correct_choice_index:
            mean_nll_hits += 1
        if p_sum == c.correct_choice_index:
            sum_nll_hits += 1
        if p_pmi == c.correct_choice_index:
            pmi_nll_hits += 1

        # Negative margin => wrong choice beat correct choice (lower NLL is preferred)
        best_wrong = min(mean_scores[i] for i in range(len(mean_scores)) if i != c.correct_choice_index)
        margin = best_wrong - mean_scores[c.correct_choice_index]
        mean_nll_margins.append(margin)

        case_details.append(
            {
                "case_id": c.case_id,
                "domain": c.domain,
                "choice_tokens": tok_lens,
                "mean_nll_scores": [round(s, 4) for s in mean_scores],
                "sum_nll_scores": [round(s, 4) for s in sum_scores],
                "pmi_nll_scores": [round(s, 4) for s in pmi_scores],
                "pred_mean": p_mean,
                "pred_sum": p_sum,
                "pred_pmi": p_pmi,
                "correct_idx": c.correct_choice_index,
                "mean_nll_correct": p_mean == c.correct_choice_index,
                "sum_nll_correct": p_sum == c.correct_choice_index,
                "pmi_nll_correct": p_pmi == c.correct_choice_index,
                "mean_nll_margin": round(margin, 4),
            }
        )

    return {
        "label": label,
        "cases_evaluated": total,
        "chance_baseline": 0.25,
        "mean_nll_accuracy": round(mean_nll_hits / max(1, total), 4),
        "mean_nll_hits": mean_nll_hits,
        "sum_nll_accuracy": round(sum_nll_hits / max(1, total), 4),
        "sum_nll_hits": sum_nll_hits,
        "pmi_nll_accuracy": round(pmi_nll_hits / max(1, total), 4),
        "pmi_nll_hits": pmi_nll_hits,
        "mean_correct_choice_tokens": round(sum(correct_tok_lens) / max(1, len(correct_tok_lens)), 3),
        "mean_wrong_choice_tokens": round(sum(wrong_tok_lens) / max(1, len(wrong_tok_lens)), 3),
        "mean_nll_margin_avg": round(sum(mean_nll_margins) / max(1, len(mean_nll_margins)), 4),
        "details": case_details,
    }


@torch.no_grad()
def evaluate_reasoning_ood_subset(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    test_ood_path: Union[str, Path],
    *,
    max_items: int = 39,
) -> Dict[str, Any]:
    """Evaluate answer-span teacher-forced NLL across all held-out Phase 5 OOD reasoning domains."""
    model.eval()
    max_ctx = int(model.config.context_length)
    rows: List[Dict[str, Any]] = []
    for ln in Path(test_ood_path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))

    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_dom.setdefault(str(r["domain"]), []).append(r)

    per_dom_take = max(1, max_items // max(1, len(by_dom)))
    sampled: List[Dict[str, Any]] = []
    for d in sorted(by_dom):
        sampled.extend(by_dom[d][:per_dom_take])
    sampled = sampled[:max_items]

    losses: List[float] = []
    dom_losses: Dict[str, List[float]] = {}
    exact_hits = 0
    for item in sampled:
        prompt = f"Question: {item['prompt']}\nAnswer:"
        ans = f" {item['final_answer']}"
        nll_s, n_tok = _continuation_nll(model, tokenizer, prompt, ans, max_context=max_ctx)
        mean_nll = nll_s / max(1, n_tok)
        losses.append(mean_nll)
        dom_losses.setdefault(str(item["domain"]), []).append(mean_nll)
        gen = generate_text(model, tokenizer, prompt, max_new_tokens=12, do_sample=False, repetition_penalty=1.15, no_repeat_ngram_size=3)
        cont = gen[len(prompt) :] if gen.startswith(prompt) else gen
        if str(item["final_answer"]).strip().lower() in cont.strip().lower():
            exact_hits += 1

    mean_loss = sum(losses) / max(1, len(losses))
    return {
        "items_evaluated": len(sampled),
        "domains_covered": len(dom_losses),
        "mean_answer_loss_nats": round(mean_loss, 6),
        "mean_answer_perplexity": round(math.exp(min(mean_loss, 20.0)), 4),
        "greedy_answer_match_count": exact_hits,
        "greedy_answer_match_rate": round(exact_hits / max(1, len(sampled)), 4),
        "per_domain_mean_loss_nats": {d: round(sum(v) / len(v), 4) for d, v in sorted(dom_losses.items())},
    }
