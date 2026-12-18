"""Task-balanced instruction formatting, SFT prompt masking, and multi-task evaluation.

Covers Brainstine's 9 prioritized general-intelligence and educational capabilities
(NOT exclusively coding):
1. nlu
2. general_knowledge
3. document_understanding
4. logical_reasoning
5. instruction_following
6. summarization
7. quiz_generation
8. tutoring
9. content_creation
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch

from .intelligence import (
    analyze_document,
    create_structured_content,
    evaluate_quiz,
    evaluate_summary,
    explain_concept,
    generate_quiz,
    summarize_document,
)
from .tokenizer import BrainstineTokenizer
from .training import PreparedBatch

INTELLIGENCE_PRIORITIES: Tuple[str, ...] = (
    "nlu",
    "general_knowledge",
    "document_understanding",
    "logical_reasoning",
    "instruction_following",
    "summarization",
    "quiz_generation",
    "tutoring",
    "content_creation",
)

CODING_DOMAINS: Set[str] = {
    "coding",
    "programming",
    "software_engineering",
    "software",
    "developer_tools",
}

SFT_IGNORE_INDEX = -100


@dataclass
class InstructionExample:
    """Single task-balanced instruction-tuning example with license and domain tags."""

    example_id: str
    task_category: str
    domain: str
    instruction: str
    response: str
    context: str = ""
    reasoning_steps: List[str] = field(default_factory=list)
    concepts: List[str] = field(default_factory=list)
    license: str = "CC0-1.0"

    def __post_init__(self) -> None:
        if self.task_category not in INTELLIGENCE_PRIORITIES:
            raise ValueError(
                f"Unsupported task_category {self.task_category!r}; "
                f"expected one of {INTELLIGENCE_PRIORITIES}."
            )
        if not self.instruction.strip() or not self.response.strip():
            raise ValueError("InstructionExample must have non-empty instruction and response.")
        if not self.domain.strip():
            raise ValueError("InstructionExample must specify a domain.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InstructionExample":
        return cls(
            example_id=str(data["example_id"]),
            task_category=str(data["task_category"]),
            domain=str(data["domain"]),
            instruction=str(data["instruction"]),
            response=str(data["response"]),
            context=str(data.get("context", "")),
            reasoning_steps=[str(s) for s in data.get("reasoning_steps", [])],
            concepts=[str(c) for c in data.get("concepts", [])],
            license=str(data.get("license", "CC0-1.0")),
        )


def load_instruction_dataset(path: Union[str, Path]) -> List[InstructionExample]:
    """Load and validate an instruction JSONL dataset."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Instruction dataset not found: {file_path}")
    examples: List[InstructionExample] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            examples.append(InstructionExample.from_dict(json.loads(stripped)))
    return examples


def format_instruction_prompt(example: InstructionExample) -> Tuple[str, str]:
    """Render deterministic prompt prefix and target response strings."""
    lines = [
        f"Task: {example.task_category}",
        f"Domain: {example.domain}",
        f"Instruction: {example.instruction.strip()}",
    ]
    if example.context.strip():
        lines.append(f"Context:\n{example.context.strip()}")
    lines.append("Response:")
    prompt = "\n".join(lines) + "\n"

    target_parts: List[str] = []
    if example.reasoning_steps:
        steps_text = " ".join(s.strip() for s in example.reasoning_steps if s.strip())
        if steps_text:
            target_parts.append(f"Reasoning: {steps_text}")
    target_parts.append(example.response.strip())
    target = "\n".join(target_parts)
    return prompt, target


def encode_instruction_example(
    example: InstructionExample,
    tokenizer: BrainstineTokenizer,
    max_seq_len: Optional[int] = None,
    ignore_index: int = SFT_IGNORE_INDEX,
) -> Tuple[List[int], List[int]]:
    """Encode an instruction example and mask prompt tokens with ``ignore_index=-100``.

    Returns ``(input_ids, targets)`` aligned for ``BrainstineLM.forward(..., shift_targets=False)``
    so cross-entropy loss trains **only** on the assistant response (and EOS).
    """
    prompt_str, target_str = format_instruction_prompt(example)
    prompt_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
    target_ids = tokenizer.encode(target_str, add_bos=False, add_eos=True)
    if not target_ids:
        raise ValueError(f"Example {example.example_id!r} encoded to empty target sequence.")

    full_tokens = prompt_ids + target_ids
    prompt_len = len(prompt_ids)

    if max_seq_len is not None:
        if max_seq_len < 2:
            raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}.")
        window = max_seq_len + 1
        if len(full_tokens) > window:
            # Preserve both prompt masking (-100) and the start of target reasoning/response.
            min_prompt = min(prompt_len, 2)
            max_target_budget = max(1, window - min_prompt)
            target_keep = min(
                len(target_ids),
                max(1, min(max_target_budget, max(8, window // 2))),
            )
            prompt_budget = window - target_keep
            if prompt_len <= prompt_budget:
                kept_prompt = prompt_ids
                kept_target = target_ids[: window - len(kept_prompt)]
            else:
                kept_prompt = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []
                kept_target = target_ids[:target_keep]
            full_tokens = kept_prompt + kept_target
            prompt_len = len(kept_prompt)

    if len(full_tokens) < 2:
        raise ValueError(f"Encoded sequence for {example.example_id!r} has fewer than 2 tokens.")

    input_ids = full_tokens[:-1]
    shifted_targets = full_tokens[1:]
    masked_targets: List[int] = []
    # Token at shifted position i corresponds to full_tokens[i + 1].
    for pos, tok in enumerate(shifted_targets):
        orig_idx = pos + 1
        if orig_idx < prompt_len:
            masked_targets.append(ignore_index)
        else:
            masked_targets.append(tok)

    if all(t == ignore_index for t in masked_targets):
        # Guarantee at least the final token contributes gradient if prompt filled the window.
        masked_targets[-1] = shifted_targets[-1]

    return input_ids, masked_targets


def prepare_instruction_batch(
    examples: Sequence[InstructionExample],
    tokenizer: BrainstineTokenizer,
    max_seq_len: Optional[int] = None,
    ignore_index: int = SFT_IGNORE_INDEX,
    device: Optional[Union[str, torch.device]] = None,
) -> PreparedBatch:
    """Batch and pad SFT instruction examples with prompt and pad masking set to ``ignore_index``."""
    if not examples:
        raise ValueError("examples must contain at least one InstructionExample.")

    encoded = [
        encode_instruction_example(
            ex, tokenizer=tokenizer, max_seq_len=max_seq_len, ignore_index=ignore_index
        )
        for ex in examples
    ]
    batch_len = max(len(inp) for inp, _ in encoded)
    batch_size = len(encoded)
    pad_id = tokenizer.pad_token_id

    input_ids = torch.full((batch_size, batch_len), pad_id, dtype=torch.long)
    targets = torch.full((batch_size, batch_len), ignore_index, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, batch_len), dtype=torch.long)

    for row, (inp, tgt) in enumerate(encoded):
        length = len(inp)
        input_ids[row, :length] = torch.tensor(inp, dtype=torch.long)
        targets[row, :length] = torch.tensor(tgt, dtype=torch.long)
        attention_mask[row, :length] = 1

    if device is not None:
        dev = torch.device(device)
        input_ids = input_ids.to(dev)
        targets = targets.to(dev)
        attention_mask = attention_mask.to(dev)

    return PreparedBatch(input_ids=input_ids, targets=targets, attention_mask=attention_mask)


def audit_instruction_dataset(
    examples: Sequence[InstructionExample],
    max_coding_fraction: float = 0.20,
) -> Dict[str, Any]:
    """Audit task coverage across the 9 priorities and ensure non-coding general balance."""
    if not examples:
        raise ValueError("Cannot audit an empty instruction dataset.")

    task_counts = Counter(ex.task_category for ex in examples)
    domain_counts = Counter(ex.domain.lower() for ex in examples)
    coding_count = sum(
        count for dom, count in domain_counts.items() if dom in CODING_DOMAINS
    )
    coding_fraction = coding_count / float(len(examples))
    missing_tasks = [task for task in INTELLIGENCE_PRIORITIES if task_counts[task] == 0]

    return {
        "total_examples": len(examples),
        "task_counts": {k: task_counts[k] for k in INTELLIGENCE_PRIORITIES},
        "domain_counts": dict(sorted(domain_counts.items())),
        "missing_priorities": missing_tasks,
        "all_9_priorities_covered": len(missing_tasks) == 0,
        "coding_example_count": coding_count,
        "coding_fraction": round(coding_fraction, 4),
        "non_coding_majority": coding_fraction <= max_coding_fraction,
        "valid_general_purpose_mix": len(missing_tasks) == 0 and coding_fraction <= max_coding_fraction,
    }


def evaluate_intelligence_suite(
    instruction_dataset_path: Union[str, Path],
    eval_benchmark_path: Union[str, Path],
) -> Dict[str, Any]:
    """Evaluate Brainstine's data balance and document/educational intelligence pipeline."""
    instruction_examples = load_instruction_dataset(instruction_dataset_path)
    dataset_audit = audit_instruction_dataset(instruction_examples)

    eval_records: List[Dict[str, Any]] = []
    with Path(eval_benchmark_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                eval_records.append(json.loads(s))

    if not eval_records:
        raise ValueError("Evaluation benchmark dataset is empty.")

    summary_scores: List[float] = []
    summary_grounding_scores: List[float] = []
    quiz_scores: List[float] = []
    quiz_grounding_scores: List[float] = []
    essential_recall_hits = 0
    essential_checks = 0
    hallucination_rejected = 0
    hallucination_tests = 0
    concept_recall_scores: List[float] = []
    tutoring_grounded_hits = 0
    tutoring_checks = 0
    content_grounded_hits = 0
    content_checks = 0

    per_case_results: List[Dict[str, Any]] = []

    for rec in eval_records:
        case_id = str(rec["id"])
        source = str(rec["context"])
        analysis = analyze_document(source)

        # 1. Concept extraction recall
        expected_concepts = [c.lower() for c in rec.get("expected_concepts", [])]
        extracted_text = " ".join(c.term.lower() for c in analysis.concepts)
        if expected_concepts:
            hits = sum(1 for c in expected_concepts if c in extracted_text)
            concept_recall_scores.append(hits / float(len(expected_concepts)))

        # 2. Essential vs supporting distinction
        expected_ess_kw = str(rec.get("expected_essential_keyword", "")).lower()
        if expected_ess_kw:
            essential_checks += 1
            if any(expected_ess_kw in s.lower() for s in analysis.essential_sentences):
                essential_recall_hits += 1

        # 3. Grounded summarization + adversarial ungrounded claim check
        sum_res = summarize_document(source, max_sentences=2)
        summary_scores.append(sum_res.quality.overall_score)
        summary_grounding_scores.append(sum_res.quality.grounding_score)

        ungrounded_sample = rec.get("ungrounded_summary_probe")
        if ungrounded_sample:
            hallucination_tests += 1
            adv_rep = evaluate_summary(source, str(ungrounded_sample), analysis=analysis)
            if adv_rep.grounding_score < 1.0 and adv_rep.unsupported_claims:
                hallucination_rejected += 1

        # 4. Original quiz generation + distractor plausibility + grounding
        quiz_res = generate_quiz(source, num_questions=2, num_choices=4)
        quiz_scores.append(quiz_res.quality.overall_score)
        quiz_grounding_scores.append(quiz_res.quality.grounding_score)

        # 5. Tutoring groundedness (and refusal when missing)
        tutor_q = rec.get("tutor_question")
        if tutor_q:
            tutoring_checks += 1
            tut = explain_concept(str(tutor_q), context=source)
            if tut.grounded_in_context and tut.evidence_sentences:
                tutoring_grounded_hits += 1

        # 6. Structured content creation
        content_res = create_structured_content(f"Study guide for {case_id}", context=source)
        content_checks += 1
        if content_res["grounded_in_context"] and content_res["summary_quality"]["grounding_score"] >= 0.8:
            content_grounded_hits += 1

        per_case_results.append(
            {
                "id": case_id,
                "domain": rec.get("domain"),
                "concepts_extracted": analysis.main_topics,
                "relations_extracted": len(analysis.relations),
                "summary_overall": sum_res.quality.overall_score,
                "summary_grounding": sum_res.quality.grounding_score,
                "quiz_overall": quiz_res.quality.overall_score,
                "quiz_grounding": quiz_res.quality.grounding_score,
            }
        )

    def _mean(xs: Sequence[float]) -> float:
        return round(sum(xs) / float(len(xs)), 4) if xs else 0.0

    return {
        "dataset_audit": dataset_audit,
        "benchmark_cases": len(eval_records),
        "mean_concept_recall": _mean(concept_recall_scores),
        "essential_distinction_rate": round(essential_recall_hits / float(max(1, essential_checks)), 4),
        "mean_summary_quality": _mean(summary_scores),
        "mean_summary_grounding": _mean(summary_grounding_scores),
        "hallucination_rejection_rate": round(hallucination_rejected / float(max(1, hallucination_tests)), 4),
        "mean_quiz_quality": _mean(quiz_scores),
        "mean_quiz_grounding": _mean(quiz_grounding_scores),
        "tutoring_grounded_rate": round(tutoring_grounded_hits / float(max(1, tutoring_checks)), 4),
        "content_grounded_rate": round(content_grounded_hits / float(max(1, content_checks)), 4),
        "per_case": per_case_results,
    }
