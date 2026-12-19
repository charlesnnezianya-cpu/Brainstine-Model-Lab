"""Task-balanced instruction formatting, multi-turn conversation serialization, SFT loss masking, and evaluation.

Supports both:
- Legacy Phase 3–5 single-turn ``InstructionExample`` records and intelligence suite evaluation.
- Complete Phase 6 multi-turn ``ConversationExample`` dataset pipeline:
  - System + user + optional context + multi-turn history + assistant turns
  - Strict validation (rejects malformed/empty/unlicensed/disallowed records)
  - Exact normalized deduplication and zero-leakage train/val splitting
  - Explicit conversation markers (``<BOS>``, ``[SYSTEM]``, ``[USER]``, ``[ASSISTANT]``,
    ``[END_TURN]``, ``<EOS>``)
  - Assistant-only cross-entropy loss masking (``ignore_index=-100`` on system,
    user, context, role markers, and padding)
  - Packed and padded batching with strict cross-conversation ``document_ids`` isolation
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

import torch

from .data_pipeline import LicensingError, validate_license
from .intelligence import (
    analyze_document,
    create_structured_content,
    evaluate_quiz,
    evaluate_summary,
    explain_concept,
    generate_quiz,
    summarize_document,
)
from .model import build_document_ids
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

PHASE6_EXTENDED_CATEGORIES: Tuple[str, ...] = (
    "qa",
    "explanation_teaching",
    "math",
    "science",
    "language_writing",
    "document_understanding",
    "summarization",
    "logical_reasoning",
    "multi_step_instruction",
    "structured_output",
    "multi_turn_dialogue",
    "context_dependent",
    "ambiguous_clarification",
    "refusal_safety",
)

PHASE6_TASK_CATEGORIES: Tuple[str, ...] = tuple(
    dict.fromkeys([*PHASE6_EXTENDED_CATEGORIES, *INTELLIGENCE_PRIORITIES])
)

CODING_DOMAINS: Set[str] = {
    "coding",
    "programming",
    "software_engineering",
    "software",
    "developer_tools",
}

SFT_IGNORE_INDEX = -100

VALID_ROLES: Tuple[str, ...] = ("system", "user", "assistant")
SYSTEM_MARKER = "[SYSTEM]\n"
USER_MARKER = "[USER]\n"
ASSISTANT_MARKER = "[ASSISTANT]\n"
END_TURN_MARKER = "[END_TURN]\n"
END_TURN_FINAL_TEXT = "[END_TURN]"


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


@dataclass
class ConversationTurn:
    """A single turn inside an instruction conversation."""

    role: Literal["system", "user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"Unsupported role {self.role!r}; expected one of {VALID_ROLES}.")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError(f"Turn with role {self.role!r} must have non-empty content.")
        self.content = self.content.strip()

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationTurn":
        if not isinstance(data, dict):
            raise ValueError("ConversationTurn entry must be a JSON object.")
        if "role" not in data or "content" not in data:
            raise ValueError("ConversationTurn must include 'role' and 'content'.")
        return cls(role=str(data["role"]), content=str(data["content"]))  # type: ignore[arg-type]


@dataclass
class ConversationExample:
    """Phase 6 instruction/multi-turn conversation record with provenance and validation."""

    example_id: str
    task_category: str
    domain: str
    messages: List[ConversationTurn]
    context: str = ""
    license: str = "CC0-1.0"
    source: str = "brainstine_sft_cc0"
    attribution: str = "Original CC0-1.0 instruction conversation authored for Brainstine Model Lab."
    expected_keywords: List[str] = field(default_factory=list)
    expected_format: Optional[str] = None
    expects_clarification: bool = False
    expects_refusal: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.example_id, str) or not self.example_id.strip():
            raise ValueError("ConversationExample requires a non-empty 'example_id'.")
        if self.task_category not in PHASE6_TASK_CATEGORIES:
            raise ValueError(
                f"Unsupported task_category {self.task_category!r}; "
                f"expected one of {PHASE6_TASK_CATEGORIES}."
            )
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("ConversationExample requires a non-empty 'domain'.")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("ConversationExample requires a non-empty 'source'.")
        if not isinstance(self.attribution, str) or not self.attribution.strip():
            raise ValueError("ConversationExample requires non-empty 'attribution'.")
        self.license = validate_license(self.license, source_name=self.source)

        if not isinstance(self.messages, list) or not self.messages:
            raise ValueError(f"Conversation {self.example_id!r} must have at least one turn.")

        coerced: List[ConversationTurn] = []
        for turn in self.messages:
            if isinstance(turn, ConversationTurn):
                coerced.append(turn)
            elif isinstance(turn, dict):
                coerced.append(ConversationTurn.from_dict(turn))
            else:
                raise ValueError(f"Invalid turn entry in {self.example_id!r}: {type(turn).__name__}.")
        self.messages = coerced

        start_idx = 0
        if self.messages[0].role == "system":
            start_idx = 1

        dialogue = self.messages[start_idx:]
        if not dialogue:
            raise ValueError(f"Conversation {self.example_id!r} cannot contain only a system turn.")
        if dialogue[0].role != "user":
            raise ValueError(
                f"Conversation {self.example_id!r} must begin user/assistant dialogue with a 'user' turn."
            )
        for i, turn in enumerate(dialogue):
            if turn.role == "system":
                raise ValueError(
                    f"Conversation {self.example_id!r} has a 'system' turn after index 0."
                )
            if i > 0 and dialogue[i - 1].role == turn.role:
                raise ValueError(
                    f"Conversation {self.example_id!r} cannot have consecutive {turn.role!r} turns."
                )
        if not any(t.role == "assistant" for t in dialogue):
            raise ValueError(
                f"Conversation {self.example_id!r} must include at least one 'assistant' turn."
            )
        if dialogue[-1].role != "assistant":
            raise ValueError(
                f"Conversation {self.example_id!r} must end with an 'assistant' response turn."
            )

    @property
    def assistant_turn_count(self) -> int:
        return sum(1 for t in self.messages if t.role == "assistant")

    @property
    def is_multi_turn(self) -> bool:
        return self.assistant_turn_count > 1

    @property
    def system_prompt(self) -> Optional[str]:
        if self.messages and self.messages[0].role == "system":
            return self.messages[0].content
        return None

    def primary_user_prompt(self) -> str:
        for t in self.messages:
            if t.role == "user":
                return t.content
        return ""

    def final_assistant_response(self) -> str:
        for t in reversed(self.messages):
            if t.role == "assistant":
                return t.content
        return ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["messages"] = [t.to_dict() for t in self.messages]
        return payload

    @classmethod
    def from_instruction_example(cls, ex: InstructionExample) -> "ConversationExample":
        """Upgrade a legacy single-turn ``InstructionExample`` to ``ConversationExample``."""
        _, target = format_instruction_prompt(ex)
        return cls(
            example_id=ex.example_id,
            task_category=ex.task_category,
            domain=ex.domain,
            messages=[
                ConversationTurn(
                    role="system",
                    content=(
                        "You are Brainstine, an independent educational and reasoning assistant. "
                        "Answer accurately, stay grounded in provided context, and state clearly "
                        "when information is missing."
                    ),
                ),
                ConversationTurn(role="user", content=ex.instruction),
                ConversationTurn(role="assistant", content=target),
            ],
            context=ex.context,
            license=ex.license,
            source="brainstine_instruction_legacy_cc0",
            attribution="Original CC0-1.0 Brainstine single-turn instruction example.",
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationExample":
        if not isinstance(data, dict):
            raise ValueError("Conversation record must be a JSON object.")
        if "messages" in data:
            raw_turns = data.get("messages")
            if not isinstance(raw_turns, list):
                raise ValueError("'messages' must be a list of turns.")
            turns = [ConversationTurn.from_dict(item) for item in raw_turns]
            return cls(
                example_id=str(data.get("example_id", "")),
                task_category=str(data.get("task_category", "")),
                domain=str(data.get("domain", "")),
                messages=turns,
                context=str(data.get("context", "")),
                license=str(data.get("license", "")),
                source=str(data.get("source", "")),
                attribution=str(data.get("attribution", "")),
                expected_keywords=[str(k) for k in data.get("expected_keywords", [])],
                expected_format=(
                    str(data["expected_format"]) if data.get("expected_format") is not None else None
                ),
                expects_clarification=bool(data.get("expects_clarification", False)),
                expects_refusal=bool(data.get("expects_refusal", False)),
            )
        if "instruction" in data and "response" in data:
            return cls.from_instruction_example(InstructionExample.from_dict(data))
        raise ValueError("Record must contain 'messages' or legacy 'instruction'/'response' fields.")


def load_instruction_dataset(path: Union[str, Path]) -> List[InstructionExample]:
    """Load and validate a legacy single-turn instruction JSONL dataset."""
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


def load_conversation_dataset(
    path: Union[str, Path],
    strict: bool = True,
) -> Tuple[List[ConversationExample], Dict[str, Any]]:
    """Load, validate, and license-check a Phase 6 conversation JSONL dataset.

    When ``strict=True`` (default), malformed JSON lines, missing fields, empty turns,
    or disallowed/missing licenses raise ``ValueError`` or ``LicensingError``.
    When ``strict=False``, invalid records are counted in ``rejected_count`` and skipped.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Conversation dataset not found: {file_path}")

    examples: List[ConversationExample] = []
    total_lines = 0
    empty_lines = 0
    rejected: List[Dict[str, Any]] = []

    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            total_lines += 1
            stripped = raw_line.strip()
            if not stripped:
                empty_lines += 1
                continue
            try:
                record = json.loads(stripped)
                example = ConversationExample.from_dict(record)
                examples.append(example)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, LicensingError) as exc:
                if strict:
                    if isinstance(exc, LicensingError):
                        raise
                    raise ValueError(f"Invalid conversation record at {file_path}:{line_no}: {exc}") from exc
                rejected.append({"line": line_no, "error": str(exc)})

    stats = {
        "path": str(file_path),
        "total_lines": total_lines,
        "empty_lines": empty_lines,
        "loaded_count": len(examples),
        "rejected_count": len(rejected),
        "rejected_samples": rejected[:10],
    }
    return examples, stats


def _conversation_signature(ex: ConversationExample) -> bytes:
    parts = [ex.context.strip().lower()]
    for t in ex.messages:
        parts.append(f"{t.role}:{' '.join(t.content.lower().split())}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).digest()


def _prompt_signature(ex: ConversationExample) -> bytes:
    non_assistant = [
        f"{t.role}:{' '.join(t.content.lower().split())}"
        for t in ex.messages
        if t.role != "assistant"
    ]
    ctx = " ".join(ex.context.lower().split())
    payload = "\n".join([ctx, *non_assistant])
    return hashlib.sha256(payload.encode("utf-8")).digest()


def deduplicate_conversation_examples(
    examples: Sequence[ConversationExample],
) -> Tuple[List[ConversationExample], Dict[str, Any]]:
    """Remove exact duplicate conversations deterministically while preserving order."""
    seen: Set[bytes] = set()
    kept: List[ConversationExample] = []
    removed = 0
    for ex in examples:
        sig = _conversation_signature(ex)
        if sig in seen:
            removed += 1
            continue
        seen.add(sig)
        kept.append(ex)
    return kept, {
        "input_count": len(examples),
        "kept_count": len(kept),
        "duplicates_removed": removed,
        "duplicate_rate": round(removed / float(max(1, len(examples))), 6),
    }


def check_conversation_split_leakage(
    train_examples: Sequence[ConversationExample],
    val_examples: Sequence[ConversationExample],
    fail_on_leakage: bool = True,
) -> Dict[str, Any]:
    """Verify zero full-conversation or user-prompt overlap between train and validation."""
    train_conv = {_conversation_signature(ex) for ex in train_examples}
    val_conv = {_conversation_signature(ex) for ex in val_examples}
    train_prompts = {_prompt_signature(ex) for ex in train_examples}
    val_prompts = {_prompt_signature(ex) for ex in val_examples}

    conv_overlap = len(train_conv & val_conv)
    prompt_overlap = len(train_prompts & val_prompts)
    leaked = conv_overlap > 0 or prompt_overlap > 0
    report = {
        "train_count": len(train_examples),
        "val_count": len(val_examples),
        "conversation_overlap_count": conv_overlap,
        "prompt_overlap_count": prompt_overlap,
        "leakage_detected": leaked,
    }
    if leaked and fail_on_leakage:
        raise ValueError(
            f"Instruction split leakage detected: conversation_overlap={conv_overlap}, "
            f"prompt_overlap={prompt_overlap}."
        )
    return report


def split_conversation_dataset(
    examples: Sequence[ConversationExample],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[ConversationExample], List[ConversationExample]]:
    """Split deduplicated conversations into zero-leakage train and val sets by prompt group."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be strictly between 0 and 1, got {val_fraction}.")
    deduped, _ = deduplicate_conversation_examples(examples)
    groups: Dict[bytes, List[ConversationExample]] = {}
    for ex in deduped:
        groups.setdefault(_prompt_signature(ex), []).append(ex)

    ordered_groups = list(groups.values())
    if len(ordered_groups) < 2:
        raise ValueError("Need at least 2 distinct prompt groups to build train and val splits.")
    rng = random.Random(seed)
    rng.shuffle(ordered_groups)

    val_group_count = max(1, int(round(len(ordered_groups) * val_fraction)))
    if val_group_count >= len(ordered_groups):
        val_group_count = len(ordered_groups) - 1

    val_groups = ordered_groups[:val_group_count]
    train_groups = ordered_groups[val_group_count:]

    train_out = [ex for grp in train_groups for ex in grp]
    val_out = [ex for grp in val_groups for ex in grp]
    check_conversation_split_leakage(train_out, val_out, fail_on_leakage=True)
    return train_out, val_out


def format_instruction_prompt(example: InstructionExample) -> Tuple[str, str]:
    """Render deterministic prompt prefix and target response strings (legacy single-turn)."""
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


def serialize_conversation_segments(
    example: ConversationExample,
) -> List[Tuple[str, bool, bool]]:
    """Serialize a multi-turn conversation into ``(text_segment, train_on_tokens, append_eos)``.

    Explicitly separates system instructions, optional context, user messages,
    assistant response turns, turn-end markers, and conversation boundary ``<EOS>``.
    Only assistant response content + turn-end/EOS tokens have ``train_on_tokens=True``.
    """
    segments: List[Tuple[str, bool, bool]] = []
    seen_first_user = False
    assistant_indices = [i for i, t in enumerate(example.messages) if t.role == "assistant"]
    last_assistant_idx = assistant_indices[-1]

    for idx, turn in enumerate(example.messages):
        if turn.role == "system":
            segments.append((f"{SYSTEM_MARKER}{turn.content}\n{END_TURN_MARKER}", False, False))
        elif turn.role == "user":
            if not seen_first_user and example.context.strip():
                body = f"Context:\n{example.context.strip()}\n\n{turn.content}"
            else:
                body = turn.content
            seen_first_user = True
            segments.append((f"{USER_MARKER}{body}\n{END_TURN_MARKER}", False, False))
        else:
            is_final = idx == last_assistant_idx
            segments.append((ASSISTANT_MARKER, False, False))
            if is_final:
                segments.append((f"{turn.content}\n{END_TURN_FINAL_TEXT}", True, True))
            else:
                segments.append((f"{turn.content}\n{END_TURN_MARKER}", True, False))
    return segments


def format_conversation_text(example: ConversationExample) -> str:
    """Render full human-readable serialized conversation with explicit markers."""
    return "<BOS>" + "".join(
        f"{seg}<EOS>" if add_eos else seg
        for seg, _, add_eos in serialize_conversation_segments(example)
    )


def format_conversation_inference_prompt(
    messages: Sequence[Union[ConversationTurn, Dict[str, Any]]],
    context: str = "",
) -> str:
    """Render an inference prompt ending with ``[ASSISTANT]\\n`` for Brainstine generation."""
    if not messages:
        raise ValueError("Inference prompt requires at least one user message.")
    turns = [
        m if isinstance(m, ConversationTurn) else ConversationTurn.from_dict(m) for m in messages
    ]
    parts: List[str] = []
    seen_first_user = False
    for turn in turns:
        if turn.role == "system":
            parts.append(f"{SYSTEM_MARKER}{turn.content}\n{END_TURN_MARKER}")
        elif turn.role == "user":
            if not seen_first_user and context.strip():
                body = f"Context:\n{context.strip()}\n\n{turn.content}"
            else:
                body = turn.content
            seen_first_user = True
            parts.append(f"{USER_MARKER}{body}\n{END_TURN_MARKER}")
        else:
            parts.append(f"{ASSISTANT_MARKER}{turn.content}\n{END_TURN_MARKER}")
    if turns[-1].role == "assistant":
        raise ValueError("Inference prompt must end with a user (or system) turn, not assistant.")
    parts.append(ASSISTANT_MARKER)
    return "".join(parts)


def encode_conversation_example(
    example: ConversationExample,
    tokenizer: BrainstineTokenizer,
    max_seq_len: Optional[int] = None,
    ignore_index: int = SFT_IGNORE_INDEX,
) -> Tuple[List[int], List[int]]:
    """Encode a full (single- or multi-turn) conversation and mask non-assistant tokens with ``-100``.

    Returns ``(input_ids, targets)`` aligned for ``BrainstineLM(..., shift_targets=False)``:
    - ``<BOS>``, system, user, context, role markers, and ``[END_TURN]`` are preserved in context.
    - Cross-entropy loss targets train **only** on assistant response tokens, their turn-end
      markers, and final ``<EOS>``.
    """
    tokens: List[int] = [tokenizer.bos_token_id]
    train_flags: List[bool] = [False]

    for seg_text, is_trained, add_eos in serialize_conversation_segments(example):
        seg_ids = tokenizer.encode(seg_text, add_bos=False, add_eos=add_eos)
        tokens.extend(seg_ids)
        train_flags.extend([is_trained] * len(seg_ids))

    if len(tokens) < 2:
        raise ValueError(f"Conversation {example.example_id!r} encoded to fewer than 2 tokens.")

    if max_seq_len is not None:
        if max_seq_len < 2:
            raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}.")
        window = max_seq_len + 1
        if len(tokens) > window:
            # Find earliest trained assistant token and keep context up to `window` while retaining supervision.
            first_trained = next((i for i, f in enumerate(train_flags) if f), len(tokens) - 1)
            min_assistant_keep = min(len(tokens) - first_trained, max(8, window // 3))
            prompt_budget = window - min_assistant_keep
            if first_trained <= prompt_budget:
                tokens = tokens[:window]
                train_flags = train_flags[:window]
            else:
                # Keep leading BOS + sliced prompt tail + assistant continuation within window.
                tail_prompt_count = max(0, prompt_budget - 1)
                prompt_slice = tokens[first_trained - tail_prompt_count : first_trained]
                prompt_flags = train_flags[first_trained - tail_prompt_count : first_trained]
                asst_slice = tokens[first_trained : first_trained + min_assistant_keep]
                asst_flags = train_flags[first_trained : first_trained + min_assistant_keep]
                tokens = [tokenizer.bos_token_id] + prompt_slice + asst_slice
                train_flags = [False] + prompt_flags + asst_flags
                tokens = tokens[:window]
                train_flags = train_flags[:window]

    input_ids = tokens[:-1]
    shifted_targets = tokens[1:]
    shifted_flags = train_flags[1:]

    masked_targets = [
        tok if is_trained else ignore_index
        for tok, is_trained in zip(shifted_targets, shifted_flags)
    ]
    if all(t == ignore_index for t in masked_targets):
        raise ValueError(
            f"Conversation {example.example_id!r} has zero unmasked assistant target tokens within max_seq_len={max_seq_len}."
        )
    return input_ids, masked_targets


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_text_units(text: str) -> List[str]:
    """Split text cleanly along sentence/newline boundaries while keeping original separators."""
    units: List[str] = []
    last = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.end()
        piece = text[last:end]
        if piece:
            units.append(piece)
        last = end
    tail = text[last:]
    if tail:
        units.append(tail)
    return units or [text]


def _compact_prompt_segments(
    system_prompt: Optional[str],
    context: str,
    prior_turns: Sequence[ConversationTurn],
    user_content: str,
    tokenizer: BrainstineTokenizer,
    prompt_budget: int,
) -> List[int]:
    """Build a prompt prefix up to ``prompt_budget`` preserving <BOS>, final [USER], and [ASSISTANT]."""
    core_user_text = f"{USER_MARKER}{user_content}\n{END_TURN_MARKER}{ASSISTANT_MARKER}"
    core_ids = tokenizer.encode(core_user_text, add_bos=False, add_eos=False)

    # Minimum possible prompt is <BOS> + trimmed user + [ASSISTANT]\n
    if 1 + len(core_ids) > prompt_budget:
        asst_ids = tokenizer.encode(ASSISTANT_MARKER, add_bos=False, add_eos=False)
        user_marker_ids = tokenizer.encode(USER_MARKER, add_bos=False, add_eos=False)
        end_turn_ids = tokenizer.encode(f"\n{END_TURN_MARKER}", add_bos=False, add_eos=False)
        body_ids = tokenizer.encode(user_content, add_bos=False, add_eos=False)
        avail = max(1, prompt_budget - 1 - len(user_marker_ids) - len(end_turn_ids) - len(asst_ids))
        return [tokenizer.bos_token_id] + user_marker_ids + body_ids[-avail:] + end_turn_ids + asst_ids

    sys_str = f"{SYSTEM_MARKER}{system_prompt}\n{END_TURN_MARKER}" if system_prompt else ""
    prefix_str = ""
    if sys_str and 1 + len(tokenizer.encode(sys_str + core_user_text, add_bos=False, add_eos=False)) <= prompt_budget:
        prefix_str = sys_str

    # Include context (full if possible, else tail sentences) attached cleanly to first user turn or prefix.
    ctx_clean = context.strip()
    if prior_turns:
        # Context sits on Turn 0 if prior turns exist; otherwise directly before current user_content.
        kept_prior: List[str] = []
        for idx in range(len(prior_turns) - 1, -1, -1):
            turn = prior_turns[idx]
            marker = USER_MARKER if turn.role == "user" else ASSISTANT_MARKER
            body = f"Context:\n{ctx_clean}\n\n{turn.content}" if (idx == 0 and ctx_clean) else turn.content
            t_str = f"{marker}{body}\n{END_TURN_MARKER}"
            test_text = prefix_str + t_str + "".join(kept_prior) + core_user_text
            if 1 + len(tokenizer.encode(test_text, add_bos=False, add_eos=False)) <= prompt_budget:
                kept_prior.insert(0, t_str)
            else:
                break
        if kept_prior:
            cand_ids = [tokenizer.bos_token_id] + tokenizer.encode(
                prefix_str + "".join(kept_prior) + core_user_text, add_bos=False, add_eos=False
            )
            if len(cand_ids) <= prompt_budget:
                return cand_ids

    if ctx_clean:
        full_user_body = f"Context:\n{ctx_clean}\n\n{user_content}"
        cand_text = f"{prefix_str}{USER_MARKER}{full_user_body}\n{END_TURN_MARKER}{ASSISTANT_MARKER}"
        cand_ids = [tokenizer.bos_token_id] + tokenizer.encode(cand_text, add_bos=False, add_eos=False)
        if len(cand_ids) <= prompt_budget:
            return cand_ids
        ctx_units = _split_text_units(ctx_clean)
        kept_ctx = list(ctx_units)
        while kept_ctx:
            trimmed_body = f"Context:\n{''.join(kept_ctx).strip()}\n\n{user_content}"
            cand_text = f"{prefix_str}{USER_MARKER}{trimmed_body}\n{END_TURN_MARKER}{ASSISTANT_MARKER}"
            cand_ids = [tokenizer.bos_token_id] + tokenizer.encode(cand_text, add_bos=False, add_eos=False)
            if len(cand_ids) <= prompt_budget:
                return cand_ids
            kept_ctx.pop(0)

    final_ids = [tokenizer.bos_token_id] + tokenizer.encode(prefix_str + core_user_text, add_bos=False, add_eos=False)
    if len(final_ids) <= prompt_budget:
        return final_ids
    return [tokenizer.bos_token_id] + core_ids


def segment_conversation_example(
    example: ConversationExample,
    tokenizer: BrainstineTokenizer,
    max_seq_len: Optional[int] = None,
    ignore_index: int = SFT_IGNORE_INDEX,
) -> Tuple[List[Tuple[List[int], List[int]]], Dict[str, Any]]:
    """Convert a conversation into >=1 non-truncated ``(input_ids, targets)`` segments.

    Short conversations (``len(tokens) <= max_seq_len + 1``) are retained verbatim as a single
    segment. Longer multi-turn or long-context conversations are split along turn and sentence
    boundaries so assistant responses and final ``[END_TURN]<EOS>`` supervision are preserved
    rather than silently truncated.
    """
    full_tokens: List[int] = [tokenizer.bos_token_id]
    full_flags: List[bool] = [False]
    for seg_text, is_trained, add_eos in serialize_conversation_segments(example):
        seg_ids = tokenizer.encode(seg_text, add_bos=False, add_eos=add_eos)
        full_tokens.extend(seg_ids)
        full_flags.extend([is_trained] * len(seg_ids))

    orig_len = len(full_tokens)
    if max_seq_len is None or orig_len <= max_seq_len + 1:
        inp = full_tokens[:-1]
        tgt = [tok if f else ignore_index for tok, f in zip(full_tokens[1:], full_flags[1:])]
        trained_toks = sum(1 for t in tgt if t != ignore_index)
        return [(inp, tgt)], {
            "example_id": example.example_id,
            "status": "retained",
            "original_tokens": orig_len,
            "segment_count": 1,
            "preserves_eos": tokenizer.eos_token_id in tgt,
            "trained_assistant_tokens": trained_toks,
            "rejected_reason": None,
        }

    if max_seq_len < 16:
        return [], {
            "example_id": example.example_id,
            "status": "rejected",
            "original_tokens": orig_len,
            "segment_count": 0,
            "preserves_eos": False,
            "trained_assistant_tokens": 0,
            "rejected_reason": f"max_seq_len={max_seq_len} is too small (< 16) for segmentation.",
        }

    window = max_seq_len + 1
    end_turn_eos_ids = tokenizer.encode(f"\n{END_TURN_FINAL_TEXT}", add_bos=False, add_eos=True)
    min_asst_room = max(16, len(end_turn_eos_ids) + 8)
    max_prompt_budget = window - min_asst_room

    system_prompt = example.system_prompt
    dialogue = [t for t in example.messages if t.role != "system"]
    pairs: List[Tuple[int, ConversationTurn, ConversationTurn]] = []
    idx = 0
    while idx < len(dialogue) - 1:
        if dialogue[idx].role == "user" and dialogue[idx + 1].role == "assistant":
            pairs.append((idx, dialogue[idx], dialogue[idx + 1]))
            idx += 2
        else:
            idx += 1

    segments_out: List[Tuple[List[int], List[int]]] = []
    all_eos_preserved = True

    for pair_pos, (d_idx, user_turn, asst_turn) in enumerate(pairs):
        include_ctx = example.context if pair_pos == 0 or len(pairs) > 1 else ""
        prior_turns = dialogue[:d_idx]
        prompt_ids = _compact_prompt_segments(
            system_prompt=system_prompt,
            context=include_ctx,
            prior_turns=prior_turns,
            user_content=user_turn.content,
            tokenizer=tokenizer,
            prompt_budget=max_prompt_budget,
        )
        asst_full_ids = tokenizer.encode(asst_turn.content, add_bos=False, add_eos=False) + end_turn_eos_ids
        if len(prompt_ids) + len(asst_full_ids) <= window:
            seq = prompt_ids + asst_full_ids
            flags = ([False] * len(prompt_ids)) + ([True] * len(asst_full_ids))
            inp = seq[:-1]
            tgt = [tok if f else ignore_index for tok, f in zip(seq[1:], flags[1:])]
            if tokenizer.eos_token_id not in tgt:
                all_eos_preserved = False
            segments_out.append((inp, tgt))
            continue

        # Assistant response exceeds window; split by sentence/token units preserving EOS on terminal chunk.
        asst_room = window - len(prompt_ids) - len(end_turn_eos_ids)
        if asst_room < 4:
            compact_prompt = _compact_prompt_segments(
                system_prompt=None,
                context="",
                prior_turns=(),
                user_content=user_turn.content,
                tokenizer=tokenizer,
                prompt_budget=max(8, window - len(end_turn_eos_ids) - 16),
            )
            prompt_ids = compact_prompt
            asst_room = window - len(prompt_ids) - len(end_turn_eos_ids)
        if asst_room < 1:
            all_eos_preserved = False
            continue

        units = _split_text_units(asst_turn.content)
        unit_token_lists: List[List[int]] = []
        for unit in units:
            u_ids = tokenizer.encode(unit, add_bos=False, add_eos=False)
            if len(u_ids) <= asst_room:
                if u_ids:
                    unit_token_lists.append(u_ids)
            else:
                for start in range(0, len(u_ids), asst_room):
                    unit_token_lists.append(u_ids[start : start + asst_room])

        chunks: List[List[int]] = []
        cur_chunk: List[int] = []
        for u_ids in unit_token_lists:
            if cur_chunk and len(cur_chunk) + len(u_ids) > asst_room:
                chunks.append(cur_chunk)
                cur_chunk = list(u_ids)
            else:
                cur_chunk.extend(u_ids)
        if cur_chunk:
            chunks.append(cur_chunk)

        for chunk_ids in chunks:
            full_chunk_asst = chunk_ids + end_turn_eos_ids
            seq = prompt_ids + full_chunk_asst
            flags = ([False] * len(prompt_ids)) + ([True] * len(full_chunk_asst))
            inp = seq[:-1]
            tgt = [tok if f else ignore_index for tok, f in zip(seq[1:], flags[1:])]
            if tokenizer.eos_token_id not in tgt:
                all_eos_preserved = False
            segments_out.append((inp, tgt))

    if not segments_out:
        return [], {
            "example_id": example.example_id,
            "status": "rejected",
            "original_tokens": orig_len,
            "segment_count": 0,
            "preserves_eos": False,
            "trained_assistant_tokens": 0,
            "rejected_reason": f"No valid segments fit within max_seq_len={max_seq_len}.",
        }

    total_trained = sum(sum(1 for t in tgt if t != ignore_index) for _, tgt in segments_out)
    return segments_out, {
        "example_id": example.example_id,
        "status": "segmented",
        "original_tokens": orig_len,
        "segment_count": len(segments_out),
        "preserves_eos": all_eos_preserved,
        "trained_assistant_tokens": total_trained,
        "rejected_reason": None,
    }


def encode_instruction_example(
    example: InstructionExample,
    tokenizer: BrainstineTokenizer,
    max_seq_len: Optional[int] = None,
    ignore_index: int = SFT_IGNORE_INDEX,
) -> Tuple[List[int], List[int]]:
    """Encode a legacy instruction example and mask prompt tokens with ``ignore_index=-100``."""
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
    for pos, tok in enumerate(shifted_targets):
        orig_idx = pos + 1
        if orig_idx < prompt_len:
            masked_targets.append(ignore_index)
        else:
            masked_targets.append(tok)

    if all(t == ignore_index for t in masked_targets):
        masked_targets[-1] = shifted_targets[-1]

    return input_ids, masked_targets


def prepare_instruction_batch(
    examples: Sequence[InstructionExample],
    tokenizer: BrainstineTokenizer,
    max_seq_len: Optional[int] = None,
    ignore_index: int = SFT_IGNORE_INDEX,
    device: Optional[Union[str, torch.device]] = None,
) -> PreparedBatch:
    """Batch and pad legacy SFT instruction examples with prompt and pad masking set to ``ignore_index``."""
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


def prepare_conversation_batch(
    examples: Sequence[ConversationExample],
    tokenizer: BrainstineTokenizer,
    max_seq_len: int,
    ignore_index: int = SFT_IGNORE_INDEX,
    pack_conversations: bool = False,
    device: Optional[Union[str, torch.device]] = None,
) -> PreparedBatch:
    """Batch (or pack) multi-turn conversations with ``-100`` prompt masking and ``document_ids`` isolation.

    When ``pack_conversations=True``, multiple short conversations are packed end-to-end
    inside a row up to ``max_seq_len``, inserting an ``<EOS> -> <BOS>`` boundary with
    ``target=-100`` across conversation transitions and setting ``document_ids`` via
    ``build_document_ids(..., eos_token_id=tokenizer.eos_token_id)`` so attention never
    leaks between unrelated conversations.
    """
    if not examples:
        raise ValueError("examples must contain at least one ConversationExample.")
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}.")

    encoded_rows: List[Tuple[List[int], List[int]]] = []
    for ex in examples:
        segs, _ = segment_conversation_example(
            ex, tokenizer=tokenizer, max_seq_len=max_seq_len, ignore_index=ignore_index
        )
        encoded_rows.extend(segs)
    if not encoded_rows:
        raise ValueError(
            f"All {len(examples)} conversation examples were rejected within max_seq_len={max_seq_len}."
        )

    packed_rows: List[Tuple[List[int], List[int], List[int]]] = []
    if not pack_conversations:
        for inp, tgt in encoded_rows:
            doc_ids = [0] * len(inp)
            packed_rows.append((inp, tgt, doc_ids))
    else:
        cur_inp: List[int] = []
        cur_tgt: List[int] = []
        cur_doc: List[int] = []
        cur_doc_idx = 0

        for inp, tgt in encoded_rows:
            # Transition between packed conversations: append previous final EOS into input_ids
            # paired with target=ignore_index so conversation_1 never predicts conversation_2's <BOS>.
            needed = len(inp) if not cur_inp else len(inp) + 1
            if cur_inp and (len(cur_inp) + needed > max_seq_len):
                packed_rows.append((cur_inp, cur_tgt, cur_doc))
                cur_inp = []
                cur_tgt = []
                cur_doc = []
                cur_doc_idx = 0

            if cur_inp:
                # Terminate prior conversation cleanly with <EOS> token in input_ids and masked target
                cur_inp.append(tokenizer.eos_token_id)
                cur_tgt.append(ignore_index)
                cur_doc.append(cur_doc_idx)
                cur_doc_idx += 1

            cur_inp.extend(inp)
            cur_tgt.extend(tgt)
            cur_doc.extend([cur_doc_idx] * len(inp))

        if cur_inp:
            packed_rows.append((cur_inp, cur_tgt, cur_doc))

    batch_len = max(len(r[0]) for r in packed_rows)
    batch_size = len(packed_rows)
    pad_id = tokenizer.pad_token_id

    input_ids = torch.full((batch_size, batch_len), pad_id, dtype=torch.long)
    targets = torch.full((batch_size, batch_len), ignore_index, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, batch_len), dtype=torch.long)
    document_ids = torch.zeros((batch_size, batch_len), dtype=torch.long)

    for row, (inp, tgt, doc) in enumerate(packed_rows):
        length = len(inp)
        input_ids[row, :length] = torch.tensor(inp, dtype=torch.long)
        targets[row, :length] = torch.tensor(tgt, dtype=torch.long)
        attention_mask[row, :length] = 1
        document_ids[row, :length] = torch.tensor(doc, dtype=torch.long)
        if length < batch_len and doc:
            document_ids[row, length:] = doc[-1] + 1

    if device is not None:
        dev = torch.device(device)
        input_ids = input_ids.to(dev)
        targets = targets.to(dev)
        attention_mask = attention_mask.to(dev)
        document_ids = document_ids.to(dev)

    return PreparedBatch(
        input_ids=input_ids,
        targets=targets,
        attention_mask=attention_mask,
        document_ids=document_ids,
    )


def build_conversation_batches(
    examples: Sequence[ConversationExample],
    tokenizer: BrainstineTokenizer,
    batch_size: int,
    max_seq_len: int,
    pack_conversations: bool = False,
    ignore_index: int = SFT_IGNORE_INDEX,
    shuffle: bool = False,
    seed: int = 42,
) -> List[PreparedBatch]:
    """Convert conversation examples into deterministic micro-batches."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    items = list(examples)
    if shuffle and len(items) > 1:
        rng = random.Random(seed)
        rng.shuffle(items)

    if not pack_conversations:
        return [
            prepare_conversation_batch(
                items[i : i + batch_size],
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                ignore_index=ignore_index,
                pack_conversations=False,
            )
            for i in range(0, len(items), batch_size)
        ]

    # When packing, prepare packed sequences first, then group by batch_size.
    packed_single = prepare_conversation_batch(
        items,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        ignore_index=ignore_index,
        pack_conversations=True,
    )
    num_rows = packed_single.input_ids.shape[0]
    batches: List[PreparedBatch] = []
    for start in range(0, num_rows, batch_size):
        end = min(num_rows, start + batch_size)
        row_inputs = packed_single.input_ids[start:end]
        row_targets = packed_single.targets[start:end]
        row_mask = packed_single.attention_mask[start:end]
        row_docs = (
            packed_single.document_ids[start:end]
            if packed_single.document_ids is not None
            else build_document_ids(row_inputs, eos_token_id=tokenizer.eos_token_id)
        )
        batches.append(
            PreparedBatch(
                input_ids=row_inputs,
                targets=row_targets,
                attention_mask=row_mask,
                document_ids=row_docs,
            )
        )
    return batches


def verify_instruction_dataset(
    train_examples: Sequence[ConversationExample],
    val_examples: Optional[Sequence[ConversationExample]] = None,
    tokenizer: Optional[BrainstineTokenizer] = None,
    model_vocab_size: Optional[int] = None,
    max_seq_len: int = 256,
    max_coding_fraction: float = 0.20,
    require_zero_leakage: bool = True,
) -> Dict[str, Any]:
    """Audit Phase 6 conversation datasets for licenses, duplicates, leakage, balance, and masking."""
    if not train_examples:
        raise ValueError("train_examples cannot be empty.")

    if tokenizer is not None and model_vocab_size is not None and tokenizer.vocab_size != model_vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match model_vocab_size ({model_vocab_size})."
        )

    _, train_dedup_stats = deduplicate_conversation_examples(train_examples)
    if train_dedup_stats["duplicates_removed"] > 0:
        raise ValueError(
            f"train_examples contains {train_dedup_stats['duplicates_removed']} duplicate conversation(s); deduplicate before training."
        )

    leakage_report: Dict[str, Any]
    if val_examples is not None:
        if not val_examples:
            raise ValueError("val_examples cannot be empty when supplied.")
        _, val_dedup_stats = deduplicate_conversation_examples(val_examples)
        if val_dedup_stats["duplicates_removed"] > 0:
            raise ValueError(
                f"val_examples contains {val_dedup_stats['duplicates_removed']} duplicate conversation(s)."
            )
        leakage_report = check_conversation_split_leakage(
            train_examples, val_examples, fail_on_leakage=require_zero_leakage
        )
    else:
        leakage_report = {"skipped": True, "leakage_detected": False}

    all_examples = list(train_examples) + list(val_examples or [])
    licenses = sorted({ex.license for ex in all_examples})
    sources = sorted({ex.source for ex in all_examples})
    category_counts = Counter(ex.task_category for ex in all_examples)
    domain_counts = Counter(ex.domain.lower() for ex in all_examples)
    multi_turn_count = sum(1 for ex in all_examples if ex.is_multi_turn)
    context_count = sum(1 for ex in all_examples if ex.context.strip())
    clarification_count = sum(1 for ex in all_examples if ex.expects_clarification)
    refusal_count = sum(1 for ex in all_examples if ex.expects_refusal)
    coding_count = sum(c for dom, c in domain_counts.items() if dom in CODING_DOMAINS)
    coding_fraction = coding_count / float(len(all_examples))

    token_summary: Optional[Dict[str, Any]] = None
    if tokenizer is not None:
        total_input_tokens = 0
        trained_assistant_tokens = 0
        masked_prompt_tokens = 0
        retained_examples = 0
        segmented_examples = 0
        rejected_examples = 0
        total_segments = 0
        eos_preserved_examples = 0
        eos_preserved_segments = 0
        for ex in all_examples:
            segs, seg_info = segment_conversation_example(
                ex, tokenizer=tokenizer, max_seq_len=max_seq_len
            )
            st = seg_info["status"]
            if st == "retained":
                retained_examples += 1
            elif st == "segmented":
                segmented_examples += 1
            else:
                rejected_examples += 1
            if seg_info.get("preserves_eos"):
                eos_preserved_examples += 1
            for inp, tgt in segs:
                total_segments += 1
                total_input_tokens += len(inp)
                trained = sum(1 for t in tgt if t != SFT_IGNORE_INDEX)
                trained_assistant_tokens += trained
                masked_prompt_tokens += len(tgt) - trained
                if tokenizer.eos_token_id in tgt:
                    eos_preserved_segments += 1
        token_summary = {
            "segmentation_policy": "turn_and_sentence_segmented",
            "max_seq_len": max_seq_len,
            "retained_examples": retained_examples,
            "segmented_examples": segmented_examples,
            "rejected_examples": rejected_examples,
            "total_segments": total_segments,
            "eos_preserved_examples": eos_preserved_examples,
            "eos_preserved_segments": eos_preserved_segments,
            "total_sequence_positions": total_input_tokens,
            "trained_assistant_tokens": trained_assistant_tokens,
            "masked_prompt_tokens": masked_prompt_tokens,
            "assistant_token_fraction": round(
                trained_assistant_tokens / float(max(1, total_input_tokens)), 4
            ),
        }

    return {
        "verified": True,
        "train_count": len(train_examples),
        "val_count": len(val_examples or []),
        "total_examples": len(all_examples),
        "licenses": licenses,
        "sources": sources,
        "multi_turn_count": multi_turn_count,
        "context_dependent_count": context_count,
        "clarification_count": clarification_count,
        "refusal_safety_count": refusal_count,
        "coding_fraction": round(coding_fraction, 4),
        "non_coding_majority": coding_fraction <= max_coding_fraction,
        "task_category_counts": dict(sorted(category_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "leakage_report": leakage_report,
        "token_masking_summary": token_summary,
    }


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

        expected_concepts = [c.lower() for c in rec.get("expected_concepts", [])]
        extracted_text = " ".join(c.term.lower() for c in analysis.concepts)
        if expected_concepts:
            hits = sum(1 for c in expected_concepts if c in extracted_text)
            concept_recall_scores.append(hits / float(len(expected_concepts)))

        expected_ess_kw = str(rec.get("expected_essential_keyword", "")).lower()
        if expected_ess_kw:
            essential_checks += 1
            if any(expected_ess_kw in s.lower() for s in analysis.essential_sentences):
                essential_recall_hits += 1

        sum_res = summarize_document(source, max_sentences=2)
        summary_scores.append(sum_res.quality.overall_score)
        summary_grounding_scores.append(sum_res.quality.grounding_score)

        ungrounded_sample = rec.get("ungrounded_summary_probe")
        if ungrounded_sample:
            hallucination_tests += 1
            adv_rep = evaluate_summary(source, str(ungrounded_sample), analysis=analysis)
            if adv_rep.grounding_score < 1.0 and adv_rep.unsupported_claims:
                hallucination_rejected += 1

        quiz_res = generate_quiz(source, num_questions=2, num_choices=4)
        quiz_scores.append(quiz_res.quality.overall_score)
        quiz_grounding_scores.append(quiz_res.quality.grounding_score)

        tutor_q = rec.get("tutor_question")
        if tutor_q:
            tutoring_checks += 1
            tut = explain_concept(str(tutor_q), context=source)
            if tut.grounded_in_context and tut.evidence_sentences:
                tutoring_grounded_hits += 1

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
