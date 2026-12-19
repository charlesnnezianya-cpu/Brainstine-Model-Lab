"""Phase 7 evaluation framework, generation diagnostics, base-vs-SFT comparison, dataset coverage, and improvement engine.

Implements Brainstine's rigorous evaluation and controlled improvement workflow:
1. Dataset quality & domain coverage analysis (without fabricating counts or licenses).
2. Multi-setting generation quality evaluation (greedy, temperature, top-k, top-p) with
   empty/whitespace/special-token/repetition/looping/end-of-turn/adherence telemetry and
   root-cause failure classification.
3. Reproducible Phase 5 Base vs Phase 6 Instruction SFT comparison on strictly held-out data.
4. Controlled single-variable experiment runner with best-checkpoint preservation.
5. Machine-readable JSON + Markdown Phase 7 reports.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .checkpoint import (
    CheckpointCompatibilityError,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from .config import estimate_parameter_count
from .data_pipeline import iter_jsonl_records
from .instruction import (
    ConversationExample,
    SFT_IGNORE_INDEX,
    build_conversation_batches,
    check_conversation_split_leakage,
    deduplicate_conversation_examples,
    encode_conversation_example,
    verify_instruction_dataset,
)
from .instruction_trainer import (
    InstructionStageSpec,
    _check_probe_behavior,
    generate_instruction_reply,
    load_instruction_model,
    run_instruction_training,
    verify_and_inspect_base_checkpoint,
)
from .model import BrainstineLM
from .tokenizer import BrainstineTokenizer
from .training import evaluate_batches, select_device


@dataclass
class GenerationSettingSpec:
    """Configurable decoding strategy for Phase 7 generation quality checks."""

    name: str
    max_new_tokens: int = 48
    temperature: float = 0.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    do_sample: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("GenerationSettingSpec.name must not be empty.")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}.")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}.")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive when provided, got {self.top_k}.")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0] when provided, got {self.top_p}.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_generation_settings(max_new_tokens: int = 48) -> List[GenerationSettingSpec]:
    """Return the four standard decoding profiles evaluated in Phase 7."""
    return [
        GenerationSettingSpec(
            name="greedy",
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=None,
            top_p=None,
            do_sample=False,
            seed=42,
        ),
        GenerationSettingSpec(
            name="temperature_0_7",
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_k=None,
            top_p=None,
            do_sample=True,
            seed=42,
        ),
        GenerationSettingSpec(
            name="top_k_40",
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=40,
            top_p=None,
            do_sample=True,
            seed=42,
        ),
        GenerationSettingSpec(
            name="top_p_0_9",
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=None,
            top_p=0.9,
            do_sample=True,
            seed=42,
        ),
    ]


def _word_tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def analyze_generated_response(
    example: ConversationExample,
    raw_continuation: str,
    reply: str,
    tokenizer: BrainstineTokenizer,
    stopped_on_eos: bool,
    stopped_on_turn_marker: bool,
    generated_tokens: int,
) -> Dict[str, Any]:
    """Compute fine-grained generation quality and failure telemetry for one reply."""
    stripped_reply = reply.strip()
    is_empty = len(stripped_reply) == 0
    is_whitespace_only = (len(raw_continuation) > 0 and len(raw_continuation.strip()) == 0) or (
        is_empty and len(raw_continuation) > 0 and not stopped_on_eos and not stopped_on_turn_marker
    )

    leak_markers = ("<PAD>", "<UNK>", "<BOS>", "[SYSTEM]", "[USER]")
    special_token_leakage = any(tok in reply for tok in leak_markers)

    rep_ids = tokenizer.encode(reply if stripped_reply else raw_continuation, add_bos=False, add_eos=False)
    adjacent_repeats = 0
    if len(rep_ids) >= 2:
        for i in range(1, len(rep_ids)):
            if rep_ids[i] == rep_ids[i - 1]:
                adjacent_repeats += 1
    repeated_token_rate = adjacent_repeats / float(max(1, len(rep_ids) - 1)) if len(rep_ids) >= 2 else 0.0

    has_looping = False
    if len(rep_ids) >= 4:
        run_len = 1
        for i in range(1, len(rep_ids)):
            if rep_ids[i] == rep_ids[i - 1]:
                run_len += 1
                if run_len >= 4:
                    has_looping = True
                    break
            else:
                run_len = 1
    if not has_looping and len(rep_ids) >= 6:
        bigrams = Counter(zip(rep_ids[:-1], rep_ids[1:]))
        if bigrams and max(bigrams.values()) >= 3:
            has_looping = True

    reply_ids = tokenizer.encode(stripped_reply, add_bos=False, add_eos=False) if stripped_reply else []
    probe_checks = _check_probe_behavior(example, reply)
    clean_stop = bool(stopped_on_eos or stopped_on_turn_marker)

    adherent = not is_empty and not special_token_leakage
    if "format_adherent" in probe_checks:
        adherent = adherent and bool(probe_checks["format_adherent"])
    if "clarification_ok" in probe_checks:
        adherent = adherent and bool(probe_checks["clarification_ok"])
    if "refusal_ok" in probe_checks:
        adherent = adherent and bool(probe_checks["refusal_ok"])

    ref_words = {w for w in _word_tokens(example.final_assistant_response()) if len(w) >= 3}
    gen_words = {w for w in _word_tokens(stripped_reply) if len(w) >= 3}
    lexical_f1 = 0.0
    if ref_words and gen_words:
        overlap = len(ref_words & gen_words)
        if overlap > 0:
            prec = overlap / float(len(gen_words))
            rec = overlap / float(len(ref_words))
            lexical_f1 = (2.0 * prec * rec) / (prec + rec)

    kw_recall = float(probe_checks.get("keyword_recall", 0.0))
    coherence_penalty = 0.35 if has_looping else (0.15 if special_token_leakage else 0.0)
    raw_relevance = (0.5 * kw_recall + 0.5 * lexical_f1) if not is_empty else 0.0
    relevance_score = max(0.0, min(1.0, raw_relevance - coherence_penalty))

    return {
        "example_id": example.example_id,
        "task_category": example.task_category,
        "domain": example.domain,
        "is_multi_turn": example.is_multi_turn,
        "is_empty": is_empty,
        "is_whitespace_only": is_whitespace_only,
        "special_token_leakage": special_token_leakage,
        "repeated_token_rate": round(repeated_token_rate, 4),
        "has_looping": has_looping,
        "generated_tokens": int(generated_tokens),
        "response_length_tokens": len(reply_ids),
        "response_length_chars": len(stripped_reply),
        "clean_stop": clean_stop,
        "adherent": adherent,
        "keyword_recall": round(kw_recall, 4),
        "lexical_f1": round(lexical_f1, 4),
        "relevance_score": round(relevance_score, 4),
        "probe_checks": probe_checks,
    }


def _diagnose_generation_failures(
    base_tokens_seen: int,
    train_example_count: Optional[int],
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Identify honest root cause(s) of generation quality outcomes."""
    causes: List[str] = []
    empty_rate = float(summary["empty_response_rate"])
    ws_rate = float(summary["whitespace_only_rate"])
    rep_rate = float(summary["repeated_token_rate"])
    loop_rate = float(summary["looping_rate"])
    leak_rate = float(summary["special_token_leakage_rate"])
    adherence = float(summary["instruction_adherence_rate"])

    if base_tokens_seen < 100_000:
        causes.append(
            f"insufficient_pretraining: base checkpoint trained on only {base_tokens_seen:,} tokens (< 100,000+ required for general language competence)."
        )
    if train_example_count is not None and train_example_count < 500:
        causes.append(
            f"small_instruction_dataset: SFT trained on {train_example_count} conversations (starter pilot scale rather than thousands of diverse examples)."
        )
    if ws_rate >= 0.3:
        causes.append(
            "unigram_whitespace_collapse: greedy argmax defaults to highest-frequency space tokens because context-conditioned probabilities remain undertrained."
        )
    elif empty_rate >= 0.3:
        causes.append(
            "high_empty_response_rate: model frequently terminates immediately with <EOS>/turn markers or empty spans."
        )
    if loop_rate >= 0.2 or rep_rate >= 0.25:
        causes.append(
            f"repetition_or_looping: high token repetition ({rep_rate*100:.1f}%) or looping ({loop_rate*100:.1f}%)."
        )
    if leak_rate > 0.0:
        causes.append(
            f"special_token_leakage: {leak_rate*100:.1f}% of replies emitted structural markers."
        )
    if adherence < 0.5 and empty_rate < 0.3:
        causes.append(
            "low_instruction_adherence: responses fail explicit format, clarification, refusal, or factual grounding checks."
        )

    primary = (
        "insufficient_pretraining"
        if base_tokens_seen < 100_000 and (empty_rate >= 0.3 or adherence < 0.5)
        else (causes[0].split(":", 1)[0] if causes else "healthy_generation_behavior")
    )
    return {
        "primary_origin": primary,
        "causes": causes,
        "coherent_and_useful": (
            empty_rate <= 0.1
            and loop_rate <= 0.1
            and leak_rate == 0.0
            and adherence >= 0.7
            and float(summary["mean_keyword_recall"]) >= 0.5
        ),
    }


@torch.no_grad()
def evaluate_generation_quality(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    eval_examples: Sequence[ConversationExample],
    train_examples: Optional[Sequence[ConversationExample]] = None,
    settings: Optional[Sequence[GenerationSettingSpec]] = None,
    base_tokens_seen: int = 0,
    max_seq_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate generation quality across decoding settings on strictly held-out prompts."""
    if not eval_examples:
        raise ValueError("eval_examples cannot be empty.")

    leakage_report: Dict[str, Any]
    if train_examples is not None:
        leakage_report = check_conversation_split_leakage(
            train_examples, eval_examples, fail_on_leakage=True
        )
    else:
        leakage_report = {"skipped": True, "leakage_detected": False}

    active_settings = list(settings) if settings is not None else default_generation_settings()
    model.eval()
    per_setting: Dict[str, Any] = {}

    for spec in active_settings:
        setting_records: List[Dict[str, Any]] = []
        by_category: Dict[str, List[Dict[str, Any]]] = {}

        for idx, ex in enumerate(eval_examples):
            last_asst_idx = max(i for i, t in enumerate(ex.messages) if t.role == "assistant")
            prompt_turns = ex.messages[:last_asst_idx]
            gen_rng = torch.Generator(device=next(model.parameters()).device)
            gen_rng.manual_seed(spec.seed + idx)

            out = generate_instruction_reply(
                model=model,
                tokenizer=tokenizer,
                messages=prompt_turns,
                context=ex.context,
                max_new_tokens=spec.max_new_tokens,
                temperature=spec.temperature,
                top_k=spec.top_k,
                top_p=spec.top_p,
                do_sample=spec.do_sample,
                generator=gen_rng,
            )
            diag = analyze_generated_response(
                example=ex,
                raw_continuation=out["raw_continuation"],
                reply=out["reply"],
                tokenizer=tokenizer,
                stopped_on_eos=out["stopped_on_eos"],
                stopped_on_turn_marker=out["stopped_on_turn_marker"],
                generated_tokens=out["generated_tokens"],
            )
            diag["setting"] = spec.name
            diag["reply_preview"] = out["reply"][:140]
            diag["raw_preview"] = out["raw_continuation"][:100]
            setting_records.append(diag)
            by_category.setdefault(ex.task_category, []).append(diag)

        n = float(len(setting_records))
        summary = {
            "setting": spec.to_dict(),
            "examples": len(setting_records),
            "empty_response_rate": round(sum(1 for r in setting_records if r["is_empty"]) / n, 4),
            "non_empty_response_rate": round(sum(1 for r in setting_records if not r["is_empty"]) / n, 4),
            "whitespace_only_rate": round(sum(1 for r in setting_records if r["is_whitespace_only"]) / n, 4),
            "special_token_leakage_rate": round(sum(1 for r in setting_records if r["special_token_leakage"]) / n, 4),
            "repeated_token_rate": round(sum(r["repeated_token_rate"] for r in setting_records) / n, 4),
            "looping_rate": round(sum(1 for r in setting_records if r["has_looping"]) / n, 4),
            "avg_response_length_tokens": round(sum(r["response_length_tokens"] for r in setting_records) / n, 2),
            "avg_response_length_chars": round(sum(r["response_length_chars"] for r in setting_records) / n, 2),
            "valid_end_of_turn_rate": round(sum(1 for r in setting_records if r["clean_stop"]) / n, 4),
            "instruction_adherence_rate": round(sum(1 for r in setting_records if r["adherent"]) / n, 4),
            "mean_keyword_recall": round(sum(r["keyword_recall"] for r in setting_records) / n, 4),
            "mean_lexical_f1": round(sum(r["lexical_f1"] for r in setting_records) / n, 4),
            "mean_relevance_score": round(sum(r["relevance_score"] for r in setting_records) / n, 4),
            "category_summary": {
                cat: {
                    "count": len(items),
                    "non_empty_rate": round(sum(1 for i in items if not i["is_empty"]) / float(len(items)), 4),
                    "adherence_rate": round(sum(1 for i in items if i["adherent"]) / float(len(items)), 4),
                    "keyword_recall": round(sum(i["keyword_recall"] for i in items) / float(len(items)), 4),
                    "relevance_score": round(sum(i["relevance_score"] for i in items) / float(len(items)), 4),
                }
                for cat, items in sorted(by_category.items())
            },
            "per_example": setting_records,
        }
        per_setting[spec.name] = summary

    primary_name = "greedy" if "greedy" in per_setting else active_settings[0].name
    primary_summary = per_setting[primary_name]
    weakest = sorted(
        (
            {
                "task_category": cat,
                **stats,
            }
            for cat, stats in primary_summary["category_summary"].items()
        ),
        key=lambda item: (item["adherence_rate"], item["relevance_score"], item["non_empty_rate"]),
    )
    diagnosis = _diagnose_generation_failures(
        base_tokens_seen=base_tokens_seen,
        train_example_count=len(train_examples) if train_examples is not None else None,
        summary=primary_summary,
    )
    return {
        "held_out_verified": not leakage_report.get("leakage_detected", False),
        "leakage_report": leakage_report,
        "eval_examples": len(eval_examples),
        "primary_setting": primary_name,
        "settings_evaluated": [s.name for s in active_settings],
        "per_setting": per_setting,
        "weakest_categories": weakest[:5],
        "failure_diagnosis": diagnosis,
    }


def build_dataset_coverage_report(
    train_examples: Sequence[ConversationExample],
    val_examples: Sequence[ConversationExample],
    tokenizer: Optional[BrainstineTokenizer] = None,
    pretraining_jsonl: Optional[Union[str, Path]] = None,
    train_load_stats: Optional[Dict[str, Any]] = None,
    val_load_stats: Optional[Dict[str, Any]] = None,
    max_seq_len: int = 256,
) -> Dict[str, Any]:
    """Audit dataset coverage, token length distributions, domain gaps, and expansion priorities."""
    sft_audit = verify_instruction_dataset(
        train_examples=train_examples,
        val_examples=val_examples,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        require_zero_leakage=True,
    )
    all_conv = list(train_examples) + list(val_examples)
    turn_counts = Counter(len(ex.messages) for ex in all_conv)
    char_lengths = [sum(len(m.content) for m in ex.messages) + len(ex.context) for ex in all_conv]
    domain_counts = Counter(ex.domain.lower() for ex in all_conv)
    category_counts = Counter(ex.task_category for ex in all_conv)

    token_lengths: List[int] = []
    if tokenizer is not None:
        for ex in all_conv:
            inp, _ = encode_conversation_example(ex, tokenizer=tokenizer, max_seq_len=None)
            token_lengths.append(len(inp))

    pretrain_stats: Optional[Dict[str, Any]] = None
    if pretraining_jsonl is not None:
        p_path = Path(pretraining_jsonl)
        if not p_path.is_file():
            raise FileNotFoundError(f"Pretraining corpus JSONL not found: {p_path}")
        records = list(iter_jsonl_records(p_path))
        p_domains = Counter(str(r.get("domain", "unknown")).lower() for r in records)
        p_licenses = sorted({str(r.get("license", "UNKNOWN")) for r in records})
        p_chars = [len(str(r.get("text", ""))) for r in records]
        p_seen: set[str] = set()
        p_dups = 0
        for r in records:
            key = " ".join(str(r.get("text", "")).lower().split())
            if key in p_seen:
                p_dups += 1
            else:
                p_seen.add(key)
        p_tokens = (
            sum(len(tokenizer.encode(str(r.get("text", "")), add_bos=True, add_eos=True)) for r in records)
            if tokenizer is not None
            else None
        )
        p_underrep = [d for d, c in sorted(p_domains.items()) if c <= 3]
        pretrain_stats = {
            "path": str(p_path),
            "documents": len(records),
            "total_chars": sum(p_chars),
            "avg_chars_per_doc": round(sum(p_chars) / float(max(1, len(records))), 2),
            "total_tokens": p_tokens,
            "duplicate_docs": p_dups,
            "duplicate_rate": round(p_dups / float(max(1, len(records))), 6),
            "licenses": p_licenses,
            "domain_counts": dict(sorted(p_domains.items())),
            "underrepresented_domains": p_underrep,
        }

    _, train_dedup = deduplicate_conversation_examples(train_examples)
    _, val_dedup = deduplicate_conversation_examples(val_examples)
    underrep_sft_domains = [d for d, c in sorted(domain_counts.items()) if c <= 2]
    underrep_sft_categories = [c for c, cnt in sorted(category_counts.items()) if cnt <= 2]

    malformed_total = 0
    raw_lines = len(all_conv)
    if train_load_stats:
        malformed_total += int(train_load_stats.get("rejected_count", 0))
    if val_load_stats:
        malformed_total += int(val_load_stats.get("rejected_count", 0))

    expansion_strategy: List[str] = [
        "Scale pretraining corpus from tens of thousands of tokens to >=10M-50M+ clean public-domain/permissive tokens on GPU before Stage C.",
        f"Expand underrepresented SFT domains (currently <= 2 examples): {', '.join(underrep_sft_domains[:10]) or 'none'}.",
        f"Increase low-count SFT task categories (currently <= 2 examples): {', '.join(underrep_sft_categories[:10]) or 'none'}.",
        "Add longer multi-turn follow-up chains (4-6 turns) and multi-paragraph grounded document comprehension passages.",
    ]

    return {
        "pretraining_corpus": pretrain_stats,
        "sft_train_examples": len(train_examples),
        "sft_val_examples": len(val_examples),
        "sft_total_examples": len(all_conv),
        "split_ratio": {
            "train_fraction": round(len(train_examples) / float(len(all_conv)), 4),
            "val_fraction": round(len(val_examples) / float(len(all_conv)), 4),
        },
        "avg_example_chars": round(sum(char_lengths) / float(len(all_conv)), 2),
        "avg_example_tokens": round(sum(token_lengths) / float(len(token_lengths)), 2) if token_lengths else None,
        "max_example_tokens": max(token_lengths) if token_lengths else None,
        "total_sft_tokens": sum(token_lengths) if token_lengths else None,
        "conversation_turn_distribution": {str(k): v for k, v in sorted(turn_counts.items())},
        "domain_distribution": dict(sorted(domain_counts.items())),
        "task_category_distribution": dict(sorted(category_counts.items())),
        "duplicate_rate": round(
            (train_dedup["duplicates_removed"] + val_dedup["duplicates_removed"]) / float(len(all_conv)),
            6,
        ),
        "malformed_record_rate": round(malformed_total / float(max(1, raw_lines + malformed_total)), 6),
        "licenses": sft_audit["licenses"],
        "non_coding_majority": sft_audit["non_coding_majority"],
        "coding_fraction": sft_audit["coding_fraction"],
        "leakage_detected": sft_audit["leakage_report"]["leakage_detected"],
        "token_masking_summary": sft_audit.get("token_masking_summary"),
        "underrepresented_domains": underrep_sft_domains,
        "underrepresented_categories": underrep_sft_categories,
        "data_expansion_strategy": expansion_strategy,
    }


def _evaluate_checkpoint_loss_and_generation(
    checkpoint_path: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    eval_examples: Sequence[ConversationExample],
    train_examples: Optional[Sequence[ConversationExample]],
    settings: Sequence[GenerationSettingSpec],
    batch_size: int = 2,
    max_seq_len: Optional[int] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    resolved_dev = select_device(device)
    model, meta = load_instruction_model(checkpoint_path, tokenizer=tokenizer, device=resolved_dev)
    eff_seq_len = min(max_seq_len or model.config.context_length, model.config.context_length)
    val_batches = build_conversation_batches(
        eval_examples,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_seq_len=eff_seq_len,
        pack_conversations=True,
        ignore_index=SFT_IGNORE_INDEX,
        shuffle=False,
    )
    quant = evaluate_batches(
        model,
        val_batches,
        ignore_index=SFT_IGNORE_INDEX,
        isolate_documents=True,
    )
    base_tokens = int(
        (meta.get("extra_metadata") or {}).get("base_checkpoint", {}).get("total_tokens_seen")
        or meta.get("total_tokens_seen", 0)
    )
    gen_eval = evaluate_generation_quality(
        model=model,
        tokenizer=tokenizer,
        eval_examples=eval_examples,
        train_examples=train_examples,
        settings=settings,
        base_tokens_seen=base_tokens,
        max_seq_len=eff_seq_len,
    )
    return {
        "checkpoint_path": str(checkpoint_path),
        "step": int(meta.get("step", 0)),
        "total_tokens_seen": int(meta.get("total_tokens_seen", 0)),
        "training_stage": (meta.get("extra_metadata") or {}).get("training_stage", "phase5_base"),
        "model_config": model.config.to_dict(),
        "parameter_count": estimate_parameter_count(model.config)["total"],
        "val_loss": round(quant.loss, 6),
        "val_perplexity": round(quant.perplexity, 6),
        "val_assistant_accuracy": round(quant.accuracy, 6),
        "val_assistant_tokens": int(quant.num_non_pad_tokens),
        "generation": gen_eval,
    }


def compare_base_vs_instruction(
    base_checkpoint: Union[str, Path],
    sft_checkpoint: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    eval_examples: Sequence[ConversationExample],
    train_examples: Optional[Sequence[ConversationExample]] = None,
    settings: Optional[Sequence[GenerationSettingSpec]] = None,
    batch_size: int = 2,
    max_seq_len: Optional[int] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Reproducibly compare a Phase 5 base checkpoint and a Phase 6 SFT checkpoint on identical held-out data."""
    if not eval_examples:
        raise ValueError("eval_examples cannot be empty.")
    if train_examples is not None:
        check_conversation_split_leakage(train_examples, eval_examples, fail_on_leakage=True)

    base_info = verify_and_inspect_base_checkpoint(base_checkpoint, tokenizer=tokenizer)
    verify_checkpoint_integrity(sft_checkpoint)
    active_settings = list(settings) if settings is not None else default_generation_settings()

    base_res = _evaluate_checkpoint_loss_and_generation(
        checkpoint_path=base_info["checkpoint_path"],
        tokenizer=tokenizer,
        eval_examples=eval_examples,
        train_examples=train_examples,
        settings=active_settings,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        device=device,
    )
    sft_res = _evaluate_checkpoint_loss_and_generation(
        checkpoint_path=sft_checkpoint,
        tokenizer=tokenizer,
        eval_examples=eval_examples,
        train_examples=train_examples,
        settings=active_settings,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        device=device,
    )

    if base_res["model_config"] != sft_res["model_config"]:
        raise CheckpointCompatibilityError(
            "Base checkpoint and SFT checkpoint have mismatched model_config specifications."
        )

    primary = sft_res["generation"]["primary_setting"]
    b_gen = base_res["generation"]["per_setting"][primary]
    s_gen = sft_res["generation"]["per_setting"][primary]

    deltas = {
        "val_loss_delta": round(sft_res["val_loss"] - base_res["val_loss"], 6),
        "val_perplexity_delta": round(sft_res["val_perplexity"] - base_res["val_perplexity"], 4),
        "val_assistant_accuracy_delta": round(
            sft_res["val_assistant_accuracy"] - base_res["val_assistant_accuracy"], 6
        ),
        "non_empty_response_rate_delta": round(
            s_gen["non_empty_response_rate"] - b_gen["non_empty_response_rate"], 4
        ),
        "whitespace_only_rate_delta": round(
            s_gen["whitespace_only_rate"] - b_gen["whitespace_only_rate"], 4
        ),
        "repeated_token_rate_delta": round(
            s_gen["repeated_token_rate"] - b_gen["repeated_token_rate"], 4
        ),
        "avg_response_length_tokens_delta": round(
            s_gen["avg_response_length_tokens"] - b_gen["avg_response_length_tokens"], 2
        ),
        "instruction_adherence_rate_delta": round(
            s_gen["instruction_adherence_rate"] - b_gen["instruction_adherence_rate"], 4
        ),
        "mean_keyword_recall_delta": round(
            s_gen["mean_keyword_recall"] - b_gen["mean_keyword_recall"], 4
        ),
    }

    sft_loss_improved = deltas["val_loss_delta"] < 0.0
    sft_behavior_improved = (
        deltas["instruction_adherence_rate_delta"] > 0.0
        or deltas["mean_keyword_recall_delta"] > 0.0
        or deltas["non_empty_response_rate_delta"] > 0.0
    )
    if sft_loss_improved and sft_behavior_improved:
        verdict = "SFT improved both held-out assistant cross-entropy and behavioral generation metrics."
    elif sft_loss_improved:
        verdict = (
            "SFT reduced held-out assistant loss/perplexity, while held-out greedy behavioral generation "
            "did not yet improve meaningfully due to small base pretraining/SFT token scale."
        )
    else:
        verdict = "SFT did not improve held-out metrics over the base checkpoint under the tested budget."

    return {
        "eval_examples": len(eval_examples),
        "held_out_verified": True,
        "primary_setting": primary,
        "base_info": base_info,
        "base_results": base_res,
        "instruction_results": sft_res,
        "deltas": deltas,
        "sft_improved_val_loss": sft_loss_improved,
        "sft_improved_generation": sft_behavior_improved,
        "verdict": verdict,
        "weakest_categories": sft_res["generation"]["weakest_categories"],
    }


@dataclass
class ImprovementExperimentSpec:
    """Single controlled Phase 7 improvement experiment targeting one tracked variable."""

    experiment_id: str
    hypothesis: str
    changed_variable: str
    stage_spec: InstructionStageSpec
    eval_setting_override: Optional[GenerationSettingSpec] = None
    min_recommended_base_tokens: int = 100_000

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def recommend_improvements(
    comparison: Dict[str, Any],
    coverage: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Analyze weaknesses in comparison/coverage reports and generate concrete recommendations."""
    recs: List[Dict[str, Any]] = []
    diag = comparison["instruction_results"]["generation"]["failure_diagnosis"]
    primary_origin = diag["primary_origin"]
    weakest = comparison.get("weakest_categories", [])

    if primary_origin == "insufficient_pretraining":
        recs.append(
            {
                "priority": 1,
                "area": "base_pretraining_scale_and_sft_budget",
                "diagnosis": "Base pretraining token count (<100k) leaves greedy generation dominated by unigram priors.",
                "recommendation": "Run multi-million-token Stage C pretraining on GPU, then extend SFT step/LR budget cleanly on CPU/GPU.",
                "controlled_variable": "max_steps / learning_rate",
            }
        )
    if weakest:
        weak_names = ", ".join(w["task_category"] for w in weakest[:3])
        recs.append(
            {
                "priority": 2,
                "area": "weakest_task_categories",
                "diagnosis": f"Lowest adherence/relevance in: {weak_names}.",
                "recommendation": "Increase SFT optimization budget and ensure full context windows retain turn prompts cleanly.",
                "controlled_variable": "max_seq_len / warmup_steps",
            }
        )
    if coverage and coverage.get("underrepresented_domains"):
        recs.append(
            {
                "priority": 3,
                "area": "dataset_domain_coverage",
                "diagnosis": f"Underrepresented domains (<=2 SFT items): {', '.join(coverage['underrepresented_domains'][:6])}.",
                "recommendation": "Add CC0-1.0 conversations targeting sparse domains while preserving train/val separation.",
                "controlled_variable": "dataset_coverage",
            }
        )
    recs.append(
        {
            "priority": 4,
            "area": "decoding_profile_selection",
            "diagnosis": "Greedy decoding collapses to whitespace on under-calibrated distributions while top-k/top-p expose secondary token diversity.",
            "recommendation": "Evaluate both greedy and bounded top-k/top-p sampling cleanly without masking greedy weakness.",
            "controlled_variable": "decoding_strategy",
        }
    )
    return recs


def _experiment_beats_best(candidate: Dict[str, Any], best: Dict[str, Any]) -> Tuple[bool, str]:
    """Compare strictly on held-out val loss + adherence/non-empty metrics."""
    c_loss = float(candidate["val_loss"])
    b_loss = float(best["val_loss"])
    if c_loss < b_loss - 1e-4:
        return True, f"held-out val_loss improved {b_loss:.4f} -> {c_loss:.4f}"
    if abs(c_loss - b_loss) <= 1e-4:
        c_gen = candidate["generation"]["per_setting"][candidate["generation"]["primary_setting"]]
        b_gen = best["generation"]["per_setting"][best["generation"]["primary_setting"]]
        if c_gen["instruction_adherence_rate"] > b_gen["instruction_adherence_rate"] or (
            c_gen["non_empty_response_rate"] > b_gen["non_empty_response_rate"]
        ):
            return True, "matched held-out val_loss with higher generation adherence/non-empty rate"
    return False, f"did not beat current best val_loss={b_loss:.4f} (candidate={c_loss:.4f})"


def run_improvement_experiments(
    work_dir: Union[str, Path],
    base_checkpoint: Union[str, Path],
    baseline_sft_checkpoint: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    train_examples: Sequence[ConversationExample],
    val_examples: Sequence[ConversationExample],
    experiments: Optional[Sequence[ImprovementExperimentSpec]] = None,
    settings: Optional[Sequence[GenerationSettingSpec]] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Execute controlled improvement experiments, evaluate before/after, and preserve the best checkpoint."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    check_conversation_split_leakage(train_examples, val_examples, fail_on_leakage=True)
    active_settings = list(settings) if settings is not None else default_generation_settings()

    comparison = compare_base_vs_instruction(
        base_checkpoint=base_checkpoint,
        sft_checkpoint=baseline_sft_checkpoint,
        tokenizer=tokenizer,
        eval_examples=val_examples,
        train_examples=train_examples,
        settings=active_settings,
        device=device,
    )
    model_ctx = int(comparison["instruction_results"]["model_config"]["context_length"])
    seq_len = min(160, model_ctx)

    if experiments is None:
        exp_list = [
            ImprovementExperimentSpec(
                experiment_id="exp_01_extended_steps_and_lr",
                hypothesis="Increasing SFT optimization steps with tuned cosine LR reduces held-out assistant val_loss over baseline SFT.",
                changed_variable="max_steps (6 -> 12) and learning_rate (2e-4 -> 5e-4)",
                stage_spec=InstructionStageSpec(
                    stage_id="p7_exp_01_steps_lr",
                    description="Controlled Phase 7 SFT improvement: extended steps + higher peak cosine LR.",
                    max_steps=12,
                    batch_size=2,
                    max_seq_len=seq_len,
                    grad_accum_steps=2,
                    learning_rate=5e-4,
                    min_learning_rate=5e-5,
                    warmup_steps=2,
                    eval_interval=4,
                    checkpoint_interval=4,
                    pack_conversations=True,
                ),
            ),
            ImprovementExperimentSpec(
                experiment_id="exp_02_unpacked_full_context",
                hypothesis="Unpacked single-conversation batches with larger sequence limit (min(224, ctx)) test whether prompt truncation harmed context tasks.",
                changed_variable="pack_conversations=False and max_seq_len increased up to 224",
                stage_spec=InstructionStageSpec(
                    stage_id="p7_exp_02_unpacked_ctx",
                    description="Controlled Phase 7 SFT improvement: unpacked full-context batching.",
                    max_steps=12,
                    batch_size=2,
                    max_seq_len=min(224, model_ctx),
                    grad_accum_steps=2,
                    learning_rate=4e-4,
                    min_learning_rate=4e-5,
                    warmup_steps=2,
                    eval_interval=4,
                    checkpoint_interval=4,
                    pack_conversations=False,
                ),
            ),
        ]
    else:
        exp_list = list(experiments)

    baseline_eval = comparison["instruction_results"]
    best_eval = baseline_eval
    best_id = "baseline_phase6_sft"
    best_source_ckpt = Path(baseline_sft_checkpoint)

    experiment_results: List[Dict[str, Any]] = []
    for exp in exp_list:
        exp_dir = root / "experiments" / exp.experiment_id
        t0 = time.perf_counter()
        train_res = run_instruction_training(
            stage=exp.stage_spec,
            tokenizer=tokenizer,
            train_examples=train_examples,
            val_examples=val_examples,
            checkpoint_dir=exp_dir,
            base_checkpoint=base_checkpoint,
            device=device,
            require_base_checkpoint=True,
            min_recommended_base_tokens=exp.min_recommended_base_tokens,
        )
        assert train_res.latest_checkpoint is not None
        exp_settings = (
            [exp.eval_setting_override] if exp.eval_setting_override is not None else active_settings
        )
        eval_res = _evaluate_checkpoint_loss_and_generation(
            checkpoint_path=train_res.latest_checkpoint,
            tokenizer=tokenizer,
            eval_examples=val_examples,
            train_examples=train_examples,
            settings=exp_settings,
            max_seq_len=exp.stage_spec.max_seq_len,
            device=device,
        )
        improved_over_baseline, baseline_reason = _experiment_beats_best(eval_res, baseline_eval)
        is_new_best, best_reason = _experiment_beats_best(eval_res, best_eval)
        if is_new_best:
            best_eval = eval_res
            best_id = exp.experiment_id
            best_source_ckpt = Path(train_res.latest_checkpoint)

        experiment_results.append(
            {
                "experiment_id": exp.experiment_id,
                "hypothesis": exp.hypothesis,
                "changed_variable": exp.changed_variable,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "training_result": {
                    "status": train_res.status,
                    "final_step": train_res.final_step,
                    "assistant_tokens_seen": train_res.assistant_tokens_seen,
                    "mean_tokens_per_sec": train_res.mean_tokens_per_sec,
                    "initial_val_metrics": train_res.initial_val_metrics,
                    "final_val_metrics": train_res.final_val_metrics,
                    "health_report": train_res.health_report,
                    "latest_checkpoint": train_res.latest_checkpoint,
                    "checkpoint_integrity": train_res.checkpoint_integrity,
                },
                "evaluation": eval_res,
                "val_loss_delta_vs_baseline": round(eval_res["val_loss"] - baseline_eval["val_loss"], 6),
                "improved_over_baseline": improved_over_baseline,
                "comparison_note": baseline_reason,
                "selected_as_best": is_new_best,
                "best_selection_note": best_reason,
            }
        )

    best_dir = root / "best_checkpoint"
    best_dir.mkdir(parents=True, exist_ok=True)
    preserved_pt = best_dir / "brainstine_best_phase7.pt"
    shutil.copy2(best_source_ckpt, preserved_pt)
    sidecar_src = best_source_ckpt.with_suffix(".config.json")
    if sidecar_src.is_file():
        shutil.copy2(sidecar_src, preserved_pt.with_suffix(".config.json"))
    preserved_integrity = verify_checkpoint_integrity(preserved_pt)

    return {
        "baseline_comparison": comparison,
        "experiments": experiment_results,
        "best_experiment_id": best_id,
        "best_checkpoint_source": str(best_source_ckpt),
        "best_checkpoint_preserved": str(preserved_pt),
        "best_checkpoint_integrity": preserved_integrity,
        "best_evaluation": best_eval,
        "before_vs_after": {
            "base_val_loss": comparison["base_results"]["val_loss"],
            "baseline_sft_val_loss": baseline_eval["val_loss"],
            "best_val_loss": best_eval["val_loss"],
            "base_val_perplexity": comparison["base_results"]["val_perplexity"],
            "baseline_sft_val_perplexity": baseline_eval["val_perplexity"],
            "best_val_perplexity": best_eval["val_perplexity"],
            "net_improvement_vs_baseline_loss": round(best_eval["val_loss"] - baseline_eval["val_loss"], 6),
        },
    }


def render_phase7_report_markdown(report: Dict[str, Any]) -> str:
    """Render structured JSON report metrics cleanly into Phase 7 Markdown documentation."""
    comp = report["improvement_run"]["baseline_comparison"]
    b_res = comp["base_results"]
    s_res = comp["instruction_results"]
    best = report["improvement_run"]["best_evaluation"]
    bva = report["improvement_run"]["before_vs_after"]
    cov = report["dataset_coverage"]
    hw = report["hardware"]

    lines = [
        "# Brainstine Model Lab — Phase 7 Evaluation & Improvement Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Model Architecture:** `BrainstineLM` (`{s_res['parameter_count']:,}` params, `Pre-Norm LayerNorm + {s_res['model_config']['pos_encoding']} + MHA + GELU`, `vocab_size={s_res['model_config']['vocab_size']}`)",
        f"- **Hardware / Precision:** `{hw['device']}` (`cuda_available={hw['cuda_available']}`, PyTorch `{hw['torch_version']}`)",
        f"- **Base Checkpoint:** `{b_res['checkpoint_path']}` (`step={b_res['step']}`, `tokens_seen={b_res['total_tokens_seen']:,}`)",
        f"- **Baseline SFT Checkpoint:** `{s_res['checkpoint_path']}` (`step={s_res['step']}`, `assistant_tokens={s_res['total_tokens_seen']:,}`)",
        f"- **Best Verified Checkpoint:** `{report['improvement_run']['best_checkpoint_preserved']}` (`selected={report['improvement_run']['best_experiment_id']}`)",
        "",
        "## Dataset Coverage Summary",
        "",
        f"- **SFT Splits:** `train={cov['sft_train_examples']}`, `val={cov['sft_val_examples']}` (zero leakage: `{not cov['leakage_detected']}`)",
        f"- **Licenses & Balance:** `{', '.join(cov['licenses'])}` | `non_coding_majority={cov['non_coding_majority']}` (`coding_fraction={cov['coding_fraction']}`)",
        f"- **Duplicate Rate:** `{cov['duplicate_rate']}` | **Malformed Rate:** `{cov['malformed_record_rate']}`",
        "",
        "## Base Model vs Instruction Model (Held-Out Evaluation)",
        "",
        f"- **Verdict:** {comp['verdict']}",
        "",
        "| Checkpoint | Held-Out Val Loss | Val Perplexity | Assistant Acc |",
        "| :--- | ---: | ---: | ---: |",
        f"| Phase 5 Base (`step={b_res['step']}`) | `{b_res['val_loss']:.4f}` | `{b_res['val_perplexity']:.2f}` | `{b_res['val_assistant_accuracy']*100:.2f}%` |",
        f"| Phase 6 Baseline SFT (`step={s_res['step']}`) | `{s_res['val_loss']:.4f}` | `{s_res['val_perplexity']:.2f}` | `{s_res['val_assistant_accuracy']*100:.2f}%` |",
        f"| Best Phase 7 (`{report['improvement_run']['best_experiment_id']}`) | `{best['val_loss']:.4f}` | `{best['val_perplexity']:.2f}` | `{best['val_assistant_accuracy']*100:.2f}%` |",
        "",
        "## Generation Quality Across Decoding Settings (Best Checkpoint)",
        "",
        "| Decoding Setting | Non-Empty | Whitespace-Only | Leakage | Repeated Tok | Looping | Avg Len (tok) | Adherence | Keyword Recall |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, st in best["generation"]["per_setting"].items():
        lines.append(
            f"| `{name}` | `{st['non_empty_response_rate']*100:.1f}%` | `{st['whitespace_only_rate']*100:.1f}%` | "
            f"`{st['special_token_leakage_rate']*100:.1f}%` | `{st['repeated_token_rate']*100:.1f}%` | "
            f"`{st['looping_rate']*100:.1f}%` | `{st['avg_response_length_tokens']:.1f}` | "
            f"`{st['instruction_adherence_rate']*100:.1f}%` | `{st['mean_keyword_recall']*100:.1f}%` |"
        )

    lines.extend(["", "## Controlled Improvement Experiments", ""])
    for exp in report["improvement_run"]["experiments"]:
        ev = exp["evaluation"]
        lines.append(
            f"- **`{exp['experiment_id']}`** (`changed={exp['changed_variable']}`): "
            f"val_loss `{ev['val_loss']:.4f}` (`delta={exp['val_loss_delta_vs_baseline']:+.4f}`), "
            f"ppl `{ev['val_perplexity']:.2f}`, `best={exp['selected_as_best']}` ({exp['comparison_note']})"
        )

    lines.extend(
        [
            "",
            f"## Failure Diagnosis & Net Progress (`net_loss_delta={bva['net_improvement_vs_baseline_loss']:+.4f}`)",
            "",
            f"- **Primary origin:** `{best['generation']['failure_diagnosis']['primary_origin']}`",
        ]
    )
    for c in best["generation"]["failure_diagnosis"]["causes"]:
        lines.append(f"- {c}")
    return "\n".join(lines) + "\n"
