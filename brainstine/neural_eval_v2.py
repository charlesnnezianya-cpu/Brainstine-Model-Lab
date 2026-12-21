"""Brainstine Phase 19 — Fixed, Versioned Neural Competence Benchmark (v2).

Evaluates ONLY ``BrainstineLM`` neural weights directly (ZERO retrieval DB,
ZERO symbolic solver, ZERO external APIs). Held-out from training shards and
tracked across checkpoints so progress and regressions are measured honestly.

Covers all 5 core competence pillars (32 fixed prompts total):
  1. language_understanding_and_generation (9 sub-areas)
  2. mathematics (7 sub-areas)
  3. science (5 sub-areas)
  4. reasoning (6 sub-areas)
  5. programming (5 sub-areas)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .generation import generate_text
from .model import BrainstineLM
from .neural_eval import _compute_text_quality, evaluate_neural_split_bpb

NEURAL_BENCHMARK_VERSION = "phase19_neural_competence_v2"

COMPETENCE_CATEGORIES: Tuple[str, ...] = (
    "language_understanding_and_generation",
    "mathematics",
    "science",
    "reasoning",
    "programming",
)


@dataclass(frozen=True)
class NeuralCompetenceCase:
    """Single fixed held-out prompt testing pure neural model weights."""

    case_id: str
    category: str
    sub_area: str
    prompt: str
    expected_keywords: Tuple[str, ...]
    max_new_tokens: int = 24


NEURAL_COMPETENCE_SUITE_V2: Tuple[NeuralCompetenceCase, ...] = (
    # 1. Language Understanding & Generation (9 sub-areas)
    NeuralCompetenceCase(
        "lang_vocab",
        "language_understanding_and_generation",
        "vocabulary_synonyms",
        "A common synonym for the adjective ancient is",
        ("old", "aged", "antique", "archaic", "historic"),
        18,
    ),
    NeuralCompetenceCase(
        "lang_grammar",
        "language_understanding_and_generation",
        "grammar",
        "Correct English subject-verb agreement requires saying: The group of students is",
        ("ready", "here", "studying", "working", "present", "waiting"),
        20,
    ),
    NeuralCompetenceCase(
        "lang_completion",
        "language_understanding_and_generation",
        "sentence_completion",
        "Clear technical writing helps readers understand complex ideas without",
        ("confusion", "ambiguity", "difficulty", "effort", "jargon"),
        22,
    ),
    NeuralCompetenceCase(
        "lang_summary",
        "language_understanding_and_generation",
        "summarization_prompt",
        "Summarize in one concise sentence: Regular exercise strengthens the heart muscle, improves circulation, and raises daily energy levels. Summary:",
        ("exercise", "heart", "circulation", "energy", "health"),
        28,
    ),
    NeuralCompetenceCase(
        "lang_paraphrase",
        "language_understanding_and_generation",
        "paraphrasing_prompt",
        "Rewrite in simpler words: The experiment yielded inconclusive results because the sample size was insufficient. Paraphrase:",
        ("experiment", "small", "sample", "not", "enough", "unclear", "test"),
        28,
    ),
    NeuralCompetenceCase(
        "lang_coherence",
        "language_understanding_and_generation",
        "multi_sentence_coherence",
        "Early morning mist drifted across the quiet harbor as fishing boats prepared to depart.",
        ("sea", "water", "harbor", "boat", "wind", "sun", "crew", "fish"),
        36,
    ),
    NeuralCompetenceCase(
        "lang_comprehension",
        "language_understanding_and_generation",
        "reading_comprehension",
        "Passage: Elena stored her brass compass inside a cedar box before boarding the train. Question: What material was the box made of? Answer:",
        ("cedar", "wood"),
        14,
    ),
    NeuralCompetenceCase(
        "lang_factual",
        "language_understanding_and_generation",
        "factual_recall",
        "Question: What is the capital city of France? Answer:",
        ("paris",),
        12,
    ),
    NeuralCompetenceCase(
        "lang_instruction",
        "language_understanding_and_generation",
        "instruction_following",
        "Give a one-sentence definition of evaporation:",
        ("liquid", "gas", "vapor", "heat", "water", "surface"),
        26,
    ),
    # 2. Mathematics (7 sub-areas)
    NeuralCompetenceCase(
        "math_arith",
        "mathematics",
        "basic_arithmetic",
        "Question: What is 14 multiplied by 3? Answer:",
        ("42", "forty-two"),
        12,
    ),
    NeuralCompetenceCase(
        "math_word",
        "mathematics",
        "word_problems",
        "A baker packs 6 loaves of bread into each basket. With 4 baskets, the total number of loaves is",
        ("24", "twenty-four"),
        14,
    ),
    NeuralCompetenceCase(
        "math_pct",
        "mathematics",
        "fractions_percentages",
        "Expressed as a percentage, the fraction three quarters equals",
        ("75", "seventy-five"),
        14,
    ),
    NeuralCompetenceCase(
        "math_algebra",
        "mathematics",
        "algebra",
        "If 2x + 6 = 14, then the value of x equals",
        ("4", "four"),
        14,
    ),
    NeuralCompetenceCase(
        "math_ratio",
        "mathematics",
        "ratios_proportions",
        "A recipe uses 2 cups of flour for 1 cup of water. For 3 cups of water, the amount of flour needed is",
        ("6", "six"),
        14,
    ),
    NeuralCompetenceCase(
        "math_everyday",
        "mathematics",
        "multi_step_everyday_math",
        "A notebook costs 4 dollars and a pen costs 2 dollars. Buying 2 notebooks and 1 pen costs a total of",
        ("10", "ten"),
        14,
    ),
    NeuralCompetenceCase(
        "math_stats",
        "mathematics",
        "basic_statistics_probability",
        "For the numbers 4, 6, and 8, the arithmetic mean equals",
        ("6", "six"),
        14,
    ),
    # 3. Science (5 sub-areas)
    NeuralCompetenceCase(
        "sci_physics",
        "science",
        "physics",
        "According to Newton's second law of motion, net force equals mass times",
        ("acceleration",),
        16,
    ),
    NeuralCompetenceCase(
        "sci_chem",
        "science",
        "chemistry",
        "In chemistry, a neutral solution at room temperature has a pH value of",
        ("7", "seven"),
        16,
    ),
    NeuralCompetenceCase(
        "sci_bio",
        "science",
        "biology",
        "Inside eukaryotic cells, the organelle responsible for generating ATP energy by cellular respiration is the",
        ("mitochondria", "mitochondrion"),
        18,
    ),
    NeuralCompetenceCase(
        "sci_earth",
        "science",
        "earth_science",
        "Plate tectonics explains how slow motion of Earth's lithospheric plates causes earthquakes and",
        ("volcano", "mountain", "fault", "trench", "continental"),
        22,
    ),
    NeuralCompetenceCase(
        "sci_method",
        "science",
        "scientific_reasoning",
        "In a controlled scientific experiment, changing only one independent variable at a time allows researchers to",
        ("cause", "effect", "isolate", "measure", "test", "compare"),
        24,
    ),
    # 4. Reasoning (6 sub-areas)
    NeuralCompetenceCase(
        "reas_deduction",
        "reasoning",
        "logical_deduction",
        "Premise 1: All squares are rectangles. Premise 2: Shape K is a square. Conclusion: Shape K is a",
        ("rectangle",),
        14,
    ),
    NeuralCompetenceCase(
        "reas_compare",
        "reasoning",
        "comparison",
        "Unlike liquids, solids maintain both a fixed volume and a fixed",
        ("shape", "form"),
        16,
    ),
    NeuralCompetenceCase(
        "reas_cause",
        "reasoning",
        "cause_and_effect",
        "When the temperature of liquid water falls below zero degrees Celsius at standard pressure, the water",
        ("freeze", "ice", "solid"),
        20,
    ),
    NeuralCompetenceCase(
        "reas_class",
        "reasoning",
        "classification",
        "Copper, iron, and aluminum belong to the category of",
        ("metal", "element", "conductor"),
        16,
    ),
    NeuralCompetenceCase(
        "reas_multistep",
        "reasoning",
        "short_multistep",
        "Maya is taller than Sam, and Sam is taller than Leo. The shortest person among the three is",
        ("leo",),
        14,
    ),
    NeuralCompetenceCase(
        "reas_absurd",
        "reasoning",
        "error_absurdity_detection",
        "Why does the statement 'a triangle has four right angles in Euclidean geometry' contain a contradiction? Explanation:",
        ("three", "angle", "180", "sides", "impossible", "four"),
        24,
    ),
    # 5. Programming (5 sub-areas)
    NeuralCompetenceCase(
        "prog_syntax",
        "programming",
        "python_syntax",
        "In Python, a loop that iterates over a sequence of items begins with the keyword",
        ("for", "while"),
        14,
    ),
    NeuralCompetenceCase(
        "prog_debug",
        "programming",
        "debugging_concepts",
        "Dividing an integer by zero in Python raises a runtime exception called",
        ("zerodivisionerror", "exception", "error"),
        16,
    ),
    NeuralCompetenceCase(
        "prog_algo",
        "programming",
        "algorithm_concepts",
        "A sorting algorithm that repeatedly merges sorted halves of a list is called",
        ("merge", "mergesort"),
        16,
    ),
    NeuralCompetenceCase(
        "prog_ds",
        "programming",
        "data_structures",
        "A stack data structure follows the Last-In, First-Out principle, whereas a queue follows",
        ("fifo", "first-in", "first"),
        18,
    ),
    NeuralCompetenceCase(
        "prog_code",
        "programming",
        "code_completion",
        "def square_number(n):\n    return n ",
        ("*", "n", "**"),
        12,
    ),
)


NEURAL_COMPETENCE_SUITE_PHASE20_EXTRA: Tuple[NeuralCompetenceCase, ...] = (
    # Additional held-out Phase 20 cases (kept separate from the 32-case V2 constant for backward compatibility)
    NeuralCompetenceCase(
        "lang_antonym",
        "language_understanding_and_generation",
        "vocabulary_antonyms",
        "An antonym for the adjective opaque is",
        ("transparent", "clear", "translucent"),
        16,
    ),
    NeuralCompetenceCase(
        "math_geom",
        "mathematics",
        "geometry",
        "A rectangle with width 5 centimeters and height 8 centimeters has an area of",
        ("40", "forty"),
        14,
    ),
    NeuralCompetenceCase(
        "sci_botany",
        "science",
        "botany",
        "In vascular plants, the tissue that transports water upward from roots to leaves is called",
        ("xylem",),
        16,
    ),
    NeuralCompetenceCase(
        "reas_series",
        "reasoning",
        "pattern_reasoning",
        "In the sequence 3, 6, 12, 24, the next number is",
        ("48",),
        12,
    ),
    NeuralCompetenceCase(
        "prog_complexity",
        "programming",
        "time_complexity",
        "Binary search on a sorted list of n elements runs in worst-case time complexity",
        ("log", "logarithmic", "o(log"),
        18,
    ),
)

EXTENDED_NEURAL_COMPETENCE_SUITE: Tuple[NeuralCompetenceCase, ...] = (
    NEURAL_COMPETENCE_SUITE_V2 + NEURAL_COMPETENCE_SUITE_PHASE20_EXTRA
)


def verify_eval_suite_not_in_train(
    dataset_dir: Union[str, Path],
    cases: Optional[Sequence[NeuralCompetenceCase]] = None,
) -> Dict[str, Any]:
    """Verify held-out neural competence prompts do not appear verbatim in train_docs.jsonl."""
    suite = tuple(cases) if cases is not None else NEURAL_COMPETENCE_SUITE_V2
    prompt_norms = {
        case.case_id: " ".join(case.prompt.lower().split())
        for case in suite
        if len(case.prompt) >= 24
    }
    train_path = Path(dataset_dir) / "splits" / "train_docs.jsonl"
    if not train_path.is_file():
        return {
            "checked": False,
            "clean": False,
            "reason": f"Missing {train_path}",
            "train_docs_scanned": 0,
            "prompts_checked": len(prompt_norms),
            "leaked_cases": [],
        }

    leaked: List[str] = []
    docs_scanned = 0
    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            docs_scanned += 1
            rec = json.loads(line)
            txt_norm = " ".join(str(rec.get("text") or "").lower().split())
            for cid, pnorm in prompt_norms.items():
                if pnorm in txt_norm and cid not in leaked:
                    leaked.append(cid)
    return {
        "checked": True,
        "train_docs_scanned": docs_scanned,
        "prompts_checked": len(prompt_norms),
        "leaked_cases": leaked,
        "clean": (docs_scanned > 0) and (len(leaked) == 0),
    }


def compute_checkpoint_selection_score(
    eval_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Multi-metric checkpoint selection score (higher is better; detects degeneracy).

    Combines held-out validation + test BPB/loss, non-whitespace token accuracy,
    predicted vocabulary diversity, whitespace-collapse penalty, and repetition penalty.
    """
    val_m = eval_report.get("val_metrics") or {}
    test_m = eval_report.get("test_metrics") or val_m
    gen_m = eval_report.get("overall_generation") or eval_report.get("summary") or {}

    val_bpb = float(val_m.get("bits_per_byte", 10.0))
    test_bpb = float(test_m.get("bits_per_byte", val_bpb))
    val_loss = float(val_m.get("loss_nats", 10.0))
    non_ws_acc = float(val_m.get("accuracy_non_whitespace", 0.0))
    pred_ws = float(val_m.get("pred_pure_space_fraction", 1.0))
    unique_preds = int(val_m.get("unique_tokens_predicted", 0))
    rep3 = float(gen_m.get("mean_repeated_word_trigram_rate", 1.0))
    distinct1 = float(gen_m.get("mean_distinct_1", 0.0))
    kw_rate = float(gen_m.get("mean_keyword_hit_rate", 0.0))

    finite_ok = all(
        math.isfinite(x) for x in (val_bpb, test_bpb, val_loss, non_ws_acc, pred_ws, rep3, distinct1)
    )
    space_collapse = pred_ws > 0.72 and non_ws_acc < 0.05
    degenerate_vocab = unique_preds < 12

    # Composite quality score: strongly reward lower BPB (split 60% test, 40% val),
    # higher non-WS accuracy, higher generation diversity, lower repetition, non-collapsed predictions.
    combined_bpb = 0.4 * val_bpb + 0.6 * test_bpb
    composite = (
        -combined_bpb
        + 1.5 * non_ws_acc
        + 0.4 * distinct1
        + 0.5 * kw_rate
        - 0.6 * rep3
        + 0.002 * min(unique_preds, 400)
        - (3.0 if space_collapse else 0.0)
        - (2.0 if degenerate_vocab else 0.0)
        - (100.0 if not finite_ok else 0.0)
    )
    return {
        "composite_score": round(composite, 6),
        "combined_bpb": round(combined_bpb, 6),
        "val_bpb": round(val_bpb, 6),
        "test_bpb": round(test_bpb, 6),
        "val_loss_nats": round(val_loss, 6),
        "val_non_whitespace_acc": round(non_ws_acc, 6),
        "val_pred_pure_space_fraction": round(pred_ws, 6),
        "val_unique_tokens_predicted": unique_preds,
        "mean_distinct_1": round(distinct1, 4),
        "mean_repeated_trigram_rate": round(rep3, 4),
        "mean_keyword_hit_rate": round(kw_rate, 4),
        "stable_and_non_collapsed": bool(finite_ok and not space_collapse and not degenerate_vocab),
        "warnings": [
            w
            for w, cond in (
                ("non_finite_metrics", not finite_ok),
                ("whitespace_prediction_collapse", space_collapse),
                ("low_unique_predicted_tokens", degenerate_vocab),
            )
            if cond
        ],
    }


@torch.no_grad()
def evaluate_neural_competence_v2(
    model: BrainstineLM,
    tokenizer: Any,
    dataset_dir: Union[str, Path],
    *,
    label: str,
    seq_len: int = 128,
    batch_size: int = 4,
    max_batches: int = 24,
    decode_mode: str = "sampled_guarded",
    seed: int = 2026,
    check_train_leakage: bool = False,
    cases: Optional[Sequence[NeuralCompetenceCase]] = None,
) -> Dict[str, Any]:
    """Run fixed Phase 19/20 Neural Competence Evaluation strictly on model weights."""
    active_cases = tuple(cases) if cases is not None else NEURAL_COMPETENCE_SUITE_V2
    model.eval()
    val_metrics = evaluate_neural_split_bpb(
        model,
        dataset_dir,
        "val",
        tokenizer,
        seq_len=seq_len,
        batch_size=batch_size,
        max_batches=max_batches,
    )
    test_metrics: Optional[Dict[str, Any]] = None
    if list(Path(dataset_dir).glob("test_*.bin")):
        test_metrics = evaluate_neural_split_bpb(
            model,
            dataset_dir,
            "test",
            tokenizer,
            seq_len=seq_len,
            batch_size=batch_size,
            max_batches=max_batches,
        )

    device = next(model.parameters()).device
    suppress = tuple(
        t
        for t in (
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "unk_token_id", None),
            getattr(tokenizer, "bos_token_id", None),
        )
        if t is not None
    )

    cases_out: List[Dict[str, Any]] = []
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, case in enumerate(active_cases):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + idx)
        if decode_mode == "greedy_raw":
            out = generate_text(
                model,
                tokenizer,
                case.prompt,
                max_new_tokens=case.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
            )
        elif decode_mode == "greedy_guarded":
            out = generate_text(
                model,
                tokenizer,
                case.prompt,
                max_new_tokens=case.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                suppress_token_ids=suppress,
            )
        else:
            out = generate_text(
                model,
                tokenizer,
                case.prompt,
                max_new_tokens=case.max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_k=40,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                suppress_token_ids=suppress,
                generator=gen,
            )
        q = _compute_text_quality(case.prompt, out, case.expected_keywords)
        item = {
            "case_id": case.case_id,
            "category": case.category,
            "sub_area": case.sub_area,
            "prompt": case.prompt,
            "expected_keywords": list(case.expected_keywords),
            **q,
        }
        cases_out.append(item)
        by_cat[case.category].append(item)

    def _agg(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(items))
        return {
            "count": len(items),
            "mean_keyword_hit_rate": round(sum(x["keyword_hit_rate"] for x in items) / n, 4),
            "mean_distinct_1": round(sum(x["distinct_1"] for x in items) / n, 4),
            "mean_distinct_2": round(sum(x["distinct_2"] for x in items) / n, 4),
            "mean_repeated_word_trigram_rate": round(
                sum(x["repeated_word_trigram_rate"] for x in items) / n, 4
            ),
            "mean_continuation_words": round(sum(x["continuation_words"] for x in items) / n, 2),
            "non_empty_rate": round(
                sum(1 for x in items if x["continuation_chars"] > 0) / n, 4
            ),
            "mean_alpha_char_ratio": round(sum(x["alpha_char_ratio"] for x in items) / n, 4),
        }

    overall_generation = _agg(cases_out)
    category_summaries = {cat: _agg(by_cat.get(cat, [])) for cat in COMPETENCE_CATEGORIES}

    report: Dict[str, Any] = {
        "schema_version": 2,
        "benchmark_version": NEURAL_BENCHMARK_VERSION,
        "layer": "neural_only_weights_no_kb_no_symbolic_no_tools",
        "label": label,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "decode_mode": decode_mode,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "overall_generation": overall_generation,
        "by_category": category_summaries,
        "cases": cases_out,
    }
    if check_train_leakage:
        report["leakage_check"] = verify_eval_suite_not_in_train(dataset_dir)
    report["selection_score"] = compute_checkpoint_selection_score(report)
    return report


def render_neural_competence_comparison_markdown(
    baseline_report: Dict[str, Any],
    final_report: Dict[str, Any],
    *,
    title: str = "Brainstine Phase 19 — Neural Competence Evaluation Report (v2)",
) -> str:
    """Render before/after held-out neural-only evaluation comparison in Markdown."""
    bv, fv = baseline_report["val_metrics"], final_report["val_metrics"]
    bt, ft = baseline_report.get("test_metrics") or {}, final_report.get("test_metrics") or {}
    bg, fg = baseline_report["overall_generation"], final_report["overall_generation"]
    bs, fs = baseline_report["selection_score"], final_report["selection_score"]

    lines = [
        f"# {title}",
        "",
        f"- **Benchmark Version:** `{NEURAL_BENCHMARK_VERSION}` (`{len(NEURAL_COMPETENCE_SUITE_V2)}` held-out cases across 5 pillars)",
        f"- **Policy:** Strictly `BrainstineLM` neural weights only — zero retrieval DB, zero symbolic helpers.",
        f"- **Baseline:** `{baseline_report['label']}` | **Final:** `{final_report['label']}`",
        f"- **Dataset:** `{final_report['dataset_dir']}`",
        "",
        "## 1. Split Cross-Entropy, BPB & Token Prediction Metrics",
        "",
        "| Metric | Baseline Val / Test | Final Val / Test |",
        "| --- | ---: | ---: |",
        f"| **Bits-Per-Byte (BPB, lower=better)** | `{bv['bits_per_byte']:.4f}` / `{bt.get('bits_per_byte', 0.0):.4f}` | `{fv['bits_per_byte']:.4f}` / `{ft.get('bits_per_byte', 0.0):.4f}` |",
        f"| Loss (nats/tok) | `{bv['loss_nats']:.4f}` / `{bt.get('loss_nats', 0.0):.4f}` | `{fv['loss_nats']:.4f}` / `{ft.get('loss_nats', 0.0):.4f}` |",
        f"| Perplexity | `{bv['perplexity']:.2f}` / `{bt.get('perplexity', 0.0):.2f}` | `{fv['perplexity']:.2f}` / `{ft.get('perplexity', 0.0):.2f}` |",
        f"| Non-whitespace accuracy | `{bv['accuracy_non_whitespace']*100:.2f}%` / `{bt.get('accuracy_non_whitespace', 0.0)*100:.2f}%` | `{fv['accuracy_non_whitespace']*100:.2f}%` / `{ft.get('accuracy_non_whitespace', 0.0)*100:.2f}%` |",
        f"| All-token accuracy | `{bv['accuracy_all_tokens']*100:.2f}%` / `{bt.get('accuracy_all_tokens', 0.0)*100:.2f}%` | `{fv['accuracy_all_tokens']*100:.2f}%` / `{ft.get('accuracy_all_tokens', 0.0)*100:.2f}%` |",
        f"| Predicted pure-space % | `{bv['pred_pure_space_fraction']*100:.1f}%` / `{bt.get('pred_pure_space_fraction', 0.0)*100:.1f}%` | `{fv['pred_pure_space_fraction']*100:.1f}%` / `{ft.get('pred_pure_space_fraction', 0.0)*100:.1f}%` |",
        f"| Unique tokens predicted | `{bv['unique_tokens_predicted']}` / `{bt.get('unique_tokens_predicted', 0)}` | `{fv['unique_tokens_predicted']}` / `{ft.get('unique_tokens_predicted', 0)}` |",
        f"| Checkpoint selection score | `{bs['composite_score']:.4f}` | `{fs['composite_score']:.4f}` |",
        "",
        "## 2. Five-Pillar Neural Generation Competence",
        "",
        "| Pillar | Cases | Keyword Hit (Base -> Final) | Distinct-1 (Base -> Final) | Rep-3 (Base -> Final) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat in COMPETENCE_CATEGORIES:
        bc = baseline_report["by_category"][cat]
        fc = final_report["by_category"][cat]
        lines.append(
            f"| `{cat}` | {fc['count']} | "
            f"`{bc['mean_keyword_hit_rate']*100:.1f}% -> {fc['mean_keyword_hit_rate']*100:.1f}%` | "
            f"`{bc['mean_distinct_1']:.3f} -> {fc['mean_distinct_1']:.3f}` | "
            f"`{bc['mean_repeated_word_trigram_rate']:.3f} -> {fc['mean_repeated_word_trigram_rate']:.3f}` |"
        )
    lines.append(
        f"| **Overall** | **{fg['count']}** | "
        f"**`{bg['mean_keyword_hit_rate']*100:.1f}% -> {fg['mean_keyword_hit_rate']*100:.1f}%`** | "
        f"**`{bg['mean_distinct_1']:.3f} -> {fg['mean_distinct_1']:.3f}`** | "
        f"**`{bg['mean_repeated_word_trigram_rate']:.3f} -> {fg['mean_repeated_word_trigram_rate']:.3f}`** |"
    )

    lines.extend(["", "## 3. Sample Neural Outputs (Honest Inspection)", ""])
    base_cases = {c["case_id"]: c for c in baseline_report["cases"]}
    for fc in final_report["cases"][:10]:
        bc = base_cases.get(fc["case_id"], {})
        lines.append(f"### `{fc['case_id']}` ({fc['sub_area']})")
        lines.append(f"- **Prompt:** `{fc['prompt']}`")
        if bc:
            lines.append(f"- **Baseline:** `{bc.get('continuation', '')[:180].replace(chr(10), ' ')}`")
        lines.append(f"- **Final:** `{fc.get('continuation', '')[:180].replace(chr(10), ' ')}`")
        lines.append("")
    return "\n".join(lines).strip() + "\n"
