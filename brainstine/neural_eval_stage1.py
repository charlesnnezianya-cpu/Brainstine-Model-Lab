"""Strict Neural-Only Intelligence Evaluation Suite (v2 — Breakthrough Edition).

Evaluates Brainstine neural checkpoints strictly WITHOUT retrieval, symbolic
solvers, hardcoded answers, or external LLMs:
  - 8 held-out categories (25 probes): language_understanding, mathematics,
    science, reasoning, programming, instruction_following, general_knowledge,
    and grammar_structure
  - Separates combined loss from standalone whitespace-token inflation:
      * heldout_reference_loss / ppl (all tokens)
      * heldout_space_only_loss (pure space token, if tokenizer emits one)
      * heldout_non_space_loss / non_space_ppl (real word/subword tokens)
  - Side-by-side decoding comparison:
      * greedy (temperature=0.0, no penalties)
      * controlled (temperature=0.8, top_p=0.9, top_k=40, repetition_penalty=1.18,
                    no_repeat_ngram_size=3)
  - Explicit 4-level separation:
      1. Training-loss progress
      2. Held-out generalization
      3. Coherent generation quality
      4. Task competence
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class EvalPrompt:
    prompt_id: str
    category: str
    prompt: str
    expected_keywords: tuple[str, ...]
    reference_completion: str


# Strictly held-out original evaluation probes (never copied from Wikipedia training articles)
STAGE1_HELDOUT_PROBES: tuple[EvalPrompt, ...] = (
    # 1. Language understanding & coherent completion
    EvalPrompt("lang_1", "language_understanding", "Complete the sentence logically: When the sun sets behind the distant hills, the sky grows", ("dark", "night", "orange", "red", "dim", "twilight", "evening"), " dark and the stars gradually appear overhead."),
    EvalPrompt("lang_2", "language_understanding", "Complete the sentence logically: Reading books regularly helps students improve their", ("vocabulary", "reading", "writing", "knowledge", "comprehension", "skills"), " vocabulary and comprehension skills over time."),
    EvalPrompt("lang_3", "language_understanding", "A synonym for the word rapid is", ("fast", "quick", "swift", "speedy"), " fast or quick."),
    # 2. Basic & intermediate mathematics
    EvalPrompt("math_1", "mathematics", "Question: What is 17 plus 25? Answer:", ("42",), " 42."),
    EvalPrompt("math_2", "mathematics", "Question: Solve for x if 3x + 6 = 21. Answer: x =", ("5",), " 5."),
    EvalPrompt("math_3", "mathematics", "Question: What is the derivative of x^2 with respect to x? Answer:", ("2x", "2*x"), " 2x."),
    # 3. Science & factual knowledge
    EvalPrompt("sci_1", "science", "Question: What gas do green plants absorb during photosynthesis? Answer:", ("carbon dioxide", "co2"), " Carbon dioxide."),
    EvalPrompt("sci_2", "science", "Question: What is the chemical symbol for water? Answer:", ("h2o",), " H2O."),
    EvalPrompt("sci_3", "science", "Question: What force keeps planets orbiting the Sun? Answer:", ("gravity", "gravitational"), " Gravity."),
    # 4. Logical & multi-step reasoning
    EvalPrompt("reas_1", "reasoning", "Premise: All mammals are warm-blooded. Premise: Whales are mammals. Conclusion: Whales are", ("warm-blooded", "warm blooded"), " warm-blooded."),
    EvalPrompt("reas_2", "reasoning", "If Alice is taller than Bob, and Bob is taller than Carol, the tallest person is", ("alice",), " Alice."),
    EvalPrompt("reas_3", "reasoning", "A jar has 10 red marbles and 0 blue marbles. Picking one at random must give a", ("red",), " red marble."),
    # 5. Programming & code understanding
    EvalPrompt("prog_1", "programming", "In Python, the keyword used to define a function is", ("def",), " def."),
    EvalPrompt("prog_2", "programming", "What does print(2 + 3 * 4) output in Python? Output:", ("14",), " 14."),
    EvalPrompt("prog_3", "programming", "A loop that iterates while a condition remains true uses the keyword", ("while",), " while."),
    # 6. Instruction following
    EvalPrompt("inst_1", "instruction_following", "Instruction: Reply with only the color of a clear daytime sky. Response:", ("blue",), " Blue"),
    EvalPrompt("inst_2", "instruction_following", "Instruction: Repeat the single word apple. Response:", ("apple",), " apple"),
    EvalPrompt("inst_3", "instruction_following", "Instruction: Answer yes or no. Is ice frozen water? Response:", ("yes",), " Yes"),
    # 7. General knowledge & explanation
    EvalPrompt("gen_1", "general_knowledge", "Question: Which ocean is the largest on Earth? Answer:", ("pacific",), " The Pacific Ocean."),
    EvalPrompt("gen_2", "general_knowledge", "Question: How many continents are commonly recognized on Earth? Answer:", ("seven", "7"), " Seven."),
    EvalPrompt("gen_3", "general_knowledge", "Question: In what season do deciduous trees usually shed their leaves? Answer:", ("autumn", "fall"), " Autumn."),
    # 8. Grammar & sentence structure
    EvalPrompt("gram_1", "grammar_structure", "The children plays outside every afternoon. Corrected sentence: The children", ("play",), " play outside every afternoon."),
    EvalPrompt("gram_2", "grammar_structure", "Yesterday she go to the library. Past tense verb: Yesterday she", ("went",), " went to the library."),
    EvalPrompt("gram_3", "grammar_structure", "One mouse, two", ("mice",), " mice."),
    EvalPrompt("gram_4", "grammar_structure", "An apple and a", ("pear", "banana", "orange", "book", "cup", "cat", "dog", "tree", "hat"), " banana."),
)


def _detect_standalone_space_id(tokenizer: Any) -> Optional[int]:
    """Return the token ID if the tokenizer encodes a single space as a standalone token."""
    try:
        ids = tokenizer.encode(" ", add_bos=False, add_eos=False)
        if len(ids) == 1 and tokenizer.decode([ids[0]]) == " ":
            return int(ids[0])
    except Exception:
        return None
    return None


def _compute_text_quality_metrics(text: str) -> Dict[str, float]:
    tokens = text.split()
    if not tokens:
        return {"distinct_token_ratio": 0.0, "repetition_3gram_rate": 0.0, "non_empty": 0.0, "word_count": 0.0}
    distinct_ratio = len(set(t.lower() for t in tokens)) / float(len(tokens))
    if len(tokens) >= 3:
        tris = [tuple(t.lower() for t in tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        rep3 = 1.0 - (len(set(tris)) / float(len(tris)))
    else:
        rep3 = 0.0
    return {
        "distinct_token_ratio": round(distinct_ratio, 4),
        "repetition_3gram_rate": round(rep3, 4),
        "non_empty": 1.0,
        "word_count": float(len(tokens)),
    }


def _generate_with_mode(
    model: nn.Module,
    prompt_ids: List[int],
    max_new: int,
    device: torch.device,
    ctx_len: int,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    stop_on_eos: bool = True,
) -> List[int]:
    tail = prompt_ids[-(ctx_len - max_new) :]
    if hasattr(model, "generate"):
        inp = torch.tensor([tail], dtype=torch.long, device=device)
        try:
            out = model.generate(
                inp,
                max_new_tokens=max_new,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                stop_on_eos=stop_on_eos,
            )
        except TypeError:
            out = model.generate(inp, max_new_tokens=max_new, temperature=temperature)
        return out[0, inp.shape[1] :].tolist()
    from .frontier_lm import _sample_next_token
    model.eval()
    seq = torch.tensor([list(tail)], dtype=torch.long, device=device)
    gen: List[int] = []
    eos_id = int(getattr(model.config, "eos_token_id", 3))
    with torch.no_grad():
        for _ in range(max_new):
            inp = seq[:, -ctx_len:]
            res = model(inp)
            logits = (res["logits"] if isinstance(res, dict) else res.logits)[:, -1, :]
            nxt_t = _sample_next_token(
                logits,
                seq,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            nxt = int(nxt_t.item())
            seq = torch.cat([seq, nxt_t], dim=1)
            gen.append(nxt)
            if stop_on_eos and nxt == eos_id:
                break
    return gen


def _generate_greedy(model: nn.Module, prompt_ids: List[int], max_new: int, device: torch.device, ctx_len: int) -> List[int]:
    return _generate_with_mode(
        model, prompt_ids, max_new, device, ctx_len,
        temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0, no_repeat_ngram_size=0, stop_on_eos=True,
    )


def evaluate_neural_only(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_label: str,
    max_new_tokens: int = 16,
    device: torch.device | None = None,
    controlled_seed: int = 1234,
    controlled_temperature: float = 0.8,
    controlled_top_p: float = 0.9,
    controlled_top_k: int = 40,
    controlled_repetition_penalty: float = 1.18,
    controlled_no_repeat_ngram_size: int = 3,
    train_loss_delta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Strict neural-only evaluation (ZERO retrieval/symbolic/external assistance)."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()
    ctx_len = int(getattr(model.config, "context_length", 128))
    pad_id = int(getattr(model.config, "pad_token_id", 0))
    space_id = _detect_standalone_space_id(tokenizer)

    total_nll = 0.0
    total_tokens = 0
    space_nll = 0.0
    space_tokens = 0
    word_nll = 0.0
    word_tokens = 0
    total_bytes = 0
    ws_correct = 0
    non_ws_total = 0
    pred_pure_space_count = 0
    all_pred_count = 0

    by_cat: Dict[str, Dict[str, Any]] = {}
    greedy_samples: List[Dict[str, Any]] = []
    controlled_samples: List[Dict[str, Any]] = []

    for p_idx, probe in enumerate(STAGE1_HELDOUT_PROBES):
        p_ids = tokenizer.encode(probe.prompt, add_bos=True, add_eos=False)
        r_ids = tokenizer.encode(probe.reference_completion, add_bos=False, add_eos=True)
        full = (p_ids + r_ids)[:ctx_len]
        p_len = min(len(p_ids), len(full) - 1)
        if p_len < 1 or len(full) <= p_len:
            continue

        inp = torch.tensor([full], dtype=torch.long, device=dev)
        with torch.no_grad():
            res = model(inp)
            logits = (res["logits"] if isinstance(res, dict) else res.logits)[0]  # (T, V)
        comp_logits = logits[p_len - 1 : len(full) - 1, :]
        comp_targets = inp[0, p_len : len(full)]

        per_tok = F.cross_entropy(comp_logits.float(), comp_targets, ignore_index=pad_id, reduction="none")
        valid_mask = comp_targets != pad_id
        n_comp = int(valid_mask.sum().item())
        probe_nll = float(per_tok[valid_mask].sum().item())
        total_nll += probe_nll
        total_tokens += n_comp
        total_bytes += len(probe.reference_completion.encode("utf-8"))

        if space_id is not None:
            sp_mask = comp_targets == space_id
            wd_mask = valid_mask & (~sp_mask)
            if sp_mask.any():
                space_nll += float(per_tok[sp_mask].sum().item())
                space_tokens += int(sp_mask.sum().item())
            if wd_mask.any():
                word_nll += float(per_tok[wd_mask].sum().item())
                word_tokens += int(wd_mask.sum().item())
        else:
            word_nll += probe_nll
            word_tokens += n_comp

        preds = comp_logits.argmax(dim=-1).tolist()
        targs = comp_targets.tolist()
        for pr, tg in zip(preds, targs):
            if tg == pad_id:
                continue
            all_pred_count += 1
            decoded_p = tokenizer.decode([pr]) if hasattr(tokenizer, "decode") else ""
            if decoded_p == " ":
                pred_pure_space_count += 1
            decoded_t = tokenizer.decode([tg]) if hasattr(tokenizer, "decode") else ""
            if decoded_t.strip():
                non_ws_total += 1
                if pr == tg:
                    ws_correct += 1

        # Greedy decoding (deterministic baseline)
        g_ids = _generate_with_mode(
            model, p_ids, max_new_tokens, dev, ctx_len,
            temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0, no_repeat_ngram_size=0, stop_on_eos=True,
        )
        g_text = tokenizer.decode(g_ids) if hasattr(tokenizer, "decode") else ""
        gq = _compute_text_quality_metrics(g_text)
        g_hit = any(kw in g_text.lower() for kw in probe.expected_keywords)

        # Controlled decoding (deterministic seed per probe for reproducibility)
        torch.manual_seed(controlled_seed + p_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(controlled_seed + p_idx)
        c_ids = _generate_with_mode(
            model, p_ids, max_new_tokens, dev, ctx_len,
            temperature=controlled_temperature,
            top_k=controlled_top_k,
            top_p=controlled_top_p,
            repetition_penalty=controlled_repetition_penalty,
            no_repeat_ngram_size=controlled_no_repeat_ngram_size,
            stop_on_eos=True,
        )
        c_text = tokenizer.decode(c_ids) if hasattr(tokenizer, "decode") else ""
        cq = _compute_text_quality_metrics(c_text)
        c_hit = any(kw in c_text.lower() for kw in probe.expected_keywords)

        cat_bucket = by_cat.setdefault(
            probe.category,
            {
                "probes": 0, "keyword_hits": 0, "controlled_hits": 0,
                "avg_distinct": [], "avg_rep3": [],
                "ctrl_distinct": [], "ctrl_rep3": [],
                "nll_sum": 0.0, "tok_sum": 0,
            },
        )
        cat_bucket["probes"] += 1
        cat_bucket["keyword_hits"] += int(g_hit)
        cat_bucket["controlled_hits"] += int(c_hit)
        cat_bucket["avg_distinct"].append(gq["distinct_token_ratio"])
        cat_bucket["avg_rep3"].append(gq["repetition_3gram_rate"])
        cat_bucket["ctrl_distinct"].append(cq["distinct_token_ratio"])
        cat_bucket["ctrl_rep3"].append(cq["repetition_3gram_rate"])
        cat_bucket["nll_sum"] += probe_nll
        cat_bucket["tok_sum"] += n_comp

        greedy_samples.append(
            {
                "prompt_id": probe.prompt_id,
                "category": probe.category,
                "prompt": probe.prompt,
                "expected_keywords": list(probe.expected_keywords),
                "generated_text": g_text,
                "keyword_hit": g_hit,
                "distinct_token_ratio": gq["distinct_token_ratio"],
                "repetition_3gram_rate": gq["repetition_3gram_rate"],
            }
        )
        controlled_samples.append(
            {
                "prompt_id": probe.prompt_id,
                "category": probe.category,
                "prompt": probe.prompt,
                "expected_keywords": list(probe.expected_keywords),
                "generated_text": c_text,
                "keyword_hit": c_hit,
                "distinct_token_ratio": cq["distinct_token_ratio"],
                "repetition_3gram_rate": cq["repetition_3gram_rate"],
            }
        )

    mean_nll = total_nll / float(max(1, total_tokens))
    sp_mean = (space_nll / float(space_tokens)) if space_tokens > 0 else None
    wd_mean = (word_nll / float(max(1, word_tokens))) if word_tokens > 0 else None
    bpb = (total_nll / math.log(2.0)) / float(max(1, total_bytes))

    cat_summary: Dict[str, Dict[str, Any]] = {}
    for cat, cb in by_cat.items():
        c_nll = cb["nll_sum"] / float(max(1, cb["tok_sum"]))
        cat_summary[cat] = {
            "probes": cb["probes"],
            "task_accuracy": round(cb["keyword_hits"] / float(max(1, cb["probes"])), 4),
            "controlled_task_accuracy": round(cb["controlled_hits"] / float(max(1, cb["probes"])), 4),
            "ref_loss": round(c_nll, 4),
            "ref_ppl": round(math.exp(min(20.0, c_nll)), 2),
            "distinct_token_ratio": round(sum(cb["avg_distinct"]) / max(1, len(cb["avg_distinct"])), 4),
            "repetition_3gram_rate": round(sum(cb["avg_rep3"]) / max(1, len(cb["avg_rep3"])), 4),
            "controlled_distinct_token_ratio": round(sum(cb["ctrl_distinct"]) / max(1, len(cb["ctrl_distinct"])), 4),
            "controlled_repetition_3gram_rate": round(sum(cb["ctrl_rep3"]) / max(1, len(cb["ctrl_rep3"])), 4),
        }

    n_s = max(1, len(greedy_samples))
    g_hits = sum(1 for s in greedy_samples if s["keyword_hit"])
    c_hits = sum(1 for s in controlled_samples if s["keyword_hit"])
    g_dist = round(sum(s["distinct_token_ratio"] for s in greedy_samples) / n_s, 4)
    g_rep3 = round(sum(s["repetition_3gram_rate"] for s in greedy_samples) / n_s, 4)
    c_dist = round(sum(s["distinct_token_ratio"] for s in controlled_samples) / n_s, 4)
    c_rep3 = round(sum(s["repetition_3gram_rate"] for s in controlled_samples) / n_s, 4)
    g_acc = round(g_hits / float(n_s), 4)
    c_acc = round(c_hits / float(n_s), 4)
    non_ws_acc = round(ws_correct / float(max(1, non_ws_total)), 4)

    return {
        "eval_version": "brainstine_neural_only_v2",
        "model_label": model_label,
        "tokenizer_standalone_space_id": space_id,
        "external_assistance": "NONE (zero retrieval, zero symbolic, zero external LLM)",
        "probes_evaluated": len(greedy_samples),
        "heldout_reference_loss": round(mean_nll, 4),
        "heldout_reference_ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "heldout_space_only_loss": round(sp_mean, 4) if sp_mean is not None else None,
        "heldout_non_space_loss": round(wd_mean, 4) if wd_mean is not None else None,
        "heldout_non_space_ppl": round(math.exp(min(20.0, wd_mean)), 3) if wd_mean is not None else None,
        "heldout_space_fraction": round(space_tokens / float(max(1, total_tokens)), 4),
        "predicted_pure_space_rate": round(pred_pure_space_count / float(max(1, all_pred_count)), 4),
        "bits_per_byte": round(bpb, 4),
        "non_whitespace_token_accuracy": non_ws_acc,
        "overall_task_keyword_accuracy": g_acc,
        "avg_distinct_token_ratio": g_dist,
        "avg_repetition_3gram_rate": g_rep3,
        "controlled_decoding_config": {
            "seed": controlled_seed,
            "temperature": controlled_temperature,
            "top_p": controlled_top_p,
            "top_k": controlled_top_k,
            "repetition_penalty": controlled_repetition_penalty,
            "no_repeat_ngram_size": controlled_no_repeat_ngram_size,
        },
        "controlled_overall_task_keyword_accuracy": c_acc,
        "controlled_avg_distinct_token_ratio": c_dist,
        "controlled_avg_repetition_3gram_rate": c_rep3,
        "four_level_assessment": {
            "level_1_training_loss_progress": train_loss_delta or {"note": "See train_summary.json"},
            "level_2_heldout_generalization": {
                "all_tokens_loss": round(mean_nll, 4),
                "space_only_loss": round(sp_mean, 4) if sp_mean is not None else None,
                "non_space_word_loss": round(wd_mean, 4) if wd_mean is not None else None,
                "non_space_word_ppl": round(math.exp(min(20.0, wd_mean)), 3) if wd_mean is not None else None,
                "bits_per_byte": round(bpb, 4),
                "interpretation": "Lower non-space word loss & BPB measure genuine token prediction independent of standalone space inflation.",
            },
            "level_3_coherent_generation": {
                "greedy_distinct_ratio": g_dist,
                "greedy_repetition_3gram_rate": g_rep3,
                "controlled_distinct_ratio": c_dist,
                "controlled_repetition_3gram_rate": c_rep3,
                "interpretation": "Higher distinct ratio & lower 3-gram repetition reflect decoding diversity; human review of verbatim samples is mandatory for true coherence.",
            },
            "level_4_task_competence": {
                "non_whitespace_token_accuracy": non_ws_acc,
                "greedy_keyword_accuracy": g_acc,
                "controlled_keyword_accuracy": c_acc,
                "demonstrates_general_intelligence": False,
            },
        },
        "by_category": cat_summary,
        "generated_samples": greedy_samples,
        "controlled_samples": controlled_samples,
        "human_review_note": (
            "Keyword hit accuracy and distinct/repetition ratios are lower-level proxies; "
            "human review of verbatim greedy and controlled samples is required to confirm "
            "genuine grammar, coherence, and factual correctness."
        ),
    }


def save_eval_dataset(output_path: Union[str, Path]) -> Path:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = [
        {
            "prompt_id": x.prompt_id,
            "category": x.category,
            "prompt": x.prompt,
            "expected_keywords": list(x.expected_keywords),
            "reference_completion": x.reference_completion,
        }
        for x in STAGE1_HELDOUT_PROBES
    ]
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return p
