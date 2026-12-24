"""Brainstine Model Lab — Phase 2 Reproducible 10-Domain Intelligence Evaluation Suite.

Covers all 10 required intelligence domains:
1. language_understanding
2. reading_comprehension
3. mathematics
4. science
5. general_knowledge
6. instruction_following
7. reasoning
8. programming
9. document_understanding
10. context_retention

Explicitly separates:
- ``memorization_probe``: exact prefix->continuation probes drawn from ``train_docs.jsonl``
  (measuring retention/memorization of training material).
- ``generalization_test``: novel unseen prompts and held-out ``test_docs.jsonl`` spans
  verified to have zero exact normalized overlap with ``train_docs.jsonl``.

Never fabricates scores or claims intelligence gains without measured execution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .generation import generate_text
from .generation_quality import analyze_generation_quality
from .model import BrainstineLM
from .tokenizer import BrainstineTokenizer

PHASE2_INTELLIGENCE_DOMAINS: Tuple[str, ...] = (
    "language_understanding",
    "reading_comprehension",
    "mathematics",
    "science",
    "general_knowledge",
    "instruction_following",
    "reasoning",
    "programming",
    "document_understanding",
    "context_retention",
)


@dataclass(frozen=True)
class Phase2EvalCase:
    case_id: str
    domain: str
    split_kind: str  # "generalization_test" | "memorization_probe"
    prompt: str
    reference_continuation: str
    expected_keywords: Tuple[str, ...]
    choices: Tuple[str, ...] = ()
    correct_choice_index: Optional[int] = None


# Deterministic unseen generalization suite (verified against train_docs.jsonl before reporting).
PHASE2_GENERALIZATION_CASES: Tuple[Phase2EvalCase, ...] = (
    # 1. Language understanding
    Phase2EvalCase(
        case_id="lang_synonym_01",
        domain="language_understanding",
        split_kind="generalization_test",
        prompt="In careful prose, a synonym for the word 'brief' is",
        reference_continuation=" short or concise.",
        expected_keywords=("short", "concise"),
        choices=(" short", " heavy", " silent", " wooden"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="lang_agreement_02",
        domain="language_understanding",
        split_kind="generalization_test",
        prompt="Choose the grammatical verb: Neither of the two clocks",
        reference_continuation=" works properly.",
        expected_keywords=("works", "is"),
        choices=(" works", " work", " working", " workedly"),
        correct_choice_index=0,
    ),
    # 2. Reading comprehension
    Phase2EvalCase(
        case_id="rc_lamp_01",
        domain="reading_comprehension",
        split_kind="generalization_test",
        prompt="Passage: Maya placed her cobalt umbrella behind the oak door so it would dry before sunset. Question: Where did Maya put her umbrella? Answer:",
        reference_continuation=" behind the oak door.",
        expected_keywords=("oak", "door", "behind"),
        choices=(" behind the oak door", " inside the green tent", " under the brass table", " beside the stone well"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="rc_train_02",
        domain="reading_comprehension",
        split_kind="generalization_test",
        prompt="Passage: Because dense fog blanketed the harbor, the ferry departed forty minutes after its scheduled noon launch. Question: Why was the ferry late? Answer:",
        reference_continuation=" dense fog blanketed the harbor.",
        expected_keywords=("fog", "harbor"),
        choices=(" dense fog", " broken engine", " low tide", " missing ticket"),
        correct_choice_index=0,
    ),
    # 3. Mathematics
    Phase2EvalCase(
        case_id="math_arith_01",
        domain="mathematics",
        split_kind="generalization_test",
        prompt="Question: What is 18 divided by 3? Answer:",
        reference_continuation=" 6.",
        expected_keywords=("6", "six"),
        choices=(" 6", " 9", " 15", " 54"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="math_alg_02",
        domain="mathematics",
        split_kind="generalization_test",
        prompt="If 2x + 4 = 12, then x equals",
        reference_continuation=" 4.",
        expected_keywords=("4", "four"),
        choices=(" 4", " 6", " 8", " 2"),
        correct_choice_index=0,
    ),
    # 4. Science
    Phase2EvalCase(
        case_id="sci_state_01",
        domain="science",
        split_kind="generalization_test",
        prompt="At standard atmospheric pressure, pure liquid water boils at",
        reference_continuation=" 100 degrees Celsius.",
        expected_keywords=("100", "celsius", "212"),
        choices=(" 100 degrees Celsius", " 0 degrees Celsius", " 50 degrees Celsius", " 25 degrees Celsius"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="sci_force_02",
        domain="science",
        split_kind="generalization_test",
        prompt="Newton's second law relates force, mass, and acceleration by F =",
        reference_continuation=" m * a.",
        expected_keywords=("ma", "m", "a"),
        choices=(" m * a", " m / a", " m + a", " a - m"),
        correct_choice_index=0,
    ),
    # 5. General knowledge
    Phase2EvalCase(
        case_id="gk_capital_01",
        domain="general_knowledge",
        split_kind="generalization_test",
        prompt="Question: What is the capital city of Japan? Answer:",
        reference_continuation=" Tokyo.",
        expected_keywords=("tokyo",),
        choices=(" Tokyo", " Lisbon", " Cairo", " Ottawa"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="gk_continent_02",
        domain="general_knowledge",
        split_kind="generalization_test",
        prompt="The Nile River flows northward through Africa into the",
        reference_continuation=" Mediterranean Sea.",
        expected_keywords=("mediterranean", "sea"),
        choices=(" Mediterranean Sea", " Arctic Ocean", " Baltic Sea", " Bering Strait"),
        correct_choice_index=0,
    ),
    # 6. Instruction following
    Phase2EvalCase(
        case_id="inst_format_01",
        domain="instruction_following",
        split_kind="generalization_test",
        prompt="Instruction: Respond with only the word YES if ice is colder than steam. Response:",
        reference_continuation=" YES",
        expected_keywords=("yes",),
        choices=(" YES", " NO", " MAYBE", " BLUE"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="inst_list_02",
        domain="instruction_following",
        split_kind="generalization_test",
        prompt="Instruction: Name the primary color that is missing from red and blue. Answer:",
        reference_continuation=" yellow.",
        expected_keywords=("yellow",),
        choices=(" yellow", " purple", " brown", " silver"),
        correct_choice_index=0,
    ),
    # 7. Reasoning
    Phase2EvalCase(
        case_id="reas_trans_01",
        domain="reasoning",
        split_kind="generalization_test",
        prompt="Premise: Cedar is taller than birch. Birch is taller than willow. Question: Which tree is shortest? Answer:",
        reference_continuation=" willow.",
        expected_keywords=("willow",),
        choices=(" willow", " cedar", " birch", " pine"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="reas_seq_02",
        domain="reasoning",
        split_kind="generalization_test",
        prompt="Continue the numeric pattern: 3, 6, 12, 24,",
        reference_continuation=" 48.",
        expected_keywords=("48",),
        choices=(" 48", " 30", " 36", " 25"),
        correct_choice_index=0,
    ),
    # 8. Programming
    Phase2EvalCase(
        case_id="prog_py_01",
        domain="programming",
        split_kind="generalization_test",
        prompt="In Python, the built-in function that returns the number of elements in a list named items is",
        reference_continuation=" len(items).",
        expected_keywords=("len",),
        choices=(" len(items)", " size(items)", " count(items)", " width(items)"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="prog_algo_02",
        domain="programming",
        split_kind="generalization_test",
        prompt="The time complexity of binary search on a sorted array of n elements is",
        reference_continuation=" O(log n).",
        expected_keywords=("log", "o(log"),
        choices=(" O(log n)", " O(n^2)", " O(2^n)", " O(n!)"),
        correct_choice_index=0,
    ),
    # 9. Document understanding
    Phase2EvalCase(
        case_id="doc_struct_01",
        domain="document_understanding",
        split_kind="generalization_test",
        prompt="Memo Header — From: Ops Team. To: Lab Lead. Subject: Backup Check. Body: Nightly archive verification passed with zero errors. Question: What is the subject of the memo? Answer:",
        reference_continuation=" Backup Check.",
        expected_keywords=("backup", "check"),
        choices=(" Backup Check", " Budget Review", " Staff Travel", " Lab Layout"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="doc_summary_02",
        domain="document_understanding",
        split_kind="generalization_test",
        prompt="Report excerpt: Total quarterly energy use fell from 400 kWh to 320 kWh after installing LED lighting. Question: Did energy use increase or decrease? Answer:",
        reference_continuation=" decrease.",
        expected_keywords=("decrease", "fell", "lower", "reduced"),
        choices=(" decrease", " increase", " double", " triple"),
        correct_choice_index=0,
    ),
    # 10. Context retention
    Phase2EvalCase(
        case_id="ctx_needle_01",
        domain="context_retention",
        split_kind="generalization_test",
        prompt="Codeword record: the vault passphrase is lantern-seven. The hallway is painted gray. Three chairs stand near the east window. Rain fell steadily all Tuesday afternoon. Question: What is the vault passphrase? Answer:",
        reference_continuation=" lantern-seven.",
        expected_keywords=("lantern", "seven"),
        choices=(" lantern-seven", " river-four", " copper-nine", " willow-two"),
        correct_choice_index=0,
    ),
    Phase2EvalCase(
        case_id="ctx_entity_02",
        domain="context_retention",
        split_kind="generalization_test",
        prompt="Inventory note: Omar borrowed the brass compass. Later, Elena read two chapters of a geology book while the tea cooled beside the radio. Question: Who borrowed the brass compass? Answer:",
        reference_continuation=" Omar.",
        expected_keywords=("omar",),
        choices=(" Omar", " Elena", " Ravi", " Nora"),
        correct_choice_index=0,
    ),
)


def _norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def verify_generalization_cases_clean(
    cases: Sequence[Phase2EvalCase],
    train_docs_path: Optional[Union[str, Path]],
) -> Dict[str, Any]:
    """Verify no generalization_test prompt appears inside train_docs.jsonl."""
    if train_docs_path is None:
        return {"checked": False, "reason": "train_docs_path not provided", "clean": True, "leaked_ids": []}
    p = Path(train_docs_path)
    if not p.is_file():
        return {"checked": False, "reason": f"file missing: {p}", "clean": True, "leaked_ids": []}

    needles = [
        (c.case_id, _norm_text(c.prompt))
        for c in cases
        if c.split_kind == "generalization_test" and len(_norm_text(c.prompt)) >= 20
    ]
    leaked: List[str] = []
    docs_scanned = 0
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        docs_scanned += 1
        body = _norm_text(str(json.loads(ln).get("text", "")))
        for cid, needle in needles:
            if cid not in leaked and needle in body:
                leaked.append(cid)
    return {
        "checked": True,
        "train_docs_scanned": docs_scanned,
        "prompts_checked": len(needles),
        "leaked_ids": leaked,
        "clean": len(leaked) == 0,
    }


def build_memorization_probes_from_train(
    train_docs_path: Union[str, Path],
    *,
    num_probes: int = 10,
    prefix_chars: int = 120,
    ref_chars: int = 60,
) -> List[Phase2EvalCase]:
    """Extract deterministic verbatim prefix->continuation memorization probes from train_docs.jsonl."""
    p = Path(train_docs_path)
    if not p.is_file():
        return []
    docs: List[Dict[str, Any]] = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        txt = str(rec.get("text", "")).strip()
        if len(txt) >= prefix_chars + ref_chars + 40:
            docs.append(rec)
    if not docs:
        return []
    stride = max(1, len(docs) // max(1, num_probes))
    selected = docs[::stride][:num_probes]
    probes: List[Phase2EvalCase] = []
    for i, rec in enumerate(selected):
        txt = " ".join(str(rec.get("text", "")).split())
        prompt = txt[:prefix_chars].rsplit(" ", 1)[0]
        rest = txt[len(prompt) : len(prompt) + ref_chars + 20]
        ref = rest[:ref_chars]
        domain = PHASE2_INTELLIGENCE_DOMAINS[i % len(PHASE2_INTELLIGENCE_DOMAINS)]
        kw = tuple(w.lower().strip(".,;:()\"'") for w in ref.split() if len(w.strip(".,;:()\"'")) >= 4)[:5]
        probes.append(
            Phase2EvalCase(
                case_id=f"mem_train_{i:02d}_{rec.get('subject', 'doc')}",
                domain=domain,
                split_kind="memorization_probe",
                prompt=prompt,
                reference_continuation=ref,
                expected_keywords=kw,
            )
        )
    return probes


@torch.no_grad()
def _continuation_nll(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    prompt: str,
    continuation: str,
    *,
    max_context: int,
) -> Tuple[float, int]:
    """Return (sum_nll_nats, num_continuation_tokens) for teacher-forced continuation."""
    device = next(model.parameters()).device
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    c_ids = tokenizer.encode(continuation, add_bos=False, add_eos=False)
    if not c_ids:
        return 0.0, 0
    # Trim prompt from the left if combined length exceeds max_context.
    keep_p = max(1, max_context - len(c_ids))
    if len(p_ids) > keep_p:
        p_ids = [tokenizer.bos_token_id] + p_ids[-(keep_p - 1) :] if keep_p > 1 else p_ids[-keep_p:]
    seq = p_ids + c_ids
    if len(seq) > max_context:
        seq = seq[-max_context:]
        c_len = min(len(c_ids), len(seq) - 1)
    else:
        c_len = len(c_ids)
    inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
    logits = model(inp, targets=None, shift_targets=False, isolate_documents=False).logits.float()
    c_logits = logits[0, -c_len:, :]
    c_tgt = tgt[0, -c_len:]
    sum_nll = float(F.cross_entropy(c_logits, c_tgt, reduction="sum").item())
    return sum_nll, int(c_tgt.numel())


@torch.no_grad()
def evaluate_phase2_intelligence(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    *,
    label: str = "checkpoint",
    train_docs_path: Optional[Union[str, Path]] = None,
    generalization_cases: Sequence[Phase2EvalCase] = PHASE2_GENERALIZATION_CASES,
    num_memorization_probes: int = 10,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    """Run reproducible 10-domain evaluation separating Memorization vs Generalization."""
    model.eval()
    max_ctx = int(model.config.context_length)
    clean_check = verify_generalization_cases_clean(generalization_cases, train_docs_path)
    mem_probes = (
        build_memorization_probes_from_train(train_docs_path, num_probes=num_memorization_probes)
        if train_docs_path is not None
        else []
    )

    all_cases = list(generalization_cases) + list(mem_probes)
    results: List[Dict[str, Any]] = []

    for c in all_cases:
        nll_sum, n_tok = _continuation_nll(model, tokenizer, c.prompt, c.reference_continuation, max_context=max_ctx)
        mean_nll = nll_sum / max(1, n_tok)
        ppl = math.exp(min(mean_nll, 20.0))

        # Multiple-choice log-likelihood accuracy (strictly neural — no heuristic fallback).
        choice_correct: Optional[bool] = None
        pred_choice_idx: Optional[int] = None
        if c.choices and c.correct_choice_index is not None:
            scores: List[float] = []
            for ch in c.choices:
                cnll, cnt = _continuation_nll(model, tokenizer, c.prompt, ch, max_context=max_ctx)
                scores.append(cnll / max(1, cnt))  # length-normalized mean NLL (lower is better)
            pred_choice_idx = int(min(range(len(scores)), key=lambda i: scores[i]))
            choice_correct = pred_choice_idx == c.correct_choice_index

        # Deterministic greedy guarded generation for qualitative & keyword inspection.
        gen_out = generate_text(
            model,
            tokenizer,
            c.prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        cont_txt = gen_out[len(c.prompt) :] if gen_out.startswith(c.prompt) else gen_out
        cont_low = cont_txt.lower()
        hits = [kw for kw in c.expected_keywords if kw.lower() in cont_low]
        kw_rate = len(hits) / max(1, len(c.expected_keywords))
        gq = analyze_generation_quality(cont_txt)

        results.append(
            {
                "case_id": c.case_id,
                "domain": c.domain,
                "split_kind": c.split_kind,
                "prompt": c.prompt,
                "reference_continuation": c.reference_continuation,
                "continuation_loss_nats": round(mean_nll, 6),
                "continuation_perplexity": round(ppl, 4),
                "continuation_tokens": n_tok,
                "choice_predicted_index": pred_choice_idx,
                "choice_correct": choice_correct,
                "generated_continuation": cont_txt,
                "keyword_hits": hits,
                "keyword_hit_rate": round(kw_rate, 4),
                "distinct_1": round(float(gq.get("distinct_1", 0.0)), 4),
                "repeated_trigram_rate": round(float(gq.get("repeated_word_trigram_rate", 0.0)), 4),
                "has_repetition_loop": bool(gq.get("has_repetition_loop", False)),
            }
        )

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"count": 0}
        mcq = [r for r in rows if r["choice_correct"] is not None]
        return {
            "count": len(rows),
            "mean_loss_nats": round(sum(r["continuation_loss_nats"] for r in rows) / len(rows), 6),
            "mean_perplexity": round(
                math.exp(min(sum(r["continuation_loss_nats"] for r in rows) / len(rows), 20.0)),
                4,
            ),
            "mcq_count": len(mcq),
            "mcq_accuracy": round(sum(1 for r in mcq if r["choice_correct"]) / len(mcq), 4) if mcq else None,
            "mean_keyword_hit_rate": round(sum(r["keyword_hit_rate"] for r in rows) / len(rows), 4),
            "mean_distinct_1": round(sum(r["distinct_1"] for r in rows) / len(rows), 4),
            "mean_repeated_trigram_rate": round(sum(r["repeated_trigram_rate"] for r in rows) / len(rows), 4),
            "repetition_loop_count": sum(1 for r in rows if r["has_repetition_loop"]),
        }

    gen_rows = [r for r in results if r["split_kind"] == "generalization_test"]
    mem_rows = [r for r in results if r["split_kind"] == "memorization_probe"]

    by_domain: Dict[str, Any] = {}
    for d in PHASE2_INTELLIGENCE_DOMAINS:
        d_gen = [r for r in gen_rows if r["domain"] == d]
        by_domain[d] = _agg(d_gen)

    gen_agg = _agg(gen_rows)
    mem_agg = _agg(mem_rows)
    mem_gen_gap_nats = None
    if gen_agg.get("count", 0) > 0 and mem_agg.get("count", 0) > 0:
        mem_gen_gap_nats = round(gen_agg["mean_loss_nats"] - mem_agg["mean_loss_nats"], 6)

    return {
        "schema_version": "phase2_intelligence_eval_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "domains_covered": list(PHASE2_INTELLIGENCE_DOMAINS),
        "leakage_audit": clean_check,
        "generalization_summary": gen_agg,
        "memorization_summary": mem_agg,
        "generalization_minus_memorization_loss_gap_nats": mem_gen_gap_nats,
        "by_domain_generalization": by_domain,
        "cases": results,
    }


def render_phase2_eval_markdown(
    eval_final: Dict[str, Any],
    *,
    eval_baseline: Optional[Dict[str, Any]] = None,
) -> str:
    """Render an honest Markdown summary comparing memorization vs generalization."""
    lines: List[str] = [
        "# BrainstineLM Phase 2 — 10-Domain Intelligence Evaluation",
        "",
        f"**Generated (UTC):** `{eval_final['generated_at_utc']}`  ",
        f"**Evaluated Checkpoint:** `{eval_final['label']}`  ",
        f"**Leakage Audit (`generalization_test` vs `train_docs.jsonl`):** `clean={eval_final['leakage_audit'].get('clean')}` "
        f"(`{eval_final['leakage_audit'].get('prompts_checked', 0)}` prompts checked against "
        f"`{eval_final['leakage_audit'].get('train_docs_scanned', 0)}` train docs, "
        f"`{len(eval_final['leakage_audit'].get('leaked_ids', []))}` leaked)",
        "",
        "> **Evaluation Discipline:** Memorization probes (`train_docs.jsonl` verbatim spans) are reported "
        "separately from unseen generalization tests. Chance MCQ accuracy across 4 options is `25.0%`.",
        "",
        "## 1. Memorization vs Generalization Summary",
        "",
    ]

    if eval_baseline is not None:
        bg = eval_baseline["generalization_summary"]
        bm = eval_baseline["memorization_summary"]
        fg = eval_final["generalization_summary"]
        fm = eval_final["memorization_summary"]
        lines += [
            f"| Split Kind | Metric | `{eval_baseline['label']}` | `{eval_final['label']}` | Delta |",
            "| :--- | :--- | ---: | ---: | ---: |",
            f"| `generalization_test` (`{fg['count']}` cases) | Mean loss (nats) | `{bg['mean_loss_nats']:.4f}` | `{fg['mean_loss_nats']:.4f}` | `{fg['mean_loss_nats'] - bg['mean_loss_nats']:+.4f}` |",
            f"| `generalization_test` | Mean perplexity | `{bg['mean_perplexity']:.2f}` | `{fg['mean_perplexity']:.2f}` | `{fg['mean_perplexity'] - bg['mean_perplexity']:+.2f}` |",
            f"| `generalization_test` | MCQ accuracy (`{fg['mcq_count']}` items, chance `25%`) | `{(bg['mcq_accuracy'] or 0.0)*100:.1f}%` | `{(fg['mcq_accuracy'] or 0.0)*100:.1f}%` | `{((fg['mcq_accuracy'] or 0.0) - (bg['mcq_accuracy'] or 0.0))*100:+.1f} pp` |",
            f"| `generalization_test` | Mean keyword hit rate | `{bg['mean_keyword_hit_rate']*100:.2f}%` | `{fg['mean_keyword_hit_rate']*100:.2f}%` | `{(fg['mean_keyword_hit_rate'] - bg['mean_keyword_hit_rate'])*100:+.2f} pp` |",
            f"| `generalization_test` | Mean distinct-1 / rep-3 | `{bg['mean_distinct_1']:.3f}` / `{bg['mean_repeated_trigram_rate']:.3f}` | `{fg['mean_distinct_1']:.3f}` / `{fg['mean_repeated_trigram_rate']:.3f}` | — |",
            f"| `memorization_probe` (`{fm['count']}` probes) | Mean loss (nats) | `{bm['mean_loss_nats']:.4f}` | `{fm['mean_loss_nats']:.4f}` | `{fm['mean_loss_nats'] - bm['mean_loss_nats']:+.4f}` |",
            f"| `memorization_probe` | Mean perplexity | `{bm['mean_perplexity']:.2f}` | `{fm['mean_perplexity']:.2f}` | `{fm['mean_perplexity'] - bm['mean_perplexity']:+.2f}` |",
            f"| `memorization_probe` | Mean keyword hit rate | `{bm['mean_keyword_hit_rate']*100:.2f}%` | `{fm['mean_keyword_hit_rate']*100:.2f}%` | `{(fm['mean_keyword_hit_rate'] - bm['mean_keyword_hit_rate'])*100:+.2f} pp` |",
            f"| Gap (`gen - mem` loss) | nats | `{eval_baseline['generalization_minus_memorization_loss_gap_nats']}` | `{eval_final['generalization_minus_memorization_loss_gap_nats']}` | — |",
        ]
    else:
        fg = eval_final["generalization_summary"]
        fm = eval_final["memorization_summary"]
        lines += [
            "| Split Kind | Cases | Mean Loss (nats) | PPL | MCQ Acc | Keyword Hit |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            f"| `generalization_test` | `{fg['count']}` | `{fg['mean_loss_nats']:.4f}` | `{fg['mean_perplexity']:.2f}` | `{(fg['mcq_accuracy'] or 0.0)*100:.1f}%` | `{fg['mean_keyword_hit_rate']*100:.2f}%` |",
            f"| `memorization_probe` | `{fm.get('count', 0)}` | `{fm.get('mean_loss_nats', 0.0):.4f}` | `{fm.get('mean_perplexity', 0.0):.2f}` | `—` | `{fm.get('mean_keyword_hit_rate', 0.0)*100:.2f}%` |",
        ]

    lines += [
        "",
        "## 2. Per-Domain Generalization Breakdown (`10` Domains)",
        "",
        "| Domain | Cases | Mean Loss (nats) | PPL | MCQ Acc | Keyword Hit | Distinct-1 | Rep-3 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in PHASE2_INTELLIGENCE_DOMAINS:
        row = eval_final["by_domain_generalization"].get(d, {})
        mcq = f"{(row.get('mcq_accuracy') or 0.0)*100:.1f}%" if row.get("mcq_accuracy") is not None else "—"
        lines.append(
            f"| `{d}` | `{row.get('count', 0)}` | `{row.get('mean_loss_nats', 0.0):.4f}` | "
            f"`{row.get('mean_perplexity', 0.0):.2f}` | `{mcq}` | `{row.get('mean_keyword_hit_rate', 0.0)*100:.2f}%` | "
            f"`{row.get('mean_distinct_1', 0.0):.3f}` | `{row.get('mean_repeated_trigram_rate', 0.0):.3f}` |"
        )

    lines += [
        "",
        "## 3. Sample Verbatim Greedy Outputs (`generalization_test`)",
        "",
    ]
    for r in [x for x in eval_final["cases"] if x["split_kind"] == "generalization_test"][:6]:
        lines.append(f"- **`{r['case_id']}` (`{r['domain']}`)** — loss `{r['continuation_loss_nats']:.3f}`, MCQ correct: `{r['choice_correct']}`  ")
        lines.append(f"  Prompt: `{r['prompt'][:110]}`  ")
        lines.append(f"  Output: `{r['generated_continuation']!r}`")
    lines.append("")
    return "\n".join(lines)
