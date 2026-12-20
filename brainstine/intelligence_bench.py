"""Brainstine Phase 16 — Reproducible 10-Domain Intelligence & Neural LM Evaluation Suite.

Evaluates two clearly separated layers (never conflating them):
  1. Neural Language Model (BrainstineLM weights):
       - Held-out val & test cross-entropy loss and perplexity
       - Total token accuracy vs NON-WHITESPACE token accuracy (excludes token 264 ' '
         so the ~36.7% standalone-space unigram prior cannot mask true learning)
       - Space-token unigram majority baseline
       - Controlled decoding ablation: raw greedy vs guarded greedy
         (no_repeat_ngram_size=3 + special-token suppression) vs sampled
  2. Integrated Symbolic & Document-Intelligence System:
       - Reproducible deterministic tasks across all 10 target capability domains:
         natural_language_understanding, reading_comprehension, general_knowledge,
         mathematics, science, logical_reasoning, instruction_following, coding,
         multi_step_reasoning, context_retention.

Zero external APIs. Zero fabricated scores. Fully reproducible.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .checkpoint import load_model_from_checkpoint
from .dataset import ShardedTokenDataset
from .generation import generate_text
from .intelligence import (
    analyze_document,
    explain_concept,
    split_sentences,
    summarize_document,
    verify_claim_grounding,
)
from .model import BrainstineLM
from .task_router import solve_math_expression
from .tokenizer import BrainstineTokenizer


BENCHMARK_DOMAINS: Tuple[str, ...] = (
    "natural_language_understanding",
    "reading_comprehension",
    "general_knowledge",
    "mathematics",
    "science",
    "logical_reasoning",
    "instruction_following",
    "coding",
    "multi_step_reasoning",
    "context_retention",
)

LM_EVAL_PROMPTS: Tuple[str, ...] = (
    "Photosynthesis converts carbon dioxide and water into",
    "In mathematics, a derivative measures",
    "A binary search algorithm works by",
    "Thermodynamics governs the transfer of",
    "The Scientific Revolution changed how",
)


@dataclass(frozen=True)
class CapabilityProbe:
    """Single reproducible capability probe with objective pass/fail check."""

    probe_id: str
    domain: str
    description: str
    expected_summary: str


def _detect_space_token_ids(tokenizer: BrainstineTokenizer) -> Tuple[int, ...]:
    """Identify token IDs whose decoded text is exclusively ASCII space(s)."""
    ids: List[int] = []
    for ch in (" ", "  "):
        enc = tokenizer.encode(ch, add_bos=False, add_eos=False)
        if len(enc) == 1 and enc[0] not in ids:
            ids.append(enc[0])
    return tuple(ids)


@torch.no_grad()
def evaluate_lm_split_detailed(
    model: BrainstineLM,
    dataset_dir: Union[str, Path],
    split: str,
    tokenizer: BrainstineTokenizer,
    *,
    seq_len: int = 128,
    batch_size: int = 4,
    max_batches: int = 24,
    isolate_documents: bool = True,
) -> Dict[str, Any]:
    """Evaluate a BrainstineLM split with raw AND non-whitespace token accuracy."""
    model.eval()
    device = next(model.parameters()).device
    pad_id = model.config.pad_token_id
    space_ids = set(_detect_space_token_ids(tokenizer))
    eff_seq_len = min(seq_len, model.config.context_length)

    total_nll = 0.0
    total_non_pad = 0
    total_correct = 0
    total_non_ws = 0
    total_non_ws_correct = 0
    total_ws = 0
    total_pred_ws = 0

    with ShardedTokenDataset(
        dataset_dir,
        split=split,
        seq_len=eff_seq_len,
        expected_vocab_size=model.config.vocab_size,
        pad_token_id=pad_id,
    ) as ds:
        batches_evaluated = 0
        for idx, batch in enumerate(ds.iter_batches(batch_size=batch_size, shuffle=False)):
            if idx >= max_batches:
                break
            inp = batch.input_ids.to(device)
            tgt = batch.targets.to(device)
            mask = batch.attention_mask.to(device) if batch.attention_mask is not None else None
            out = model(
                inp,
                targets=None,
                attention_mask=mask,
                shift_targets=False,
                isolate_documents=isolate_documents,
            )
            logits = out.logits.float()
            flat_logits = logits.reshape(-1, logits.size(-1))
            flat_tgt = tgt.reshape(-1)
            valid = flat_tgt != pad_id
            if not bool(valid.any().item()):
                continue

            v_logits = flat_logits[valid]
            v_tgt = flat_tgt[valid]
            nll = F.cross_entropy(v_logits, v_tgt, reduction="sum").item()
            preds = v_logits.argmax(dim=-1)
            correct = preds == v_tgt

            is_ws = torch.zeros_like(valid_t := v_tgt, dtype=torch.bool)
            for sid in space_ids:
                is_ws = is_ws | (valid_t == sid)
            is_pred_ws = torch.zeros_like(preds, dtype=torch.bool)
            for sid in space_ids:
                is_pred_ws = is_pred_ws | (preds == sid)
            is_non_ws = ~is_ws

            total_nll += float(nll)
            total_non_pad += int(v_tgt.numel())
            total_correct += int(correct.sum().item())
            total_ws += int(is_ws.sum().item())
            total_pred_ws += int(is_pred_ws.sum().item())
            total_non_ws += int(is_non_ws.sum().item())
            total_non_ws_correct += int((correct & is_non_ws).sum().item())
            batches_evaluated += 1

    mean_loss = total_nll / max(1, total_non_pad)
    ppl = math.exp(min(mean_loss, 20.0))
    return {
        "split": split,
        "batches_evaluated": batches_evaluated,
        "seq_len": eff_seq_len,
        "non_pad_tokens": total_non_pad,
        "loss": round(mean_loss, 6),
        "perplexity": round(ppl, 4),
        "accuracy_all_tokens": round(total_correct / max(1, total_non_pad), 6),
        "accuracy_non_whitespace": round(total_non_ws_correct / max(1, total_non_ws), 6),
        "whitespace_token_fraction": round(total_ws / max(1, total_non_pad), 6),
        "predicted_whitespace_fraction": round(total_pred_ws / max(1, total_non_pad), 6),
        "space_token_ids": sorted(space_ids),
    }


def _surface_stats(prompt: str, text: str, tokenizer: BrainstineTokenizer) -> Dict[str, Any]:
    cont = text[len(prompt) :] if text.startswith(prompt) else text
    ids = tokenizer.encode(cont, add_bos=False, add_eos=False)
    n = len(ids)
    trigrams = [tuple(ids[i : i + 3]) for i in range(max(0, n - 2))]
    rep3 = 0.0
    if trigrams:
        cnt = Counter(trigrams)
        rep3 = sum(c - 1 for c in cnt.values() if c > 1) / len(trigrams)
    space_ids = set(_detect_space_token_ids(tokenizer))
    ws_frac = sum(1 for i in ids if i in space_ids) / max(1, n)
    return {
        "continuation_tokens": n,
        "unique_token_ratio": round(len(set(ids)) / max(1, n), 4),
        "repeated_trigram_rate": round(rep3, 4),
        "whitespace_token_fraction": round(ws_frac, 4),
        "whitespace_only": len(cont.strip()) == 0,
    }


@torch.no_grad()
def evaluate_decoding_ablation(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    prompts: Sequence[str] = LM_EVAL_PROMPTS,
    *,
    max_new_tokens: int = 40,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Compare raw greedy vs guarded greedy (no-repeat-3gram + special suppression) vs sampled."""
    device = next(model.parameters()).device
    suppress = tuple(
        t for t in (tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.bos_token_id) if t is not None
    )
    modes = {
        "greedy_raw": {"do_sample": False, "no_repeat_ngram_size": None, "suppress_token_ids": None, "repetition_penalty": 1.0},
        "greedy_guarded": {"do_sample": False, "no_repeat_ngram_size": 3, "suppress_token_ids": suppress, "repetition_penalty": 1.15},
        "sampled_guarded": {"do_sample": True, "temperature": 0.8, "top_k": 40, "no_repeat_ngram_size": 3, "suppress_token_ids": suppress, "repetition_penalty": 1.1},
    }
    summary: Dict[str, Any] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {}

    for mode_name, kwargs in modes.items():
        mode_samples: List[Dict[str, Any]] = []
        for idx, prompt in enumerate(prompts):
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + idx)
            out = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                add_bos=True,
                stop_on_eos=True,
                skip_special_tokens=True,
                generator=gen if kwargs.get("do_sample") else None,
                **kwargs,
            )
            stats = _surface_stats(prompt, out, tokenizer)
            mode_samples.append({"prompt": prompt, "output": out, "stats": stats})
        n = max(1, len(mode_samples))
        summary[mode_name] = {
            "mean_repeated_trigram_rate": round(sum(s["stats"]["repeated_trigram_rate"] for s in mode_samples) / n, 4),
            "mean_unique_token_ratio": round(sum(s["stats"]["unique_token_ratio"] for s in mode_samples) / n, 4),
            "mean_whitespace_token_fraction": round(sum(s["stats"]["whitespace_token_fraction"] for s in mode_samples) / n, 4),
            "whitespace_only_rate": round(sum(1 for s in mode_samples if s["stats"]["whitespace_only"]) / n, 4),
        }
        samples[mode_name] = mode_samples

    return {"summary": summary, "samples": samples}


def _run_probe(
    probe_id: str,
    domain: str,
    description: str,
    fn: Callable[[], Tuple[bool, str, str]],
) -> Dict[str, Any]:
    try:
        passed, expected, actual = fn()
        return {
            "probe_id": probe_id,
            "domain": domain,
            "description": description,
            "passed": bool(passed),
            "expected": expected,
            "actual": actual,
            "error": None,
        }
    except Exception as exc:
        return {
            "probe_id": probe_id,
            "domain": domain,
            "description": description,
            "passed": False,
            "expected": "no exception",
            "actual": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_symbolic_10domain_benchmark() -> Dict[str, Any]:
    """Run deterministic pure-Python capability probes across all 10 Brainstine target domains."""
    passage = (
        "Photosynthesis converts carbon dioxide, water, and sunlight into glucose and oxygen "
        "inside plant chloroplasts. Chlorophyll pigments absorb light energy to drive chemical "
        "reactions that sustain terrestrial food webs. In particular, forest leaves absorb "
        "sunlight during bright summer afternoons to store chemical energy."
    )
    econ_passage = (
        "Inflation measures a sustained rise in the general price level of goods and services "
        "over time, reducing purchasing power per currency unit. Central banks monitor inflation "
        "indexes to balance price stability and employment growth."
    )
    code_passage = (
        "Binary search locates a target value inside a sorted array by repeatedly dividing the "
        "search interval in half. Therefore, its worst-case time complexity is logarithmic, O(log n), "
        "unlike linear search which requires O(n) comparisons in the worst case."
    )

    passage_sents = split_sentences(passage)
    econ_sents = split_sentences(econ_passage)
    code_sents = split_sentences(code_passage)

    probes: List[Dict[str, Any]] = [
        _run_probe(
            "nlu_01",
            "natural_language_understanding",
            "Extract core concepts & essential definition sentence from science prose.",
            lambda: (
                lambda a: (
                    any("photosynthesis" in c.term for c in a.concepts)
                    and len(a.essential_sentences) >= 1
                    and "chloroplasts" in a.essential_sentences[0].lower(),
                    "photosynthesis concept + chloroplasts in essential sentence",
                    f"concepts={[c.term for c in a.concepts[:5]]} ess={a.essential_sentences[:1]}",
                )
            )(analyze_document(passage)),
        ),
        _run_probe(
            "rc_01",
            "reading_comprehension",
            "Answer grounded comprehension question from passage without hallucinating.",
            lambda: (
                lambda r: (
                    r.grounded_in_context
                    and ("chloroplasts" in r.explanation.lower() or "carbon dioxide" in r.explanation.lower()),
                    "grounded explanation mentioning chloroplasts or carbon dioxide",
                    f"grounded={r.grounded_in_context} text={r.explanation[:160]}",
                )
            )(explain_concept("Where does photosynthesis convert carbon dioxide into glucose?", context=passage)),
        ),
        _run_probe(
            "gk_01",
            "general_knowledge",
            "Reject fabricated claim contradicting economic definition (grounding gate).",
            lambda: (
                lambda res: (
                    not bool(res[0]),
                    "grounded=False for fabricated inflation claim",
                    f"grounded={res[0]} score={res[1]}",
                )
            )(verify_claim_grounding("Inflation drops prices by 75% every Tuesday when tides reverse.", econ_sents)),
        ),
        _run_probe(
            "math_01",
            "mathematics",
            "Evaluate multi-operator arithmetic via safe AST math solver.",
            lambda: (
                lambda res: (
                    res is not None and abs(float(res["value"]) - 42.0) < 1e-9,
                    "42.0",
                    str(res),
                )
            )(solve_math_expression("(18 + 24) * 3 / 3")),
        ),
        _run_probe(
            "math_02",
            "mathematics",
            "Evaluate exponentiation and order of operations accurately.",
            lambda: (
                lambda res: (
                    res is not None and abs(float(res["value"]) - 31.0) < 1e-9,
                    "31.0",
                    str(res),
                )
            )(solve_math_expression("2**5 - 1")),
        ),
        _run_probe(
            "sci_01",
            "science",
            "Extract typed scientific relation (converts/transforms) from passage.",
            lambda: (
                lambda a: (
                    len(a.relations) >= 1 and any(r.relation in ("transforms_into", "acts_on", "enables_or_governs") for r in a.relations),
                    ">=1 typed relation in science passage",
                    str([(r.subject, r.relation, r.object) for r in a.relations[:3]]),
                )
            )(analyze_document(passage)),
        ),
        _run_probe(
            "logic_01",
            "logical_reasoning",
            "Distinguish grounded entailment from ungrounded contradiction.",
            lambda: (
                lambda g_true, g_false: (
                    bool(g_true[0]) and not bool(g_false[0]),
                    "true claim grounded & false claim rejected",
                    f"true=({g_true[0]}, {g_true[1]}) false=({g_false[0]}, {g_false[1]})",
                )
            )(
                verify_claim_grounding("Binary search worst-case time complexity is logarithmic.", code_sents),
                verify_claim_grounding("Binary search requires unsorted arrays and runs in cubic 3 time.", code_sents),
            ),
        ),
        _run_probe(
            "instr_01",
            "instruction_following",
            "Produce grounded summary strictly respecting max sentence count constraint.",
            lambda: (
                lambda s: (
                    len(s.key_points) <= 1 and len(s.summary.strip()) > 0 and s.quality.grounding_score >= 0.9,
                    "<= 1 summary sentence, non-empty, grounded",
                    f"n_sent={len(s.key_points)} grounding={s.quality.grounding_score} text={s.summary[:120]}",
                )
            )(summarize_document(econ_passage, max_sentences=1)),
        ),
        _run_probe(
            "code_01",
            "coding",
            "Answer algorithmic complexity question accurately from technical text.",
            lambda: (
                lambda r: (
                    r.grounded_in_context and ("log n" in r.explanation.lower() or "logarithmic" in r.explanation.lower()),
                    "grounded answer mentioning O(log n) or logarithmic",
                    f"grounded={r.grounded_in_context} text={r.explanation[:160]}",
                )
            )(explain_concept("What is the worst-case time complexity of binary search?", context=code_passage)),
        ),
        _run_probe(
            "mstep_01",
            "multi_step_reasoning",
            "Evaluate chained multi-step algebraic expression via safe AST solver.",
            lambda: (
                lambda res: (
                    res is not None and abs(float(res["value"]) - 125.0) < 1e-9,
                    "125.0",
                    str(res),
                )
            )(solve_math_expression("((10 + 15) * 2) ** 2 / 20")),
        ),
        _run_probe(
            "ctx_01",
            "context_retention",
            "Retain entity + causal effect across multi-sentence document context.",
            lambda: (
                lambda r: (
                    r.grounded_in_context and ("purchasing power" in r.explanation.lower() or "price stability" in r.explanation.lower()),
                    "retains purchasing power / price stability across sentences",
                    f"grounded={r.grounded_in_context} text={r.explanation[:160]}",
                )
            )(explain_concept("Why do central banks monitor inflation indexes?", context=econ_passage)),
        ),
    ]

    by_domain: Dict[str, Dict[str, Any]] = {}
    for d in BENCHMARK_DOMAINS:
        items = [p for p in probes if p["domain"] == d]
        passed_n = sum(1 for p in items if p["passed"])
        by_domain[d] = {
            "total": len(items),
            "passed": passed_n,
            "accuracy": round(passed_n / max(1, len(items)), 4),
        }

    total_passed = sum(1 for p in probes if p["passed"])
    return {
        "layer": "integrated_symbolic_and_document_intelligence",
        "note": "Measures deterministic Brainstine intelligence/routing modules — NOT standalone neural LM capability.",
        "total_probes": len(probes),
        "passed_probes": total_passed,
        "overall_accuracy": round(total_passed / max(1, len(probes)), 4),
        "by_domain": by_domain,
        "probes": probes,
    }


def run_full_intelligence_evaluation(
    *,
    dataset_dir: Union[str, Path],
    tokenizer_path: Union[str, Path],
    checkpoint_path: Optional[Union[str, Path]] = None,
    seq_len: int = 128,
    batch_size: int = 4,
    max_batches: int = 24,
    max_new_tokens: int = 40,
) -> Dict[str, Any]:
    """Run complete reproducible evaluation across both neural LM and symbolic layers."""
    tokenizer = BrainstineTokenizer.load(tokenizer_path)
    symbolic = run_symbolic_10domain_benchmark()

    neural: Dict[str, Any] = {"evaluated": False, "reason": "No checkpoint provided."}
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        model, ckpt_meta = load_model_from_checkpoint(checkpoint_path, device="cpu")
        val_metrics = evaluate_lm_split_detailed(
            model,
            dataset_dir,
            "val",
            tokenizer,
            seq_len=seq_len,
            batch_size=batch_size,
            max_batches=max_batches,
            isolate_documents=True,
        )
        test_metrics: Optional[Dict[str, Any]] = None
        if list(Path(dataset_dir).glob("test_*.bin")):
            test_metrics = evaluate_lm_split_detailed(
                model,
                dataset_dir,
                "test",
                tokenizer,
                seq_len=seq_len,
                batch_size=batch_size,
                max_batches=max_batches,
                isolate_documents=True,
            )
        ablation = evaluate_decoding_ablation(
            model, tokenizer, LM_EVAL_PROMPTS, max_new_tokens=max_new_tokens
        )
        neural = {
            "evaluated": True,
            "layer": "neural_lm_weights_only",
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_step": int(ckpt_meta.get("step", 0)),
            "checkpoint_tokens_seen": int(ckpt_meta.get("total_tokens_seen", 0)),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "decoding_ablation": ablation,
        }

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "symbolic_10domain_benchmark": symbolic,
        "neural_lm_evaluation": neural,
    }


def render_intelligence_report_markdown(report: Dict[str, Any]) -> str:
    """Render reproducible Phase 16 intelligence benchmark report in Markdown."""
    sym = report["symbolic_10domain_benchmark"]
    neu = report["neural_lm_evaluation"]
    lines = [
        "# Brainstine Phase 16 — 10-Domain Intelligence Evaluation Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset Snapshot:** `{report['dataset_dir']}`",
        f"- **Tokenizer `vocab_sha256`:** `{report['tokenizer_vocab_sha256']}`",
        "",
        "## 1. Integrated Symbolic & Document-Intelligence Layer (10 Domains)",
        "",
        f"- **Note:** {sym['note']}",
        f"- **Overall:** **{sym['passed_probes']} / {sym['total_probes']}** probes passed (`{sym['overall_accuracy']*100:.1f}%`)",
        "",
        "| Domain | Passed | Total | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for dom, st in sym["by_domain"].items():
        lines.append(f"| `{dom}` | {st['passed']} | {st['total']} | {st['accuracy']*100:.1f}% |")

    lines.extend(["", "## 2. Neural Language Model Evaluation (`BrainstineLM` Weights Only)", ""])
    if not neu.get("evaluated"):
        lines.append(f"- Not evaluated: {neu.get('reason')}")
    else:
        lines.append(
            f"- **Checkpoint:** `{neu['checkpoint_path']}` (step `{neu['checkpoint_step']}`, "
            f"`{neu['checkpoint_tokens_seen']:,}` non-pad tokens processed)"
        )
        lines.append("")
        lines.append("| Split | Loss | Perplexity | Acc (All) | Acc (Non-WS) | True WS % | Pred WS % |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for key in ("val_metrics", "test_metrics"):
            m = neu.get(key)
            if not m:
                continue
            lines.append(
                f"| `{m['split']}` | `{m['loss']:.4f}` | `{m['perplexity']:.2f}` | "
                f"`{m['accuracy_all_tokens']*100:.2f}%` | `{m['accuracy_non_whitespace']*100:.2f}%` | "
                f"`{m['whitespace_token_fraction']*100:.1f}%` | `{m['predicted_whitespace_fraction']*100:.1f}%` |"
            )
        lines.extend(["", "### Controlled Decoding Ablation", ""])
        lines.append("| Decoding Mode | Mean Rep-3 | Mean Unique Ratio | Mean WS % | WS-Only Rate |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for mode, st in neu["decoding_ablation"]["summary"].items():
            lines.append(
                f"| `{mode}` | `{st['mean_repeated_trigram_rate']:.4f}` | `{st['mean_unique_token_ratio']:.4f}` | "
                f"`{st['mean_whitespace_token_fraction']*100:.1f}%` | `{st['whitespace_only_rate']*100:.1f}%` |"
            )
    return "\n".join(lines) + "\n"
