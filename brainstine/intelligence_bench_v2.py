"""Brainstine Phase 18 — 15-Domain Layered Intelligence Evaluation Suite.

Evaluates ALL 15 Directive 6 domains independently with strict separation between:
  1. ``neural_only``             — ``BrainstineLM`` neural weights only (no KB, no tools)
  2. ``retrieval_assisted``      — ``KnowledgeEngine`` local SQLite + FTS5/TF-IDF QA
  3. ``deterministic_symbolic``  — Safe AST math solver, doc analyzer, grounding gates

Never combines these three layers into a single misleading "intelligence score".
Zero external APIs. Zero fabricated metrics. Fully reproducible.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .generation import generate_text
from .intelligence import (
    analyze_document,
    split_sentences,
    summarize_document,
    verify_claim_grounding,
)
from .knowledge import KnowledgeDatabase, KnowledgeEngine, classify_query_intent
from .model import BrainstineLM
from .neural_eval import evaluate_neural_split_bpb
from .task_router import route_request, solve_math_expression


DOMAINS_15: Tuple[str, ...] = (
    "language_understanding",
    "natural_language_generation",
    "mathematics",
    "physics",
    "chemistry",
    "biology",
    "general_science",
    "history",
    "geography",
    "computer_science",
    "programming",
    "logical_reasoning",
    "instruction_following",
    "context_understanding",
    "factual_qa",
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


@dataclass(frozen=True)
class NeuralDomainPrompt:
    domain: str
    prompt: str
    expected_keywords: Tuple[str, ...]
    max_new_tokens: int = 24


NEURAL_15DOMAIN_PROMPTS: Tuple[NeuralDomainPrompt, ...] = (
    NeuralDomainPrompt("language_understanding", "A synonym for rapid is", ("fast", "quick", "swift", "speedy")),
    NeuralDomainPrompt("natural_language_generation", "Once upon a quiet evening in the forest,", ("tree", "wind", "night", "star", "bird", "light"), 32),
    NeuralDomainPrompt("mathematics", "Question: What is 8 plus 9? Answer:", ("17", "seventeen"), 12),
    NeuralDomainPrompt("physics", "In physics, force equals mass multiplied by", ("acceleration", "a")),
    NeuralDomainPrompt("chemistry", "Water is a chemical compound made of hydrogen and", ("oxygen", "h2o")),
    NeuralDomainPrompt("biology", "A plant produces its own food through", ("photosynthesis", "sunlight", "chlorophyll")),
    NeuralDomainPrompt("general_science", "The scientific method begins with observation and forming a", ("hypothesis", "question")),
    NeuralDomainPrompt("history", "The Industrial Revolution transformed manufacturing using", ("steam", "machine", "factory", "coal")),
    NeuralDomainPrompt("geography", "The largest ocean on Earth is the", ("pacific",)),
    NeuralDomainPrompt("computer_science", "Binary search finds an item in a sorted array in time", ("log", "logarithmic")),
    NeuralDomainPrompt("programming", "In Python, a reusable block of code is defined with the keyword", ("def", "function"), 16),
    NeuralDomainPrompt("logical_reasoning", "If all mammals breathe air and whales are mammals, then whales", ("breathe", "air")),
    NeuralDomainPrompt("instruction_following", "Write one short sentence defining energy:", ("work", "capacity", "ability", "force"), 24),
    NeuralDomainPrompt("context_understanding", "Context: David locked the red bicycle inside the garage. Question: Where is the red bicycle? Answer:", ("garage",), 16),
    NeuralDomainPrompt("factual_qa", "Question: Which planet is closest to the Sun? Answer:", ("mercury",), 12),
)


@dataclass(frozen=True)
class RetrievalDomainCase:
    domain: str
    question: str
    expected_title: Optional[str]
    expected_phrase: Optional[str]
    expect_status: str = "sufficient"
    expect_intent: Optional[str] = None


RETRIEVAL_15DOMAIN_CASES: Tuple[RetrievalDomainCase, ...] = (
    RetrievalDomainCase("language_understanding", "What is grammar?", "Grammar", "rules", "sufficient", "definition"),
    RetrievalDomainCase("natural_language_generation", "What is creative writing?", "Creative writing", "writing", "sufficient", "definition"),
    RetrievalDomainCase("mathematics", "What is algebra?", "Algebra", "equation", "sufficient", "definition"),
    RetrievalDomainCase("physics", "What is gravity?", "Gravity", "attract", "sufficient", "definition"),
    RetrievalDomainCase("chemistry", "What is an atom?", "Atom", "matter", "sufficient", "definition"),
    RetrievalDomainCase("biology", "What is a plant?", "Plant", "eukaryotic", "sufficient", "definition"),
    RetrievalDomainCase("general_science", "What is the scientific method?", "Scientific method", "empirical", "sufficient", "definition"),
    RetrievalDomainCase("history", "What is the Renaissance?", "Renaissance", "europe", "sufficient", "definition"),
    RetrievalDomainCase("geography", "What is geography?", "Geography", "earth", "sufficient", "definition"),
    RetrievalDomainCase("computer_science", "What is software architecture?", "Software architecture", "software system", "sufficient", "definition"),
    RetrievalDomainCase("programming", "What is an algorithm?", "Algorithm", "finite", "sufficient", "definition"),
    RetrievalDomainCase("logical_reasoning", "What is deductive reasoning?", "Deductive reasoning", "premise", "sufficient", "definition"),
    RetrievalDomainCase("instruction_following", "What is the difference between mitosis and meiosis?", "Mitosis", "meiosis", "sufficient", "comparison"),
    RetrievalDomainCase("context_understanding", "What is digital literacy?", "Digital literacy", "information", "sufficient", "definition"),
    RetrievalDomainCase("factual_qa", "Who won the 2099 Martian Olympics?", None, None, "insufficient", "factual"),
)


def _score_generation(prompt: str, out: str, keywords: Sequence[str]) -> Dict[str, Any]:
    cont = out[len(prompt) :] if out.startswith(prompt) else out
    cont_s = cont.strip()
    words = [w.lower() for w in _WORD_RE.findall(cont_s)]
    n = len(words)
    distinct1 = len(set(words)) / max(1, n)
    trigrams = [tuple(words[i : i + 3]) for i in range(max(0, n - 2))]
    rep3 = 0.0
    if trigrams:
        cnt = Counter(trigrams)
        rep3 = sum(c - 1 for c in cnt.values() if c > 1) / len(trigrams)
    low = cont_s.lower()
    hits = [k for k in keywords if k.lower() in low]
    return {
        "continuation": cont,
        "words": n,
        "distinct_1": round(distinct1, 4),
        "repeated_word_trigram_rate": round(rep3, 4),
        "keyword_hits": hits,
        "keyword_hit_rate": round(len(hits) / max(1, len(keywords)), 4),
    }


@torch.no_grad()
def evaluate_neural_layer_15domains(
    model: BrainstineLM,
    tokenizer: Any,
    dataset_dir: Union[str, Path],
    *,
    label: str,
    seq_len: int = 128,
    batch_size: int = 4,
    max_batches: int = 16,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Strictly neural-only evaluation (BrainstineLM weights only, zero KB/tools)."""
    val_m = evaluate_neural_split_bpb(model, dataset_dir, "val", tokenizer, seq_len=seq_len, batch_size=batch_size, max_batches=max_batches)
    test_m = None
    if list(Path(dataset_dir).glob("test_*.bin")):
        test_m = evaluate_neural_split_bpb(model, dataset_dir, "test", tokenizer, seq_len=seq_len, batch_size=batch_size, max_batches=max_batches)

    device = next(model.parameters()).device
    suppress = tuple(t for t in (tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.bos_token_id) if t is not None)
    by_domain: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(NEURAL_15DOMAIN_PROMPTS):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + idx)
        out = generate_text(
            model,
            tokenizer,
            item.prompt,
            max_new_tokens=item.max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_k=40,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            suppress_token_ids=suppress,
            generator=gen,
        )
        by_domain[item.domain] = {
            "prompt": item.prompt,
            "expected_keywords": list(item.expected_keywords),
            **_score_generation(item.prompt, out, item.expected_keywords),
        }

    n = len(by_domain)
    return {
        "layer": "neural_only_weights_no_kb_no_tools",
        "label": label,
        "dataset_dir": str(dataset_dir),
        "val_metrics": val_m,
        "test_metrics": test_m,
        "summary": {
            "domains_evaluated": n,
            "mean_keyword_hit_rate": round(sum(v["keyword_hit_rate"] for v in by_domain.values()) / max(1, n), 4),
            "mean_distinct_1": round(sum(v["distinct_1"] for v in by_domain.values()) / max(1, n), 4),
            "mean_repeated_trigram_rate": round(sum(v["repeated_word_trigram_rate"] for v in by_domain.values()) / max(1, n), 4),
        },
        "by_domain": by_domain,
    }


def evaluate_retrieval_layer_15domains(kb_path: Union[str, Path]) -> Dict[str, Any]:
    """Evaluate KnowledgeEngine + task router across all 15 domains (strictly separate from neural LM)."""
    by_domain: Dict[str, Dict[str, Any]] = {}
    passed = 0
    with KnowledgeDatabase(kb_path) as db:
        eng = KnowledgeEngine(db)
        for case in RETRIEVAL_15DOMAIN_CASES:
            routing = route_request(case.question)
            ans = eng.answer(
                case.question,
                top_k=max(4, routing.retrieval_top_k),
                preferred_categories=routing.target_categories or None,
                preferred_subjects=routing.preferred_subjects or None,
            )
            intent = classify_query_intent(case.question)
            status_ok = ans.evidence_status == case.expect_status
            intent_ok = (case.expect_intent is None) or (intent == case.expect_intent)
            if case.expected_title is None:
                title_ok = not ans.retrieved_evidence
            else:
                titles_found = [p.title for p in ans.retrieved_evidence]
                title_ok = any(case.expected_title.lower() == t.lower() for t in titles_found[:2])
            phrase_ok = (case.expected_phrase is None) or (case.expected_phrase.lower() in ans.answer.lower())
            ok = bool(status_ok and intent_ok and title_ok and phrase_ok)
            if ok:
                passed += 1
            by_domain[case.domain] = {
                "question": case.question,
                "passed": ok,
                "intent_detected": intent,
                "expected_intent": case.expect_intent,
                "evidence_status": ans.evidence_status,
                "expected_status": case.expect_status,
                "top_title": ans.retrieved_evidence[0].title if ans.retrieved_evidence else None,
                "expected_title": case.expected_title,
                "confidence": ans.retrieval_confidence,
                "source_count": len(ans.sources),
                "answer_preview": ans.answer[:240],
            }
    total = len(RETRIEVAL_15DOMAIN_CASES)
    return {
        "layer": "retrieval_assisted_sqlite_fts5_tfidf_no_neural_lm",
        "kb_path": str(kb_path),
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / max(1, total), 4),
        "by_domain": by_domain,
    }


def evaluate_symbolic_layer_15domains() -> Dict[str, Any]:
    """Evaluate pure deterministic/symbolic helper modules (strictly separate from neural LM)."""
    sci_txt = (
        "Photosynthesis converts carbon dioxide and water into glucose and oxygen in chloroplasts. "
        "Cells break down glucose during cellular respiration to release usable ATP energy."
    )
    sci_sents = split_sentences(sci_txt)

    def _p(fn: Callable[[], bool], desc: str) -> Dict[str, Any]:
        try:
            ok = bool(fn())
            return {"passed": ok, "description": desc}
        except Exception as exc:
            return {"passed": False, "description": desc, "error": f"{type(exc).__name__}: {exc}"}

    by_domain: Dict[str, Dict[str, Any]] = {
        "language_understanding": _p(lambda: len(analyze_document(sci_txt).concepts) >= 2, "Concept extraction"),
        "natural_language_generation": _p(lambda: len(summarize_document(sci_txt, max_sentences=1).summary) > 10, "Extractive summary"),
        "mathematics": _p(lambda: abs(float(solve_math_expression("(18 + 24) * 3 / 3")["value"]) - 42.0) < 1e-9, "AST arithmetic"),
        "physics": _p(lambda: abs(float(solve_math_expression("0.5 * 10 * 4**2")["value"]) - 80.0) < 1e-9, "Kinetic energy calc"),
        "chemistry": _p(lambda: abs(float(solve_math_expression("2 * 1 + 16")["value"]) - 18.0) < 1e-9, "Molar mass calc H2O"),
        "biology": _p(lambda: any("photosynthesis" in c.term for c in analyze_document(sci_txt).concepts), "Bio concept extract"),
        "general_science": _p(lambda: len(analyze_document(sci_txt).relations) >= 1, "Typed science relation"),
        "history": _p(lambda: abs(float(solve_math_expression("1945 - 1939")["value"]) - 6.0) < 1e-9, "Year delta arithmetic"),
        "geography": _p(lambda: abs(float(solve_math_expression("40075 / 24")["value"]) - 1669.7916666666667) < 1e-5, "Earth rate calc"),
        "computer_science": _p(lambda: abs(float(solve_math_expression("2**10")["value"]) - 1024.0) < 1e-9, "Binary power calc"),
        "programming": _p(lambda: solve_math_expression("import os") is None, "Unsafe code rejected by AST solver"),
        "logical_reasoning": _p(lambda: (not verify_claim_grounding("Chloroplasts freeze steel at 900 degrees.", sci_sents)[0]), "Grounding gate rejects false claim"),
        "instruction_following": _p(lambda: len(summarize_document(sci_txt, max_sentences=1).key_points) <= 1, "Respects max_sentences=1"),
        "context_understanding": _p(lambda: verify_claim_grounding("Photosynthesis converts carbon dioxide into glucose.", sci_sents)[0], "Grounding accepts entailed claim"),
        "factual_qa": _p(lambda: abs(float(solve_math_expression("7 + 5")["value"]) - 12.0) < 1e-9, "Exact arithmetic fact"),
    }
    passed = sum(1 for v in by_domain.values() if v["passed"])
    return {
        "layer": "deterministic_symbolic_only_no_neural_lm",
        "passed": passed,
        "total": len(by_domain),
        "pass_rate": round(passed / max(1, len(by_domain)), 4),
        "by_domain": by_domain,
    }


def render_15domain_report_markdown(report: Dict[str, Any]) -> str:
    neu = report["neural_only"]
    ret = report["retrieval_assisted"]
    sym = report["deterministic_symbolic"]
    vm = neu["val_metrics"]
    tm = neu.get("test_metrics") or {}
    lines = [
        "# Brainstine Phase 18 — 15-Domain Layered Intelligence Benchmark",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        "- **Policy:** Three strictly separated layers — **never** combined into one score.",
        "",
        "## 1. Layer A — Neural Language Model Only (`BrainstineLM` Weights)",
        "",
        f"- **Label:** `{neu['label']}` | **Dataset:** `{neu['dataset_dir']}`",
        f"- **Val:** loss=`{vm['loss_nats']:.4f}`, ppl=`{vm['perplexity']:.2f}`, **BPB=`{vm['bits_per_byte']:.4f}`**, "
        f"non-WS acc=`{vm['accuracy_non_whitespace']*100:.2f}%`, all acc=`{vm['accuracy_all_tokens']*100:.2f}%`, "
        f"pred pure-space=`{vm['pred_pure_space_fraction']*100:.1f}%`, unique preds=`{vm['unique_tokens_predicted']}`",
    ]
    if tm:
        lines.append(
            f"- **Test:** loss=`{tm['loss_nats']:.4f}`, ppl=`{tm['perplexity']:.2f}`, **BPB=`{tm['bits_per_byte']:.4f}`**, "
            f"non-WS acc=`{tm['accuracy_non_whitespace']*100:.2f}%`, all acc=`{tm['accuracy_all_tokens']*100:.2f}%`, "
            f"pred pure-space=`{tm['pred_pure_space_fraction']*100:.1f}%`, unique preds=`{tm['unique_tokens_predicted']}`"
        )
    lines.extend([
        f"- **15-domain neural keyword hit rate:** `{neu['summary']['mean_keyword_hit_rate']*100:.1f}%` | "
        f"distinct-1=`{neu['summary']['mean_distinct_1']:.4f}` | rep-3=`{neu['summary']['mean_repeated_trigram_rate']:.4f}`",
        "",
        "## 2. Layer B — Retrieval-Assisted QA (`KnowledgeEngine` + Router, No Neural LM)",
        "",
        f"- **Passed:** **{ret['passed']} / {ret['total']}** (`{ret['pass_rate']*100:.1f}%`)",
        "",
        "| Domain | Passed | Intent | Status | Top Title | Question |",
        "| --- | :---: | --- | --- | --- | --- |",
    ])
    for d in DOMAINS_15:
        r = ret["by_domain"][d]
        lines.append(
            f"| `{d}` | {'PASS' if r['passed'] else 'FAIL'} | `{r['intent_detected']}` | `{r['evidence_status']}` | "
            f"`{r['top_title']}` | {r['question']} |"
        )
    lines.extend([
        "",
        "## 3. Layer C — Deterministic / Symbolic Modules Only (No Neural LM)",
        "",
        f"- **Passed:** **{sym['passed']} / {sym['total']}** (`{sym['pass_rate']*100:.1f}%`)",
        "",
    ])
    return "\n".join(lines) + "\n"
