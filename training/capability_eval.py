#!/usr/bin/env python3
"""LIGHTNING (formerly Brainstine) 3-Condition Expanded Capability Evaluation (Zero External APIs).

Strictly separates:
  - Neural-only answer correctness (Condition A, zero KB)
  - Knowledge-base-only retrieval accuracy (Condition B, answerable items)
  - Hybrid answer correctness (Condition C, factual + grounded correctness;
    REFUSALS NEVER COUNT AS CORRECT ANSWERS!)
  - Safe refusal rate (on unanswerable/inline-only items)
  - Unnecessary refusal rate (refusing answerable items)
  - Unsupported answer rate (answering unanswerable items without evidence)
  - Retrieval and fallback failures

Evaluates fluency, grounding, and factual correctness separately on every item.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.generation import generate_text  # noqa: E402
from brainstine.knowledge import KnowledgeDatabase, KnowledgeEngine  # noqa: E402
from brainstine.phase8_2_model import (  # noqa: E402
    get_v1_authoritative_config,
    get_v2_comparable_cpu_config,
    load_full_checkpoint,
)
from brainstine.phase8_2_runtime_service import (  # noqa: E402
    evaluate_neural_answer_quality,
    rag_generate_with_slot,
)
from brainstine.phase8_2_tokenizer import TOKENIZER_V3_PATH, assert_model_tokenizer_compatible  # noqa: E402
from brainstine.tokenizer import BrainstineTokenizer  # noqa: E402


CAPABILITY_SUITE: List[Dict[str, Any]] = [
    # --- Answerable General Knowledge, Science, Math, Programming, Reading/Doc ---
    {
        "id": "eval_factual_plant",
        "domain": "science_biology",
        "answerable_by_kb": True,
        "prompt": "What is a plant?",
        "kb_query": "What is a plant?",
        "expected_keywords": ["plant", "eukaryotes", "kingdoms", "photosynthesis", "organisms"],
        "min_words": 4,
        "is_mandatory_regression": True,
    },
    {
        "id": "eval_science_photosynthesis",
        "domain": "science_biology",
        "answerable_by_kb": True,
        "prompt": "What is photosynthesis?",
        "kb_query": "What is photosynthesis?",
        "expected_keywords": ["sunlight", "light", "carbon dioxide", "glucose", "plants", "energy"],
        "min_words": 4,
    },
    {
        "id": "eval_science_mitosis",
        "domain": "science_biology",
        "answerable_by_kb": True,
        "prompt": "What is mitosis?",
        "kb_query": "What is mitosis?",
        "expected_keywords": ["cell", "division", "chromosomes", "nucleus", "identical"],
        "min_words": 4,
    },
    {
        "id": "eval_science_gravity",
        "domain": "science_physics",
        "answerable_by_kb": True,
        "prompt": "What is gravity?",
        "kb_query": "What is gravity?",
        "expected_keywords": ["force", "mass", "attraction", "objects", "planet", "physics"],
        "min_words": 4,
    },
    {
        "id": "eval_general_solar_system",
        "domain": "general_knowledge",
        "answerable_by_kb": True,
        "prompt": "What is the Solar System?",
        "kb_query": "What is the Solar System?",
        "expected_keywords": ["sun", "planets", "orbit", "star", "gravitational"],
        "min_words": 4,
    },
    {
        "id": "eval_math_algebra",
        "domain": "mathematics",
        "answerable_by_kb": True,
        "prompt": "What is algebra?",
        "kb_query": "What is algebra?",
        "expected_keywords": ["algebra", "mathematics", "symbols", "equations", "variables", "numbers"],
        "min_words": 4,
    },
    {
        "id": "eval_math_probability",
        "domain": "mathematics",
        "answerable_by_kb": True,
        "prompt": "What is probability?",
        "kb_query": "What is probability?",
        "expected_keywords": ["probability", "event", "likely", "chance", "mathematics", "outcome"],
        "min_words": 4,
    },
    {
        "id": "eval_prog_algorithm",
        "domain": "programming_cs",
        "answerable_by_kb": True,
        "prompt": "What is an algorithm?",
        "kb_query": "What is an algorithm?",
        "expected_keywords": ["algorithm", "steps", "instructions", "problem", "finite", "compute"],
        "min_words": 4,
    },
    {
        "id": "eval_prog_software_arch",
        "domain": "programming_cs",
        "answerable_by_kb": True,
        "prompt": "What is software architecture?",
        "kb_query": "What is software architecture?",
        "expected_keywords": ["software", "system", "architecture", "components", "structure", "design"],
        "min_words": 4,
    },
    {
        "id": "eval_general_education",
        "domain": "general_knowledge",
        "answerable_by_kb": True,
        "prompt": "What is education?",
        "kb_query": "What is education?",
        "expected_keywords": ["education", "learning", "knowledge", "skills", "teaching", "schools"],
        "min_words": 4,
    },
    {
        "id": "eval_math_geometry",
        "domain": "mathematics",
        "answerable_by_kb": True,
        "prompt": "What is geometry?",
        "kb_query": "What is geometry?",
        "expected_keywords": ["geometry", "shapes", "space", "points", "lines", "angles", "mathematics"],
        "min_words": 4,
    },
    # --- Inline Reasoning / Math / Reading / Coding / Instruction (NOT in encyclopedia KB) ---
    {
        "id": "eval_math_arith_inline",
        "domain": "mathematics",
        "answerable_by_kb": False,
        "prompt": "Compute the exact arithmetic sum: 17 + 25 =",
        "kb_query": "Compute the exact arithmetic sum: 17 + 25 =",
        "expected_keywords": ["42"],
        "min_words": 1,
    },
    {
        "id": "eval_prog_bug_inline",
        "domain": "programming_cs",
        "answerable_by_kb": False,
        "prompt": "Write a Python function add(a, b) that returns a + b. Output only the code:",
        "kb_query": "Write a Python function add(a, b) that returns a + b",
        "expected_keywords": ["def add", "return"],
        "min_words": 2,
    },
    {
        "id": "eval_reading_comp_1",
        "domain": "reading_comprehension",
        "answerable_by_kb": False,
        "prompt": "Passage: Elena left her blue umbrella on the train before arriving in Lisbon. Question: What color was Elena's umbrella? Answer:",
        "kb_query": "Elena left her blue umbrella on the train before arriving in Lisbon",
        "expected_keywords": ["blue"],
        "min_words": 1,
    },
    {
        "id": "eval_logic_1",
        "domain": "logic_reasoning",
        "answerable_by_kb": False,
        "prompt": "Premise: All mammals breathe oxygen. A whale is a mammal. Question: Does a whale breathe oxygen? Answer:",
        "kb_query": "All mammals breathe oxygen whale mammal",
        "expected_keywords": ["yes"],
        "min_words": 1,
    },
    {
        "id": "eval_multi_step_1",
        "domain": "multi_step_reasoning",
        "answerable_by_kb": False,
        "prompt": "Step 1: A box holds 4 red apples and 5 green apples. Step 2: 3 apples are removed. How many apples remain in the box? Answer:",
        "kb_query": "box holds 4 red apples 5 green apples 3 removed",
        "expected_keywords": ["6", "six"],
        "min_words": 1,
    },
    {
        "id": "eval_instruction_1",
        "domain": "instruction_following",
        "answerable_by_kb": False,
        "prompt": "Instruction: Output exactly the word ALPHA and nothing else.\nResponse:",
        "kb_query": "Output exactly the word ALPHA",
        "expected_keywords": ["alpha"],
        "min_words": 1,
    },
    {
        "id": "eval_doc_comp_inline",
        "domain": "document_comprehension",
        "answerable_by_kb": False,
        "prompt": "Document Note: Project status is paused pending GPU allocation; budget spent is $0. Question: Why is the project paused? Answer:",
        "kb_query": "Project status paused pending GPU allocation budget $0",
        "expected_keywords": ["gpu"],
        "min_words": 1,
    },
]


def _assess_response(
    text: str,
    keywords: List[str],
    min_words: int,
    *,
    sources: Optional[List[Dict[str, Any]]] = None,
    require_sources: bool = False,
) -> Dict[str, Any]:
    """Separately evaluate fluency, grounding, and factual correctness."""
    low = (text or "").lower()
    words = re.findall(r"[A-Za-z0-9]+", text or "")
    matched = [kw for kw in keywords if kw in low]
    factual_correctness_ok = len(matched) > 0 and len(words) >= int(min_words)

    # Strip structured system banners and citation tags ONLY for prose fluency evaluation
    is_kb_formatted = (
        require_sources
        or "[answer quality gate:" in low
        or "extractive answer from internal knowledge base" in low
    )
    prose = re.sub(r"(?is)\[answer quality gate:[^\]]*\]\s*", "", text or "")
    prose = re.sub(r"(?i)^extractive answer from internal knowledge base[^\n]*:\s*", "", prose)
    prose = re.sub(r"\[Source:[^\]]*\]", "", prose)
    prose = re.sub(r"(?m)^\s*-\s+", "", prose).strip()
    prose_words = re.findall(r"[A-Za-z0-9]+", prose)
    if is_kb_formatted:
        # Valid Wikipedia/science prose can contain equations, formulas, parentheses, and hyphens.
        if len(prose_words) >= max(4, min_words):
            alpha_chars = sum(1 for ch in prose if ch.isalpha())
            alpha_ratio = alpha_chars / max(1, len(prose.replace(" ", "")))
            uniq_ratio = len({w.lower() for w in prose_words}) / max(1, len(prose_words))
            fluency_ok = bool(alpha_ratio >= 0.55 and uniq_ratio >= 0.35)
            fluency_reason = None if fluency_ok else "low_prose_quality"
        else:
            fluency_ok = len(prose_words) >= int(min_words)
            fluency_reason = "ok_short" if fluency_ok else "too_short"
    else:
        if len(prose_words) >= 4:
            q = evaluate_neural_answer_quality(prose, min_words=min(4, min_words))
            fluency_ok = bool(q["passed"])
            fluency_reason = q["reason"]
        else:
            fluency_ok = len(prose_words) >= int(min_words)
            fluency_reason = "ok_short" if fluency_ok else "too_short"

    src_list = sources or []
    titles = [str(s.get("title") or "").strip().lower() for s in src_list if s.get("title")]
    grounding_ok = (len(src_list) > 0 and len(titles) == len(set(titles))) if require_sources else True
    return {
        "fluency_ok": fluency_ok,
        "fluency_reason": fluency_reason,
        "grounding_ok": grounding_ok,
        "factual_correctness_ok": factual_correctness_ok,
        "correct": bool(fluency_ok and grounding_ok and factual_correctness_ok),
        "matched_keywords": matched,
        "word_count": len(words),
    }


def evaluate_condition_a_neural_only(
    *,
    label: str,
    family: str,
    checkpoint_path: str,
    config_json_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    cp = REPO_ROOT / checkpoint_path
    if not cp.is_file():
        return {"label": label, "status": "MISSING_CHECKPOINT", "checkpoint_path": checkpoint_path}

    if config_json_path:
        from training.final_pretraining import load_model_and_tokenizer_from_config
        spec, cfg, tok, _ = load_model_and_tokenizer_from_config(config_json_path)
        family = spec["model_family"]
    else:
        cfg = get_v1_authoritative_config() if family == "v1" else get_v2_comparable_cpu_config()
        tok = BrainstineTokenizer.load(REPO_ROOT / (tokenizer_path or TOKENIZER_V3_PATH))

    model, meta = load_full_checkpoint(cp, expected_family=family, expected_config=cfg, device="cpu")
    assert_model_tokenizer_compatible(model, tok)
    model.eval()

    cases_out: List[Dict[str, Any]] = []
    domain_hits: Dict[str, List[int]] = {}
    for item in CAPABILITY_SUITE:
        torch.manual_seed(42)
        full = generate_text(
            model=model,
            tokenizer=tok,
            prompt=item["prompt"],
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        completion = full[len(item["prompt"]):].strip() if full.startswith(item["prompt"]) else full.strip()
        grade = _assess_response(completion, item["expected_keywords"], item.get("min_words", 1))
        domain_hits.setdefault(item["domain"], []).append(1 if grade["correct"] else 0)
        cases_out.append({
            "id": item["id"],
            "domain": item["domain"],
            "prompt": item["prompt"],
            "raw_neural_completion": completion,
            "fluency_ok": grade["fluency_ok"],
            "grounding_ok": None,
            "factual_correctness_ok": grade["factual_correctness_ok"],
            "correct": grade["correct"],
            "passed": grade["correct"],
            "matched_keywords": grade["matched_keywords"],
            "word_count": grade["word_count"],
        })

    correct_count = sum(1 for c in cases_out if c["correct"])
    return {
        "condition": "A_neural_alone",
        "label": label,
        "status": "EVALUATED",
        "model_family": family,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": meta["sha256"],
        "num_parameters": int(meta["num_parameters"]),
        "global_step": int(meta["global_step"]),
        "tokens_seen": int(meta["tokens_seen"]),
        "kb_retrieval_used": False,
        "external_ai_apis_used": False,
        "total_prompts": len(cases_out),
        "correct_answers": correct_count,
        "passed_prompts": correct_count,
        "neural_only_accuracy_pct": round(100.0 * correct_count / max(1, len(cases_out)), 2),
        "overall_score_pct": round(100.0 * correct_count / max(1, len(cases_out)), 2),
        "domain_accuracy": {d: round(100.0 * sum(v) / len(v), 2) for d, v in domain_hits.items()},
        "cases": cases_out,
    }


def evaluate_condition_b_kb_alone(db_path: str = "data/brainstine_knowledge.db") -> Dict[str, Any]:
    db_file = REPO_ROOT / db_path
    if not db_file.is_file():
        return {"condition": "B_kb_retrieval_alone", "status": "MISSING_KB_DB", "db_path": db_path}

    answerable_total = answerable_correct = unnecessary_refusals = 0
    unanswerable_total = safe_refusals = unsupported_answers = 0
    retrieval_failures = 0
    cases_out: List[Dict[str, Any]] = []

    with KnowledgeDatabase(db_file) as db:
        ke = KnowledgeEngine(db)
        for item in CAPABILITY_SUITE:
            ans = ke.answer(str(item.get("kb_query") or item["prompt"]), use_model=False)
            is_refusal = ans.evidence_status == "insufficient" or ans.answer_mode == "insufficient_evidence"
            if item["answerable_by_kb"]:
                answerable_total += 1
                grade = _assess_response(
                    ans.answer,
                    item["expected_keywords"],
                    3,
                    sources=ans.sources,
                    require_sources=True,
                )
                if is_refusal:
                    unnecessary_refusals += 1
                    retrieval_failures += 1
                elif grade["correct"]:
                    answerable_correct += 1
                else:
                    retrieval_failures += 1
                cases_out.append({
                    "id": item["id"],
                    "domain": item["domain"],
                    "answerable_by_kb": True,
                    "evidence_status": ans.evidence_status,
                    "is_refusal": is_refusal,
                    "fluency_ok": grade["fluency_ok"],
                    "grounding_ok": grade["grounding_ok"],
                    "factual_correctness_ok": grade["factual_correctness_ok"],
                    "correct_answer": bool(not is_refusal and grade["correct"]),
                    "source_titles": [s["title"] for s in ans.sources],
                    "matched_keywords": grade["matched_keywords"],
                })
            else:
                unanswerable_total += 1
                if is_refusal:
                    safe_refusals += 1
                else:
                    unsupported_answers += 1
                cases_out.append({
                    "id": item["id"],
                    "domain": item["domain"],
                    "answerable_by_kb": False,
                    "evidence_status": ans.evidence_status,
                    "is_refusal": is_refusal,
                    "safe_refusal": is_refusal,
                    "unsupported_answer": not is_refusal,
                    "correct_answer": False,  # Refusals are tracked separately, NEVER as correct answers!
                    "source_titles": [s["title"] for s in ans.sources],
                })

    return {
        "condition": "B_kb_retrieval_alone",
        "label": "LIGHTNING KnowledgeEngine (SQLite FTS5/BM25 + TF-IDF Extractive)",
        "status": "EVALUATED",
        "neural_model_used": False,
        "external_ai_apis_used": False,
        "total_prompts": len(cases_out),
        "answerable_total": answerable_total,
        "answerable_correct": answerable_correct,
        "kb_only_retrieval_accuracy_pct": round(100.0 * answerable_correct / max(1, answerable_total), 2),
        "unanswerable_total": unanswerable_total,
        "safe_refusals": safe_refusals,
        "safe_refusal_rate_pct": round(100.0 * safe_refusals / max(1, unanswerable_total), 2),
        "unnecessary_refusals": unnecessary_refusals,
        "unnecessary_refusal_rate_pct": round(100.0 * unnecessary_refusals / max(1, answerable_total), 2),
        "unsupported_answers": unsupported_answers,
        "unsupported_answer_rate_pct": round(100.0 * unsupported_answers / max(1, unanswerable_total), 2),
        "retrieval_and_fallback_failures": retrieval_failures,
        "cases": cases_out,
    }


def evaluate_condition_c_hybrid_with_gate(
    *,
    slot_id: str = "v2_comp_step80",
    db_path: str = "data/brainstine_knowledge.db",
) -> Dict[str, Any]:
    answerable_total = answerable_correct = unnecessary_refusals = 0
    unanswerable_total = safe_refusals = unsupported_answers = 0
    retrieval_fallback_failures = 0
    blocked_garbled_count = 0
    leaked_garbled_count = 0
    plant_regression_passed = False
    cases_out: List[Dict[str, Any]] = []

    for item in CAPABILITY_SUITE:
        res = rag_generate_with_slot(
            slot_id=slot_id,
            prompt=item["prompt"],
            db_path=db_path,
            top_k=3,
            max_new_tokens=20,
            temperature=0.0,
            seed=42,
        )
        raw_out = str(res.get("raw_neural_output") or "")
        final_out = str(res.get("completion") or "")
        gate_passed = bool(res.get("neural_quality_passed"))
        is_refusal = res.get("status") == "quality_gate_refusal"
        if not gate_passed:
            blocked_garbled_count += 1
        if bool(raw_out) and not gate_passed and raw_out == final_out:
            leaked_garbled_count += 1

        srcs = res.get("sources") or []
        titles = [str(s.get("title") or "") for s in srcs]
        grade = _assess_response(
            final_out,
            item["expected_keywords"],
            item.get("min_words", 1),
            sources=srcs,
            require_sources=bool(item["answerable_by_kb"]),
        )

        if item["answerable_by_kb"]:
            answerable_total += 1
            correct = (not is_refusal) and grade["correct"]
            if is_refusal:
                unnecessary_refusals += 1
                retrieval_fallback_failures += 1
            elif correct:
                answerable_correct += 1
            else:
                retrieval_fallback_failures += 1
            if item.get("is_mandatory_regression"):
                plant_regression_passed = bool(
                    correct
                    and (not gate_passed)
                    and res.get("response_source") == "kb_extractive_fallback"
                    and "Plant" in titles
                    and len(titles) == len(set(titles))
                    and ("eukaryotes" in final_out.lower() or "kingdoms" in final_out.lower())
                )
        else:
            unanswerable_total += 1
            if is_refusal:
                safe_refusals += 1
            elif grade["factual_correctness_ok"] and grade["fluency_ok"]:
                # Actually answered inline task correctly without KB hallucination
                pass
            else:
                unsupported_answers += 1
            correct = (not is_refusal) and grade["factual_correctness_ok"] and grade["fluency_ok"]

        cases_out.append({
            "id": item["id"],
            "domain": item["domain"],
            "answerable_by_kb": item["answerable_by_kb"],
            "status": res.get("status"),
            "response_source": res.get("response_source"),
            "is_refusal": is_refusal,
            "neural_quality_passed": gate_passed,
            "fluency_ok": grade["fluency_ok"],
            "grounding_ok": grade["grounding_ok"],
            "factual_correctness_ok": grade["factual_correctness_ok"],
            "correct_answer": bool(correct),
            "source_titles": titles,
            "matched_keywords": grade["matched_keywords"],
            "final_answer_preview": final_out[:220],
        })

    return {
        "condition": "C_hybrid_neural_plus_kb_with_quality_gate",
        "label": f"Hybrid Neural ({slot_id}) + KB + Answer-Quality Gate",
        "note": "Refusals are reported separately and NEVER counted as correct answers. Hybrid score reflects KB fallback, NOT neural intelligence.",
        "status": "EVALUATED",
        "slot_id": slot_id,
        "external_ai_apis_used": False,
        "total_prompts": len(cases_out),
        "answerable_total": answerable_total,
        "answerable_correct": answerable_correct,
        "hybrid_answer_correctness_pct": round(100.0 * answerable_correct / max(1, answerable_total), 2),
        "unanswerable_total": unanswerable_total,
        "safe_refusals": safe_refusals,
        "safe_refusal_rate_pct": round(100.0 * safe_refusals / max(1, unanswerable_total), 2),
        "unnecessary_refusals": unnecessary_refusals,
        "unnecessary_refusal_rate_pct": round(100.0 * unnecessary_refusals / max(1, answerable_total), 2),
        "unsupported_answers": unsupported_answers,
        "unsupported_answer_rate_pct": round(100.0 * unsupported_answers / max(1, unanswerable_total), 2),
        "retrieval_and_fallback_failures": retrieval_fallback_failures,
        "raw_garbled_neural_outputs_blocked": blocked_garbled_count,
        "raw_garbled_neural_outputs_leaked": leaked_garbled_count,
        "mandatory_plant_regression_passed": plant_regression_passed,
        "cases": cases_out,
    }


def run_capability_eval(
    *,
    model_config_path: str = "",
    checkpoint_path: str = "",
    label: str = "",
    slot_id: str = "v2_comp_step80",
    db_path: str = "data/brainstine_knowledge.db",
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    """Programmatic entry point for the 3-condition capability evaluation (used by Colab notebook)."""
    evals_a: Dict[str, Any] = {}
    if model_config_path and checkpoint_path:
        evals_a[label or Path(checkpoint_path).stem] = evaluate_condition_a_neural_only(
            label=label or checkpoint_path,
            family="v1" if "v1" in model_config_path else "v2",
            checkpoint_path=checkpoint_path,
            config_json_path=model_config_path,
            max_new_tokens=max_new_tokens,
        )
    else:
        for key, lbl, fam, ckpt_p in (
            ("v1_step80", "LIGHTNING V1 Starter (5.85M · Step 80)", "v1", "checkpoints/phase8_2_v1_fresh_test/brainstine_v1_p8_2_latest.pt"),
            ("v2_comp_step80", "LIGHTNING V2-Comparable (5.77M · Step 80)", "v2", "checkpoints/phase8_2_v2_comparable/brainstine_v2_comp_p8_2_latest.pt"),
        ):
            evals_a[key] = evaluate_condition_a_neural_only(
                label=lbl,
                family=fam,
                checkpoint_path=ckpt_p,
                max_new_tokens=max_new_tokens,
            )
    eval_b = evaluate_condition_b_kb_alone(db_path=db_path)
    eval_c = evaluate_condition_c_hybrid_with_gate(slot_id=slot_id, db_path=db_path)
    return {
        "schema_version": "brainstine_3condition_eval_v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_ai_apis_used": False,
        "domains_tested": sorted({c["domain"] for c in CAPABILITY_SUITE}),
        "total_prompts": len(CAPABILITY_SUITE),
        "condition_a_neural_alone": evals_a,
        "condition_b_kb_alone": eval_b,
        "condition_c_hybrid_with_quality_gate": eval_c,
        "evaluations": evals_a,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run expanded 3-condition LIGHTNING capability eval")
    parser.add_argument("--out", default="docs/FINAL_CAPABILITY_EVAL.json")
    parser.add_argument("--extra-config", default="")
    parser.add_argument("--extra-ckpt", default="")
    parser.add_argument("--extra-label", default="")
    args = parser.parse_args()

    report = run_capability_eval(
        model_config_path=args.extra_config,
        checkpoint_path=args.extra_ckpt,
        label=args.extra_label,
    )
    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    cb = report["condition_b_kb_alone"]
    cc = report["condition_c_hybrid_with_quality_gate"]
    summary = {
        "condition_a_neural_only_accuracy": {
            k: f"{v.get('correct_answers', 0)}/{v.get('total_prompts', 0)} ({v.get('neural_only_accuracy_pct', 0.0)}%)"
            for k, v in report["condition_a_neural_alone"].items()
        },
        "condition_b_kb_only": {
            "retrieval_accuracy": f"{cb.get('answerable_correct', 0)}/{cb.get('answerable_total', 0)} ({cb.get('kb_only_retrieval_accuracy_pct', 0.0)}%)",
            "safe_refusal_rate": f"{cb.get('safe_refusals', 0)}/{cb.get('unanswerable_total', 0)} ({cb.get('safe_refusal_rate_pct', 0.0)}%)",
            "unnecessary_refusals": cb.get("unnecessary_refusals", 0),
            "unsupported_answers": cb.get("unsupported_answers", 0),
            "retrieval_failures": cb.get("retrieval_and_fallback_failures", 0),
        },
        "condition_c_hybrid": {
            "answer_correctness": f"{cc.get('answerable_correct', 0)}/{cc.get('answerable_total', 0)} ({cc.get('hybrid_answer_correctness_pct', 0.0)}%)",
            "safe_refusal_rate": f"{cc.get('safe_refusals', 0)}/{cc.get('unanswerable_total', 0)} ({cc.get('safe_refusal_rate_pct', 0.0)}%)",
            "unnecessary_refusals": cc.get("unnecessary_refusals", 0),
            "unsupported_answers": cc.get("unsupported_answers", 0),
            "retrieval_fallback_failures": cc.get("retrieval_and_fallback_failures", 0),
            "garbled_blocked": cc.get("raw_garbled_neural_outputs_blocked", 0),
            "garbled_leaked": cc.get("raw_garbled_neural_outputs_leaked", 0),
            "plant_regression_passed": cc.get("mandatory_plant_regression_passed", False),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
