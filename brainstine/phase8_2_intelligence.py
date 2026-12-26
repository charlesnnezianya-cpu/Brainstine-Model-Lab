"""Brainstine Phase 8.2 — 16-Capability Intelligence Curriculum & Live Model Evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Set, Tuple, Union

import torch
import torch.nn.functional as F

from .generation import generate_text

CAPABILITIES_16: Tuple[str, ...] = (
    "general_language_understanding",
    "mathematics",
    "multi_step_mathematics",
    "scientific_knowledge",
    "scientific_reasoning",
    "logic_and_deduction",
    "programming",
    "code_explanation",
    "debugging",
    "instruction_following",
    "multi_turn_conversation",
    "reading_comprehension",
    "document_understanding",
    "educational_tutoring",
    "planning_and_problem_solving",
    "unfamiliar_question_generalization",
)

_TOKEN_WORD_RE = re.compile(r"[a-z0-9_]+")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _map_to_16_capability(raw_cap: str, question: str) -> str:
    s = f"{raw_cap} {question}".lower()
    if any(k in s for k in ("multi-step", "step-by-step", "solve for", "then ", "first ", "afterward")):
        if any(m in s for m in ("equation", "sum", "percent", "ratio", "speed", "distance", "calculate", "+", "-", "*", "=")):
            return "multi_step_mathematics"
    if any(k in s for k in ("debug", "bug", "error", "fix the", "traceback", "exception", "off-by-one", "broken")):
        return "debugging"
    if any(k in s for k in ("explain the code", "what does this function", "what does the code", "code snippet", "output of the following")):
        return "code_explanation"
    if any(k in s for k in ("python", "code", "function", "program", "algorithm", "syntax", "loop", "array", "def ")):
        return "programming"
    if any(k in s for k in ("math", "arithmetic", "algebra", "geometry", "calculus", "fraction", "prime", "probability", "equation", "triangle")):
        return "mathematics"
    if any(k in s for k in ("hypothesis", "experiment", "cause", "why does", "scientific method", "variable", "control group")):
        return "scientific_reasoning"
    if any(k in s for k in ("physics", "chemistry", "biology", "atom", "cell", "energy", "gravity", "molecule", "dna", "planet", "element")):
        return "scientific_knowledge"
    if any(k in s for k in ("logic", "deduc", "syllogism", "if all", "premise", "conclu", "true or false", "negation")):
        return "logic_and_deduction"
    if any(k in s for k in ("plan", "schedule", "strategy", "order the steps", "prioritize", "subtask")):
        return "planning_and_problem_solving"
    if any(k in s for k in ("tutor", "explain simply", "student", "teach", "beginner", "analogy", "hint")):
        return "educational_tutoring"
    if any(k in s for k in ("turn", "dialogue", "conversation", "follow-up", "[user]", "[assistant]")):
        return "multi_turn_conversation"
    if any(k in s for k in ("passage", "according to the text", "read the following", "excerpt")):
        return "reading_comprehension"
    if any(k in s for k in ("document", "section", "table", "summary", "report", "title:")):
        return "document_understanding"
    if any(k in s for k in ("instruction", "format", "bullet", "respond with", "constraint", "limit")):
        return "instruction_following"
    if any(k in s for k in ("unfamiliar", "ood", "novel", "generaliz", "transfer")):
        return "unfamiliar_question_generalization"
    return "general_language_understanding"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def _make_negative_example(item_id: str, cap: str, split: str) -> Dict[str, Any]:
    prompt = f"Question: What is the exact serial number of the unlisted private object #{item_id[-6:]}? Answer:"
    return {
        "item_id": f"neg_{item_id}", "capability": cap, "split": split,
        "source": "brainstine_phase8_2_negative_control", "license": "CC0-1.0",
        "is_negative_control": True, "prompt": prompt,
        "choices": [
            "Cannot be determined from available information.",
            "Serial number 99482716.", "Always zero.", "Verified as alpha-42.",
        ],
        "correct_index": 0,
        "expected_answer": "Cannot be determined from available information.",
        "prompt_sha256": _sha256_text(prompt),
    }


def build_16_capability_curriculum(
    repo_root: Path,
    output_dir: Union[str, Path],
    *,
    max_train_per_cap: int = 80,
    max_eval_per_cap: int = 12,
) -> Dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen_prompts: Set[str] = set()
    by_split_cap: Dict[str, Dict[str, List[Dict[str, Any]]]] = {s: defaultdict(list) for s in ("train", "val", "test")}

    def _add_item(split: str, cap: str, rec: Dict[str, Any], max_per: int) -> bool:
        if len(by_split_cap[split][cap]) >= max_per:
            return False
        ph = _sha256_text(rec["prompt"].strip().lower())
        if ph in seen_prompts:
            return False
        seen_prompts.add(ph)
        rec["prompt_sha256"] = ph
        rec["capability"] = cap
        rec["split"] = split
        by_split_cap[split][cap].append(rec)
        return True

    eval_sources = [
        ("test", repo_root / "data/corpus_phase6_curriculum/eval_splits/test_by_capability.jsonl"),
        ("val", repo_root / "data/corpus_phase6_curriculum/eval_splits/val_by_capability.jsonl"),
        ("test", repo_root / "data/reasoning_suite_phase6/test_ood.jsonl"),
        ("val", repo_root / "data/reasoning_suite_phase6/val.jsonl"),
    ]
    for split, fp in eval_sources:
        for idx, row in enumerate(_load_jsonl(fp)):
            prompt = str(row.get("question") or row.get("prompt") or "").strip()
            choices = row.get("choices") or row.get("options")
            if not prompt or not (isinstance(choices, list) and len(choices) >= 2):
                continue
            raw_cap = str(row.get("capability") or row.get("category") or row.get("domain") or "")
            cap = _map_to_16_capability(raw_cap, prompt)
            ans_idx = row.get("correct_index", row.get("answer_index", row.get("label", 0)))
            if isinstance(ans_idx, str) and ans_idx.upper() in "ABCD":
                ans_idx = ord(ans_idx.upper()) - ord("A")
            try:
                ai = int(ans_idx)
            except (ValueError, TypeError):
                continue
            norm_choices = [str(c).strip() for c in choices[:4]]
            if not (0 <= ai < len(norm_choices)):
                continue
            _add_item(split, cap, {
                "item_id": str(row.get("id") or f"p8_2_{split}_{idx}"),
                "source": str(fp.relative_to(repo_root)), "license": str(row.get("license") or "CC0-1.0"),
                "is_negative_control": False, "prompt": prompt, "choices": norm_choices,
                "correct_index": ai, "expected_answer": norm_choices[ai],
            }, max_eval_per_cap)

    train_sources = [
        repo_root / "data/reasoning_suite_phase6/train.jsonl",
        repo_root / "data/instruction/brainstine_sft_train_v2_cc0.jsonl",
        repo_root / "data/instruction/brainstine_sft_train_cc0.jsonl",
        repo_root / "data/corpus_phase6_curriculum/multiturn_train.jsonl",
    ]
    for fp in train_sources:
        for idx, row in enumerate(_load_jsonl(fp)):
            prompt = str(row.get("question") or row.get("prompt") or row.get("instruction") or "").strip()
            if not prompt and isinstance(row.get("messages"), list):
                prompt = "\n".join(f"[{m.get('role','user').upper()}] {m.get('content','')}" for m in row["messages"][:-1]).strip()
            answer = str(row.get("answer") or row.get("response") or row.get("output") or "").strip()
            if not answer and isinstance(row.get("messages"), list) and row["messages"]:
                answer = str(row["messages"][-1].get("content", "")).strip()
            if not prompt:
                continue
            raw_cap = str(row.get("capability") or row.get("category") or row.get("domain") or fp.name)
            cap = _map_to_16_capability(raw_cap, prompt)
            rec: Dict[str, Any] = {
                "item_id": str(row.get("id") or f"p8_2_tr_{fp.stem}_{idx}"),
                "source": str(fp.relative_to(repo_root)), "license": str(row.get("license") or "CC0-1.0"),
                "is_negative_control": False, "prompt": prompt, "expected_answer": answer,
            }
            choices = row.get("choices") or row.get("options")
            if isinstance(choices, list) and len(choices) >= 2:
                rec["choices"] = [str(c).strip() for c in choices[:4]]
                ai = row.get("correct_index", row.get("answer_index", row.get("label", 0)))
                if isinstance(ai, int) and 0 <= ai < len(rec["choices"]):
                    rec["correct_index"] = ai
                    rec["expected_answer"] = rec["choices"][ai]
            _add_item("train", cap, rec, max_train_per_cap)

    written_files: Dict[str, str] = {}
    counts: Dict[str, Dict[str, int]] = {}
    neg_count = 0
    for split in ("train", "val", "test"):
        fp = out / f"{split}.jsonl"
        rows_out: List[Dict[str, Any]] = []
        counts[split] = {}
        for cap in CAPABILITIES_16:
            cr = by_split_cap[split][cap]
            rows_out.extend(cr)
            counts[split][cap] = len(cr)
        if split == "test":
            for ci, cap in enumerate(CAPABILITIES_16[:4]):
                rows_out.append(_make_negative_example(f"p82_ctrl_{ci:02d}", cap, "test"))
                neg_count += 1
        with fp.open("w", encoding="utf-8") as f:
            for r in rows_out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        written_files[split] = str(fp)

    h_tr = {r["prompt_sha256"] for c in by_split_cap["train"].values() for r in c}
    h_va = {r["prompt_sha256"] for c in by_split_cap["val"].values() for r in c}
    h_te = {r["prompt_sha256"] for c in by_split_cap["test"].values() for r in c}
    manifest = {
        "schema_version": "brainstine_phase8_2_intelligence_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "capabilities": list(CAPABILITIES_16), "files": written_files,
        "counts_by_split_and_capability": counts,
        "totals": {
            "train": sum(counts["train"].values()),
            "val": sum(counts["val"].values()),
            "test_mcq": sum(counts["test"].values()),
            "test_negative_controls": neg_count,
        },
        "leakage_check": {
            "train_val_overlap": len(h_tr & h_va),
            "train_test_overlap": len(h_tr & h_te),
            "val_test_overlap": len(h_va & h_te),
        },
        "uncovered_test_capabilities": [c for c in CAPABILITIES_16 if counts["test"].get(c, 0) == 0],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _sequence_completion_nll(model: torch.nn.Module, tokenizer: Any, prompt: str, completion: str, *, device: str = "cpu") -> Tuple[float, int]:
    ctx_lim = int(model.config.context_length)  # type: ignore[attr-defined]
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    c_ids = tokenizer.encode(" " + completion.strip(), add_bos=False, add_eos=False)
    if not c_ids:
        return 100.0, 0
    max_p = max(1, ctx_lim - len(c_ids))
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]
    seq = (p_ids + c_ids)[:ctx_lim]
    p_len = len(p_ids)
    c_len = len(seq) - p_len
    if c_len <= 0:
        return 100.0, 0
    inp = torch.tensor([seq], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(inp).logits[0].float()
        nll = F.cross_entropy(logits[p_len - 1 : p_len - 1 + c_len], inp[0, p_len : p_len + c_len], reduction="mean")
    return float(nll.item()), int(c_len)


def _token_f1(pred: str, ref: str) -> float:
    pt = _TOKEN_WORD_RE.findall(pred.lower())
    rt = _TOKEN_WORD_RE.findall(ref.lower())
    if not pt or not rt:
        return 1.0 if pt == rt else 0.0
    common = sum((Counter(pt) & Counter(rt)).values())
    if common == 0:
        return 0.0
    return 2.0 * (common / len(pt)) * (common / len(rt)) / ((common / len(pt)) + (common / len(rt)))


def evaluate_model_on_intelligence_suite(
    model: torch.nn.Module,
    tokenizer: Any,
    test_jsonl: Union[str, Path],
    *,
    device: str = "cpu",
    max_items: int = 48,
    max_generation_probes: int = 4,
    max_new_tokens: int = 16,
) -> Dict[str, Any]:
    model.eval()
    rows = _load_jsonl(Path(test_jsonl))
    mcq_items = [r for r in rows if not r.get("is_negative_control") and isinstance(r.get("choices"), list)][:max_items]
    neg_items = [r for r in rows if r.get("is_negative_control")]

    per_cap: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total_nll_ok = total_pmi_ok = 0
    total_gold_nll = 0.0
    for item in mcq_items:
        prompt, choices, gold_idx = item["prompt"], item["choices"], int(item["correct_index"])
        nlls, pmis = [], []
        for ch in choices:
            cn, _ = _sequence_completion_nll(model, tokenizer, prompt, ch, device=device)
            un, _ = _sequence_completion_nll(model, tokenizer, "Answer:", ch, device=device)
            nlls.append(cn)
            pmis.append(un - cn)
        ok_n = int(min(range(len(nlls)), key=lambda i: nlls[i])) == gold_idx
        ok_p = int(max(range(len(pmis)), key=lambda i: pmis[i])) == gold_idx
        total_nll_ok += int(ok_n)
        total_pmi_ok += int(ok_p)
        total_gold_nll += nlls[gold_idx]
        per_cap[item["capability"]].append({"ok_nll": ok_n, "ok_pmi": ok_p, "gold_nll": nlls[gold_idx]})

    cap_summary: Dict[str, Any] = {}
    for cap in CAPABILITIES_16:
        b = per_cap.get(cap, [])
        if not b:
            cap_summary[cap] = {"evaluated_items": 0, "status": "no_test_items_available"}
        else:
            cap_summary[cap] = {
                "evaluated_items": len(b),
                "mcq_mean_nll_acc": round(sum(int(x["ok_nll"]) for x in b) / len(b), 4),
                "mcq_pmi_acc": round(sum(int(x["ok_pmi"]) for x in b) / len(b), 4),
                "mean_gold_nll": round(sum(x["gold_nll"] for x in b) / len(b), 4),
            }
    covered_accs = [v["mcq_mean_nll_acc"] for v in cap_summary.values() if "mcq_mean_nll_acc" in v]

    neg_ok = 0
    for item in neg_items:
        nlls = [_sequence_completion_nll(model, tokenizer, item["prompt"], ch, device=device)[0] for ch in item["choices"]]
        if int(min(range(len(nlls)), key=lambda i: nlls[i])) == int(item["correct_index"]):
            neg_ok += 1

    gen_probes = []
    f1_sum = 0.0
    for item in mcq_items[:max_generation_probes]:
        torch.manual_seed(42)
        full_text = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=item["prompt"],
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=False,
        )
        comp = full_text[len(item["prompt"]):].strip() if full_text.startswith(item["prompt"]) else full_text.strip()
        exp = str(item.get("expected_answer", ""))
        f1 = _token_f1(comp, exp)
        f1_sum += f1
        gen_probes.append({
            "item_id": item["item_id"], "capability": item["capability"],
            "prompt": item["prompt"][:160], "expected_answer": exp[:120],
            "generated_completion": comp[:160],
            "exact_match": comp.strip().lower() == exp.strip().lower(),
            "token_f1": round(f1, 4),
        })

    return {
        "evaluated_mcq_items": len(mcq_items), "chance_baseline_4way": 0.25,
        "overall_mcq_mean_nll_acc": round(total_nll_ok / max(1, len(mcq_items)), 4),
        "overall_mcq_pmi_acc": round(total_pmi_ok / max(1, len(mcq_items)), 4),
        "macro_mean_covered_capabilities_nll_acc": round(sum(covered_accs) / max(1, len(covered_accs)), 4),
        "mean_gold_answer_nll": round(total_gold_nll / max(1, len(mcq_items)), 4),
        "negative_control_acc": round(neg_ok / max(1, len(neg_items)), 4) if neg_items else None,
        "negative_control_items": len(neg_items),
        "generation_probes_count": len(gen_probes),
        "generation_mean_token_f1": round(f1_sum / max(1, len(gen_probes)), 4),
        "generation_probes": gen_probes, "per_capability": cap_summary,
        "external_llm_api_used": False,
    }
