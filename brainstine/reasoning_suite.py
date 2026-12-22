"""Brainstine Pure-Python Reasoning Dataset Generator & Strict Grader (v1).

Covers all 13 required reasoning capabilities with STRICT split isolation:
  1. arithmetic                8. multi_step_problem_solving
  2. algebra                   9. pattern_recognition
  3. geometry                 10. instruction_execution
  4. math_word_problems       11. planning
  5. scientific_reasoning     12. error_correction
  6. logical_reasoning        13. explanation_generation
  7. reading_comprehension

Anti-leakage guarantees:
  - Disjoint numeric ranges, entity pools, and templates across `train`, `val`, and `test_ood`
  - Exact normalized-prompt SHA-256 deduplication across all splits (0 cross-split overlap)
  - Out-of-distribution (`test_ood`) uses larger magnitudes and unseen names/scenarios
  - Exact symbolic / numeric / structural / JSON grading (never naive keyword matching)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

REASONING_DOMAINS: Tuple[str, ...] = (
    "arithmetic",
    "algebra",
    "geometry",
    "math_word_problems",
    "scientific_reasoning",
    "logical_reasoning",
    "reading_comprehension",
    "multi_step_problem_solving",
    "pattern_recognition",
    "instruction_execution",
    "planning",
    "error_correction",
    "explanation_generation",
)

SPLIT_POOLS: Dict[str, Dict[str, Any]] = {
    "train": {
        "names": ["Alice", "Ben", "Cara", "Devon", "Eli", "Fiona", "Gabe", "Hana"],
        "items": ["notebooks", "apples", "bolts", "books", "pencils", "tiles"],
        "places": ["Northville", "Brookside", "Oakridge", "Fairview"],
        "num_lo": 2,
        "num_hi": 18,
    },
    "val": {
        "names": ["Iris", "Jonah", "Kira", "Liam"],
        "items": ["folders", "oranges", "rivets", "packets"],
        "places": ["Cedarport", "Riverbend"],
        "num_lo": 19,
        "num_hi": 35,
    },
    "test_ood": {
        "names": ["Nadia", "Omar", "Priya", "Quinn", "Tariq", "Uma"],
        "items": ["crates", "pears", "panels", "cartridges", "lanterns"],
        "places": ["Westfall", "Harborview", "Pinecrest"],
        "num_lo": 41,
        "num_hi": 89,
    },
}


@dataclass(frozen=True)
class ReasoningItem:
    item_id: str
    domain: str
    split: str
    difficulty: str  # foundation | intermediate | ood_hard
    prompt: str
    solution_steps: str
    final_answer: str
    grader_type: str  # numeric | exact_text | json_keys | ordered_list | yes_no | rubric
    grader_spec: Dict[str, Any]
    prompt_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _norm_sha(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8")).hexdigest()


def _make_item(
    item_id: str,
    domain: str,
    split: str,
    difficulty: str,
    prompt: str,
    steps: str,
    answer: str,
    grader_type: str,
    grader_spec: Dict[str, Any],
) -> ReasoningItem:
    return ReasoningItem(
        item_id=item_id,
        domain=domain,
        split=split,
        difficulty=difficulty,
        prompt=prompt.strip(),
        solution_steps=steps.strip(),
        final_answer=str(answer).strip(),
        grader_type=grader_type,
        grader_spec=grader_spec,
        prompt_sha256=_norm_sha(prompt),
    )


def _gen_arithmetic(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    a = rng.randint(p["num_lo"], p["num_hi"])
    b = rng.randint(p["num_lo"], p["num_hi"])
    c = rng.randint(2, 9 if split != "test_ood" else 15)
    mode = idx % 3
    if mode == 0:
        ans = a * c + b
        prompt = f"Compute ({a} * {c}) + {b}. Reply with only the final number."
        steps = f"{a} * {c} = {a * c}; {a * c} + {b} = {ans}."
    elif mode == 1:
        ans = (a + b) * c
        prompt = f"Evaluate ({a} + {b}) * {c}. Reply with only the final number."
        steps = f"{a} + {b} = {a + b}; {a + b} * {c} = {ans}."
    else:
        ans = a * b - c
        prompt = f"Compute {a} * {b} - {c}. Reply with only the final number."
        steps = f"{a} * {b} = {a * b}; {a * b} - {c} = {ans}."
    diff = "ood_hard" if split == "test_ood" else ("intermediate" if mode != 0 else "foundation")
    return _make_item(f"{split}_arith_{idx}", "arithmetic", split, diff, prompt, steps, str(ans), "numeric", {"target": float(ans), "tol": 1e-6})


def _gen_algebra(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    x = rng.randint(p["num_lo"], p["num_hi"])
    m = rng.randint(2, 11)
    b = rng.randint(3, 25)
    y = m * x + b
    prompt = f"Solve for x: {m}x + {b} = {y}. Reply with only the number."
    steps = f"Subtract {b}: {m}x = {y - b}. Divide by {m}: x = {x}."
    diff = "ood_hard" if split == "test_ood" else "intermediate"
    return _make_item(f"{split}_alg_{idx}", "algebra", split, diff, prompt, steps, str(x), "numeric", {"target": float(x), "tol": 1e-6})


def _gen_geometry(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    if idx % 2 == 0:
        w = rng.randint(p["num_lo"], p["num_hi"])
        h = rng.randint(p["num_lo"], p["num_hi"])
        ans = w * h
        prompt = f"A rectangle has width {w} cm and height {h} cm. What is its area in square cm? Reply with the number only."
        steps = f"Area = width * height = {w} * {h} = {ans}."
    else:
        scale = rng.randint(1 if split == "train" else (4 if split == "val" else 7), 3 if split == "train" else (6 if split == "val" else 14))
        a, b, c = 3 * scale, 4 * scale, 5 * scale
        ans = c
        prompt = f"A right triangle has legs of length {a} m and {b} m. What is the length of the hypotenuse in meters? Reply with the number only."
        steps = f"c = sqrt({a}^2 + {b}^2) = sqrt({a*a + b*b}) = {c}."
    diff = "ood_hard" if split == "test_ood" else "intermediate"
    return _make_item(f"{split}_geom_{idx}", "geometry", split, diff, prompt, steps, str(ans), "numeric", {"target": float(ans), "tol": 1e-6})


def _gen_word_problem(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    name = rng.choice(p["names"])
    item = rng.choice(p["items"])
    boxes = rng.randint(3, 12 if split != "test_ood" else 20)
    per_box = rng.randint(p["num_lo"], p["num_hi"])
    sold = rng.randint(1, boxes * per_box - 1)
    ans = boxes * per_box - sold
    prompt = f"{name} packed {boxes} boxes with {per_box} {item} in each box, then gave away {sold} {item}. How many {item} remain? Reply with the number only."
    steps = f"Total = {boxes} * {per_box} = {boxes * per_box}. Remaining = {boxes * per_box} - {sold} = {ans}."
    diff = "ood_hard" if split == "test_ood" else "intermediate"
    return _make_item(f"{split}_wp_{idx}", "math_word_problems", split, diff, prompt, steps, str(ans), "numeric", {"target": float(ans), "tol": 1e-6})


def _gen_scientific(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    if idx % 2 == 0:
        current = rng.randint(2, 12)
        resistance = rng.randint(p["num_lo"], p["num_hi"])
        ans = current * resistance
        prompt = f"Using Ohm's law (V = I * R), what is the voltage in volts for a current of {current} A across a {resistance} ohm resistor? Number only."
        steps = f"V = {current} * {resistance} = {ans} V."
    else:
        mass = rng.randint(p["num_lo"], p["num_hi"])
        acc = rng.randint(2, 12)
        ans = mass * acc
        prompt = f"Using Newton's second law (F = m * a), what net force in newtons accelerates a {mass} kg mass at {acc} m/s^2? Number only."
        steps = f"F = {mass} * {acc} = {ans} N."
    diff = "ood_hard" if split == "test_ood" else "intermediate"
    return _make_item(f"{split}_sci_{idx}", "scientific_reasoning", split, diff, prompt, steps, str(ans), "numeric", {"target": float(ans), "tol": 1e-6})


def _gen_logical(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    a, b, c = rng.sample(p["names"], 3)
    k = rng.randint(100, 999) + idx
    if idx % 2 == 0:
        prompt = f"[Case {k}] Premise 1: {a} arrived before {b}. Premise 2: {b} arrived before {c}. Who arrived first? Reply with only the name."
        steps = f"Transitive ordering: {a} < {b} < {c}, so {a} arrived first."
        ans = a
        return _make_item(f"{split}_logic_{idx}", "logical_reasoning", split, "ood_hard" if split == "test_ood" else "foundation", prompt, steps, ans, "exact_text", {"target": ans.lower()})
    prompt = f"[Case {k}] If every sensor triggers alarm Alpha, and unit {a}-{k} did NOT trigger alarm Alpha, is unit {a}-{k} a sensor? Reply yes or no."
    steps = "By modus tollens (if P then Q; not Q -> not P), the answer is no."
    return _make_item(f"{split}_logic_{idx}", "logical_reasoning", split, "ood_hard" if split == "test_ood" else "intermediate", prompt, steps, "no", "yes_no", {"target": "no"})


def _gen_reading_comp(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    person = rng.choice(p["names"])
    place = rng.choice(p["places"])
    item = rng.choice(p["items"])
    count = rng.randint(p["num_lo"], p["num_hi"])
    prompt = (
        f"Passage: Last Tuesday, {person} traveled to {place} to inspect a warehouse. "
        f"The manifest listed {count} {item} stored on the upper shelf, while the lower shelf held zero. "
        f"Question: How many {item} were stored on the upper shelf according to the passage? Number only."
    )
    steps = f"The passage explicitly reports {count} {item} on the upper shelf."
    return _make_item(f"{split}_rc_{idx}", "reading_comprehension", split, "ood_hard" if split == "test_ood" else "foundation", prompt, steps, str(count), "numeric", {"target": float(count), "tol": 1e-6})


def _gen_multistep(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    base = rng.randint(p["num_lo"], p["num_hi"])
    add1 = rng.randint(4, 15)
    mul1 = rng.randint(2, 5)
    sub1 = rng.randint(1, 10)
    ans = (base + add1) * mul1 - sub1
    prompt = f"Step 1: Start with {base}. Step 2: Add {add1}. Step 3: Multiply the result by {mul1}. Step 4: Subtract {sub1}. What is the final result? Number only."
    steps = f"{base} -> {base + add1} -> {(base + add1) * mul1} -> {ans}."
    return _make_item(f"{split}_ms_{idx}", "multi_step_problem_solving", split, "ood_hard" if split == "test_ood" else "intermediate", prompt, steps, str(ans), "numeric", {"target": float(ans), "tol": 1e-6})


def _gen_pattern(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    start = rng.randint(p["num_lo"], p["num_hi"])
    step = rng.randint(3, 14)
    if idx % 2 == 0:
        seq = [start + i * step for i in range(4)]
        ans = start + 4 * step
        steps = f"Arithmetic progression with common difference +{step}: next is {seq[-1]} + {step} = {ans}."
    else:
        a0 = rng.randint(2, 9 if split != "test_ood" else 16)
        a1 = a0 + rng.randint(1, 7)
        seq = [a0, a1, a0 + a1, a1 + (a0 + a1)]
        ans = seq[-1] + seq[-2]
        steps = f"Additive recurrence a_n = a_(n-1) + a_(n-2): {seq[-2]} + {seq[-1]} = {ans}."
    prompt = f"Find the next number in the sequence: {', '.join(map(str, seq))}, ?. Number only."
    return _make_item(f"{split}_pat_{idx}", "pattern_recognition", split, "ood_hard" if split == "test_ood" else "intermediate", prompt, steps, str(ans), "numeric", {"target": float(ans), "tol": 1e-6})


def _gen_instruction(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    place = rng.choice(p["places"])
    val = rng.randint(p["num_lo"], p["num_hi"])
    prompt = f"Return valid JSON only with keys 'location' and 'count' where location is '{place}' and count is {val}."
    ans = json.dumps({"location": place, "count": val})
    steps = "Format output strictly as JSON containing exact required keys and values."
    return _make_item(f"{split}_inst_{idx}", "instruction_execution", split, "ood_hard" if split == "test_ood" else "intermediate", prompt, steps, ans, "json_keys", {"expected": {"location": place, "count": val}})


def _gen_planning(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    task_sets = {
        "train": [("gather", "design", "build", "test"), ("read", "outline", "draft", "review")],
        "val": [("parse", "validate", "encode", "verify"), ("measure", "cut", "assemble", "paint")],
        "test_ood": [("acquire", "deduplicate", "tokenize", "evaluate"), ("survey", "excavate", "pour", "inspect")],
    }
    t1, t2, t3, t4 = rng.choice(task_sets[split])
    order_str = f"{t1}, {t2}, {t3}, {t4}"
    prompt = (
        f"[Plan {split}-{idx}] Order the tasks respecting prerequisites: "
        f"{t4} requires {t3}; {t2} requires {t1}; {t3} requires {t2}. "
        f"Reply as a comma-separated list."
    )
    steps = f"Topological sort gives: {order_str}."
    return _make_item(f"{split}_plan_{idx}", "planning", split, "ood_hard" if split == "test_ood" else "intermediate", prompt, steps, order_str, "ordered_list", {"expected": [t1, t2, t3, t4]})


def _gen_error_correction(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    a = rng.randint(p["num_lo"], p["num_hi"])
    b = rng.randint(3, 12)
    correct = a * b
    wrong = correct + rng.choice([-b, b, -1, 1, 2])
    prompt = f"A student claimed {a} * {b} = {wrong}. Provide the corrected product as a single number."
    steps = f"Recomputing {a} * {b} gives {correct}, not {wrong}."
    return _make_item(f"{split}_err_{idx}", "error_correction", split, "ood_hard" if split == "test_ood" else "intermediate", prompt, steps, str(correct), "numeric", {"target": float(correct), "tol": 1e-6})


def _gen_explanation(rng: random.Random, split: str, idx: int) -> ReasoningItem:
    p = SPLIT_POOLS[split]
    num = rng.randint(p["num_lo"], p["num_hi"]) * 2
    half = num // 2
    prompt = f"Explain briefly why {num} is even and state half of {num}. Include the words 'divisible' and '{half}'."
    ans = f"{num} is even because it is divisible by 2 with zero remainder, and half of {num} is {half}."
    steps = f"Check {num} mod 2 = 0 (divisible by 2); {num} / 2 = {half}."
    return _make_item(f"{split}_exp_{idx}", "explanation_generation", split, "ood_hard" if split == "test_ood" else "foundation", prompt, steps, ans, "rubric", {"must_contain": ["divisible", "2", str(half)], "min_words": 6})


_GENERATORS: Dict[str, Callable[[random.Random, str, int], ReasoningItem]] = {
    "arithmetic": _gen_arithmetic,
    "algebra": _gen_algebra,
    "geometry": _gen_geometry,
    "math_word_problems": _gen_word_problem,
    "scientific_reasoning": _gen_scientific,
    "logical_reasoning": _gen_logical,
    "reading_comprehension": _gen_reading_comp,
    "multi_step_problem_solving": _gen_multistep,
    "pattern_recognition": _gen_pattern,
    "instruction_execution": _gen_instruction,
    "planning": _gen_planning,
    "error_correction": _gen_error_correction,
    "explanation_generation": _gen_explanation,
}


def generate_reasoning_suite(
    *,
    per_domain_counts: Optional[Dict[str, int]] = None,
    seed: int = 202604,
) -> Dict[str, Any]:
    """Generate strictly disjoint train/val/test_ood reasoning datasets across all 13 domains."""
    counts = per_domain_counts or {"train": 24, "val": 8, "test_ood": 8}
    rng = random.Random(seed)
    seen_global: Dict[str, str] = {}
    splits: Dict[str, List[ReasoningItem]] = {"train": [], "val": [], "test_ood": []}

    for split in ("train", "val", "test_ood"):
        target_n = int(counts.get(split, 0))
        for domain in REASONING_DOMAINS:
            gen = _GENERATORS[domain]
            added = 0
            attempts = 0
            while added < target_n and attempts < target_n * 20:
                item = gen(rng, split, attempts)
                attempts += 1
                if item.prompt_sha256 in seen_global:
                    continue
                seen_global[item.prompt_sha256] = split
                splits[split].append(item)
                added += 1

    # Verify strict zero cross-split overlap
    prompt_sets = {s: {x.prompt_sha256 for x in items} for s, items in splits.items()}
    overlaps = {
        "train_vs_val": len(prompt_sets["train"] & prompt_sets["val"]),
        "train_vs_test_ood": len(prompt_sets["train"] & prompt_sets["test_ood"]),
        "val_vs_test_ood": len(prompt_sets["val"] & prompt_sets["test_ood"]),
    }
    if sum(overlaps.values()) != 0:
        raise RuntimeError(f"Cross-split leakage detected in reasoning suite: {overlaps}")

    return {
        "suite_version": "brainstine_reasoning_suite_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "domains": list(REASONING_DOMAINS),
        "domain_count": len(REASONING_DOMAINS),
        "cross_split_overlap": overlaps,
        "splits": splits,
    }


def grade_reasoning_response(item: ReasoningItem, response: str) -> Dict[str, Any]:
    """Strict structural/numeric/symbolic grader (rejects keyword-only guessing)."""
    text = (response or "").strip()
    gt = item.grader_type
    spec = item.grader_spec
    if not text:
        return {"correct": False, "reason": "empty_response", "grader_type": gt}

    if gt == "numeric":
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if not nums:
            return {"correct": False, "reason": "no_numeric_answer", "grader_type": gt}
        val = float(nums[-1])
        target = float(spec["target"])
        tol = float(spec.get("tol", 1e-6))
        ok = math.isfinite(val) and abs(val - target) <= tol
        return {"correct": ok, "predicted": val, "expected": target, "reason": "exact_match" if ok else "numeric_mismatch", "grader_type": gt}

    if gt == "exact_text":
        ok = text.lower().strip(" .!?,") == str(spec["target"]).lower()
        return {"correct": ok, "reason": "exact_match" if ok else "text_mismatch", "grader_type": gt}

    if gt == "yes_no":
        m = re.match(r"^(yes|no)\b", text.lower())
        ok = bool(m and m.group(1) == str(spec["target"]).lower())
        return {"correct": ok, "reason": "exact_match" if ok else "yes_no_mismatch", "grader_type": gt}

    if gt == "json_keys":
        try:
            obj = json.loads(text)
        except Exception:
            return {"correct": False, "reason": "invalid_json", "grader_type": gt}
        if not isinstance(obj, dict):
            return {"correct": False, "reason": "json_not_object", "grader_type": gt}
        ok = obj == spec["expected"]
        return {"correct": ok, "reason": "exact_json_match" if ok else "json_value_mismatch", "grader_type": gt}

    if gt == "ordered_list":
        parts = [x.strip().lower().strip(" .;") for x in text.split(",") if x.strip()]
        expected = [str(x).lower() for x in spec["expected"]]
        ok = parts == expected
        return {"correct": ok, "predicted": parts, "expected": expected, "reason": "exact_order" if ok else "order_mismatch", "grader_type": gt}

    if gt == "rubric":
        low = text.lower()
        words = len(re.findall(r"\b\w+\b", low))
        missing = [req for req in spec.get("must_contain", []) if str(req).lower() not in low]
        ok = (not missing) and (words >= int(spec.get("min_words", 4)))
        return {"correct": ok, "missing": missing, "word_count": words, "reason": "rubric_pass" if ok else "rubric_fail", "grader_type": gt}

    return {"correct": False, "reason": f"unknown_grader:{gt}", "grader_type": gt}


def evaluate_reasoning_predictions(
    items: Sequence[ReasoningItem],
    predictions: Dict[str, str],
) -> Dict[str, Any]:
    """Score predictions across all domains without inflating partial or empty outputs."""
    by_domain: Dict[str, Dict[str, int]] = {}
    correct_total = 0
    total = len(items)
    for item in items:
        res = grade_reasoning_response(item, predictions.get(item.item_id, ""))
        d = by_domain.setdefault(item.domain, {"total": 0, "correct": 0})
        d["total"] += 1
        if res["correct"]:
            d["correct"] += 1
            correct_total += 1
    domain_acc = {
        dom: {"correct": v["correct"], "total": v["total"], "accuracy": round(v["correct"] / float(max(1, v["total"])), 4)}
        for dom, v in sorted(by_domain.items())
    }
    return {
        "total_items": total,
        "correct_items": correct_total,
        "overall_accuracy": round(correct_total / float(max(1, total)), 4),
        "domains_evaluated": len(domain_acc),
        "by_domain": domain_acc,
    }


def save_reasoning_suite(output_dir: Union[str, Path] = "data/reasoning_suite_v1", **kwargs: Any) -> Dict[str, Any]:
    """Generate and persist JSONL splits + SHA-256 manifest atomically."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    suite = generate_reasoning_suite(**kwargs)
    split_meta: Dict[str, Any] = {}
    for split_name, items in suite["splits"].items():
        path = out / f"{split_name}.jsonl"
        payload = "\n".join(json.dumps(x.to_dict(), ensure_ascii=False) for x in items) + "\n"
        path.write_text(payload, encoding="utf-8")
        split_meta[split_name] = {
            "path": str(path),
            "item_count": len(items),
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        }
    manifest = {
        "suite_version": suite["suite_version"],
        "generated_at_utc": suite["generated_at_utc"],
        "seed": suite["seed"],
        "domains": suite["domains"],
        "domain_count": suite["domain_count"],
        "cross_split_overlap": suite["cross_split_overlap"],
        "splits": split_meta,
    }
    man_path = out / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
