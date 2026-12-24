"""Brainstine Model Lab — Phase 6 Structured 11-Capability Curriculum, Multi-Turn SFT, Isolated Val/Test Splits & Failure Taxonomy."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from brainstine.generation import generate_text
from brainstine.generation_quality import analyze_generation_quality
from brainstine.phase2_intelligence_eval import PHASE2_GENERALIZATION_CASES
from brainstine.phase5_curriculum import (
    CAPABILITY_PRIORITIES,
    PHASE5_CURRICULUM_STAGES,
    PHASE5_UNSEEN_EVAL_CASES,
)
from brainstine.tokenizer import BrainstineTokenizer

DIFFICULTIES: Tuple[str, ...] = ("foundation", "intermediate", "advanced")

CAPABILITY_CODES: Dict[str, str] = {c: c for c in CAPABILITY_PRIORITIES}


def _norm_text(s: str) -> str:
    return " ".join(s.lower().split())


def _hash_text(s: str) -> str:
    return hashlib.sha256(_norm_text(s).encode("utf-8")).hexdigest()


def build_multiturn_sft_records() -> List[Dict[str, Any]]:
    """Build 120 Stage-2 multi-turn & capability-aligned conversational dialogues (zero overlap with evals)."""
    records: List[Dict[str, Any]] = []
    specs = [
        ("C_mathematics", "Multiply {a} by {b}.", "{a} * {b} = {ab}.", "Now subtract {c}.", "{ab} - {c} = {res}."),
        ("H_programming_and_code_understanding", "What does list.append(x) cost in amortized time?", "Amortized O(1) time.", "And what about searching an unsorted list of n items?", "Linear search takes O(n) worst-case time."),
        ("D_scientific_understanding", "Why does boiling point drop at high altitude?", "Lower atmospheric pressure means vapor pressure reaches ambient pressure at lower temperature.", "How does a pressure cooker reverse that?", "A sealed lid raises internal pressure above 1 atm, increasing boiling temperature above 100 C."),
        ("F_logical_and_multi_step_reasoning", "If all P are Q and all Q are R, what follows for X in P?", "X must also be in R by transitivity.", "Does X in R imply X in P?", "No, affirming the consequent is invalid without converse rules."),
        ("B_reading_comprehension", "Context: River turbidity doubled after heavy rain. Why did water clarity fall?", "Storm runoff suspended silt particles in the river.", "Did rain cool the water according to the text?", "The passage does not mention temperature; only turbidity."),
        ("K_context_retention_and_consistency", "You must compile code before deploying a server. What is step 1?", "Step 1 is compiling and passing unit tests locally.", "Can you deploy before testing?", "No, testing precedes deployment to prevent broken releases."),
    ]
    for i in range(120):
        dom, u1, a1, u2, a2 = specs[i % len(specs)]
        a = 10 + (i % 19)
        b = 2 + (i % 7)
        c = 3 + (i % 5)
        ab = a * b
        res = ab - c
        u1_f = u1.format(a=a, b=b, c=c, ab=ab, res=res)
        a1_f = a1.format(a=a, b=b, c=c, ab=ab, res=res)
        u2_f = u2.format(a=a, b=b, c=c, ab=ab, res=res)
        a2_f = a2.format(a=a, b=b, c=c, ab=ab, res=res)
        text = (
            f"[SYSTEM] Brainstine Phase 6 Stage-2 Multi-Turn Tutor ({dom}). Provide accurate, concise reasoning. [END_TURN]\n"
            f"[USER] {u1_f} [END_TURN]\n"
            f"[ASSISTANT] {a1_f} [END_TURN]\n"
            f"[USER] {u2_f} [END_TURN]\n"
            f"[ASSISTANT] {a2_f} [END_TURN]"
        )
        records.append(
            {
                "dialogue_id": f"p6_mt_{i:04d}",
                "capability": dom,
                "capability_code": CAPABILITY_CODES[dom],
                "turns": 2,
                "text": text,
            }
        )
    return records


def build_isolated_capability_eval_splits() -> Dict[str, List[Dict[str, Any]]]:
    """Build 33 isolated validation items + 33 isolated test items (11 capabilities x 3 difficulties)."""
    # Exact 11 capabilities x 3 difficulties for val and test (never seen in training).
    templates: Dict[str, Dict[str, Tuple[Tuple[str, List[str], int], Tuple[str, List[str], int]]]] = {
        "A_language_understanding": {
            "foundation": (
                ("Choose the grammatically correct sentence:", ["She writes clearly every morning.", "She write clear every morning.", "Her writing clear morning.", "Writes she clearly morning."], 0),
                ("Select the sentence with proper subject-verb agreement:", ["The committee submits its report today.", "The committee submit their report today.", "The committees submits it report.", "Committee submitting reports today."], 0),
            ),
            "intermediate": (
                ("Complete smoothly: Although the storm delayed departure, the crew", ["maintained schedule once skies cleared.", "delaying sky was schedule cleared.", "sky clear schedule crew did.", "once departure crew delayed sky."], 0),
                ("Complete smoothly: Neither the voltage spikes nor the loose relay", ["damaged the primary circuit board.", "were damage circuit primary board.", "board circuit primary damaged.", "relay loose damaged board not."], 0),
            ),
            "advanced": (
                ("Select the clearest revision of a wordy scientific sentence:", ["Thermal expansion widened the steel joint by two millimeters.", "Because heat made expansion occur, the steel joint became wider two millimeters.", "Expansion that was thermal in nature did widen joint steel two millimeters.", "Steel joint widening happened by expansion thermal two mm."], 0),
                ("Select the most cohesive concluding transition:", ["Consequently, tighter tolerances eliminate vibration across high-speed turbines.", "Vibration tight tolerances eliminated turbine high-speed consequently across.", "However turbines tight vibration tolerances eliminated consequently.", "Tighter tolerances across turbines vibration eliminated therefore."], 0),
            ),
        },
        "E_general_knowledge": {
            "foundation": (
                ("Question: Which gas makes up roughly 78 percent of Earth's atmosphere?", ["Nitrogen", "Oxygen", "Argon", "Neon"], 0),
                ("Question: Which organ pumps blood through the human circulatory system?", ["Heart", "Pancreas", "Spleen", "Kidney"], 0),
            ),
            "intermediate": (
                ("Question: What SI unit measures electric charge?", ["Coulomb", "Pascal", "Henry", "Weber"], 0),
                ("Question: Which organelle performs cellular respiration to produce ATP in eukaryotes?", ["Mitochondrion", "Ribosome", "Golgi apparatus", "Lysosome"], 0),
            ),
            "advanced": (
                ("Question: Which scientist formulated the planetary laws of orbital motion before Newton?", ["Johannes Kepler", "Niels Bohr", "Antoine Lavoisier", "Max Planck"], 0),
                ("Question: What chemical bond shares electron pairs between nonmetal atoms?", ["Covalent bond", "Metallic bond", "Hydrogen bridge", "Van der Waals force"], 0),
            ),
        },
        "B_reading_comprehension": {
            "foundation": (
                ("Context: The library closes at 18:00 on Fridays and 20:00 on Mondays. Question: When does it close on Friday?", ["18:00", "20:00", "17:00", "21:00"], 0),
                ("Context: Copper conducts heat faster than stainless steel. Question: Which material conducts heat faster?", ["Copper", "Stainless steel", "Both are equal", "Neither conducts heat"], 0),
            ),
            "intermediate": (
                ("Context: Sensor logs show pump A ran at 40 Hz before shutting down at midnight due to overheat. Question: Why did pump A stop?", ["Overheating", "Power outage", "Low fluid level", "Scheduled maintenance"], 0),
                ("Context: While glacier melt raised river volume in June, dry winds reduced reservoir levels by August. Question: When was reservoir volume lower?", ["August", "June", "April", "May"], 0),
            ),
            "advanced": (
                ("Context: The trial found Drug X lowered fever faster than placebo, though sample size (n=18) prevented statistical certainty. Question: What limits the study's conclusion?", ["Small sample size", "Drug X caused fever", "Placebo outperformed Drug X", "Fever was unmeasured"], 0),
                ("Context: Although wind turbines generated record power in spring, grid bottlenecks forced operators to curtail output. Question: Why was wind energy curtailed?", ["Grid transmission bottlenecks", "Turbine blade corrosion", "Low spring wind speeds", "High solar prices"], 0),
            ),
        },
        "G_instruction_following": {
            "foundation": (
                ("Instruction: Reply with only the single word 'confirmed'. Output:", ["confirmed", "confirmed now", "yes indeed", "denied"], 0),
                ("Instruction: Answer with only the even number between 7 and 9. Output:", ["8", "7", "9", "8 or 9"], 0),
            ),
            "intermediate": (
                ("Instruction: Pick the response containing exactly two lowercase words.", ["green leaf", "Green Leaf Tree", "tree", "ONE TWO THREE"], 0),
                ("Instruction: Select the list with items in strict alphabetical order.", ["ant, bear, cat", "cat, ant, bear", "bear, ant, cat", "cat, bear, ant"], 0),
            ),
            "advanced": (
                ("Instruction: Choose the valid JSON object containing integer key 'count' equal to 5.", ['{"count": 5}', '{count: "five"}', '["count", 5]', '{"count": "5"}'], 0),
                ("Instruction: Return only the acronym of 'Central Processing Unit'. Output:", ["CPU", "GPU", "RAM", "ALU"], 0),
            ),
        },
        "C_mathematics": {
            "foundation": (
                ("Compute: 27 + 19 = ?", ["46", "44", "48", "36"], 0),
                ("Compute: 9 * 8 = ?", ["72", "64", "81", "68"], 0),
            ),
            "intermediate": (
                ("Compute: (14 * 5) - 18 = ?", ["52", "50", "56", "48"], 0),
                ("Compute: 25 percent of 240 = ?", ["60", "48", "80", "50"], 0),
            ),
            "advanced": (
                ("Solve: If 3x + 7 = 28, what is x?", ["7", "6", "8", "9"], 0),
                ("Compute compound steps: Start with 120, halve it, then add 15 squared minus 200.", ["85", "65", "95", "75"], 0),
            ),
        },
        "F_logical_and_multi_step_reasoning": {
            "foundation": (
                ("Premise: All mammals are warm-blooded. Dogs are mammals. Conclusion: Dogs are", ["warm-blooded", "cold-blooded", "amphibians", "plants"], 0),
                ("Rule: If alarm is ON, lock is CLOSED. Alarm is ON. Therefore lock is", ["CLOSED", "OPEN", "UNPLUGGED", "UNKNOWN"], 0),
            ),
            "intermediate": (
                ("Boolean logic: Evaluate (True OR False) AND (NOT False).", ["True", "False", "None", "Error"], 0),
                ("Order: Alice is taller than Bob, and Bob is taller than Cara. Who is shortest?", ["Cara", "Alice", "Bob", "Alice and Bob"], 0),
            ),
            "advanced": (
                ("Contrapositive of 'If a circuit shorts, the fuse blows' is:", ["If the fuse does not blow, the circuit did not short.", "If the fuse blows, the circuit shorted.", "If a circuit does not short, the fuse blows.", "Fuses never blow without shorts."], 0),
                ("Set logic: A={1,2,3}, B={3,4,5}. What is A intersection B?", ["{3}", "{1,2,3,4,5}", "{1,2}", "{4,5}"], 0),
            ),
        },
        "I_educational_tutoring": {
            "foundation": (
                ("Explain why ice floats on liquid water:", ["Ice is less dense than liquid water due to open hydrogen-bonded crystal spacing.", "Ice weighs more per cubic centimeter than liquid water.", "Salt pushes ice upward out of pure freshwater.", "Ice contains zero hydrogen atoms."], 0),
                ("Explain why we see lightning before hearing thunder:", ["Light travels roughly a million times faster than sound in air.", "Thunder always forms ten minutes after a cloud dissolves.", "Sound travels faster than light in humid air.", "Lightning does not produce sound waves."], 0),
            ),
            "intermediate": (
                ("Explain why binary search requires a sorted array:", ["Comparing the midpoint only safely discards half the array when order is monotonic.", "Unsorted arrays always trigger infinite recursion in Python.", "Sorting changes every integer into a floating-point number.", "Binary search compares adjacent pairs linearly."], 0),
                ("Explain why negative feedback stabilizes control loops:", ["Subtracting measured output from setpoint counteracts drift and overshoot.", "Negative feedback multiplies errors exponentially each cycle.", "It disables all sensors after the first step.", "It forces actuators to stay permanently fixed."], 0),
            ),
            "advanced": (
                ("Explain why gradient clipping protects deep recurrent or transformer training:", ["Capping the L2 norm prevents exploding gradient updates from destabilizing weights.", "Gradient clipping doubles the learning rate every batch.", "It deletes embedding parameters during backward pass.", "It removes attention heads after validation."], 0),
                ("Explain why holding out an OOD test split is essential for language evaluation:", ["It separates genuine out-of-distribution generalization from training-set memorization.", "It reduces disk size of binary shards by half.", "It replaces tokenization during forward passes.", "It increases gradient accumulation automatically."], 0),
            ),
        },
        "H_programming_and_code_understanding": {
            "foundation": (
                ("Time complexity of indexing an element arr[k] in a Python list:", ["O(1)", "O(n log n)", "O(n^2)", "O(2^n)"], 0),
                ("Which data structure follows Last-In, First-Out (LIFO) order?", ["Stack", "Queue", "Min-heap", "Hash set"], 0),
            ),
            "intermediate": (
                ("Python trace: a = [2, 4, 6]; print(sum(x * 2 for x in a)) prints:", ["24", "12", "18", "36"], 0),
                ("Worst-case time complexity of merge sort on n elements:", ["O(n log n)", "O(n^2)", "O(1)", "O(log n)"], 0),
            ),
            "advanced": (
                ("Which graph algorithm finds single-source shortest paths with non-negative edge weights?", ["Dijkstra algorithm", "Depth-first search", "Bubble sort", "Floyd cycle detection"], 0),
                ("What causes a Python dict key lookup to degenerate from O(1) to O(n) worst case?", ["Severe hash collisions mapping keys to the same bucket", "Increasing RAM size above 16 GB", "Using integer keys smaller than 100", "Sorting list copies before loop exit"], 0),
            ),
        },
        "D_scientific_understanding": {
            "foundation": (
                ("In a controlled experiment testing plant growth under blue vs red light, what must stay constant?", ["Soil volume, water, and temperature", "Plant height after harvest", "Color of the lamp", "Random weather outdoors"], 0),
                ("By Ohm's law (V = I * R), if resistance R doubles at fixed voltage V, current I:", ["halves", "doubles", "quadruples", "stays unchanged"], 0),
            ),
            "intermediate": (
                ("A closed gas cylinder is heated at constant volume. According to ideal gas law, pressure:", ["increases proportionally with Kelvin temperature", "drops to zero immediately", "decreases as temperature rises", "becomes independent of molecules"], 0),
                ("Why do catalysts speed up chemical reactions?", ["They provide an alternate pathway with lower activation energy.", "They permanently convert products back to reactants at zero cost.", "They increase the mass of reactants inside the flask.", "They stop molecular collisions completely."], 0),
            ),
            "advanced": (
                ("Why does a p-value of 0.03 NOT measure the probability the null hypothesis is true?", ["It gives the probability of observing data at least as extreme assuming the null holds.", "It measures exact effect size in kilograms.", "It guarantees zero replication error forever.", "It equals one minus sample variance."], 0),
                ("By conservation of angular momentum, when a spinning skater pulls arms inward:", ["moment of inertia decreases so angular velocity increases", "angular velocity drops to zero", "total mass increases linearly", "torque must remain infinite"], 0),
            ),
        },
        "J_document_understanding": {
            "foundation": (
                ("Plan steps to bake bread: (1) mix dough, (2) proof, (3) bake. Which step comes second?", ["Proof the dough", "Bake in oven", "Slice bread", "Wash empty pan first"], 0),
                ("Before painting a wooden door, which preparation step comes first?", ["Clean and sand the surface", "Apply gloss topcoat immediately", "Uninstall roof shingles", "Hang door before primer dries"], 0),
            ),
            "intermediate": (
                ("Constraint schedule: Task B needs Task A finished; Task C needs Task B. Valid order:", ["A -> B -> C", "B -> A -> C", "C -> B -> A", "A -> C -> B"], 0),
                ("To migrate a database safely, what must precede deleting legacy backups?", ["Verify restored data checksums and pass integration queries", "Drop production tables first", "Disable logging before copying files", "Delete staging snapshots immediately"], 0),
            ),
            "advanced": (
                ("A 3-step pipeline takes A(2s) then parallel B(5s) & C(3s) then D(1s). Minimum total latency:", ["8 seconds", "11 seconds", "6 seconds", "4 seconds"], 0),
                ("Before launching model checkpoint training, which preflight sequence prevents silent corruption?", ["Verify tokenizer hash -> verify dataset manifest SHA-256 -> verify checkpoint compatibility", "Reset weights randomly -> overwrite history -> skip eval", "Delete sidecars -> train without validation -> ignore NaNs", "Swap splits randomly -> mix test into train"], 0),
            ),
        },
        "K_context_retention_and_consistency": {
            "foundation": (
                ("[USER] My suitcase weighs 18 kg. [ASSISTANT] Limit is 23 kg, so 5 kg remains. [USER] I add 3 kg of books. Total weight?", ["21 kg", "15 kg", "26 kg", "18 kg"], 0),
                ("[USER] Train leaves at 09:15. [ASSISTANT] Trip lasts 45 minutes. [USER] What time does it arrive?", ["10:00", "09:45", "10:15", "08:30"], 0),
            ),
            "intermediate": (
                ("[USER] Keep track: x = 4. [ASSISTANT] Noted x = 4. [USER] Double x and add 3. Now what is x?", ["11", "8", "14", "7"], 0),
                ("[USER] Bucket holds 12 liters, currently has 5 liters. [ASSISTANT] Room for 7 liters. [USER] Pour in 4 liters. How full is it now?", ["9 liters", "12 liters", "3 liters", "1 liter"], 0),
            ),
            "advanced": (
                ("[USER] Rule: answer only 'A' or 'B'. [ASSISTANT] Understood. [USER] Earlier you promised 1-letter replies; which letter comes first in 'Brainstine'?", ["B", "Brainstine", "A", "First letter B"], 0),
                ("[USER] Stage 1 adds tax 10% to $50 -> $55. [ASSISTANT] Confirmed $55. [USER] Stage 2 gives $5 coupon off $55. Final price?", ["$50", "$45", "$55", "$60"], 0),
            ),
        },
    }

    val_items: List[Dict[str, Any]] = []
    test_items: List[Dict[str, Any]] = []
    for cap in CAPABILITY_PRIORITIES:
        cap_code = CAPABILITY_CODES[cap]
        for diff in DIFFICULTIES:
            v_pair, t_pair = templates[cap][diff]
            for split_list, split_name, (prompt, choices, ans_idx) in (
                (val_items, "val", v_pair),
                (test_items, "test", t_pair),
            ):
                split_list.append(
                    {
                        "case_id": f"p6_{split_name}_{cap}_{diff}",
                        "capability": cap,
                        "capability_code": cap_code,
                        "difficulty": diff,
                        "prompt": prompt,
                        "choices": choices,
                        "answer_index": ans_idx,
                        "reference_answer": choices[ans_idx],
                    }
                )
    return {"val": val_items, "test": test_items}


def audit_phase6_curriculum(repo_root: Path) -> Dict[str, Any]:
    """Verify 11 capabilities, 3 difficulty progressions, 0 val/test overlap, and 0 leakage into training texts."""
    splits = build_isolated_capability_eval_splits()
    eval_items = splits["val"] + splits["test"]
    eval_hashes = {_hash_text(it["prompt"]): it["case_id"] for it in eval_items}
    for c in PHASE2_GENERALIZATION_CASES:
        eval_hashes[_hash_text(c.prompt)] = c.case_id
    for c in PHASE5_UNSEEN_EVAL_CASES:
        eval_hashes[_hash_text(c.prompt)] = c.case_id

    train_sources = [
        repo_root / "data" / "corpus_v3_curated" / "splits" / "train_docs.jsonl",
        repo_root / "data" / "corpus_phase3" / "phase3_new_docs.jsonl",
        repo_root / "data" / "corpus_phase5" / "phase5_new_docs.jsonl",
        repo_root / "data" / "corpus_phase6" / "phase6_new_docs.jsonl",
        repo_root / "data" / "corpus_phase6_secondary" / "secondary_phase6_docs.jsonl",
        repo_root / "data" / "reasoning_suite_phase6" / "train.jsonl",
        repo_root / "data" / "instruction" / "brainstine_sft_train_v2_cc0.jsonl",
        repo_root / "data" / "intelligence" / "brainstine_instruction_cc0.jsonl",
        repo_root / "data" / "corpus_phase6_curriculum" / "multiturn_train.jsonl",
    ]
    eval_norm_strings = {_norm_text(it["prompt"]) for it in eval_items}
    leakage_hits: List[str] = []
    files_audited = 0
    for fp in train_sources:
        if not fp.is_file():
            continue
        files_audited += 1
        raw_txt = fp.read_text(encoding="utf-8", errors="replace").lower()
        for it in eval_items:
            p_low = _norm_text(it["prompt"])
            if len(p_low) > 25 and p_low in raw_txt:
                leakage_hits.append(f"{fp.name}:{it['case_id']}")

    val_set = {_hash_text(x["prompt"]) for x in splits["val"]}
    test_set = {_hash_text(x["prompt"]) for x in splits["test"]}
    return {
        "schema_version": "phase6_curriculum_audit_v1",
        "capability_count": len(CAPABILITY_PRIORITIES),
        "capabilities": list(CAPABILITY_PRIORITIES),
        "difficulties": list(DIFFICULTIES),
        "curriculum_stages": len(PHASE5_CURRICULUM_STAGES),
        "val_items": len(splits["val"]),
        "test_items": len(splits["test"]),
        "val_test_overlap": len(val_set & test_set),
        "total_eval_prompts_checked": len(eval_hashes),
        "train_files_audited": files_audited,
        "leakage_hits": leakage_hits,
        "contamination_free": (len(leakage_hits) == 0 and len(val_set & test_set) == 0),
    }


@torch.no_grad()
def _score_option_nll(model: Any, tok: BrainstineTokenizer, prompt: str, choice: str) -> Tuple[float, float, float]:
    """Return (mean_nll, sum_nll, pmi_nll) over the completion tokens of choice."""
    p_ids = tok.encode(prompt + " ", add_bos=True, add_eos=False)
    c_ids = tok.encode(choice, add_bos=False, add_eos=False) or [tok.unk_token_id]
    ctx = max(16, int(getattr(getattr(model, "config", None), "context_length", 512)))
    seq = (p_ids + c_ids)[-ctx:]
    p_len = max(0, len(seq) - len(c_ids))
    x = torch.tensor([seq[:-1]], dtype=torch.long)
    y = torch.tensor([seq[1:]], dtype=torch.long)
    logits = model(x).logits[0]
    losses = F.cross_entropy(logits, y[0], reduction="none")
    comp_losses = losses[max(0, p_len - 1) :]
    mean_nll = float(comp_losses.mean().item()) if len(comp_losses) else 20.0
    sum_nll = float(comp_losses.sum().item()) if len(comp_losses) else 20.0

    # Prior NLL without prompt for PMI calibration
    uncond = [tok.bos_token_id] + c_ids
    ux = torch.tensor([uncond[:-1]], dtype=torch.long)
    uy = torch.tensor([uncond[1:]], dtype=torch.long)
    ulog = model(ux).logits[0]
    uloss = float(F.cross_entropy(ulog, uy[0], reduction="sum").item()) if len(uncond) > 1 else 0.0
    pmi_nll = sum_nll - uloss
    return mean_nll, sum_nll, pmi_nll


@torch.no_grad()
def evaluate_phase6_capabilities(
    model: Any,
    tok: BrainstineTokenizer,
    jsonl_path: Path,
    *,
    label: str = "eval",
    generate_samples: int = 11,
) -> Dict[str, Any]:
    """Evaluate per-capability, per-difficulty, MCQ scorers + failure taxonomy."""
    items = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    model.eval()
    by_cap: Dict[str, List[Dict[str, Any]]] = {}
    by_diff: Dict[str, List[Dict[str, Any]]] = {}
    failure_taxonomy: Counter[str] = Counter()
    cases: List[Dict[str, Any]] = []

    correct_mean = 0
    correct_sum = 0
    correct_pmi = 0
    ans_nlls: List[float] = []

    for idx, it in enumerate(items):
        choices = list(it["choices"])
        ans_idx = int(it["answer_index"])
        scores = [_score_option_nll(model, tok, str(it["prompt"]), ch) for ch in choices]
        means = [s[0] for s in scores]
        sums = [s[1] for s in scores]
        pmis = [s[2] for s in scores]

        pred_mean = int(min(range(len(choices)), key=lambda i: means[i]))
        pred_sum = int(min(range(len(choices)), key=lambda i: sums[i]))
        pred_pmi = int(min(range(len(choices)), key=lambda i: pmis[i]))
        ok_mean = pred_mean == ans_idx
        ok_sum = pred_sum == ans_idx
        ok_pmi = pred_pmi == ans_idx
        correct_mean += int(ok_mean)
        correct_sum += int(ok_sum)
        correct_pmi += int(ok_pmi)
        ans_nll = means[ans_idx]
        ans_nlls.append(ans_nll)

        rep_rate = 0.0
        if idx < generate_samples:
            gen_txt = generate_text(model, tok, str(it["prompt"]), max_new_tokens=16, temperature=0.0)
            rep_rate = float(analyze_generation_quality(gen_txt[len(str(it["prompt"])) :]).get("repeated_3gram_rate", 0.0))
            if rep_rate >= 0.25:
                failure_taxonomy["repetition_loop_in_generation"] += 1

        if not ok_mean:
            failure_taxonomy["wrong_option_lower_mean_nll"] += 1
            if len(choices[pred_mean]) < len(choices[ans_idx]):
                failure_taxonomy["shorter_distractor_favored"] += 1
            if ok_pmi:
                failure_taxonomy["frequency_bias_fixed_by_pmi"] += 1
        if ans_nll > 5.0:
            failure_taxonomy["high_reference_uncertainty_nll_gt_5"] += 1

        rec = {
            "case_id": it["case_id"],
            "capability": it["capability"],
            "difficulty": it["difficulty"],
            "answer_mean_nll": round(ans_nll, 4),
            "ok_mean": ok_mean,
            "ok_sum": ok_sum,
            "ok_pmi": ok_pmi,
            "rep_3gram_rate": round(rep_rate, 4),
        }
        cases.append(rec)
        by_cap.setdefault(it["capability"], []).append(rec)
        by_diff.setdefault(it["difficulty"], []).append(rec)

    n = max(1, len(items))
    mean_loss = sum(ans_nlls) / n
    cap_summary = {
        cap: {
            "count": len(rows),
            "mean_answer_nll": round(sum(r["answer_mean_nll"] for r in rows) / len(rows), 4),
            "mcq_mean_nll_acc": round(sum(1 for r in rows if r["ok_mean"]) / len(rows), 4),
            "mcq_pmi_nll_acc": round(sum(1 for r in rows if r["ok_pmi"]) / len(rows), 4),
        }
        for cap, rows in sorted(by_cap.items())
    }
    diff_summary = {
        diff: {
            "count": len(rows),
            "mean_answer_nll": round(sum(r["answer_mean_nll"] for r in rows) / len(rows), 4),
            "mcq_mean_nll_acc": round(sum(1 for r in rows if r["ok_mean"]) / len(rows), 4),
            "mcq_pmi_nll_acc": round(sum(1 for r in rows if r["ok_pmi"]) / len(rows), 4),
        }
        for diff, rows in sorted(by_diff.items())
    }

    return {
        "label": label,
        "summary": {
            "total_cases": len(items),
            "mean_answer_nll": round(mean_loss, 5),
            "mean_answer_perplexity": round(float(torch.exp(torch.tensor(min(mean_loss, 20.0))).item()), 3),
            "mcq_mean_nll_acc": round(correct_mean / n, 4),
            "mcq_sum_nll_acc": round(correct_sum / n, 4),
            "mcq_pmi_nll_acc": round(correct_pmi / n, 4),
            "mcq_mean_correct": correct_mean,
            "mcq_pmi_correct": correct_pmi,
        },
        "by_capability": cap_summary,
        "by_difficulty": diff_summary,
        "failure_taxonomy": dict(sorted(failure_taxonomy.items())),
        "cases": cases,
    }
