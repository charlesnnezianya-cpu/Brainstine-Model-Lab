"""Rigorous 49-Subject Strict Neural Competence Benchmark (v1).

Covers ALL 49 canonical subjects in `ALL_CANONICAL_SUBJECTS` plus extra reasoning
and practical instruction-following probes (55 unseen original probes total).

Strict invariants:
  - ZERO retrieval, ZERO symbolic solvers, ZERO hardcoded answers, ZERO external LLMs
  - Separates language fluency/likelihood (non-space loss, non-space ppl, BPB,
    pure-space rate, distinct ratio, 3-gram repetition) from factual/task accuracy
  - Reports per-pillar (6 pillars) and per-subject (49 subjects) metrics
  - Auto-detects standalone space token ID so Tokenizer V3 and V4 are compared fairly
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

from .domain_registry import ALL_CANONICAL_SUBJECTS, SUBJECT_TO_PILLAR
from .neural_eval_stage1 import (
    _compute_text_quality_metrics,
    _detect_standalone_space_id,
    _generate_with_mode,
)


@dataclass(frozen=True)
class SubjectProbe:
    probe_id: str
    subject: str
    pillar: str
    prompt: str
    expected_keywords: tuple[str, ...]
    reference_completion: str


# One original, unseen held-out probe per canonical subject (49/49) + 6 practical reasoning/instruction probes = 55 probes
BENCHMARK_49_PROBES: tuple[SubjectProbe, ...] = (
    # --- Pillar 1: Fundamental sciences (10) ---
    SubjectProbe("s_math", "mathematics", "fundamental_sciences", "Question: What is the derivative of x^3 with respect to x? Answer:", ("3x^2", "3x2", "3*x^2"), " 3x^2."),
    SubjectProbe("s_stat", "statistics", "fundamental_sciences", "Question: In a symmetric normal distribution, the mean equals the median and the", ("mode",), " mode."),
    SubjectProbe("s_phys", "physics", "fundamental_sciences", "Question: According to Newton's second law, force equals mass multiplied by", ("acceleration",), " acceleration."),
    SubjectProbe("s_chem", "chemistry", "fundamental_sciences", "Question: What is the atomic number of carbon? Answer:", ("6", "six"), " 6."),
    SubjectProbe("s_biol", "biology", "fundamental_sciences", "Question: Which organelle is widely known as the powerhouse of eukaryotic cells? Answer:", ("mitochondria", "mitochondrion"), " Mitochondria."),
    SubjectProbe("s_bota", "botany", "fundamental_sciences", "Question: Which pigment gives most green plant leaves their color and absorbs light? Answer:", ("chlorophyll",), " Chlorophyll."),
    SubjectProbe("s_zool", "zoology", "fundamental_sciences", "Question: Animals that maintain a constant internal body temperature are called warm-blooded or", ("endothermic", "endotherms", "homeothermic"), " endothermic."),
    SubjectProbe("s_astr", "astronomy", "fundamental_sciences", "Question: Which planet in our solar system is closest to the Sun? Answer:", ("mercury",), " Mercury."),
    SubjectProbe("s_eart", "earth_science", "fundamental_sciences", "Question: Molten rock beneath Earth's surface is called", ("magma",), " magma."),
    SubjectProbe("s_envi", "environmental_science", "fundamental_sciences", "Question: Which atmospheric gas traps outgoing infrared radiation as the primary human-driven greenhouse gas? Answer:", ("carbon dioxide", "co2"), " Carbon dioxide."),
    # --- Pillar 2: Technology and engineering (9) ---
    SubjectProbe("s_cs", "computer_science", "technology_and_engineering", "Question: What is the worst-case time complexity of binary search on a sorted array of size n? Answer:", ("log", "o(log n)"), " O(log n)."),
    SubjectProbe("s_prog", "programming", "technology_and_engineering", "In Python, the keyword used to handle an exception raised inside a try block is", ("except",), " except."),
    SubjectProbe("s_swe", "software_engineering", "technology_and_engineering", "Question: Automated tests that verify a single isolated function or class are called", ("unit",), " unit tests."),
    SubjectProbe("s_ai", "artificial_intelligence", "technology_and_engineering", "Question: A search algorithm that combines path cost g(n) with an admissible heuristic h(n) is called", ("a*", "a-star", "a star"), " A* search."),
    SubjectProbe("s_ml", "machine_learning", "technology_and_engineering", "Question: When a model memorizes training noise and fails to generalize to unseen data, it is called", ("overfitting", "overfit"), " overfitting."),
    SubjectProbe("s_robo", "robotics", "technology_and_engineering", "Question: In robotics, devices that convert control signals into physical motion are called", ("actuators", "actuator", "motors"), " actuators."),
    SubjectProbe("s_ee", "electrical_engineering", "technology_and_engineering", "Question: Ohm's law states that voltage equals current multiplied by", ("resistance",), " resistance."),
    SubjectProbe("s_me", "mechanical_engineering", "technology_and_engineering", "Question: The ratio of output force to input force in a simple machine is called mechanical", ("advantage",), " advantage."),
    SubjectProbe("s_ce", "civil_engineering", "technology_and_engineering", "Question: A horizontal structural beam supported at both ends carries loads mainly through", ("bending", "flexure"), " bending."),
    # --- Pillar 3: Humanities and social sciences (8) ---
    SubjectProbe("s_hist", "world_history", "humanities_and_social_sciences", "Question: Which ancient river valley civilization built the Great Pyramid of Giza? Answer:", ("egypt", "egyptian"), " Ancient Egypt."),
    SubjectProbe("s_geog", "geography", "humanities_and_social_sciences", "Question: Which continent contains the Sahara Desert? Answer:", ("africa",), " Africa."),
    SubjectProbe("s_econ", "economics", "humanities_and_social_sciences", "Question: When demand rises while supply stays fixed, the market price typically", ("increases", "rises", "goes up", "higher"), " rises."),
    SubjectProbe("s_phil", "philosophy", "humanities_and_social_sciences", "Question: The branch of philosophy that studies the nature of knowledge and belief is called", ("epistemology",), " epistemology."),
    SubjectProbe("s_psyc", "psychology", "humanities_and_social_sciences", "Question: Temporary storage used to hold and manipulate a few items in mind is called working", ("memory",), " memory."),
    SubjectProbe("s_soci", "sociology", "humanities_and_social_sciences", "Question: The lifelong process of learning a society's norms and values is called", ("socialization", "socialisation"), " socialization."),
    SubjectProbe("s_pols", "political_science", "humanities_and_social_sciences", "Question: A system of government in which citizens elect representatives is called a representative", ("democracy", "republic"), " democracy."),
    SubjectProbe("s_law", "law_civics", "humanities_and_social_sciences", "Question: The fundamental supreme legal charter outlining a nation's government is its", ("constitution",), " constitution."),
    # --- Pillar 4: Practical and professional (8) ---
    SubjectProbe("s_bus", "business", "practical_and_professional", "Question: Total sales money collected before subtracting expenses is called", ("revenue", "gross"), " revenue."),
    SubjectProbe("s_entr", "entrepreneurship", "practical_and_professional", "Question: An early simplified product built to test assumptions with customers is a minimum viable", ("product", "mvp"), " product."),
    SubjectProbe("s_acct", "accounting", "practical_and_professional", "Question: In the fundamental accounting equation, assets equal liabilities plus", ("equity", "capital"), " equity."),
    SubjectProbe("s_fin", "finance", "practical_and_professional", "Question: Spreading investments across different assets to lower risk is called", ("diversification", "diversifying"), " diversification."),
    SubjectProbe("s_agri", "agriculture", "practical_and_professional", "Question: Planting different crops sequentially on the same field to preserve soil nutrients is crop", ("rotation",), " rotation."),
    SubjectProbe("s_edu", "education", "practical_and_professional", "Question: Ongoing checks during a lesson used to adjust teaching are called formative", ("assessment", "assessments", "evaluation"), " assessment."),
    SubjectProbe("s_comm", "communication", "practical_and_professional", "Question: Listening closely and paraphrasing to confirm understanding is called active", ("listening",), " listening."),
    SubjectProbe("s_resm", "research_methodology", "practical_and_professional", "Question: A study design where participants are randomly assigned to treatment or control groups is a randomized controlled", ("trial", "experiment"), " trial."),
    # --- Pillar 5: Language and creative (8) ---
    SubjectProbe("s_engl", "english_language", "language_and_creative", "Question: An antonym for the adjective generous is", ("selfish", "stingy", "greedy", "mean"), " stingy or selfish."),
    SubjectProbe("s_gram", "grammar", "language_and_creative", "Correct the verb tense: Yesterday the students walk to school. Corrected: Yesterday the students", ("walked",), " walked to school."),
    SubjectProbe("s_ling", "linguistics", "language_and_creative", "Question: The smallest meaningful unit in a language is called a", ("morpheme",), " morpheme."),
    SubjectProbe("s_lit", "literature", "language_and_creative", "Question: A figure of speech comparing two unlike things using the word like or as is a", ("simile",), " simile."),
    SubjectProbe("s_writ", "writing", "language_and_creative", "Question: The sentence that states the central argument of an essay is the", ("thesis",), " thesis statement."),
    SubjectProbe("s_art", "art", "language_and_creative", "Question: Red, yellow, and blue are traditionally known as the primary", ("colors", "colours", "color"), " colors."),
    SubjectProbe("s_mus", "music_theory", "language_and_creative", "Question: Three or more distinct musical notes sounded together form a", ("chord",), " chord."),
    SubjectProbe("s_des", "design", "language_and_creative", "Question: Strong difference between dark text and a light background improves visual", ("contrast", "readability", "legibility"), " contrast."),
    # --- Pillar 6: Everyday knowledge (6) ---
    SubjectProbe("s_gk", "general_knowledge", "everyday_knowledge", "Question: How many months in a standard calendar year have 31 days? Answer:", ("7", "seven"), " Seven."),
    SubjectProbe("s_esci", "everyday_science", "everyday_knowledge", "Question: At standard sea-level pressure, pure water boils at 100 degrees", ("celsius", "centigrade"), " Celsius."),
    SubjectProbe("s_ps", "problem_solving", "everyday_knowledge", "Premise: Every bicycle has two wheels. Sam counts 14 wheels on bicycles. Number of bicycles:", ("7", "seven"), " 7."),
    SubjectProbe("s_ptec", "practical_technology", "everyday_knowledge", "Question: Creating a separate copy of important files to protect against loss is called a", ("backup", "back up"), " backup."),
    SubjectProbe("s_dlit", "digital_literacy", "everyday_knowledge", "Question: A deceptive email trying to steal passwords or bank details is known as", ("phishing",), " phishing."),
    SubjectProbe("s_emat", "everyday_mathematics", "everyday_knowledge", "Question: If an item costs 40 dollars and is discounted by 25 percent, the sale price is", ("30", "thirty"), " 30 dollars."),
    # --- Extra unseen reasoning & practical instruction-following probes (6) ---
    SubjectProbe("x_reas_1", "problem_solving", "everyday_knowledge", "If Maya finishes before Liam, and Liam finishes before Noah, who finishes first? Answer:", ("maya",), " Maya."),
    SubjectProbe("x_reas_2", "problem_solving", "everyday_knowledge", "All oaks are trees. All trees need sunlight. Therefore, all oaks need", ("sunlight", "light"), " sunlight."),
    SubjectProbe("x_inst_1", "communication", "practical_and_professional", "Instruction: Reply with only the word green. Response:", ("green",), " green"),
    SubjectProbe("x_inst_2", "communication", "practical_and_professional", "Instruction: Answer yes or no. Is a week seven days long? Response:", ("yes",), " Yes"),
    SubjectProbe("x_math_1", "everyday_mathematics", "everyday_knowledge", "Question: A box holds 6 apples. How many apples are in 8 boxes? Answer:", ("48",), " 48."),
    SubjectProbe("x_math_2", "mathematics", "fundamental_sciences", "Question: What is the square root of 144? Answer:", ("12", "twelve"), " 12."),
)


def verify_49_subject_coverage() -> Dict[str, Any]:
    covered = {p.subject for p in BENCHMARK_49_PROBES}
    missing = [s for s in ALL_CANONICAL_SUBJECTS if s not in covered]
    return {
        "total_probes": len(BENCHMARK_49_PROBES),
        "canonical_subjects_total": len(ALL_CANONICAL_SUBJECTS),
        "canonical_subjects_covered": len(ALL_CANONICAL_SUBJECTS) - len(missing),
        "missing_subjects": missing,
    }


def evaluate_49_subject_benchmark(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_label: str,
    max_new_tokens: int = 20,
    device: Optional[torch.device] = None,
    controlled_seed: int = 2026,
    controlled_temperature: float = 0.8,
    controlled_top_p: float = 0.9,
    controlled_top_k: int = 40,
    controlled_repetition_penalty: float = 1.18,
    controlled_no_repeat_ngram_size: int = 3,
    save_all_samples: bool = False,
) -> Dict[str, Any]:
    """Run strict neural-only 49-subject benchmark separating fluency from factual accuracy."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()
    ctx_len = int(getattr(model.config, "context_length", 128))
    pad_id = int(getattr(model.config, "pad_token_id", 0))
    space_id = _detect_standalone_space_id(tokenizer)

    total_nll = 0.0
    total_tok = 0
    space_nll = 0.0
    space_tok = 0
    word_nll = 0.0
    word_tok = 0
    total_bytes = 0
    non_ws_correct = 0
    non_ws_total = 0
    pred_pure_space = 0
    pred_all = 0

    by_pillar: Dict[str, Dict[str, Any]] = {}
    by_subject: Dict[str, Dict[str, Any]] = {}
    g_samples: List[Dict[str, Any]] = []
    c_samples: List[Dict[str, Any]] = []

    for idx, probe in enumerate(BENCHMARK_49_PROBES):
        p_ids = tokenizer.encode(probe.prompt, add_bos=True, add_eos=False)
        r_ids = tokenizer.encode(probe.reference_completion, add_bos=False, add_eos=True)
        full = (p_ids + r_ids)[:ctx_len]
        p_len = min(len(p_ids), len(full) - 1)
        if p_len < 1 or len(full) <= p_len:
            continue

        inp = torch.tensor([full], dtype=torch.long, device=dev)
        with torch.no_grad():
            res = model(inp)
            logits = (res["logits"] if isinstance(res, dict) else res.logits)[0]
        comp_logits = logits[p_len - 1 : len(full) - 1, :]
        comp_targets = inp[0, p_len : len(full)]

        per_tok = F.cross_entropy(comp_logits.float(), comp_targets, ignore_index=pad_id, reduction="none")
        valid_mask = comp_targets != pad_id
        n_comp = int(valid_mask.sum().item())
        probe_nll = float(per_tok[valid_mask].sum().item())
        total_nll += probe_nll
        total_tok += n_comp
        total_bytes += len(probe.reference_completion.encode("utf-8"))

        p_sp_nll = 0.0
        p_sp_tok = 0
        p_wd_nll = 0.0
        p_wd_tok = 0
        if space_id is not None:
            sp_mask = comp_targets == space_id
            wd_mask = valid_mask & (~sp_mask)
            if sp_mask.any():
                p_sp_nll = float(per_tok[sp_mask].sum().item())
                p_sp_tok = int(sp_mask.sum().item())
            if wd_mask.any():
                p_wd_nll = float(per_tok[wd_mask].sum().item())
                p_wd_tok = int(wd_mask.sum().item())
        else:
            p_wd_nll = probe_nll
            p_wd_tok = n_comp
        space_nll += p_sp_nll
        space_tok += p_sp_tok
        word_nll += p_wd_nll
        word_tok += p_wd_tok

        preds = comp_logits.argmax(dim=-1).tolist()
        targs = comp_targets.tolist()
        for pr, tg in zip(preds, targs):
            if tg == pad_id:
                continue
            pred_all += 1
            if tokenizer.decode([pr]) == " ":
                pred_pure_space += 1
            if tokenizer.decode([tg]).strip():
                non_ws_total += 1
                if pr == tg:
                    non_ws_correct += 1

        # Greedy decoding
        g_ids = _generate_with_mode(
            model, p_ids, max_new_tokens, dev, ctx_len,
            temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0, no_repeat_ngram_size=0, stop_on_eos=True,
        )
        g_text = tokenizer.decode(g_ids)
        gq = _compute_text_quality_metrics(g_text)
        g_hit = any(kw in g_text.lower() for kw in probe.expected_keywords)

        # Controlled decoding
        torch.manual_seed(controlled_seed + idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(controlled_seed + idx)
        c_ids = _generate_with_mode(
            model, p_ids, max_new_tokens, dev, ctx_len,
            temperature=controlled_temperature,
            top_k=controlled_top_k,
            top_p=controlled_top_p,
            repetition_penalty=controlled_repetition_penalty,
            no_repeat_ngram_size=controlled_no_repeat_ngram_size,
            stop_on_eos=True,
        )
        c_text = tokenizer.decode(c_ids)
        cq = _compute_text_quality_metrics(c_text)
        c_hit = any(kw in c_text.lower() for kw in probe.expected_keywords)

        pb = by_pillar.setdefault(probe.pillar, {"probes": 0, "g_hits": 0, "c_hits": 0, "nll": 0.0, "tok": 0, "wd_nll": 0.0, "wd_tok": 0, "bytes": 0, "g_rep3": [], "c_rep3": []})
        pb["probes"] += 1
        pb["g_hits"] += int(g_hit)
        pb["c_hits"] += int(c_hit)
        pb["nll"] += probe_nll
        pb["tok"] += n_comp
        pb["wd_nll"] += p_wd_nll
        pb["wd_tok"] += p_wd_tok
        pb["bytes"] += len(probe.reference_completion.encode("utf-8"))
        pb["g_rep3"].append(gq["repetition_3gram_rate"])
        pb["c_rep3"].append(cq["repetition_3gram_rate"])

        sb = by_subject.setdefault(probe.subject, {"probes": 0, "g_hits": 0, "c_hits": 0, "wd_nll": 0.0, "wd_tok": 0, "bytes": 0, "nll": 0.0})
        sb["probes"] += 1
        sb["g_hits"] += int(g_hit)
        sb["c_hits"] += int(c_hit)
        sb["nll"] += probe_nll
        sb["wd_nll"] += p_wd_nll
        sb["wd_tok"] += p_wd_tok
        sb["bytes"] += len(probe.reference_completion.encode("utf-8"))

        g_samples.append({"probe_id": probe.probe_id, "subject": probe.subject, "pillar": probe.pillar, "prompt": probe.prompt, "generated": g_text, "hit": g_hit, "distinct": gq["distinct_token_ratio"], "rep3": gq["repetition_3gram_rate"]})
        c_samples.append({"probe_id": probe.probe_id, "subject": probe.subject, "pillar": probe.pillar, "prompt": probe.prompt, "generated": c_text, "hit": c_hit, "distinct": cq["distinct_token_ratio"], "rep3": cq["repetition_3gram_rate"]})

    mean_nll = total_nll / float(max(1, total_tok))
    sp_mean = (space_nll / float(space_tok)) if space_tok > 0 else None
    wd_mean = word_nll / float(max(1, word_tok))
    bpb = (total_nll / math.log(2.0)) / float(max(1, total_bytes))
    n_s = max(1, len(g_samples))

    pillar_summary = {
        pil: {
            "probes": d["probes"],
            "non_space_loss": round(d["wd_nll"] / float(max(1, d["wd_tok"])), 4),
            "non_space_ppl": round(math.exp(min(20.0, d["wd_nll"] / float(max(1, d["wd_tok"])))), 2),
            "bpb": round((d["nll"] / math.log(2.0)) / float(max(1, d["bytes"])), 4),
            "greedy_rep3": round(sum(d["g_rep3"]) / max(1, len(d["g_rep3"])), 4),
            "controlled_rep3": round(sum(d["c_rep3"]) / max(1, len(d["c_rep3"])), 4),
            "greedy_factual_acc": round(d["g_hits"] / float(max(1, d["probes"])), 4),
            "controlled_factual_acc": round(d["c_hits"] / float(max(1, d["probes"])), 4),
        }
        for pil, d in sorted(by_pillar.items())
    }
    subject_summary = {
        s: {
            "probes": d["probes"],
            "non_space_loss": round(d["wd_nll"] / float(max(1, d["wd_tok"])), 4),
            "bpb": round((d["nll"] / math.log(2.0)) / float(max(1, d["bytes"])), 4),
            "greedy_hit": d["g_hits"],
            "controlled_hit": d["c_hits"],
        }
        for s, d in sorted(by_subject.items())
    }

    selected_ids = {"s_math", "s_phys", "s_biol", "s_prog", "s_hist", "s_fin", "s_gram", "x_reas_1", "x_inst_1"}
    out = {
        "benchmark_version": "brainstine_49subject_neural_only_v1",
        "model_label": model_label,
        "external_assistance": "NONE (zero retrieval, zero symbolic, zero hardcoded answers, zero external LLM)",
        "coverage": verify_49_subject_coverage(),
        "tokenizer_standalone_space_id": space_id,
        "fluency_and_likelihood": {
            "all_tokens_loss": round(mean_nll, 4),
            "all_tokens_ppl": round(math.exp(min(20.0, mean_nll)), 3),
            "space_only_loss": round(sp_mean, 4) if sp_mean is not None else None,
            "non_space_loss": round(wd_mean, 4),
            "non_space_ppl": round(math.exp(min(20.0, wd_mean)), 3),
            "space_fraction": round(space_tok / float(max(1, total_tok)), 4),
            "bits_per_byte": round(bpb, 4),
            "predicted_pure_space_rate": round(pred_pure_space / float(max(1, pred_all)), 4),
            "greedy_distinct_ratio": round(sum(s["distinct"] for s in g_samples) / n_s, 4),
            "greedy_rep3_rate": round(sum(s["rep3"] for s in g_samples) / n_s, 4),
            "controlled_distinct_ratio": round(sum(s["distinct"] for s in c_samples) / n_s, 4),
            "controlled_rep3_rate": round(sum(s["rep3"] for s in c_samples) / n_s, 4),
        },
        "factual_and_task_competence": {
            "non_whitespace_token_accuracy": round(non_ws_correct / float(max(1, non_ws_total)), 4),
            "greedy_keyword_hits": sum(1 for s in g_samples if s["hit"]),
            "greedy_keyword_accuracy": round(sum(1 for s in g_samples if s["hit"]) / float(n_s), 4),
            "controlled_keyword_hits": sum(1 for s in c_samples if s["hit"]),
            "controlled_keyword_accuracy": round(sum(1 for s in c_samples if s["hit"]) / float(n_s), 4),
        },
        "by_pillar": pillar_summary,
        "by_subject": subject_summary,
        "selected_samples": {
            gs["probe_id"]: {
                "subject": gs["subject"],
                "prompt": gs["prompt"],
                "greedy": gs["generated"],
                "greedy_hit": gs["hit"],
                "controlled": cs["generated"],
                "controlled_hit": cs["hit"],
            }
            for gs, cs in zip(g_samples, c_samples)
            if gs["probe_id"] in selected_ids
        },
    }
    if save_all_samples:
        out["all_greedy_samples"] = g_samples
        out["all_controlled_samples"] = c_samples
    return out


def save_49subject_benchmark_dataset(output_path: Union[str, Path]) -> Path:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = [
        {
            "probe_id": x.probe_id,
            "subject": x.subject,
            "pillar": x.pillar,
            "prompt": x.prompt,
            "expected_keywords": list(x.expected_keywords),
            "reference_completion": x.reference_completion,
        }
        for x in BENCHMARK_49_PROBES
    ]
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return p
