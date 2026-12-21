"""General-purpose internal question understanding, task routing, and grounded answer construction.

Pure Python standard library implementation. Zero external LLMs, zero paid APIs,
zero network calls at runtime. Distinguishes 16+ user request types so ordinary
questions are answered directly rather than auto-summarized or forced through
one uniform retrieval template.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import math
import operator
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .intelligence import split_sentences
from .knowledge import (
    ConflictNotice,
    RetrievedPassage,
    _WORD_RE,
    _normalize_query_text,
    _query_terms,
    _select_best_evidence_sentences,
    extract_entities,
    resolve_category_id,
)

# ---------------------------------------------------------------------------
# Task type detection patterns
# ---------------------------------------------------------------------------

_IMAGE_GEN_RE = re.compile(
    r"\b(?:generate|create|draw|paint|sketch|render|design|illustrate|make)\s+"
    r"(?:an?\s+|the\s+|me\s+an?\s+)?(?:[\w-]+\s+){0,2}"
    r"(?:image|picture|photo|photograph|illustration|diagram|artwork|poster|logo|portrait|wallpaper|icon)\b"
    r"|^image\s*:",
    re.IGNORECASE,
)

_IMAGE_UNDERSTAND_RE = re.compile(
    r"\b(?:analyze|describe|caption|identify|read|ocr|inspect|explain|what(?:'s| is) in)\s+"
    r"(?:this|the|my|an?)\s+(?:image|picture|photo|screenshot|diagram|chart|figure)\b",
    re.IGNORECASE,
)

_VIDEO_GEN_RE = re.compile(
    r"\b(?:generate|create|render|produce|animate|make)\s+"
    r"(?:an?\s+|the\s+|me\s+an?\s+)?(?:[\w-]+\s+){0,2}"
    r"(?:video|clip|animation|movie clip|short film|motion graphic|reel|trailer)\b"
    r"|^video\s*:",
    re.IGNORECASE,
)

_VIDEO_UNDERSTAND_RE = re.compile(
    r"\b(?:analyze|describe|summarize|transcribe|inspect|watch|what happens in)\s+"
    r"(?:this|the|my|an?)\s+(?:video|clip|footage|recording|animation)\b",
    re.IGNORECASE,
)

_SUMMARY_EXPLICIT_RE = re.compile(
    r"\b(?:summarize|summary|tl;?dr|condense|brief overview|key points|give me an overview|recap)\b",
    re.IGNORECASE,
)

_COMPARISON_RE = re.compile(
    r"\b(?:compare|contrast|difference(?:s)? between|similarities between|versus|vs\.?|better than|"
    r"how (?:does|do) .+ differ from)\b",
    re.IGNORECASE,
)

_MATH_WORD_RE = re.compile(
    r"\b(?:calculate|compute|solve|evaluate|derivative|integral|equation|matrix|probability|"
    r"factorial|square root|sqrt|logarithm|percentage|percent of|algebra|geometry|theorem|sum of)\b",
    re.IGNORECASE,
)

_MATH_EXPR_RE = re.compile(
    r"(?:^|\s|[:=?])([(\s+\-*/%^0-9.,eE]+(?:sqrt|sin|cos|tan|log|log10|abs|round)?[()\s+\-*/%^0-9.,a-zA-Z]*)$"
)

_PROGRAMMING_RE = re.compile(
    r"\b(?:python|javascript|typescript|rust|java|c\+\+|golang|sql|bash|html|css|regex|"
    r"code|script|function|class|bug|debug|compile|syntax error|traceback|api|endpoint|"
    r"algorithm|hashmap|binary search|quicksort|unit test|refactor|sqlite|json|docker)\b",
    re.IGNORECASE,
)

_ENTERTAINMENT_RE = re.compile(
    r"\b(?:movie|film|tv show|tv series|television|series|episode|season|s\d{1,2}e\d{1,2}|"
    r"actor|actress|director|cast|soundtrack|oscar|emmy|grammy|anime|manga|comic|"
    r"video game|game|album|song|concert|novel|book|author|sequel|finale|showrunner)\b",
    re.IGNORECASE,
)

_HISTORY_RE = re.compile(
    r"\b(?:history|historical|when did|when was|in what year|century|empire|dynasty|war|"
    r"battle|treaty|revolution|ancient|medieval|renaissance|timeline|founded|discovered in|"
    r"president|monarch|civilization|colonial|independence)\b",
    re.IGNORECASE,
)

_SCIENCE_RE = re.compile(
    r"\b(?:science|scientific|biology|chemistry|physics|astronomy|geology|ecology|atom|molecule|"
    r"cell|cellular|mitochondria|respiration|chloroplast|ecosystem|evolution|neuron|"
    r"dna|rna|protein|enzyme|photosynthesis|fertilization|gravity|velocity|force|energy|"
    r"thermodynamics|entropy|quantum|electron|reaction|acid|vaccine|climate|planet|galaxy)\b",
    re.IGNORECASE,
)

_DEFINITION_RE = re.compile(
    r"^(?:what (?:is|are|was|were)|define|meaning of|what does .+ mean)\b",
    re.IGNORECASE,
)

_EXPLANATION_RE = re.compile(
    r"^(?:explain|how (?:does|do|did|can|to)|why (?:is|are|does|do|did)|walk me through|teach me|help me understand)\b",
    re.IGNORECASE,
)

_RESEARCH_RE = re.compile(
    r"\b(?:research|deep dive|literature review|sources on|evidence for|citations|investigate|"
    r"comprehensive analysis|state of the art|trade-?offs)\b",
    re.IGNORECASE,
)

_CREATIVE_RE = re.compile(
    r"\b(?:write (?:a |an )?(?:[\w-]+\s+)?(?:story|poem|essay|haiku|script|speech|song|dialogue|slogan|email)|"
    r"brainstorm|imagine|invent|fictional|creative)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Safe pure-Python AST arithmetic evaluator (NO eval())
# ---------------------------------------------------------------------------

_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent magnitude exceeds safe limit (1000).")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise ValueError("Keyword arguments are not permitted in math expressions.")
        args = [_eval_ast_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _extract_math_expression(text: str) -> Optional[str]:
    stripped = text.strip().rstrip("?.!")
    # Handle "X% of Y"
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", stripped, flags=re.IGNORECASE)
    if pct_match:
        return f"({pct_match.group(1)} / 100) * {pct_match.group(2)}"

    # Handle "what is <expr>" / "calculate <expr>" / "solve <expr>" / "evaluate <expr>"
    lead = re.sub(
        r"^(?:what\s+is|calculate|compute|evaluate|solve|find)\s+",
        "",
        stripped,
        flags=re.IGNORECASE,
    ).strip()
    candidate = lead.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    if re.search(r"\d", candidate) and re.search(r"[+\-*/]|sqrt|sin|cos|tan|log|abs|round", candidate):
        if re.fullmatch(r"[0-9+\-*/().\s_a-zA-Z]+", candidate):
            return candidate
    return None


def solve_math_expression(text: str) -> Optional[Dict[str, Any]]:
    """Safely evaluate simple numeric/arithmetic expressions via Python AST (no eval)."""
    expr = _extract_math_expression(text)
    if not expr:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval_ast_node(tree)
        if not math.isfinite(val):
            return None
        formatted = str(int(val)) if abs(val - round(val)) < 1e-12 else f"{val:.10g}"
        return {"expression": expr, "value": val, "formatted": formatted, "method": "safe_ast_evaluator"}
    except Exception:
        return None


def _extract_comparison_subjects(text: str) -> List[str]:
    cleaned = text.strip().rstrip("?.!")
    patterns = (
        r"(?:compare|contrast)\s+(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+)",
        r"difference(?:s)? between\s+(.+?)\s+and\s+(.+)",
        r"similarities between\s+(.+?)\s+and\s+(.+)",
        r"(.+?)\s+(?:vs\.?|versus)\s+(.+)",
    )
    for pat in patterns:
        m = re.search(pat, cleaned, flags=re.IGNORECASE)
        if m:
            left = re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip(), flags=re.IGNORECASE)
            right = re.sub(r"^(?:the|a|an)\s+", "", m.group(2).strip(), flags=re.IGNORECASE)
            if left and right:
                return [left[:80], right[:80]]
    return []


@dataclass
class RoutingDecision:
    """Structured plan emitted by the internal general-purpose task router."""

    request: str
    task_type: str
    recommended_pathway: str
    target_categories: List[str]
    extracted_entities: List[Dict[str, str]]
    key_concepts: List[str]
    requires_retrieval: bool
    auto_summarize: bool
    retrieval_top_k: int
    math_result: Optional[Dict[str, Any]] = None
    comparison_subjects: List[str] = field(default_factory=list)
    preferred_subjects: List[str] = field(default_factory=list)
    is_ambiguous: bool = False
    notes: List[str] = field(default_factory=list)
    original_request: Optional[str] = None
    normalized_request: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["original_request"] = self.original_request or self.request
        d["normalized_request"] = self.normalized_request
        return d


def _infer_target_categories(text: str, task_type: str) -> Tuple[List[str], List[str], bool]:
    lower = text.lower()
    cats: List[str] = []
    subjs: List[str] = []
    is_ambiguous = False

    def _add_cat(cat_id: str) -> None:
        canonical = resolve_category_id(cat_id)
        if canonical not in cats:
            cats.append(canonical)

    def _add_subj(subj: str) -> None:
        s = subj.strip().lower()
        if s and s not in subjs:
            subjs.append(s)

    if task_type in ("image_generation", "image_understanding"):
        _add_cat("visual_image_knowledge")
    if task_type in ("video_generation", "video_understanding"):
        _add_cat("video_motion_knowledge")
    if task_type == "mathematical":
        _add_cat("mathematics")
        _add_subj("mathematics")
    if task_type == "programming":
        _add_cat("programming_engineering")
        _add_cat("technology_cs")
        _add_subj("programming")
        _add_subj("computer_science")
    if task_type == "historical":
        _add_cat("history_geography")
        _add_subj("history")
        _add_subj("history_civics")
    if task_type == "entertainment":
        if re.search(r"\b(?:film|films|movie|movies|cinema|television|tv|tv show|tv series|series|episode|episodes|season|seasons|s\d{1,2}e\d{1,2}|director|cast|showrunner|sitcom|pilot)\b", lower):
            _add_cat("films_television")
            _add_subj("films_television")
            _add_subj("television")
        if re.search(r"\b(?:book|books|novel|novels|author|authors|chapter|literary)\b", lower):
            _add_cat("books_literature")
            _add_subj("books")
        if re.search(r"\b(?:song|album|music|painting|artist|museum|composer)\b", lower):
            _add_cat("art_music_culture")
            _add_subj("art_music_culture")
        _add_cat("entertainment_pop_culture")

    # Domain concept routing (works for definition, explanation, research, and general QA)
    if re.search(r"\b(?:computer|computers|computing|artificial intelligence|\bai\b|machine learning|neural network|transformer|algorithm|data structure|database|sql|operating system|internet|network|encryption|cybersecurity|hardware|software|cpu|binary)\b", lower):
        _add_cat("technology_cs")
        _add_subj("computer_science")
        _add_subj("computing_concepts")
    if re.search(r"\b(?:math|mathematics|mathematical|arithmetic|algebra|geometry|calculus|trigonometry|probability|statistics|theorem|equation|matrix|fraction|prime number)\b", lower):
        _add_cat("mathematics")
        _add_subj("mathematics")
    if re.search(r"\b(?:plant|plants|botany|flora|vegetation|flower|flowers|tree|trees|leaf|leaves|stem|roots|angiosperm|gymnosperm)\b", lower):
        _add_cat("botany")
        _add_cat("biology_medicine")
        _add_subj("botany")
        _add_subj("biology")
    if re.search(r"\b(?:animal|animals|zoology|fauna|mammal|mammals|vertebrate|invertebrate|insect|insects|reptile|amphibian|bird|birds)\b", lower):
        _add_cat("zoology")
        _add_cat("biology_medicine")
        _add_subj("zoology")
        _add_subj("biology")
    if re.search(r"\b(?:cell|cells|dna|rna|protein|enzyme|fertilization|zygote|gamete|photosynthesis|chloroplast|vaccine|immune|disease|biology|biological|anatomy|medical|medicine|evolution|mitosis|meiosis|respiration|neuron|organism)\b", lower):
        _add_cat("biology_medicine")
        _add_subj("biology")
    if re.search(r"\b(?:atom|atoms|molecule|molecules|physics|chemistry|chemical|force|gravity|gravitation|energy|quantum|doppler|entropy|acid|base|electron|reaction|thermodynamics|newton|ohm|voltage|optics|magnetism|electromagnetism|periodic table)\b", lower):
        _add_cat("physics_chemistry")
        if re.search(r"\b(?:chemistry|chemical|atom|atoms|molecule|molecules|acid|base|reaction|periodic table|bond|ph|oxidation)\b", lower):
            _add_subj("chemistry")
        if re.search(r"\b(?:physics|force|gravity|gravitation|energy|quantum|doppler|entropy|thermodynamics|newton|ohm|voltage|optics|magnetism)\b", lower):
            _add_subj("physics")
    if re.search(r"\b(?:scientific method|science|scientific|discovery|astronomy|planet|galaxy|climate|tectonic|earthquake|geology|earth science|fossil|ocean|water cycle)\b", lower):
        _add_cat("science_discoveries")
        _add_subj("science")
        _add_subj("earth_science")
        _add_subj("astronomy")
    if re.search(r"\b(?:law|laws|legal|statute|statutes|constitution|constitutional|court|courts|contract|tort|criminal|civil|jurisdiction|legislation|judiciary|due process|rule of law|rights|civics)\b", lower):
        # Distinguish scientific laws ("Newton's law", "Ohm's law") from legal/civic law!
        is_sci_law = bool(re.search(r"\b(?:newton'?s|ohm'?s|boyle'?s|kepler'?s|conservation|thermodynamics|universal|ideal gas|snell'?s|faraday'?s|physical|scientific)\s+law", lower))
        if not is_sci_law:
            _add_cat("literature_philosophy")
            _add_subj("law")
            _add_subj("civics_law")
            _add_subj("law_civics")
            # Bare "law" can refer to both legal systems and scientific laws — mark ambiguous so retrieval does not hard-lock one category.
            if re.fullmatch(r"\s*(?:what\s+(?:is|are)\s+(?:a|an|the)?\s*)?laws?\s*\??\s*", lower):
                is_ambiguous = True
                _add_cat("physics_chemistry")
    if re.search(r"\b(?:philosophy|ethics|logic|epistemology|metaphysics|stoicism|fallacy|moral)\b", lower):
        _add_cat("literature_philosophy")
        _add_subj("philosophy")
    if re.search(r"\b(?:economy|economics|market|inflation|gdp|tax|budget|business|revenue|finance|trade|supply|demand|macroeconomics|microeconomics)\b", lower):
        _add_cat("business_economics")
        _add_subj("economics")
    if re.search(r"\b(?:grammar|verb|noun|syntax|punctuation|linguistics|language|languages|etymology|phonology|semantics)\b", lower):
        _add_cat("languages_linguistics")
        _add_subj("language")
        _add_subj("linguistics")
    if re.search(r"\b(?:geography|continent|river|mountain|desert|latitude|longitude|capital|ocean)\b", lower):
        _add_cat("history_geography")
        _add_subj("geography")
    if re.search(r"\b(?:recipe|cooking|first aid|maintenance|cleaning|gardening|travel|practical|hygiene|sleep|exercise)\b", lower):
        _add_cat("everyday_practical")
        _add_subj("everyday_practical")
    if not cats:
        _add_cat("general_knowledge")
    return cats, subjs, is_ambiguous


def route_request(request: str, has_context: bool = False) -> RoutingDecision:
    """Classify a user request into the right internal pathway without auto-summarizing."""
    if not isinstance(request, str) or not request.strip():
        raise ValueError("Request must be a non-empty string.")
    original_request = request.strip()
    normalized_request, norm_notes = _normalize_query_text(original_request)
    text = normalized_request
    entities = extract_entities(text)
    concepts = _query_terms(text)[:10]
    math_res = solve_math_expression(text)
    comp_subjects: List[str] = []
    notes: List[str] = list(norm_notes)
    requires_retrieval = True
    retrieval_top_k = 4
    auto_summarize = False

    if _VIDEO_GEN_RE.search(text):
        task_type = "video_generation"
        pathway = "visual_capability_planner"
        retrieval_top_k = 3
        notes.append("Text-only Transformer cannot synthesize video directly; route to modular VideoGenerationBackend or instruction builder.")
    elif _VIDEO_UNDERSTAND_RE.search(text):
        task_type = "video_understanding"
        pathway = "visual_capability_planner"
        retrieval_top_k = 3
        notes.append("No local vision/video decoder attached by default; route to VideoUnderstandingBackend interface.")
    elif _IMAGE_GEN_RE.search(text):
        task_type = "image_generation"
        pathway = "visual_capability_planner"
        retrieval_top_k = 3
        notes.append("Text-only Transformer cannot synthesize images directly; route to modular ImageGenerationBackend or instruction builder.")
    elif _IMAGE_UNDERSTAND_RE.search(text):
        task_type = "image_understanding"
        pathway = "visual_capability_planner"
        retrieval_top_k = 3
        notes.append("No local vision encoder attached by default; route to ImageUnderstandingBackend interface.")
    elif _SUMMARY_EXPLICIT_RE.search(text):
        task_type = "summarization"
        pathway = "document_summarizer" if has_context else "knowledge_grounded_summary"
        auto_summarize = True
        retrieval_top_k = 5
        notes.append("Explicit summarization phrasing detected.")
    elif math_res is not None or _MATH_WORD_RE.search(text):
        task_type = "mathematical"
        pathway = "math_solver_plus_retrieval" if math_res is not None else "knowledge_grounded_qa"
        retrieval_top_k = 4
        if math_res is not None:
            notes.append("Deterministic safe AST arithmetic solver computed numeric result.")
    elif _COMPARISON_RE.search(text):
        task_type = "comparison"
        pathway = "multi_doc_comparison"
        comp_subjects = _extract_comparison_subjects(text)
        retrieval_top_k = 6
        notes.append("Structured multi-source comparison requested.")
    elif _PROGRAMMING_RE.search(text):
        task_type = "programming"
        pathway = "programming_knowledge_qa"
        retrieval_top_k = 5
    elif _CREATIVE_RE.search(text):
        task_type = "creative"
        pathway = "creative_generation_with_guardrail"
        requires_retrieval = False
        retrieval_top_k = 2
        notes.append("Creative request detected; external/local generative model capability depends on attached checkpoint.")
    elif _RESEARCH_RE.search(text):
        task_type = "research"
        pathway = "multi_doc_research"
        retrieval_top_k = 8
        notes.append("Broad multi-document retrieval with source verification and conflict audit.")
    elif has_context:
        task_type = "document_question"
        pathway = "isolated_document_qa"
        requires_retrieval = False
        retrieval_top_k = 4
        notes.append("Isolated user-provided context attached; answer grounded strictly in provided document.")
    elif _ENTERTAINMENT_RE.search(text):
        task_type = "entertainment"
        pathway = "knowledge_grounded_qa"
        retrieval_top_k = 5
    elif _HISTORY_RE.search(text):
        task_type = "historical"
        pathway = "knowledge_grounded_qa"
        retrieval_top_k = 5
    elif _DEFINITION_RE.search(text):
        task_type = "definition"
        pathway = "direct_definition_qa"
        retrieval_top_k = 4
    elif _EXPLANATION_RE.search(text):
        task_type = "explanation"
        pathway = "structured_explanation_qa"
        retrieval_top_k = 5
    elif _SCIENCE_RE.search(text):
        task_type = "scientific"
        pathway = "knowledge_grounded_qa"
        retrieval_top_k = 5
    else:
        task_type = "general_qa"
        pathway = "knowledge_grounded_qa"
        retrieval_top_k = 4

    target_categories, preferred_subjects, is_ambiguous = _infer_target_categories(text, task_type)
    if is_ambiguous:
        notes.append("Ambiguous term detected; using multi-category retrieval and sense separation.")
    return RoutingDecision(
        request=text,
        task_type=task_type,
        recommended_pathway=pathway,
        target_categories=target_categories,
        extracted_entities=entities,
        key_concepts=concepts,
        requires_retrieval=requires_retrieval,
        auto_summarize=auto_summarize,
        retrieval_top_k=retrieval_top_k,
        math_result=math_res,
        comparison_subjects=comp_subjects,
        preferred_subjects=preferred_subjects,
        is_ambiguous=is_ambiguous,
        notes=notes,
        original_request=original_request,
        normalized_request=normalized_request,
    )


def construct_grounded_response(
    decision: RoutingDecision,
    passages: Sequence[RetrievedPassage],
    conflicts: Sequence[ConflictNotice],
    evidence_status: str,
    *,
    max_sentences: int = 5,
    related_topics: Optional[Sequence[str]] = None,
) -> str:
    """Format verified evidence logically based on the routed task type.

    Never fabricates facts, clearly labels extractive evidence, separates
    established evidence from uncertainty/conflicts, and includes source citations.
    """
    lines: List[str] = []

    if decision.task_type == "mathematical" and decision.math_result is not None:
        m = decision.math_result
        lines.append(f"Computed result (deterministic local AST evaluator): {m['expression']} = {m['formatted']}")
        if not passages:
            return "\n".join(lines)
        lines.append("")
        lines.append("Supporting reference from internal knowledge base:")

    elif decision.task_type == "comparison" and decision.comparison_subjects and passages:
        subj_a, subj_b = decision.comparison_subjects[0], decision.comparison_subjects[1]
        lines.append(f"Structured comparison from internal knowledge base ({subj_a} vs {subj_b}):")
        group_a: List[Tuple[str, RetrievedPassage]] = []
        group_b: List[Tuple[str, RetrievedPassage]] = []
        shared: List[Tuple[str, RetrievedPassage]] = []
        a_low, b_low = subj_a.lower(), subj_b.lower()
        for p in passages:
            for sent in split_sentences(p.text):
                sl = sent.lower()
                in_a = any(tok in sl for tok in _query_terms(a_low))
                in_b = any(tok in sl for tok in _query_terms(b_low))
                if in_a and in_b:
                    shared.append((sent, p))
                elif in_a:
                    group_a.append((sent, p))
                elif in_b:
                    group_b.append((sent, p))
        if group_a:
            lines.append(f"\n[{subj_a}]")
            for sent, p in group_a[:2]:
                lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")
        if group_b:
            lines.append(f"\n[{subj_b}]")
            for sent, p in group_b[:2]:
                lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")
        if shared:
            lines.append("\n[Shared / Comparative Statements]")
            for sent, p in shared[:2]:
                lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")
        if not (group_a or group_b or shared):
            for sent, p in _select_best_evidence_sentences(decision.request, passages, max_sentences=max_sentences):
                lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")
        if conflicts:
            lines.append("")
            lines.append("Uncertainty / conflicting evidence detected across sources:")
            for c in conflicts:
                lines.append(f"- {c.description}")
        if related_topics:
            lines.append(f"\nRelated topics: {', '.join(related_topics[:5])}")
        return "\n".join(lines)

    elif evidence_status == "sufficient":
        lead_map = {
            "definition": "Grounded definition from internal knowledge base (extractive evidence):",
            "explanation": "Grounded explanation from internal knowledge base (extractive evidence):",
            "historical": "Historical evidence from internal knowledge base (extractive evidence):",
            "scientific": "Scientific evidence from internal knowledge base (extractive evidence):",
            "entertainment": "Verified reference entry from internal knowledge base (extractive evidence):",
            "programming": "Technical reference from internal knowledge base (extractive evidence):",
            "research": "Multi-document research evidence from internal knowledge base (extractive evidence):",
            "summarization": "Requested summary from internal knowledge base (extractive evidence):",
        }
        lines.append(
            lead_map.get(
                decision.task_type,
                "Extractive answer from internal knowledge base (no unverified model claims added):",
            )
        )
    else:
        lines.append("Partial evidence found in internal knowledge base (answer may be incomplete):")

    # Sense-separated formatting when an ambiguous term has multiple retrieved meanings (e.g., legal law vs scientific law)
    sense_groups: Dict[str, List[RetrievedPassage]] = {}
    for p in passages:
        if p.sense_label:
            sense_groups.setdefault(p.sense_label, []).append(p)
    if len(sense_groups) >= 2 and decision.task_type == "definition":
        lines.append("Multiple meanings found in internal knowledge base (extractive evidence):")
        for sense_name, group_p in sense_groups.items():
            chosen_g = _select_best_evidence_sentences(decision.request, group_p, max_sentences=2)
            if not chosen_g:
                chosen_g = [(group_p[0].snippet, group_p[0])]
            lines.append(f"\n[{sense_name}]")
            for sent, p in chosen_g:
                lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")
        if conflicts:
            lines.append("")
            lines.append("Note — potentially conflicting evidence detected across sources:")
            for c in conflicts:
                lines.append(f"- {c.description}")
        if related_topics:
            lines.append(f"\nRelated topics in knowledge base: {', '.join(related_topics[:5])}")
        return "\n".join(lines)

    chosen = _select_best_evidence_sentences(decision.request, passages, max_sentences=max_sentences)
    if not chosen:
        chosen = [(p.snippet, p) for p in passages[:2]]

    for sent, p in chosen:
        lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")

    if conflicts:
        lines.append("")
        lines.append("Note — potentially conflicting evidence detected across sources:")
        for c in conflicts:
            lines.append(f"- {c.description}")

    if related_topics:
        lines.append(f"\nRelated topics in knowledge base: {', '.join(related_topics[:5])}")

    return "\n".join(lines)
