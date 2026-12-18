"""Brainstine Document Intelligence, Grounded Summarization, Quiz Generation, and Tutoring.

Surrounds Brainstine's core Transformer with structured document analysis,
concept-and-relationship extraction, essential-vs-supporting classification,
grounded summarization, original quiz generation with plausible distractors,
educational explanations, and explicit hallucination/grounding verification.

100% independent pure Python standard library implementation:
- Zero pretrained external LLMs
- Zero paid APIs or external AI services
- Honest source-grounding verification for every generated summary and quiz
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "either", "enough", "even", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "however", "i", "if", "in", "into", "is", "it",
    "its", "itself", "just", "many", "may", "me", "might", "more", "most", "much",
    "must", "my", "myself", "neither", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "since", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "usually",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "within", "without", "would", "you", "your",
    "yours", "yourself", "yourselves",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|(?:\n{2,})")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")

_ESSENTIAL_MARKERS = (
    " is ", " are ", " refers to ", " defined as ", " means ", " consists of ",
    " enables ", " causes ", " produces ", " requires ", " governs ", " converts ",
    " primary ", " essential ", " fundamental ", " central ", " key ", " therefore ",
    " thus ", " because ", " in order to ", " results in ", " leads to ",
)
_SUPPORTING_MARKERS = (
    "for example", "for instance", "such as", "specifically", "notably",
    "in particular", "like ", "historically", "often ", "sometimes ", "e.g.",
)

# Pattern tuples: (regex, relation_label, inverse_direction)
_RELATION_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:is defined as|refers to|means|represents)\s+"
            r"([A-Za-z][A-Za-z0-9\s',-]{3,70}?)(?:[.;,]|$)"
        ),
        "defines",
    ),
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:causes|triggers|drives|creates|produces|generates|leads to|results in)\s+"
            r"([A-Za-z][A-Za-z0-9\s',-]{3,70}?)(?:[.;,]|$)"
        ),
        "causes_or_produces",
    ),
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:requires|depends on|needs|relies on)\s+"
            r"([A-Za-z][A-Za-z0-9\s',-]{3,70}?)(?:[.;,]|$)"
        ),
        "requires",
    ),
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:enables|allows|helps|supports|maintains|regulates|governs)\s+"
            r"([A-Za-z][A-Za-z0-9\s',-]{3,70}?)(?:[.;,]|$)"
        ),
        "enables_or_governs",
    ),
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:converts|transforms|turns)\s+"
            r"([A-Za-z0-9\s',-]{3,60}?)\s+into\s+([A-Za-z0-9\s',-]{3,60}?)(?:[.;,]|$)"
        ),
        "transforms_into",
    ),
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:consists of|contains|includes|comprises)\s+"
            r"([A-Za-z0-9\s',-]{3,70}?)(?:[.;,]|$)"
        ),
        "contains_or_comprises",
    ),
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:measures|quantifies|evaluates|compares|monitors|tracks|balances)\s+"
            r"([A-Za-z0-9\s',-]{3,85}?)(?:[.;,]|$)"
        ),
        "measures_or_monitors",
    ),
    (
        re.compile(
            r"\b([A-Z]?[A-Za-z][A-Za-z0-9\s'-]{2,40}?)\s+"
            r"(?:absorbs|captures|traps|transfers|transports|carries|protects|prevents|reduces|softens)\s+"
            r"([A-Za-z0-9\s',-]{3,85}?)(?:[.;,]|$)"
        ),
        "acts_on",
    ),
)


def _content_tokens(text: str) -> List[str]:
    words = [w.lower().strip("'-") for w in _WORD_RE.findall(text)]
    return [w for w in words if len(w) >= 3 and w not in _STOPWORDS]


def split_sentences(text: str) -> List[str]:
    """Split prose cleanly into normalized non-empty sentences."""
    cleaned = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").strip())
    if not cleaned:
        return []
    raw_parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    sentences: List[str] = []
    for part in raw_parts:
        for line in part.split("\n"):
            s = line.strip()
            if s:
                sentences.append(s)
    return sentences


@dataclass
class ConceptNode:
    """Important concept extracted from a document."""

    term: str
    frequency: int
    salience: float
    sentence_indices: List[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConceptRelation:
    """Typed semantic relationship extracted directly from source evidence."""

    subject: str
    relation: str
    object: str
    evidence_sentence: str
    sentence_index: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SentenceAnalysis:
    """Role and importance classification for a single document sentence."""

    index: int
    text: str
    role: str  # "essential" or "supporting"
    importance_score: float
    concepts: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentAnalysis:
    """Structured understanding of a document prior to generation."""

    sentence_count: int
    word_count: int
    concepts: List[ConceptNode]
    relations: List[ConceptRelation]
    sentences: List[SentenceAnalysis]
    essential_sentences: List[str]
    supporting_sentences: List[str]
    main_topics: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentence_count": self.sentence_count,
            "word_count": self.word_count,
            "main_topics": list(self.main_topics),
            "concepts": [c.to_dict() for c in self.concepts],
            "relations": [r.to_dict() for r in self.relations],
            "sentences": [s.to_dict() for s in self.sentences],
            "essential_sentences": list(self.essential_sentences),
            "supporting_sentences": list(self.supporting_sentences),
        }


def _clean_phrase(raw: str) -> str:
    phrase = re.sub(r"\s+", " ", raw).strip(" .,;:\"'()-")
    # Trim leading determiners for cleaner concept labels.
    phrase = re.sub(r"^(?:the|a|an|this|that|these|those|such)\s+", "", phrase, flags=re.IGNORECASE)
    return phrase.strip()


def analyze_document(text: str, max_concepts: int = 12) -> DocumentAnalysis:
    """Understand a source document: extract concepts, relations, and essential vs. supporting info."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Source document text must be a non-empty string.")

    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("Source document contains no parseable sentences.")

    all_tokens: List[str] = []
    sent_tokens_list: List[List[str]] = []
    for sent in sentences:
        toks = _content_tokens(sent)
        sent_tokens_list.append(toks)
        all_tokens.extend(toks)

    tf = Counter(all_tokens)
    # Extract recurring multi-word noun phrases / bigrams as bonus concept candidates.
    bigram_counts: Counter[str] = Counter()
    for toks in sent_tokens_list:
        for i in range(len(toks) - 1):
            bigram_counts[f"{toks[i]} {toks[i + 1]}"] += 1

    concept_scores: Dict[str, float] = {}
    concept_freq: Dict[str, int] = {}
    concept_sents: Dict[str, List[int]] = {}

    # Score single terms and frequent bigrams.
    candidates: List[Tuple[str, int]] = [(w, c) for w, c in tf.items()]
    for bg, count in bigram_counts.items():
        if count >= 2:
            candidates.append((bg, count))

    lead_subject_terms = set(sent_tokens_list[0][:3]) if sent_tokens_list else set()
    num_sents = len(sentences)
    for term, freq in candidates:
        matching_sents = [
            idx
            for idx, sent in enumerate(sentences)
            if re.search(r"\b" + re.escape(term) + r"\b", sent.lower())
        ]
        if not matching_sents:
            continue
        is_bigram = " " in term
        pos_bonus = 1.25 if 0 in matching_sents else 1.0
        lead_subj_bonus = 1.45 if term in lead_subject_terms else 1.0
        salience = (
            freq
            * (1.4 if is_bigram else 1.0)
            * pos_bonus
            * lead_subj_bonus
            * (1.0 + len(matching_sents) / float(num_sents))
        )
        concept_scores[term] = round(salience, 4)
        concept_freq[term] = freq
        concept_sents[term] = matching_sents

    ranked_terms = sorted(
        concept_scores.keys(),
        key=lambda t: (-concept_scores[t], -concept_freq[t], t),
    )[:max_concepts]

    concepts = [
        ConceptNode(
            term=t,
            frequency=concept_freq[t],
            salience=concept_scores[t],
            sentence_indices=concept_sents[t],
        )
        for t in ranked_terms
    ]
    top_term_set = set(ranked_terms[:8])

    # Extract explicit concept relations from each sentence.
    relations: List[ConceptRelation] = []
    seen_rel: Set[Tuple[str, str, str]] = set()
    for idx, sent in enumerate(sentences):
        for pattern, rel_label in _RELATION_PATTERNS:
            for match in pattern.finditer(sent):
                if rel_label == "transforms_into" and match.lastindex and match.lastindex >= 3:
                    subj = _clean_phrase(match.group(1))
                    obj = f"{_clean_phrase(match.group(2))} -> {_clean_phrase(match.group(3))}"
                else:
                    subj = _clean_phrase(match.group(1))
                    obj = _clean_phrase(match.group(2))
                if len(subj) < 3 or len(obj) < 3 or subj.lower() == obj.lower():
                    continue
                if len(subj.split()) > 7 or len(obj.split()) > 16:
                    continue
                key = (subj.lower(), rel_label, obj.lower())
                if key not in seen_rel:
                    seen_rel.add(key)
                    relations.append(
                        ConceptRelation(
                            subject=subj,
                            relation=rel_label,
                            object=obj,
                            evidence_sentence=sent,
                            sentence_index=idx,
                        )
                    )

    rel_sent_indices = {r.sentence_index for r in relations}

    # Classify sentences into essential vs supporting.
    sent_analyses: List[SentenceAnalysis] = []
    raw_scores: List[float] = []
    sent_matched_concepts: List[List[str]] = []

    for idx, (sent, toks) in enumerate(zip(sentences, sent_tokens_list)):
        lower_sent = f" {sent.lower()} "
        matched = [t for t in ranked_terms if re.search(r"\b" + re.escape(t) + r"\b", lower_sent)]
        sent_matched_concepts.append(matched)

        concept_density = sum(1.0 if t in top_term_set else 0.5 for t in matched)
        marker_boost = 1.2 if any(m in lower_sent for m in _ESSENTIAL_MARKERS) else 0.0
        relation_boost = 1.0 if idx in rel_sent_indices else 0.0
        support_penalty = -1.4 if any(m in lower_sent for m in _SUPPORTING_MARKERS) else 0.0
        lead_bonus = 0.9 if idx == 0 else (0.3 if idx == num_sents - 1 and num_sents > 2 else 0.0)
        length_factor = min(1.0, len(toks) / 6.0)

        score = (concept_density * 0.6 + marker_boost + relation_boost + lead_bonus + support_penalty) * length_factor
        raw_scores.append(round(score, 4))

    # Determine adaptive threshold ensuring at least one essential sentence and preserving
    # genuine essential-vs-supporting separation when there are multiple sentences.
    if num_sents == 1:
        roles = ["essential"]
    else:
        sorted_scores = sorted(raw_scores, reverse=True)
        cutoff_idx = max(0, min(num_sents - 1, math.ceil(num_sents * 0.5) - 1))
        threshold = sorted_scores[cutoff_idx]
        roles = []
        for idx, (sent, sc) in enumerate(zip(sentences, raw_scores)):
            lower_sent = sent.lower()
            explicit_support = any(m in lower_sent for m in _SUPPORTING_MARKERS) and idx != 0
            if explicit_support and sc < sorted_scores[0]:
                roles.append("supporting")
            elif sc >= threshold and sc > 0.0:
                roles.append("essential")
            elif idx == 0 and sc >= 0.0:
                roles.append("essential")
            else:
                roles.append("supporting")
        if "essential" not in roles:
            best_idx = max(range(num_sents), key=lambda i: raw_scores[i])
            roles[best_idx] = "essential"

    for idx, (sent, role, sc, matched) in enumerate(
        zip(sentences, roles, raw_scores, sent_matched_concepts)
    ):
        sent_analyses.append(
            SentenceAnalysis(
                index=idx,
                text=sent,
                role=role,
                importance_score=sc,
                concepts=matched[:6],
            )
        )

    essential = [s.text for s in sent_analyses if s.role == "essential"]
    supporting = [s.text for s in sent_analyses if s.role == "supporting"]

    return DocumentAnalysis(
        sentence_count=num_sents,
        word_count=len(_WORD_RE.findall(text)),
        concepts=concepts,
        relations=relations,
        sentences=sent_analyses,
        essential_sentences=essential,
        supporting_sentences=supporting,
        main_topics=ranked_terms[:5],
    )


def verify_claim_grounding(
    claim_text: str,
    source_sentences: Sequence[str],
    min_token_overlap: float = 0.55,
) -> Tuple[bool, float, Optional[str]]:
    """Verify whether a claim is grounded in at least one sentence of the source text."""
    claim_tokens = set(_content_tokens(claim_text))
    if not claim_tokens:
        return True, 1.0, source_sentences[0] if source_sentences else None

    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim_text))
    best_overlap = 0.0
    best_sentence: Optional[str] = None

    for sent in source_sentences:
        sent_tokens = set(_content_tokens(sent))
        if not sent_tokens:
            continue
        overlap = len(claim_tokens & sent_tokens) / float(len(claim_tokens))
        if claim_numbers:
            sent_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", sent))
            if not claim_numbers.issubset(sent_numbers):
                overlap *= 0.4
        if overlap > best_overlap:
            best_overlap = overlap
            best_sentence = sent

    return best_overlap >= min_token_overlap, round(best_overlap, 4), best_sentence


@dataclass
class SummaryQualityReport:
    """Quality and source-grounding metrics for a generated summary."""

    grounding_score: float
    concept_coverage: float
    essential_capture_rate: float
    compression_ratio: float
    redundancy_rate: float
    overall_score: float
    unsupported_claims: List[str]
    grounded_claims_count: int
    total_claims_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SummaryResult:
    """Grounded summary together with extracted structure and self-evaluation."""

    summary: str
    key_points: List[str]
    main_topics: List[str]
    quality: SummaryQualityReport

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "key_points": list(self.key_points),
            "main_topics": list(self.main_topics),
            "quality": self.quality.to_dict(),
        }


def evaluate_summary(
    source_text: str,
    summary_text: str,
    analysis: Optional[DocumentAnalysis] = None,
) -> SummaryQualityReport:
    """Evaluate a summary for factual grounding, concept coverage, and conciseness."""
    doc = analysis or analyze_document(source_text)
    source_sents = [s.text for s in doc.sentences]
    summary_sents = split_sentences(summary_text)

    if not summary_sents:
        return SummaryQualityReport(
            grounding_score=0.0,
            concept_coverage=0.0,
            essential_capture_rate=0.0,
            compression_ratio=0.0,
            redundancy_rate=0.0,
            overall_score=0.0,
            unsupported_claims=["Empty summary."],
            grounded_claims_count=0,
            total_claims_count=0,
        )

    unsupported: List[str] = []
    grounded_count = 0
    for s in summary_sents:
        # Strip structured prefix labels like "Key concept:" before verifying claim tokens.
        cleaned_claim = re.sub(r"^[A-Za-z\s]+:\s*", "", s)
        ok, _, _ = verify_claim_grounding(cleaned_claim, source_sents, min_token_overlap=0.5)
        if ok:
            grounded_count += 1
        else:
            unsupported.append(s)

    grounding_score = grounded_count / float(len(summary_sents))

    summary_lower = summary_text.lower()
    top_concepts = doc.main_topics or [c.term for c in doc.concepts[:5]]
    covered_concepts = sum(
        1 for term in top_concepts if re.search(r"\b" + re.escape(term) + r"\b", summary_lower)
    )
    concept_coverage = covered_concepts / float(len(top_concepts)) if top_concepts else 1.0

    # Check how many essential sentences have >= 40% lexical representation in the summary.
    ess_hits = 0
    sum_tokens = set(_content_tokens(summary_text))
    for ess in doc.essential_sentences:
        ess_toks = set(_content_tokens(ess))
        if ess_toks and (len(ess_toks & sum_tokens) / float(len(ess_toks))) >= 0.4:
            ess_hits += 1
    essential_capture = ess_hits / float(len(doc.essential_sentences)) if doc.essential_sentences else 1.0

    src_words = max(1, len(_WORD_RE.findall(source_text)))
    sum_words = len(_WORD_RE.findall(summary_text))
    compression_ratio = sum_words / float(src_words)
    conciseness_bonus = 1.0 if compression_ratio <= 0.85 else max(0.2, 1.0 - (compression_ratio - 0.85))

    # Measure repeated 3-grams in summary.
    s_words = [w.lower() for w in _WORD_RE.findall(summary_text)]
    if len(s_words) >= 3:
        trigrams = [tuple(s_words[i : i + 3]) for i in range(len(s_words) - 2)]
        redundancy = (len(trigrams) - len(set(trigrams))) / float(len(trigrams))
    else:
        redundancy = 0.0

    overall = (
        0.45 * grounding_score
        + 0.25 * concept_coverage
        + 0.20 * essential_capture
        + 0.10 * conciseness_bonus
    ) * (1.0 - 0.5 * redundancy)

    return SummaryQualityReport(
        grounding_score=round(grounding_score, 4),
        concept_coverage=round(concept_coverage, 4),
        essential_capture_rate=round(essential_capture, 4),
        compression_ratio=round(compression_ratio, 4),
        redundancy_rate=round(redundancy, 4),
        overall_score=round(max(0.0, min(1.0, overall)), 4),
        unsupported_claims=unsupported,
        grounded_claims_count=grounded_count,
        total_claims_count=len(summary_sents),
    )


def summarize_document(
    text: str,
    max_sentences: int = 3,
    audience: str = "general",
) -> SummaryResult:
    """Understand a document and synthesize a concise, source-grounded summary."""
    if max_sentences <= 0:
        raise ValueError(f"max_sentences must be positive, got {max_sentences}.")

    analysis = analyze_document(text)
    selected_analyses: List[SentenceAnalysis] = []

    essential_ranked = sorted(
        (s for s in analysis.sentences if s.role == "essential"),
        key=lambda s: (-s.importance_score, s.index),
    )
    supporting_ranked = sorted(
        (s for s in analysis.sentences if s.role == "supporting"),
        key=lambda s: (-s.importance_score, s.index),
    )

    covered_terms: Set[str] = set()
    for candidate in essential_ranked + supporting_ranked:
        if len(selected_analyses) >= max_sentences:
            break
        cand_toks = set(_content_tokens(candidate.text))
        # Avoid near-redundant additions.
        if selected_analyses:
            too_similar = any(
                (len(cand_toks & set(_content_tokens(prev.text))) / float(max(1, len(cand_toks)))) > 0.75
                for prev in selected_analyses
            )
            if too_similar:
                continue
        selected_analyses.append(candidate)
        covered_terms.update(candidate.concepts)

    if not selected_analyses:
        selected_analyses = analysis.sentences[:max_sentences]

    # Present in logical narrative order.
    selected_analyses.sort(key=lambda s: s.index)
    key_points = [s.text for s in selected_analyses]

    summary_text = " ".join(key_points)
    if audience == "student" and analysis.main_topics and len(key_points) > 1:
        summary_text = " ".join(key_points)

    quality = evaluate_summary(text, summary_text, analysis=analysis)
    return SummaryResult(
        summary=summary_text,
        key_points=key_points,
        main_topics=analysis.main_topics,
        quality=quality,
    )


@dataclass
class QuizQuestion:
    """Original comprehension/application question with plausible distractors & explanation."""

    question: str
    options: List[str]
    correct_index: int
    correct_answer: str
    explanation: str
    cognitive_level: str  # "understanding", "relationship", or "application"
    concept: str
    evidence_sentence: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QuizQualityReport:
    """Quality verification report for generated educational questions."""

    grounding_score: float
    originality_score: float
    distractor_plausibility_score: float
    cognitive_diversity_score: float
    overall_score: float
    question_count: int
    issues: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QuizResult:
    """Generated quiz items paired with source analysis and quality metrics."""

    questions: List[QuizQuestion]
    main_topics: List[str]
    quality: QuizQualityReport

    def to_dict(self) -> Dict[str, Any]:
        return {
            "main_topics": list(self.main_topics),
            "questions": [q.to_dict() for q in self.questions],
            "quality": self.quality.to_dict(),
        }


def _select_plausible_distractors(
    correct_answer: str,
    candidate_pool: Sequence[str],
    seed_offset: int,
    count: int = 3,
) -> List[str]:
    """Select domain-relevant, distinct distractors and guarantee no duplicates."""
    norm_correct = correct_answer.strip().lower()
    seen = {norm_correct}
    distractors: List[str] = []

    for item in candidate_pool:
        cand = item.strip()
        if not cand or len(cand) < 3:
            continue
        norm = cand.lower()
        if norm in seen or norm_correct in norm or norm in norm_correct:
            continue
        seen.add(norm)
        distractors.append(cand)
        if len(distractors) == count:
            return distractors

    # Domain-grounded structural fallbacks if document is very short.
    structural_fallbacks = [
        "Only minor supporting formatting details unrelated to the core mechanism",
        "An inverse process that reverses the direction stated in the passage",
        "A completely external assumption not established anywhere in the passage",
        "Only static storage without any interaction or state transition",
    ]
    for idx in range(len(structural_fallbacks)):
        cand = structural_fallbacks[(idx + seed_offset) % len(structural_fallbacks)]
        if cand.lower() not in seen:
            seen.add(cand.lower())
            distractors.append(cand)
            if len(distractors) == count:
                break
    return distractors


def evaluate_quiz(source_text: str, questions: Sequence[QuizQuestion]) -> QuizQualityReport:
    """Evaluate generated questions for grounding, originality, and distractor plausibility."""
    if not questions:
        return QuizQualityReport(
            grounding_score=0.0,
            originality_score=0.0,
            distractor_plausibility_score=0.0,
            cognitive_diversity_score=0.0,
            overall_score=0.0,
            question_count=0,
            issues=["No questions generated."],
        )

    doc = analyze_document(source_text)
    source_sents = [s.text for s in doc.sentences]
    normalized_sources = {" ".join(s.lower().split()) for s in source_sents}

    grounded_hits = 0
    original_hits = 0
    distractor_scores: List[float] = []
    levels_seen: Set[str] = set()
    issues: List[str] = []

    for idx, q in enumerate(questions):
        levels_seen.add(q.cognitive_level)
        # 1. Grounding check: evidence + correct answer + explanation supported by source.
        ev_ok, _, _ = verify_claim_grounding(q.evidence_sentence, source_sents, min_token_overlap=0.55)
        ans_ok, _, _ = verify_claim_grounding(q.correct_answer, source_sents, min_token_overlap=0.45)
        exp_ok, _, _ = verify_claim_grounding(q.explanation, source_sents, min_token_overlap=0.40)
        if ev_ok and (ans_ok or exp_ok):
            grounded_hits += 1
        else:
            issues.append(f"Question {idx + 1} lacks strong source grounding.")

        # 2. Originality check: question prompt is not merely a verbatim copy of a source sentence.
        norm_q = " ".join(q.question.lower().split())
        if norm_q not in normalized_sources and not any(norm_s in norm_q for norm_s in normalized_sources if len(norm_s) > 35):
            original_hits += 1
        else:
            issues.append(f"Question {idx + 1} copies source sentence too closely.")

        # 3. Distractor plausibility: unique options, valid correct_index, >= 3 distractors, no empty strings.
        valid_struct = (
            0 <= q.correct_index < len(q.options)
            and q.options[q.correct_index] == q.correct_answer
            and len(q.options) >= 3
            and len({opt.strip().lower() for opt in q.options}) == len(q.options)
        )
        if not valid_struct:
            distractor_scores.append(0.0)
            issues.append(f"Question {idx + 1} has duplicate or misaligned answer choices.")
        else:
            distractors = [opt for i, opt in enumerate(q.options) if i != q.correct_index]
            avg_len_ratio = sum(1.0 for d in distractors if len(d.strip()) >= 3) / float(len(distractors))
            distractor_scores.append(avg_len_ratio)

    grounding = grounded_hits / float(len(questions))
    originality = original_hits / float(len(questions))
    plausibility = sum(distractor_scores) / float(len(distractor_scores))
    diversity = min(1.0, len(levels_seen) / float(min(3, len(questions))))
    overall = 0.35 * grounding + 0.25 * originality + 0.25 * plausibility + 0.15 * diversity

    return QuizQualityReport(
        grounding_score=round(grounding, 4),
        originality_score=round(originality, 4),
        distractor_plausibility_score=round(plausibility, 4),
        cognitive_diversity_score=round(diversity, 4),
        overall_score=round(overall, 4),
        question_count=len(questions),
        issues=issues,
    )


def generate_quiz(
    text: str,
    num_questions: int = 3,
    num_choices: int = 4,
) -> QuizResult:
    """Generate original understanding, relationship, and application questions from a document."""
    if num_questions <= 0:
        raise ValueError(f"num_questions must be positive, got {num_questions}.")
    if num_choices < 2:
        raise ValueError(f"num_choices must be >= 2, got {num_choices}.")

    analysis = analyze_document(text)
    questions: List[QuizQuestion] = []
    used_prompts: Set[str] = set()

    concept_pool = [c.term for c in analysis.concepts]
    object_pool = [r.object for r in analysis.relations]

    # 1. Relationship / causal / definitional reasoning questions.
    for rel_idx, rel in enumerate(analysis.relations):
        if len(questions) >= num_questions:
            break
        if rel.relation == "causes_or_produces":
            prompt = f"According to the passage, what direct outcome or effect is driven by {rel.subject}?"
            level = "relationship"
        elif rel.relation == "requires":
            prompt = f"Which prerequisite or dependency does {rel.subject} require according to the passage?"
            level = "relationship"
        elif rel.relation == "transforms_into":
            prompt = f"During the process involving {rel.subject}, what transformation occurs?"
            level = "application"
        elif rel.relation == "enables_or_governs":
            prompt = f"What key role does {rel.subject} serve within the system described?"
            level = "application"
        elif rel.relation == "contains_or_comprises":
            prompt = f"Which components or elements are described as making up {rel.subject}?"
            level = "understanding"
        elif rel.relation == "measures_or_monitors":
            prompt = f"What quantity, trend, or condition does {rel.subject} measure or monitor?"
            level = "understanding"
        elif rel.relation == "acts_on":
            prompt = f"According to the passage, how does {rel.subject} directly interact with or affect the target system?"
            level = "relationship"
        else:
            prompt = f"How does the passage characterize {rel.subject}?"
            level = "understanding"

        if prompt in used_prompts:
            continue
        used_prompts.add(prompt)

        correct_ans = rel.object
        distractor_candidates = [o for o in object_pool if o.lower() != correct_ans.lower()] + [
            f"A process where {rel.object} prevents {rel.subject} from occurring"
            if len(rel.object.split()) <= 5
            else "A reversed relationship opposite to the stated mechanism",
        ] + [
            f"Properties unrelated to {c}" for c in concept_pool[:4] if c.lower() not in rel.subject.lower()
        ]
        distractors = _select_plausible_distractors(
            correct_ans, distractor_candidates, seed_offset=rel_idx, count=num_choices - 1
        )
        correct_pos = rel_idx % num_choices
        options = list(distractors)
        options.insert(correct_pos, correct_ans)
        explanation = (
            f"The passage establishes the relationship '{rel.relation}' from {rel.subject} "
            f"to {rel.object}. Supporting evidence: \"{rel.evidence_sentence}\""
        )
        questions.append(
            QuizQuestion(
                question=prompt,
                options=options,
                correct_index=correct_pos,
                correct_answer=correct_ans,
                explanation=explanation,
                cognitive_level=level,
                concept=rel.subject,
                evidence_sentence=rel.evidence_sentence,
            )
        )

    # 2. Concept understanding & application questions from essential sentences.
    for s_idx, sa in enumerate(analysis.sentences):
        if len(questions) >= num_questions:
            break
        if not sa.concepts:
            continue
        focus = sa.concepts[0]
        if sa.role == "essential":
            prompt = (
                f"If someone needs to apply the central idea regarding '{focus}' from this passage, "
                "which statement accurately reflects its core meaning?"
            )
            level = "application" if len(questions) % 2 == 1 else "understanding"
        else:
            prompt = f"Which supporting detail accurately illustrates '{focus}' as discussed in the passage?"
            level = "understanding"

        if prompt in used_prompts:
            continue
        used_prompts.add(prompt)

        correct_ans = sa.text
        other_sents = [other.text for other in analysis.sentences if other.index != sa.index]
        distractor_candidates = other_sents + [
            f"{focus.capitalize()} operates solely by random chance without any structured relationship.",
            f"The passage argues that {focus} contradicts every other concept introduced in the text.",
            f"{focus.capitalize()} is omitted from the discussion and has no stated role.",
        ]
        distractors = _select_plausible_distractors(
            correct_ans, distractor_candidates, seed_offset=s_idx + 1, count=num_choices - 1
        )
        correct_pos = (len(questions) + 1) % num_choices
        options = list(distractors)
        options.insert(correct_pos, correct_ans)
        explanation = (
            f"In the passage, '{focus}' is explained as: \"{sa.text}\" "
            f"(classified as {sa.role} information)."
        )
        questions.append(
            QuizQuestion(
                question=prompt,
                options=options,
                correct_index=correct_pos,
                correct_answer=correct_ans,
                explanation=explanation,
                cognitive_level=level,
                concept=focus,
                evidence_sentence=sa.text,
            )
        )

    quality = evaluate_quiz(text, questions)
    return QuizResult(
        questions=questions,
        main_topics=analysis.main_topics,
        quality=quality,
    )


@dataclass
class TutoringResponse:
    """Structured educational explanation grounded in provided context."""

    topic: str
    explanation: str
    key_concepts: List[str]
    relationships: List[str]
    practice_question: Optional[str]
    grounded_in_context: bool
    evidence_sentences: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def explain_concept(
    topic_or_question: str,
    context: Optional[str] = None,
    level: str = "intermediate",
) -> TutoringResponse:
    """Produce a structured, source-grounded educational explanation and self-check question."""
    query = topic_or_question.strip()
    if not query:
        raise ValueError("topic_or_question must be non-empty.")

    if not context or not context.strip():
        return TutoringResponse(
            topic=query,
            explanation=(
                f"To explain '{query}' reliably at the {level} level without inventing unverified facts, "
                "please provide a reference document or wait until Brainstine completes full corpus pretraining. "
                "Conceptual breakdown frame: (1) core definition, (2) underlying mechanism or relationship, "
                "(3) concrete example, and (4) common misconception check."
            ),
            key_concepts=_content_tokens(query)[:5],
            relationships=[],
            practice_question=f"What real-world example best illustrates {query} and why?",
            grounded_in_context=False,
            evidence_sentences=[],
        )

    analysis = analyze_document(context)
    query_toks = set(_content_tokens(query))

    scored_sents: List[Tuple[int, SentenceAnalysis]] = []
    for sa in analysis.sentences:
        overlap = len(query_toks & set(_content_tokens(sa.text)))
        scored_sents.append((overlap, sa))
    scored_sents.sort(key=lambda item: (-item[0], -item[1].importance_score, item[1].index))

    matched_sents = [sa for ov, sa in scored_sents if ov > 0]
    if not matched_sents:
        return TutoringResponse(
            topic=query,
            explanation=(
                f"The provided source document discusses {', '.join(analysis.main_topics) or 'different topics'}, "
                f"but does not contain grounded evidence answering '{query}'. "
                "Brainstine refuses to fabricate unsupported facts."
            ),
            key_concepts=analysis.main_topics,
            relationships=[],
            practice_question=None,
            grounded_in_context=False,
            evidence_sentences=[],
        )

    evidence = [sa.text for sa in matched_sents[:3]]
    relevant_rels = [
        f"{r.subject} [{r.relation}] -> {r.object}"
        for r in analysis.relations
        if (query_toks & set(_content_tokens(r.evidence_sentence)))
    ][:3]

    parts = [
        f"Concept focus ({level} level): {', '.join(analysis.main_topics[:4]) or query}.",
        "Core explanation from source: " + " ".join(evidence),
    ]
    if relevant_rels:
        parts.append("Key relationships: " + "; ".join(relevant_rels) + ".")

    quiz = generate_quiz(context, num_questions=1, num_choices=4)
    practice_q = quiz.questions[0].question if quiz.questions else None

    return TutoringResponse(
        topic=query,
        explanation=" ".join(parts),
        key_concepts=analysis.main_topics,
        relationships=relevant_rels,
        practice_question=practice_q,
        grounded_in_context=True,
        evidence_sentences=evidence,
    )


def create_structured_content(
    request: str,
    context: Optional[str] = None,
    content_format: str = "study_guide",
) -> Dict[str, Any]:
    """Generate structured educational/document content grounded in source analysis."""
    prompt = request.strip()
    if not prompt:
        raise ValueError("request must be non-empty.")

    if context and context.strip():
        analysis = analyze_document(context)
        summary = summarize_document(context, max_sentences=3)
        quiz = generate_quiz(context, num_questions=2, num_choices=4)

        lines = [
            f"# {content_format.replace('_', ' ').title()}: {', '.join(analysis.main_topics[:3]) or prompt}",
            "",
            "## Core Summary",
            summary.summary,
            "",
            "## Key Concepts",
            *[f"- {c.term} (mentions: {c.frequency})" for c in analysis.concepts[:5]],
        ]
        if analysis.relations:
            lines.extend([
                "",
                "## Conceptual Relationships",
                *[f"- {r.subject} -> {r.relation} -> {r.object}" for r in analysis.relations[:4]],
            ])
        if quiz.questions:
            lines.extend([
                "",
                "## Check for Understanding",
                *[f"{i + 1}. {q.question}" for i, q in enumerate(quiz.questions)],
            ])
        return {
            "format": content_format,
            "grounded_in_context": True,
            "content": "\n".join(lines),
            "main_topics": analysis.main_topics,
            "summary_quality": summary.quality.to_dict(),
        }

    topics = _content_tokens(prompt)[:5]
    outline = "\n".join([
        f"# Structured Outline: {prompt}",
        "",
        "Note: No source document was supplied; this is a conceptual structure without invented factual claims.",
        "- Core Thesis & Key Definitions",
        "- Cause-and-Effect Relationships",
        "- Concrete Applied Example",
        "- Review Questions",
    ])
    return {
        "format": content_format,
        "grounded_in_context": False,
        "content": outline,
        "main_topics": topics,
        "summary_quality": None,
    }
