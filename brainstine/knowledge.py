"""Brainstine Internal Knowledge Engine — Self-Contained Local SQLite + FTS5/BM25 + TF-IDF RAG.

Provides:
1. Persistent SQLite knowledge database (`KnowledgeDatabase`) with:
   - Document & chunk storage, metadata, source attribution, and strict licensing validation.
   - Subject/topic classification (explicit or lightweight keyword-based fallback).
   - Exact SHA-256 and MinHash/Jaccard near-duplicate detection.
   - Atomic updates, cascading deletes, WAL durability, integrity checks, and verified backup/restore.
2. Dual-stage local statistical retrieval (`KnowledgeRetriever`) with:
   - SQLite FTS5 full-text search with weighted BM25 ranking (`porter unicode61`).
   - Optional pure-Python TF-IDF cosine similarity reranking (zero external embedding models).
   - Safe query escaping, subject/source filtering, strict document-level isolation (`doc_ids`),
     near-duplicate result filtering, and neighbor context expansion.
3. Multi-format document ingestion (`ingest_file`, `ingest_directory`):
   - Supports TXT, Markdown, JSON, JSONL/NDJSON, CSV, and supported PDF documents.
   - Enforces licensing allowlist and preserves provenance metadata.
4. Evidence-based answer construction (`KnowledgeEngine`):
   - Identifies key concepts without auto-summarizing ordinary questions.
   - Assesses evidence sufficiency and detects potential conflicts across retrieved passages.
   - Integrates optionally with Brainstine's local Transformer (`BrainstineLM` / inference callable).
   - Evaluates generated output for emptiness, repetition, corruption, special-token leaks, and grounding.
   - Falls back honestly to a clearly labeled extractive evidence answer when the language model
     is unavailable or cannot generate a coherent, grounded explanation.
5. Retrieval evaluation (`evaluate_retrieval`):
   - Measures Precision@K, Recall@K, Hit@K, and Mean Reciprocal Rank (MRR) on labelled test sets.

100% pure Python standard library at runtime (optional `pypdf`/`PyPDF2`/`fitz` for richer PDFs,
optional `torch` only when attaching a local `BrainstineLM`).
Zero paid APIs, zero external LLMs, zero external embedding services, zero fabricated facts.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
import zlib

from .intelligence import (
    _STOPWORDS,
    _content_tokens,
    analyze_document,
    split_sentences,
    verify_claim_grounding,
)

# Attempt to reuse Phase 3 data_pipeline primitives directly; fall back identically when torch is absent.
try:  # pragma: no cover - exercised when torch is installed
    from .data_pipeline import (
        ALLOWED_LICENSES as _P3_ALLOWED_LICENSES,
        ALLOWED_SOURCE_TYPES as _P3_ALLOWED_SOURCE_TYPES,
        CleaningConfig as _P3CleaningConfig,
        DataImportError as _P3DataImportError,
        LicensingError as _P3LicensingError,
        clean_text as _p3_clean_text,
        validate_license as _p3_validate_license,
    )

    ALLOWED_LICENSES: Tuple[str, ...] = _P3_ALLOWED_LICENSES
    ALLOWED_SOURCE_TYPES: Tuple[str, ...] = _P3_ALLOWED_SOURCE_TYPES
    _HAS_DATA_PIPELINE = True
except ModuleNotFoundError as _exc:
    if _exc.name != "torch":
        raise
    _HAS_DATA_PIPELINE = False
    ALLOWED_LICENSES = (
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-3.0",
        "CC-BY-SA-3.0",
        "ODC-By-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "Public-Domain",
        "User-Provided-Permitted",
    )
    ALLOWED_SOURCE_TYPES = (
        "public_domain",
        "permissive_educational",
        "open_scientific",
        "licensed_reference",
        "user_provided",
    )


SCHEMA_VERSION = "2.0"
DEFAULT_DB_ENV_VAR = "BRAINSTINE_KNOWLEDGE_DB"
DEFAULT_DB_PATH = Path("data/brainstine_knowledge.db")

_DISALLOWED_LICENSE_KEYWORDS = (
    "unknown",
    "unclear",
    "proprietary",
    "copyright",
    "all rights reserved",
    "all-rights-reserved",
    "restricted",
    "non-commercial-only",
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_NUMBER_UNIT_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent|degrees?|°c|°f|kelvin|k|m/s|km/h|km|meters?|m|"
    r"cm|mm|kg|grams?|g|liters?|l|years?|days?|hours?|minutes?|seconds?|s|volts?|v|watts?|w|"
    r"hz|dollars?|usd|billion|million|thousand)?\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|neither|nor|cannot|can't|doesn't|don't|didn't|isn't|aren't|"
    r"wasn't|weren't|won't|wouldn't|impossible|false|incorrect|absence|lack|without|unlike)\b",
    re.IGNORECASE,
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# 18 extensible core knowledge categories seeded into the `knowledge_categories` table.
# New categories can be registered dynamically at runtime via `KnowledgeDatabase.register_category()`.
DEFAULT_KNOWLEDGE_CATEGORIES: Tuple[Dict[str, Any], ...] = (
    {
        "category_id": "general_knowledge",
        "display_name": "General Knowledge",
        "parent_category": None,
        "description": "Cross-domain reference facts, encyclopedic summaries, and foundational concepts.",
        "keywords": ("encyclopedia", "overview", "general", "fact", "reference", "definition", "world", "concept"),
    },
    {
        "category_id": "science_discoveries",
        "display_name": "Science & Scientific Discoveries",
        "parent_category": None,
        "description": "Scientific method, major discoveries, astronomy, earth science, and interdisciplinary research.",
        "keywords": ("science", "scientific", "discovery", "experiment", "hypothesis", "theory", "research", "astronomy", "planet", "galaxy", "telescope", "climate", "tectonic", "geology", "weather", "atmosphere", "fossil", "ocean", "glacier", "carbon cycle", "water cycle"),
    },
    {
        "category_id": "mathematics",
        "display_name": "Mathematics",
        "parent_category": "science_discoveries",
        "description": "Arithmetic, algebra, geometry, calculus, probability, statistics, linear algebra, and discrete math.",
        "keywords": ("equation", "algebra", "fraction", "geometry", "triangle", "calculus", "derivative", "integral", "matrix", "polynomial", "theorem", "arithmetic", "probability", "statistics", "logarithm", "prime", "slope", "vector", "ratio", "percentage", "mathematics", "math"),
    },
    {
        "category_id": "biology_medicine",
        "display_name": "Biology & Medical Education",
        "parent_category": "science_discoveries",
        "description": "Cell biology, genetics, ecology, human anatomy, physiology, and educational health concepts.",
        "keywords": ("cell", "photosynthesis", "chloroplast", "chlorophyll", "dna", "rna", "protein", "enzyme", "fertilization", "gamete", "zygote", "mitosis", "meiosis", "ecosystem", "evolution", "bacteria", "virus", "membrane", "nucleus", "atp", "organism", "plant", "respiration", "anatomy", "immune", "vaccine", "medicine", "symptom", "disease", "neuron", "blood", "organ", "biology"),
    },
    {
        "category_id": "physics_chemistry",
        "display_name": "Physics & Chemistry",
        "parent_category": "science_discoveries",
        "description": "Classical mechanics, electromagnetism, thermodynamics, quantum physics, atoms, bonding, and reactions.",
        "keywords": ("newton", "force", "velocity", "acceleration", "momentum", "inertia", "gravity", "energy", "kinetic", "potential", "wave", "frequency", "wavelength", "doppler", "thermodynamics", "entropy", "electric", "magnetic", "voltage", "current", "quantum", "friction", "mass", "atom", "molecule", "element", "proton", "neutron", "electron", "bond", "covalent", "ionic", "reaction", "acid", "base", "ph", "oxidation", "reduction", "compound", "periodic", "catalyst", "solvent", "molar", "isotope", "physics", "chemistry"),
    },
    {
        "category_id": "history_geography",
        "display_name": "History & Geography",
        "parent_category": None,
        "description": "World history, civilizations, timelines, historical treaties, countries, capitals, maps, and regions.",
        "keywords": ("century", "empire", "revolution", "dynasty", "treaty", "war", "ancient", "medieval", "colonial", "republic", "industrial", "civilization", "kingdom", "renaissance", "chronology", "history", "continent", "capital", "country", "river", "mountain", "latitude", "longitude", "border", "geography", "desert", "peninsula", "population"),
    },
    {
        "category_id": "languages_linguistics",
        "display_name": "Languages & Linguistics",
        "parent_category": None,
        "description": "Grammar, syntax, phonology, semantics, etymology, translation, and writing mechanics.",
        "keywords": ("noun", "verb", "adjective", "adverb", "pronoun", "grammar", "syntax", "clause", "sentence", "subject", "predicate", "punctuation", "metaphor", "essay", "paragraph", "vocabulary", "conjugation", "tense", "syllable", "linguistics", "phoneme", "dialect", "etymology", "language", "alphabet"),
    },
    {
        "category_id": "literature_philosophy",
        "display_name": "Literature & Philosophy",
        "parent_category": None,
        "description": "Literary analysis, genres, rhetoric, ethics, logic, epistemology, and philosophical traditions.",
        "keywords": ("philosophy", "ethics", "logic", "epistemology", "metaphysics", "moral", "argument", "premise", "fallacy", "aristotle", "plato", "kant", "poetry", "narrative", "theme", "allegory", "protagonist", "tragedy", "rhetoric", "existentialism", "stoicism", "justice", "law", "statute", "constitution", "court", "contract", "tort", "jurisdiction", "precedent", "legislation", "legal"),
    },
    {
        "category_id": "technology_cs",
        "display_name": "Technology & Computer Science",
        "parent_category": None,
        "description": "Computing architecture, algorithms, networking, cybersecurity, databases, AI, and distributed systems.",
        "keywords": ("computer", "algorithm", "hardware", "cpu", "gpu", "memory", "database", "sql", "network", "protocol", "http", "compiler", "binary", "encryption", "hash", "operating system", "server", "cloud", "linux", "tcp", "udp", "transformer", "neural network", "machine learning", "technology", "internet", "browser"),
    },
    {
        "category_id": "programming_engineering",
        "display_name": "Programming & Software Engineering",
        "parent_category": "technology_cs",
        "description": "Programming languages, data structures, debugging, testing, APIs, architecture, and DevOps.",
        "keywords": ("python", "javascript", "typescript", "rust", "java", "c++", "golang", "programming", "software", "function", "variable", "array", "recursion", "class", "object", "api", "rest", "git", "unit test", "refactor", "debugging", "async", "exception", "pointer", "hashmap", "sorting", "software engineering", "schema", "sqlite"),
    },
    {
        "category_id": "business_economics",
        "display_name": "Business & Economics",
        "parent_category": None,
        "description": "Microeconomics, macroeconomics, finance, markets, accounting, management, and entrepreneurship.",
        "keywords": ("market", "supply", "demand", "inflation", "gdp", "fiscal", "monetary", "interest rate", "currency", "trade", "tariff", "budget", "tax", "capital", "equilibrium", "price", "economy", "economics", "recession", "bank", "utility", "business", "revenue", "profit", "equity", "liability", "investment", "startup", "strategy"),
    },
    {
        "category_id": "entertainment_pop_culture",
        "display_name": "Entertainment & Popular Culture",
        "parent_category": None,
        "description": "Games, sports, streaming culture, awards, media franchises, comics, and pop-culture history.",
        "keywords": ("entertainment", "celebrity", "franchise", "award", "oscar", "emmy", "grammy", "comic", "anime", "manga", "video game", "console", "podcast", "pop culture", "fan", "premiere", "box office", "sports", "championship", "festival"),
    },
    {
        "category_id": "films_television",
        "display_name": "Films & Television Series",
        "parent_category": "entertainment_pop_culture",
        "description": "Movies, TV series, seasons, episodes, directors, screenplays, casts, and production history.",
        "keywords": ("film", "movie", "cinema", "director", "screenplay", "television", "tv series", "series", "season", "episode", "showrunner", "cast", "actor", "actress", "soundtrack", "cinematography", "pilot episode", "finale", "documentary", "animation", "streaming", "sitcom", "drama series"),
    },
    {
        "category_id": "books_literature",
        "display_name": "Books & Literature",
        "parent_category": "literature_philosophy",
        "description": "Novels, non-fiction books, authors, publication histories, series bibliographies, and literary works.",
        "keywords": ("book", "novel", "author", "chapter", "publisher", "edition", "isbn", "bibliography", "memoir", "biography", "fiction", "non-fiction", "bestseller", "anthology", "short story", "novella", "literary", "manuscript"),
    },
    {
        "category_id": "art_music_culture",
        "display_name": "Art, Music & Culture",
        "parent_category": None,
        "description": "Visual arts, painting, sculpture, architecture, music theory, genres, instruments, and cultural heritage.",
        "keywords": ("art", "painting", "sculpture", "architecture", "museum", "artist", "impressionism", "baroque", "music", "melody", "harmony", "chord", "rhythm", "tempo", "symphony", "jazz", "orchestra", "composer", "guitar", "piano", "culture", "tradition", "folklore", "cuisine"),
    },
    {
        "category_id": "everyday_practical",
        "display_name": "Everyday Practical Knowledge",
        "parent_category": None,
        "description": "How-to guides, cooking, budgeting, home maintenance, time management, travel, and safety fundamentals.",
        "keywords": ("recipe", "cooking", "baking", "nutrition", "exercise", "sleep", "first aid", "budgeting", "maintenance", "repair", "cleaning", "safety", "checklist", "productivity", "time management", "travel", "passport", "etiquette", "gardening", "laundry", "practical"),
    },
    {
        "category_id": "visual_image_knowledge",
        "display_name": "Visual & Image-Related Knowledge",
        "parent_category": None,
        "description": "Image composition, photography, lighting, color theory, resolution, aspect ratios, diffusion, and prompt design.",
        "keywords": ("image", "photography", "camera", "aperture", "shutter", "iso", "lighting", "composition", "color theory", "contrast", "saturation", "aspect ratio", "pixel", "resolution", "vector graphics", "raster", "illustration", "rendering", "png", "jpeg", "diffusion", "visual"),
    },
    {
        "category_id": "video_motion_knowledge",
        "display_name": "Video & Motion-Related Knowledge",
        "parent_category": None,
        "description": "Cinematography, frame rates, motion graphics, editing, codecs, storyboarding, and video synthesis concepts.",
        "keywords": ("video", "motion", "frame rate", "fps", "codec", "ffmpeg", "storyboard", "editing", "timeline", "keyframe", "camera movement", "pan", "tilt", "dolly", "tracking shot", "transition", "montage", "aspect", "animation", "temporal consistency"),
    },
)

# Backward-compatible aliases mapping legacy/short subject labels to canonical category IDs.
_SUBJECT_TO_CATEGORY_ALIAS: Dict[str, str] = {
    "general": "general_knowledge",
    "science": "science_discoveries",
    "earth_science": "science_discoveries",
    "astronomy": "science_discoveries",
    "math": "mathematics",
    "biology": "biology_medicine",
    "medicine": "biology_medicine",
    "health": "biology_medicine",
    "physics": "physics_chemistry",
    "chemistry": "physics_chemistry",
    "history": "history_geography",
    "geography": "history_geography",
    "language": "languages_linguistics",
    "linguistics": "languages_linguistics",
    "literature": "books_literature",
    "books": "books_literature",
    "philosophy": "literature_philosophy",
    "law": "literature_philosophy",
    "computer_science": "technology_cs",
    "technology": "technology_cs",
    "programming": "programming_engineering",
    "software": "programming_engineering",
    "economics": "business_economics",
    "business": "business_economics",
    "finance": "business_economics",
    "entertainment": "entertainment_pop_culture",
    "pop_culture": "entertainment_pop_culture",
    "film": "films_television",
    "films": "films_television",
    "movie": "films_television",
    "movies": "films_television",
    "television": "films_television",
    "tv": "films_television",
    "art": "art_music_culture",
    "music": "art_music_culture",
    "culture": "art_music_culture",
    "practical": "everyday_practical",
    "everyday": "everyday_practical",
    "visual": "visual_image_knowledge",
    "image": "visual_image_knowledge",
    "video": "video_motion_knowledge",
    "motion": "video_motion_knowledge",
    # Mappings for real repo corpus domain labels
    "language_writing": "languages_linguistics",
    "logic_reasoning": "literature_philosophy",
    "philosophy_ethics": "literature_philosophy",
    "civics_law": "literature_philosophy",
    "literature_rhetoric": "books_literature",
    "history_civics": "history_geography",
    "computing_concepts": "technology_cs",
    "study_skills": "everyday_practical",
    "everyday_reasoning": "everyday_practical",
    "everyday_communication": "everyday_practical",
    "nutrition_health": "biology_medicine",
    "medicine_history": "biology_medicine",
    "agriculture_ecology": "biology_medicine",
    "psychology_learning": "biology_medicine",
    "architecture_engineering": "technology_cs",
    "music_acoustics": "art_music_culture",
    "art_design": "art_music_culture",
    "climatology": "science_discoveries",
    "statistics_probability": "mathematics",
    "law_civics": "literature_philosophy",
    "tv_seasons_episodes": "films_television",
    "tv_episodes": "films_television",
    "media": "films_television",
    "botany": "botany",
    "zoology": "zoology",
    "agriculture": "agriculture",
    "environmental_science": "environmental_science",
    "flora": "botany",
    "fauna": "zoology",
}

# Lightweight keyword lexicons used when a document has no explicit subject metadata.
# Preserves legacy short labels (`biology`, `physics`, `computer_science`, `law`, etc.)
# while expanding coverage to all 18 domains.
_SUBJECT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "mathematics": (
        "equation", "algebra", "fraction", "geometry", "triangle", "calculus", "derivative",
        "integral", "matrix", "polynomial", "theorem", "arithmetic", "probability", "statistics",
        "logarithm", "prime", "slope", "vector", "ratio", "percentage",
    ),
    "biology": (
        "cell", "photosynthesis", "chloroplast", "chlorophyll", "dna", "rna", "protein", "enzyme",
        "fertilization", "gamete", "zygote", "mitosis", "meiosis", "ecosystem", "evolution",
        "bacteria", "virus", "membrane", "nucleus", "atp", "organism", "plant", "respiration",
        "anatomy", "immune", "vaccine", "medicine", "neuron", "physiology",
    ),
    "physics": (
        "newton", "force", "velocity", "acceleration", "momentum", "inertia", "gravity", "energy",
        "kinetic", "potential", "wave", "frequency", "wavelength", "doppler", "thermodynamics",
        "entropy", "electric", "magnetic", "voltage", "current", "quantum", "friction", "mass",
    ),
    "chemistry": (
        "atom", "molecule", "element", "proton", "neutron", "electron", "bond", "covalent",
        "ionic", "reaction", "acid", "base", "ph", "oxidation", "reduction", "compound",
        "periodic", "catalyst", "solvent", "molar", "isotope",
    ),
    "computer_science": (
        "computer", "algorithm", "software", "hardware", "cpu", "memory", "database", "sql",
        "network", "protocol", "http", "compiler", "binary", "encryption", "hash", "operating system",
        "server", "transformer", "neural network", "machine learning",
    ),
    "programming": (
        "python", "javascript", "typescript", "rust", "java", "programming", "function",
        "variable", "array", "recursion", "unit test", "refactor", "debugging", "async",
        "exception", "hashmap", "sorting", "api", "git", "sqlite",
    ),
    "law": (
        "law", "statute", "constitution", "court", "judge", "contract", "tort", "criminal",
        "civil", "rights", "jurisdiction", "precedent", "legislation", "liability", "legal",
        "evidence", "plaintiff", "defendant", "regulation", "treaty",
    ),
    "philosophy": (
        "philosophy", "ethics", "epistemology", "metaphysics", "stoicism", "aristotle",
        "plato", "kant", "fallacy", "premise", "argument", "logic", "moral",
    ),
    "economics": (
        "market", "supply", "demand", "inflation", "gdp", "fiscal", "monetary", "interest rate",
        "currency", "trade", "tariff", "budget", "tax", "capital", "equilibrium", "price",
        "economy", "recession", "bank", "utility", "revenue", "profit", "investment",
    ),
    "history": (
        "century", "empire", "revolution", "dynasty", "treaty", "war", "ancient", "medieval",
        "colonial", "republic", "industrial", "civilization", "kingdom", "renaissance", "chronology",
    ),
    "geography": (
        "continent", "capital", "country", "river", "mountain", "latitude", "longitude",
        "border", "geography", "desert", "peninsula", "hemisphere", "archipelago",
    ),
    "language": (
        "noun", "verb", "adjective", "adverb", "pronoun", "grammar", "syntax", "clause",
        "sentence", "subject", "predicate", "punctuation", "metaphor", "essay", "paragraph",
        "vocabulary", "conjugation", "tense", "syllable", "linguistics", "phoneme", "etymology",
    ),
    "books": (
        "novel", "book", "author", "chapter", "publisher", "edition", "isbn", "bibliography",
        "memoir", "biography", "novella", "anthology", "protagonist", "allegory",
    ),
    "films_television": (
        "film", "movie", "cinema", "director", "screenplay", "television", "tv series", "season",
        "episode", "showrunner", "cast", "actor", "actress", "soundtrack", "pilot episode",
        "finale", "sitcom", "drama series",
    ),
    "entertainment": (
        "entertainment", "franchise", "oscar", "emmy", "grammy", "comic", "anime", "manga",
        "video game", "console", "podcast", "pop culture", "box office", "championship", "festival",
    ),
    "art_music_culture": (
        "painting", "sculpture", "architecture", "museum", "artist", "impressionism", "baroque",
        "music", "melody", "harmony", "chord", "rhythm", "tempo", "symphony", "jazz", "orchestra",
        "composer", "guitar", "piano", "folklore", "cuisine",
    ),
    "everyday_practical": (
        "recipe", "cooking", "baking", "nutrition", "exercise", "first aid", "budgeting",
        "maintenance", "repair", "cleaning", "safety", "checklist", "productivity", "gardening",
    ),
    "visual_image_knowledge": (
        "photography", "aperture", "shutter", "lighting", "composition", "color theory",
        "aspect ratio", "pixel", "resolution", "raster", "vector graphics", "illustration", "diffusion",
    ),
    "video_motion_knowledge": (
        "video", "frame rate", "fps", "codec", "ffmpeg", "storyboard", "keyframe",
        "camera movement", "tracking shot", "montage", "temporal consistency", "dolly",
    ),
    "earth_science": (
        "climate", "weather", "atmosphere", "tectonic", "earthquake", "volcano", "erosion",
        "sediment", "fossil", "ocean", "glacier", "soil", "mineral", "water cycle", "evaporation",
        "condensation", "precipitation", "carbon cycle", "geology", "astronomy", "galaxy", "planet",
    ),
}


def resolve_category_id(subject_or_category: Optional[str]) -> str:
    """Map any subject/alias string to one of the canonical extensible category IDs."""
    if not subject_or_category or not subject_or_category.strip():
        return "general_knowledge"
    raw = re.sub(r"[^a-z0-9_]+", "_", subject_or_category.strip().lower()).strip("_")
    known_ids = {c["category_id"] for c in DEFAULT_KNOWLEDGE_CATEGORIES}
    if raw in known_ids:
        return raw
    if raw in _SUBJECT_TO_CATEGORY_ALIAS:
        return _SUBJECT_TO_CATEGORY_ALIAS[raw]
    # Substring fallback across default category IDs
    for cid in known_ids:
        if raw in cid or cid in raw:
            return cid
    return raw or "general_knowledge"


_SUMMARY_INTENT_RE = re.compile(
    r"\b(?:summarize|summary|tl;?dr|condense|brief overview|key points|give me an overview)\b",
    re.IGNORECASE,
)


class KnowledgeError(Exception):
    """Base error for Brainstine Internal Knowledge Engine."""


class KnowledgeLicenseError(KnowledgeError, ValueError):
    """Raised when a document lacks permitted licensing or provenance."""


class KnowledgeIngestionError(KnowledgeError, ValueError):
    """Raised when a document file cannot be parsed or is unsupported."""


class DuplicateDocumentError(KnowledgeError, ValueError):
    """Raised when adding an exact or near-duplicate document with strict deduplication."""


def resolve_knowledge_db_path(db_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the persistent SQLite knowledge database path from arg, env var, or default."""
    if db_path is not None and str(db_path).strip():
        return Path(db_path)
    env_val = os.environ.get(DEFAULT_DB_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val)
    return DEFAULT_DB_PATH


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_license_strict(license_id: str, source_name: str = "") -> str:
    """Validate license against the Phase 3 allowlist (or exact equivalent fallback)."""
    if _HAS_DATA_PIPELINE:
        try:
            return _p3_validate_license(license_id, source_name=source_name)
        except _P3LicensingError as exc:
            raise KnowledgeLicenseError(str(exc)) from exc

    label = f" for source {source_name!r}" if source_name else ""
    if not isinstance(license_id, str) or not license_id.strip():
        raise KnowledgeLicenseError(f"Missing license{label}; unclear licensing is rejected.")
    cleaned = license_id.strip()
    lower = cleaned.lower()
    for bad in _DISALLOWED_LICENSE_KEYWORDS:
        if bad in lower:
            raise KnowledgeLicenseError(
                f"Rejected license {cleaned!r}{label}: restricted or unclear licensing."
            )
    if cleaned not in ALLOWED_LICENSES:
        raise KnowledgeLicenseError(
            f"License {cleaned!r}{label} is not in ALLOWED_LICENSES {ALLOWED_LICENSES}."
        )
    return cleaned


def _clean_knowledge_text(text: str, min_chars: int = 10) -> Optional[str]:
    """Normalize text while preserving math/code notation, reusing Phase 3 cleaning when available."""
    if _HAS_DATA_PIPELINE:
        cfg = _P3CleaningConfig(min_chars=min_chars, preserve_indentation=True, dedup_paragraphs=True)
        return _p3_clean_text(text, config=cfg)

    if not isinstance(text, str) or not text:
        return None
    if len(text) > 0 and (text.count("\ufffd") / float(len(text))) > 0.05:
        return None
    cleaned = text.replace("\ufffd", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    if "&" in cleaned:
        cleaned = html.unescape(cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    lines: List[str] = []
    for line in cleaned.split("\n"):
        stripped_leading = line.lstrip(" \t")
        indent = line[: len(line) - len(stripped_leading)]
        body = _MULTI_SPACE_RE.sub(" ", stripped_leading).rstrip(" \t")
        lines.append((indent + body) if body else "")
    cleaned = _EXCESS_BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()
    if not cleaned or len(cleaned) < min_chars:
        return None
    if "\n\n" in cleaned:
        seen: Set[bytes] = set()
        kept: List[str] = []
        for para in cleaned.split("\n\n"):
            norm = para.strip()
            if not norm:
                continue
            dig = hashlib.sha256(norm.encode("utf-8")).digest()
            if dig not in seen:
                seen.add(dig)
                kept.append(para)
        cleaned = "\n\n".join(kept).strip()
    return cleaned if len(cleaned) >= min_chars else None


def normalize_content_hash(text: str) -> str:
    """Compute canonical normalized SHA-256 hex digest for exact duplicate detection."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _extract_shingles(text: str, shingle_size: int = 5) -> Set[str]:
    tokens = [w.lower() for w in _WORD_RE.findall(text)]
    if len(tokens) < shingle_size:
        return set()
    return {
        hashlib.blake2b(" ".join(tokens[i : i + shingle_size]).encode("utf-8"), digest_size=8).hexdigest()
        for i in range(len(tokens) - shingle_size + 1)
    }


def _jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / float(union) if union else 0.0


def _compute_minhash_sig(shingles: Set[str], num_perm: int = 32) -> List[int]:
    if not shingles:
        return []
    sig: List[int] = []
    for perm_idx in range(num_perm):
        salt = struct.pack("<I", perm_idx)
        min_val: Optional[int] = None
        for sh in shingles:
            val = struct.unpack("<Q", hashlib.blake2b(sh.encode("ascii"), digest_size=8, person=salt).digest())[0]
            if min_val is None or val < min_val:
                min_val = val
        sig.append(0 if min_val is None else min_val)
    return sig


def _minhash_similarity(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return matches / float(len(sig_a))


def classify_subject(text: str, title: str = "", default: str = "general") -> str:
    """Lightweight deterministic keyword classifier used when subject is omitted."""
    combined = f"{title} {text}".lower()
    words = set(_WORD_RE.findall(combined))
    best_subject = default
    best_score = 0
    for subject, keywords in _SUBJECT_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if " " in kw:
                if kw in combined:
                    score += 2
            elif kw in words:
                score += 1
        if score > best_score:
            best_score = score
            best_subject = subject
    return best_subject if best_score >= 2 else default


def infer_topic(text: str, title: str = "") -> str:
    """Infer a concise topic label from the document title or salient concepts."""
    if title.strip():
        clean_title = re.sub(r"\s+", " ", title.strip())
        return clean_title[:80]
    try:
        analysis = analyze_document(text, max_concepts=3)
        if analysis.main_topics:
            return ", ".join(analysis.main_topics[:3])
    except Exception:
        pass
    toks = _content_tokens(text)
    if toks:
        common = [term for term, _ in Counter(toks).most_common(3)]
        return ", ".join(common)
    return "general"


# ---------------------------------------------------------------------------
# Local entity extraction, concept relations, and metadata quality helpers
# ---------------------------------------------------------------------------

_EPISODE_REF_RE = re.compile(
    r"\b(?:S\d{1,2}E\d{1,2}|Season\s+\d{1,2}\s*,?\s*Episode\s+\d{1,3})\b",
    re.IGNORECASE,
)
_QUOTED_TITLE_RE = re.compile(r'["“]([A-Z][^"”\n]{2,60})["”]')
_LAW_THEOREM_RE = re.compile(
    r"\b([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){0,3}\s+(?:Law|Theorem|Principle|Equation|Effect|Cycle|Rule|Constant))\b"
)
_PROPER_NOUN_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:of|the|and|in|de|von|van)?\s*[A-Z][a-z]+){1,3})\b")
_YEAR_DATE_RE = re.compile(r"\b((?:1[0-9]|20)\d{2}(?:-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))?)\b")
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,6})\b")
_CODE_ID_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+|[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*)\b")
_ACRONYM_NOISE = frozenset({
    "THE", "AND", "FOR", "ARE", "BUT", "NOT", "YOU", "ALL", "CAN", "HER", "WAS", "ONE",
    "OUR", "OUT", "DAY", "GET", "HAS", "HIM", "HIS", "HOW", "MAN", "NEW", "NOW", "OLD",
    "SEE", "TWO", "WAY", "WHO", "BOY", "DID", "ITS", "LET", "PUT", "SAY", "SHE", "TOO",
    "USE", "THIS", "THAT", "WITH", "FROM", "HAVE", "BEEN", "MORE", "WHEN", "WHAT", "WHERE",
    "WHICH", "WILL", "INTO", "SOME", "THAN", "THEM", "THEN", "THEY", "VERY", "ALSO", "ONLY",
    "NOTE", "TRUE", "FALSE", "NONE", "NULL", "PART", "STEP", "SOURCE", "LICENSE",
})
_REL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("is_a", re.compile(r"\b([A-Za-z][A-Za-z0-9 -]{2,35}?)\s+(?:is|are)\s+(?:a|an|the)\s+([A-Za-z][A-Za-z0-9 -]{2,35})\b", re.IGNORECASE)),
    ("causes", re.compile(r"\b([A-Za-z][A-Za-z0-9 -]{2,35}?)\s+(?:causes?|produces?|creates?|leads? to|drives?)\s+([A-Za-z][A-Za-z0-9 -]{2,35})\b", re.IGNORECASE)),
    ("part_of", re.compile(r"\b([A-Za-z][A-Za-z0-9 -]{2,35}?)\s+(?:is part of|belongs to|occurs in|takes place in)\s+([A-Za-z][A-Za-z0-9 -]{2,35})\b", re.IGNORECASE)),
    ("used_for", re.compile(r"\b([A-Za-z][A-Za-z0-9 -]{2,35}?)\s+(?:is used for|used to|enables?|helps?)\s+([A-Za-z][A-Za-z0-9 -]{2,35})\b", re.IGNORECASE)),
    ("written_by", re.compile(r"\b([A-Za-z][A-Za-z0-9 -]{2,40}?)\s+(?:written|directed|created|composed|discovered|invented)\s+by\s+([A-Z][A-Za-z'’.-]+(?:\s+[A-Z][A-Za-z'’.-]+){0,2})\b")),
)


def extract_entities(text: str, title: str = "", max_entities: int = 30) -> List[Dict[str, Any]]:
    """Lightweight pure-Python local entity extractor (no external NER models)."""
    combined = f"{title}\n{text}" if title else text
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _record(name: str, entity_type: str) -> None:
        cleaned = re.sub(r"\s+", " ", name.strip(" .,;:!?()[]{}\"'"))
        if len(cleaned) < 2 or len(cleaned) > 64:
            return
        norm = cleaned.lower()
        if entity_type == "acronym" and (cleaned in _ACRONYM_NOISE or norm in _STOPWORDS):
            return
        if entity_type == "proper_noun" and norm.split()[0] in {"the", "this", "that", "in", "on", "at", "when", "what", "how", "why", "and", "or", "for", "with"}:
            parts = cleaned.split()
            cleaned = " ".join(parts[1:])
            if len(cleaned.split()) < 2:
                return
            norm = cleaned.lower()
        key = (norm, entity_type)
        if key in found:
            found[key]["mentions"] += 1
        else:
            found[key] = {"name": cleaned, "normalized_name": norm, "entity_type": entity_type, "mentions": 1}

    for m in _EPISODE_REF_RE.findall(combined):
        _record(m, "episode_ref")
    for m in _QUOTED_TITLE_RE.findall(combined):
        _record(m, "quoted_title")
    for m in _LAW_THEOREM_RE.findall(combined):
        _record(m, "law_theorem")
    for m in _PROPER_NOUN_RE.findall(combined):
        _record(m, "proper_noun")
    for m in _YEAR_DATE_RE.findall(combined):
        _record(m, "year_date")
    for m in _ACRONYM_RE.findall(combined):
        _record(m, "acronym")
    for m in _CODE_ID_RE.findall(combined):
        if len(m) >= 4:
            _record(m, "code_identifier")

    ranked = sorted(found.values(), key=lambda e: (-e["mentions"], e["entity_type"], e["name"]))
    return ranked[:max_entities]


_RELATED_NOISE_WORDS = frozenset({
    "nearly", "checking", "alternates", "break", "shifted", "sharply", "due", "open",
    "uses", "used", "using", "forms", "form", "makes", "make", "helps", "help",
    "shows", "show", "gives", "give", "allows", "allow", "provides", "provide",
    "states", "state", "describes", "describe", "explains", "explain", "involves",
    "involve", "creates", "create", "becomes", "become", "means", "mean", "refers",
    "refer", "includes", "include", "including", "common", "commonly", "usually",
    "often", "sometimes", "always", "never", "across", "within", "through", "between",
    "different", "distinct", "similar", "various", "several", "many", "much", "more",
    "most", "less", "least", "very", "high", "low", "large", "small", "long", "short",
    "early", "late", "first", "second", "third", "major", "minor", "main", "general",
    "specific", "basic", "simple", "complex", "important", "significant", "related",
    "known", "called", "named", "found", "made", "take", "takes", "part", "type",
    "types", "kind", "kinds", "example", "examples", "process", "system", "systems",
    "public", "private", "good", "well", "better", "best", "like", "alike", "around",
    "over", "under", "into", "onto", "from", "with", "without", "upon", "because",
    "however", "therefore", "thus", "whereas", "while", "since", "until", "during",
    "before", "after", "about", "against", "among", "along", "toward", "towards",
    "both", "either", "neither", "each", "every", "other", "another", "same", "such",
    "only", "also", "even", "still", "just", "here", "there", "where", "when",
    "notice", "change", "changes", "number", "numbers", "point", "points", "level",
    "levels", "rate", "rates", "work", "works", "study", "studies", "field", "area",
    "based", "human", "world", "modern", "single", "multiple", "new", "old", "true",
    "false", "real", "natural", "physical", "social", "key", "core", "clear",
    "strong", "weak", "broad", "wide", "full", "total", "fixed", "direct", "simple",
    "term", "terms", "word", "words", "fact", "facts", "idea", "ideas", "way", "ways",
    "time", "year", "years", "century", "day", "days", "place", "thing", "things",
    "person", "people", "group", "groups", "value", "values", "case", "cases",
    "set", "sets", "line", "lines", "list", "lists", "note", "notes", "page", "pages",
    "source", "sources", "article", "section", "overview", "introduction", "history",
    "definition", "concept", "concepts", "meaning",
    "represent", "independently", "functions", "organic",
    "typically", "usually", "became", "become", "created", "programmed", "acquiring",
    "concerned", "medium", "advertising", "age", "greek", "rule", "rules", "areas",
    "machine", "using", "based", "related", "known", "called", "generally", "widely",
    "largely", "mostly", "mainly", "primarily", "frequently", "commonly", "actually",
    "especially", "particularly", "simply", "readily", "quickly", "slowly", "directly",
    "indirectly", "formally", "informally", "originally", "initially", "eventually",
    "recently", "currently", "traditionally", "historically", "conventionally",
    "systematic", "discipline", "branch", "deals", "builds", "holds", "governs",
    "applies", "occurs", "exists", "remains", "contains", "consists", "produces",
    "requires", "supports", "depends", "allows", "enables", "prevents", "causes",
    "determines", "measures", "defines", "describes", "explains", "provides",
})


def _is_valid_topic_term(term: str) -> bool:
    cleaned = term.strip().lower()
    if len(cleaned) < 3 or len(cleaned) > 48:
        return False
    if "_" in cleaned:
        # Reject internal DB category/subject keys (e.g. earth_science, history_civics)
        return False
    if cleaned.isdigit():
        return False
    toks = cleaned.split()
    if not toks or len(toks) > 3:
        return False
    # Reject single noise adjectives/verbs/stopwords or adverbs ending in -ly
    if len(toks) == 1 and (
        toks[0] in _STOPWORDS
        or toks[0] in _RELATED_NOISE_WORDS
        or (len(toks[0]) > 5 and toks[0].endswith("ly"))
    ):
        return False
    if all(t in _STOPWORDS or t in _RELATED_NOISE_WORDS for t in toks):
        return False
    # Reject trailing participle/verb noise in multi-word phrases (e.g. "rules created", "machine programmed")
    if len(toks) >= 2 and toks[-1].endswith(("ed", "ing")) and len(toks[-1]) >= 6:
        if toks[-1] not in {"learning", "computing", "programming", "engineering", "processing", "modeling", "networking", "broadcasting", "streaming", "recording", "printing", "painting", "building", "reasoning", "training", "testing", "mining", "imaging", "mapping", "writing", "reading", "speaking", "thinking"}:
            return False
    return True


def _clean_rel_term(raw: str) -> Optional[str]:
    toks = [
        t for t in _content_tokens(raw)
        if t not in _RELATED_NOISE_WORDS
        and len(t) >= 3
        and not t.isdigit()
        and not (len(t) > 5 and t.endswith("ly"))
    ]
    if not toks or len(toks) > 3:
        return None
    term = " ".join(toks[:3])
    return term if _is_valid_topic_term(term) else None


def extract_topic_relations(
    text: str,
    title: str = "",
    subject: str = "",
    max_relations: int = 24,
) -> List[Tuple[str, str, str, float]]:
    """Extract clean (source_term, relation, target_term, weight) edges locally.

    Avoids indexing filler words/verbs or internal underscore subject keys as noisy topics.
    """
    edges: Dict[Tuple[str, str, str], float] = {}

    for rel_name, pat in _REL_PATTERNS:
        for m in pat.finditer(text):
            src = _clean_rel_term(m.group(1))
            tgt = _clean_rel_term(m.group(2))
            if src and tgt and src != tgt:
                key = (src, rel_name, tgt)
                edges[key] = max(edges.get(key, 0.0), 1.0)

    title_toks = [
        t for t in _content_tokens(title)
        if t not in _RELATED_NOISE_WORDS and len(t) >= 3 and not t.isdigit() and "_" not in t and not (len(t) > 5 and t.endswith("ly"))
    ]
    tok_counts = Counter(
        t for t in _content_tokens(f"{title} {text}")
        if t not in _RELATED_NOISE_WORDS and len(t) >= 3 and not t.isdigit() and "_" not in t and not (len(t) > 5 and t.endswith("ly"))
    )
    # Prefer title concepts and genuinely repeated domain concepts
    top_terms: List[str] = []
    for t in title_toks:
        if t not in top_terms:
            top_terms.append(t)
    for t, c in tok_counts.most_common(8):
        if t not in top_terms and c >= 2:
            top_terms.append(t)
    top_terms = [t for t in top_terms[:6] if _is_valid_topic_term(t)]

    for i in range(len(top_terms)):
        for j in range(i + 1, min(len(top_terms), i + 4)):
            a, b = sorted((top_terms[i], top_terms[j]))
            if a != b:
                key = (a, "related_to", b)
                freq_boost = 0.1 * min(tok_counts[a], tok_counts[b])
                title_boost = 0.15 if (a in title_toks and b in title_toks) else 0.0
                weight = round(min(0.95, 0.35 + freq_boost + title_boost), 3)
                edges[key] = max(edges.get(key, 0.0), weight)

    # Link cleanly to human-readable subject only (skip internal underscore keys like earth_science)
    if subject and top_terms:
        norm_subj = subject.strip().lower()
        if _is_valid_topic_term(norm_subj):
            for t in top_terms[:3]:
                if t != norm_subj:
                    edges[(t, "in_domain", norm_subj)] = 0.5

    ranked = sorted(edges.items(), key=lambda item: (-item[1], item[0][0], item[0][2]))
    return [(k[0], k[1], k[2], v) for k, v in ranked[:max_relations]]


def _compute_freshness_status(publication_date: str, stale_days: int = 730) -> str:
    """Classify document freshness from an optional ISO-8601 date or 4-digit year."""
    val = (publication_date or "").strip()
    if not val:
        return "undated"
    year_m = re.match(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?", val)
    if not year_m:
        return "undated"
    year = int(year_m.group(1))
    month = int(year_m.group(2) or 1)
    day = int(year_m.group(3) or 1)
    try:
        pub_dt = datetime(year, month, day, tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - pub_dt).days
        if age_days <= stale_days:
            return "fresh"
        if age_days <= stale_days * 2:
            return "aging"
        return "historical_or_stale"
    except ValueError:
        return "undated"


def _infer_source_quality_score(
    license_id: str,
    source_url: str,
    attribution: str,
    author_publisher: str = "",
    publication_date: str = "",
    explicit_score: Optional[float] = None,
) -> float:
    """Compute a transparent heuristic source-quality metadata score in [0.0, 1.0]."""
    if explicit_score is not None:
        return round(max(0.0, min(1.0, float(explicit_score))), 3)
    score = 0.45
    if license_id in ("CC0-1.0", "Public-Domain"):
        score += 0.15
    elif license_id in ALLOWED_LICENSES:
        score += 0.12
    if source_url.startswith(("http://", "https://")):
        score += 0.15
    elif source_url.startswith("file://"):
        score += 0.05
    if attribution.strip():
        score += 0.08
    if author_publisher.strip():
        score += 0.10
    if publication_date.strip():
        score += 0.07
    return round(max(0.0, min(1.0, score)), 3)



_GLOBAL_VOCAB_CACHE: Optional[Tuple[Set[str], Set[str]]] = None
_DB_SHA_CACHE: Dict[str, Tuple[float, int, str]] = {}


def _get_db_file_sha256(db_path: Path) -> Optional[str]:
    if str(db_path) == ":memory:" or not db_path.is_file():
        return None
    try:
        st = db_path.stat()
        key = str(db_path.resolve())
        cached = _DB_SHA_CACHE.get(key)
        if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
            return cached[2]
        h = hashlib.sha256()
        with db_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        digest = h.hexdigest()
        _DB_SHA_CACHE[key] = (st.st_mtime, st.st_size, digest)
        return digest
    except OSError:
        return None


def _get_query_normalization_vocab(db: Optional[KnowledgeDatabase] = None) -> Tuple[Set[str], Set[str]]:
    global _GLOBAL_VOCAB_CACHE
    if _GLOBAL_VOCAB_CACHE is not None and len(_GLOBAL_VOCAB_CACHE[0]) > 500:
        return _GLOBAL_VOCAB_CACHE

    # High-confidence domain/concept/query words allowed as typo correction targets
    correction_targets: Set[str] = {
        "plant", "plants", "science", "scientific", "law", "laws", "cell", "cells",
        "photosynthesis", "chloroplast", "chloroplasts", "chlorophyll", "mitochondria",
        "energy", "gravity", "gravitation", "dna", "rna", "protein", "proteins",
        "enzyme", "enzymes", "ecosystem", "ecosystems", "evolution", "neuron", "neurons",
        "fertilization", "zygote", "gamete", "mitosis", "meiosis", "respiration",
        "atom", "atoms", "molecule", "molecules", "electron", "proton", "neutron",
        "acid", "base", "thermodynamics", "entropy", "quantum", "doppler", "newton",
        "ohm", "voltage", "botany", "zoology", "biology", "chemistry", "physics",
        "geology", "astronomy", "mathematics", "algebra", "geometry", "calculus",
        "trigonometry", "probability", "statistics", "algorithm", "algorithms",
        "python", "javascript", "typescript", "database", "history", "geography",
        "ethics", "philosophy", "economics", "grammar", "syntax", "agriculture",
        "education", "language", "literature", "psychology", "sociology", "robotics",
        "what", "where", "when", "why", "how", "define", "explain", "compare",
    }

    vocab: Set[str] = set(correction_targets) | {
        "a", "an", "the", "is", "are", "was", "were", "who", "which", "definition",
        "definitions", "explanation", "meaning", "mean", "means", "of", "in", "to",
        "for", "with", "on", "at", "by", "from", "and", "or", "not", "no", "yes",
        "can", "do", "does", "did", "will", "would", "could", "should", "all",
        "some", "any", "each", "every", "most", "many", "few", "other", "another",
        "such", "than", "as", "like", "into", "about", "between", "through", "after",
        "before", "under", "over", "both", "either", "neither",
        # Valid common words that must never be transformed into neighboring domain terms
        "plan", "plans", "planning", "planned", "planner",
        "plane", "planes", "planet", "planets", "planetary", "plain", "plains",
        "planted", "planting", "planter", "play", "plays", "playing", "played",
        "player", "players", "plate", "plates", "place", "places", "placed",
        "pan", "pans", "pant", "pants", "paint", "paints", "painting", "call",
        "calls", "called", "calling", "star", "stars", "stat", "stats", "heat",
        "heart", "part", "parts", "path", "paths", "past", "post", "posts",
        "form", "forms", "from", "work", "word", "words", "seed", "seeds",
        "root", "roots", "leaf", "leaves", "stem", "stems", "tree", "trees",
        "flower", "flowers", "animal", "animals", "prokaryote", "prokaryotes",
        "prokaryotic", "eukaryote", "eukaryotes", "eukaryotic", "xylem", "phloem",
        "stoichiometry", "organelle", "organelles", "ribosome", "ribosomes",
        "chlorophyll", "sparkles", "brainstine",
    }

    target_db = db
    if target_db is None and DEFAULT_DB_PATH.is_file():
        try:
            target_db = KnowledgeDatabase(DEFAULT_DB_PATH)
        except Exception:
            target_db = None

    if target_db is not None:
        try:
            c = target_db._conn
            rows = c.execute("SELECT DISTINCT title, subject, category_id FROM documents").fetchall()
            for r in rows:
                for col in ("title", "subject", "category_id"):
                    val = r[col]
                    if val:
                        for w in _WORD_RE.findall(str(val).lower()):
                            if len(w) >= 3:
                                vocab.add(w)
                                correction_targets.add(w)
            chunk_rows = c.execute("SELECT text FROM chunks").fetchall()
            for cr in chunk_rows:
                for w in _WORD_RE.findall(str(cr["text"]).lower()):
                    if len(w) >= 2:
                        vocab.add(w)
        except Exception:
            pass

    _GLOBAL_VOCAB_CACHE = (vocab, correction_targets)
    return _GLOBAL_VOCAB_CACHE


def _normalize_query_text(query: str, db: Optional[KnowledgeDatabase] = None) -> Tuple[str, List[str]]:
    """Cautious, deterministic, local typo correction and query normalization.
    Preserves technical terms, proper nouns, math, code identifiers, and valid English words.
    Returns (normalized_query, notes).
    """
    if not isinstance(query, str) or not query.strip():
        return query, []

    notes: List[str] = []
    vocab, correction_targets = _get_query_normalization_vocab(db)

    def _levenshtein_distance_leq_one(s1: str, s2: str) -> bool:
        if abs(len(s1) - len(s2)) > 1:
            return False
        if len(s1) > len(s2):
            s1, s2 = s2, s1
        diffs = 0
        i = 0
        j = 0
        while i < len(s1) and j < len(s2):
            if s1[i] == s2[j]:
                i += 1
                j += 1
            else:
                diffs += 1
                if diffs > 1:
                    return False
                if len(s1) == len(s2):
                    i += 1
                    j += 1
                else:
                    j += 1
        if j < len(s2):
            diffs += 1
        return diffs <= 1

    def _get_corrections(word: str) -> Optional[str]:
        lw = word.lower()
        if lw in vocab or len(lw) < 4:
            return None
        # 1. Obvious repeated-letter typo (e.g. plaant -> plant, atomm -> atom, photosyntheesis -> photosynthesis)
        for i in range(len(lw) - 1):
            if lw[i] == lw[i + 1]:
                cand = lw[:i] + lw[i + 1 :]
                if cand in correction_targets:
                    return cand
                if i + 2 < len(lw) and lw[i] == lw[i + 2]:
                    cand2 = lw[:i] + lw[i + 2 :]
                    if cand2 in correction_targets:
                        return cand2
        # 2. Adjacent transposition typo (e.g. plnat -> plant, atmo -> atom)
        trans_cands = []
        for i in range(len(lw) - 1):
            if lw[i] == lw[i + 1]:
                continue
            cand = list(lw)
            cand[i], cand[i + 1] = cand[i + 1], cand[i]
            c_str = "".join(cand)
            if c_str in correction_targets and c_str not in trans_cands:
                trans_cands.append(c_str)
        if len(trans_cands) == 1:
            return trans_cands[0]
        # 3. Single edit-distance correction only for longer words (>= 6 chars) with unique high-confidence target
        if len(lw) >= 6:
            ed_cands = [
                v
                for v in correction_targets
                if len(v) >= 5 and abs(len(v) - len(lw)) <= 1 and _levenshtein_distance_leq_one(lw, v)
            ]
            if len(ed_cands) == 1:
                return ed_cands[0]
        return None

    words = _WORD_RE.findall(query)
    normalized = query
    corrected_any = False

    for w in words:
        if w.isdigit() or (w.isupper() and len(w) > 1) or "_" in w or any(c.isupper() for c in w[1:]):
            continue
        corr = _get_corrections(w)
        if corr:
            if w[0].isupper():
                corr = corr.capitalize()
            pattern = re.compile(rf"\b{re.escape(w)}\b")
            normalized = pattern.sub(corr, normalized)
            notes.append(f"Corrected typo '{w}' -> '{corr}'")
            corrected_any = True

    if corrected_any:
        notes.insert(0, "Query normalized and corrected for spelling robustness.")
    return normalized, notes


def _escape_fts5_term(term: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "", term.lower())
    if not cleaned:
        return ""
    return f'"{cleaned}"'


def _query_terms(query: str) -> List[str]:
    raw_words = [w.lower().strip("'-’") for w in _WORD_RE.findall(query)]
    terms: List[str] = []
    seen: Set[str] = set()
    for w in raw_words:
        if len(w) < 2 or w in _STOPWORDS:
            continue
        if w not in seen:
            seen.add(w)
            terms.append(w)
    if not terms:
        for w in raw_words:
            if len(w) >= 2 and w not in seen:
                seen.add(w)
                terms.append(w)
    return terms


def _stem_light(token: str) -> str:
    """Simple suffix normalization matching common English inflections for TF-IDF.

    Avoids destructive over-stemming that merges distinct concepts such as
    ``fertilization`` and ``fertility`` or ``science`` and ``scientific`` loosely.
    """
    if len(token) == 4 and token.endswith("s") and not token.endswith(("ss", "us", "is", "as")):
        return token[:-1]  # laws -> law, days -> day, arts -> art
    if len(token) <= 4:
        return token
    # Keep distinct biological/scientific noun forms separated from adjective/other nouns
    if token.endswith("ization") and len(token) > 8:
        return token[:-5]  # fertilization -> fertiliz (distinct from fertility -> fertil)
    if token.endswith("ize") and len(token) > 4:
        return token[:-1]  # fertilize -> fertiliz
    if token.endswith("ized") and len(token) > 5:
        return token[:-2]  # fertilized -> fertiliz
    if token.endswith("izing") and len(token) > 6:
        return token[:-3]  # fertilizing -> fertiliz
    if token.endswith("ity") and len(token) > 5:
        return token  # preserve fertility, density, velocity distinct from -ization
    if token.endswith("ities") and len(token) > 6:
        return token[:-3] + "y"
    for suffix in ("ational", "ication", "ations", "ation", "ments", "ment", "ness", "ing", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            base = token[: -len(suffix)]
            if suffix == "ies":
                return base + "y"
            return base
    return token


def _tfidf_tokens(text: str) -> List[str]:
    out: List[str] = []
    for w in _WORD_RE.findall(text.lower()):
        w_clean = w.strip("'-’")
        if len(w_clean) < 2 or w_clean in _STOPWORDS:
            continue
        out.append(_stem_light(w_clean))
    return out


# ---------------------------------------------------------------------------
# Definition detection, sentence-level relevance, and polysemy helpers
# ---------------------------------------------------------------------------

_DEF_QUERY_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|was|were)\s+(?:(?:a|an|the)\s+)?|"
    r"define\s+(?:(?:a|an|the)\s+)?|"
    r"(?:what\s+is\s+)?the\s+meaning\s+of\s+(?:(?:a|an|the)\s+)?|"
    r"what\s+does\s+(?:(?:a|an|the)\s+)?)",
    re.IGNORECASE,
)

_DEF_PREDICATE_RE = re.compile(
    r"\b(?:is|are|was|were|refers?\s+to|is\s+defined\s+as|defined\s+as|means?|"
    r"describes?|consists?\s+of|involves?|represents?|denotes?|encompasses?|"
    r"comprises?|is\s+a\s+type\s+of|is\s+an?\s+branch|is\s+a\s+field|"
    r"is\s+the\s+process|is\s+a\s+process|is\s+a\s+system|is\s+the\s+system|"
    r"is\s+an?\s+discipline|is\s+the\s+systematic|is\s+an?\s+area|"
    r"is\s+the\s+study|is\s+an?\s+electronic|is\s+a\s+machine|is\s+a\s+device|"
    r"is\s+a\s+set\s+of|is\s+an?\s+installment|is\s+an?\s+episode|"
    r"is\s+a\s+telecommunication|is\s+the\s+fusion|is\s+a\s+biological|"
    r"is\s+an?\s+empirical|studies?|examines?|transforms?|converts?|"
    r"sustains?)\b",
    re.IGNORECASE,
)

# Known ambiguous bare terms mapped to sense keywords (never hardcoded answers — used strictly for disambiguation & ranking!)
_AMBIGUOUS_TERM_SENSES: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = {
    "law": [
        ("Legal System", ("court", "statute", "constitution", "legal", "rules", "enforced", "government", "legislation", "judicial", "rights", "jurisdiction", "contract", "tort", "criminal", "civil", "attorney", "justice")),
        ("Scientific / Physical Law", ("physics", "thermodynamics", "newton", "ohm", "entropy", "voltage", "force", "mass", "acceleration", "motion", "equation", "conservation", "universal", "empirical", "physical")),
    ],
    "cell": [
        ("Biology", ("organism", "membrane", "nucleus", "dna", "mitochondria", "life", "tissue", "organelle", "biological", "eukaryotic", "prokaryotic")),
        ("Technology / Computing", ("battery", "spreadsheet", "grid", "cellular", "tower", "table", "excel", "fuel cell")),
    ],
    "wave": [
        ("Physics / Acoustics", ("frequency", "wavelength", "amplitude", "oscillation", "energy", "medium", "sound", "light", "electromagnetic")),
        ("Oceanography", ("ocean", "water", "wind", "crest", "shore", "tsunami", "surface")),
    ],
}

_SCIENTIFIC_LAW_MODIFIER_RE = re.compile(
    r"\b(?:newton'?s|ohm'?s|boyle'?s|kepler'?s|hooke'?s|coulomb'?s|faraday'?s|snell'?s|"
    r"second|first|third|zeroth|conservation|thermodynamics|gravity|gravitation|"
    r"universal|ideal\s+gas|moore'?s|hubbles?'?s|physical|scientific)\s+law\b",
    re.IGNORECASE,
)


def _extract_definition_target(question: str) -> Optional[str]:
    """Return the target concept phrase if `question` asks for a definition, else None."""
    q = question.strip().rstrip("?.!")
    if not _DEF_QUERY_RE.match(q):
        return None
    stripped = _DEF_QUERY_RE.sub("", q).strip()
    stripped = re.sub(r"\s+mean$", "", stripped, flags=re.IGNORECASE).strip()
    # Trim trailing secondary question clause (e.g. "What are enzymes and how do they work?")
    stripped = re.sub(r",?\s+(?:and|or)\s+(?:how|why|what|where|when|which)\b.*$", "", stripped, flags=re.IGNORECASE).strip()
    stripped = re.sub(r"\s*\([^)]*\)\s*", " ", stripped).strip()
    # Skip "what is the difference between..." or "what is the capital of..."
    if re.match(r"^(?:difference|differences|similarity|similarities|capital|population|date|year|distance|height|weight|price|cost|speed|formula\s+for)\b", stripped, re.IGNORECASE):
        return None
    if re.search(r"^\d", stripped):
        return None
    target_terms = _query_terms(stripped)
    if not target_terms or len(target_terms) > 5:
        return None
    return " ".join(target_terms)


def _phrase_regex(terms: Sequence[str]) -> str:
    """Build a regex matching consecutive content terms with optional short stopword connectors."""
    if not terms:
        return ""
    sep = r"(?:\s+(?:of|the|a|an|in|for|on|to|and))?\s+"
    return sep.join(re.escape(w) for w in terms)


_INV_NAMING_AFTER_COPULA_RE = re.compile(
    r"^\s*(?:(?:known|called|named|termed|referred\s+to|classified|defined|recognized|considered)\s+(?:as|to\s+be)?\b|"
    r"commonly\s+(?:known|called|termed)\b|also\s+(?:known|called|termed)\b)",
    re.IGNORECASE,
)
_PREP_OR_CONJ_BEFORE_TARGET_RE = re.compile(
    r"\b(?:of|or|and|in|on|at|from|for|by|to|with|into|between|among|about|as|than|like|"
    r"through|during|without|under|over|within|via|such\s+as|including|across|around|"
    r"near|against|upon|towards?)\s+(?:the|a|an|both|each|every|any|some|other|another|its|their|our|his|her)?\s*$",
    re.IGNORECASE,
)
_CLAUSE_SEPARATOR_RE = re.compile(
    r"\b(?:that|which|who|whom|whose|where|when|such\s+as|including|alike|foundation\s+for|"
    r"made\s+up\s+of|make\s+up|consist(?:s|ing)?\s+of|contain(?:s|ing)?)\b",
    re.IGNORECASE,
)
_COMPARISON_QUERY_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:what\s+(?:is|are)\s+the\s+)?(?:difference|differences|distinction|similarities)\s+between\s+(.+?)\s+and\s+(.+?)\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:compare|contrast)\s+(?:and\s+contrast\s+)?(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+?)\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*how\s+(?:does|do|is|are)\s+(.+?)\s+(?:differ\s+from|different\s+from|compared\s+to|unlike)\s+(.+?)\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*(.+?)\s+(?:vs\.?|versus)\s+(.+?)\s*$", re.IGNORECASE),
)
_EXPLANATION_INTENT_RE = re.compile(
    r"^\s*(?:explain|how\s+(?:does|do|did|is|are|can)|describe\s+how|walk\s+me\s+through|teach\s+me)\b",
    re.IGNORECASE,
)
_CAUSAL_INTENT_RE = re.compile(r"^\s*why\s+(?:is|are|does|do|did|can|must|should)\b", re.IGNORECASE)
_PROCEDURAL_INTENT_RE = re.compile(r"^\s*(?:how\s+to|steps?\s+(?:to|for)|what\s+are\s+the\s+steps)\b", re.IGNORECASE)
_EXPLANATORY_SENTENCE_RE = re.compile(
    r"\b(?:because|therefore|thus|consequently|through|occurs?\s+when|causes?|produces?|"
    r"converts?|transforms?|enables?|results?\s+in|leads?\s+to|allows?|by\s+[a-z]+ing|"
    r"process\s+(?:of|by\s+which|in\s+which)|mechanism|function(?:s|ing)?)\b",
    re.IGNORECASE,
)


def _extract_comparison_subjects(question: str) -> Optional[Tuple[str, str]]:
    """Extract `(subject_a, subject_b)` for comparison queries, else None."""
    q = question.strip().rstrip("?.!")
    for pat in _COMPARISON_QUERY_PATTERNS:
        m = pat.match(q)
        if m:
            a = " ".join(_query_terms(m.group(1)))
            b = " ".join(_query_terms(m.group(2)))
            if a and b and a != b:
                return a, b
    return None


def classify_query_intent(question: str) -> str:
    """Classify a user question into a clear retrieval/answering intent."""
    q = (question or "").strip()
    if not q:
        return "factual"
    if _SUMMARY_INTENT_RE.search(q):
        return "summary"
    if _extract_comparison_subjects(q) is not None:
        return "comparison"
    if _extract_definition_target(q) is not None:
        return "definition"
    if _PROCEDURAL_INTENT_RE.match(q):
        return "procedural"
    if _CAUSAL_INTENT_RE.match(q):
        return "causal"
    if _EXPLANATION_INTENT_RE.match(q):
        return "explanation"
    return "factual"


_PASSIVE_PAST_EVENT_RE = re.compile(
    r"^\s*(?:(?:independently|originally|first|widely|commonly|also|previously|historically|later|often|typically|mostly|traditionally)\s+)?"
    r"(?:cultivated|domesticated|planted|grown|harvested|discovered|invented|built|created|used|established|"
    r"founded|formed|born|developed|published|written|adopted|banned|introduced|studied|observed|measured|made|sold|bought)\b",
    re.IGNORECASE,
)


def _sentence_is_definitional(sentence: str, target_phrase: str) -> Tuple[bool, float]:
    """Assess whether `sentence` genuinely defines/explains `target_phrase` (not an incidental mention)."""
    s_clean = re.sub(r"\s+", " ", sentence).strip()
    if len(s_clean) < 20:
        return False, 0.0
    s_low = s_clean.lower()
    t_low = target_phrase.strip().lower()
    t_terms = _query_terms(t_low)
    if not t_terms:
        return False, 0.0

    # Check word-boundary occurrence of target terms
    s_words_list = [w.lower().strip("'-’") for w in _WORD_RE.findall(s_low)]
    s_words = set(s_words_list)
    exact_hits = sum(1 for t in t_terms if t in s_words)
    stem_hits = sum(1 for t in t_terms if t in s_words or _stem_light(t) in {_stem_light(w) for w in s_words})
    if exact_hits == 0 and stem_hits < len(t_terms):
        return False, 0.0
    if len(t_terms) >= 2 and (stem_hits / float(len(t_terms))) < 1.0:
        return False, 0.0

    # Penalty if target appears inside a different named compound law when asking bare "law"
    if t_low == "law" and _SCIENTIFIC_LAW_MODIFIER_RE.search(s_low):
        # It defines a specific physical law, NOT the general concept of legal law.
        return False, 0.05

    escaped_phrase = _phrase_regex(t_terms)
    copula_group = (
        r"(?:is|are|was|were|refers?\s+to|means?|denotes?|describes?|consists?\s+of|involves?|"
        r"represents?|encompasses?|comprises?|studies?|examines?|transforms?|converts?|sustains?)"
    )

    # Strong pattern: sentence starts with (optional short domain framing + "The/A/An") + target phrase + predicate
    lead_pat = re.compile(
        rf"^(?:(?:in\s+[a-z]+,\s+|generally,?\s+|broadly,?\s+)?)"
        rf"(?:(?:the|a|an)\s+)?"
        rf"({escaped_phrase}(?:s|es)?)\s*(?:\([^)]{{1,80}}\)\s*)?"
        rf"(?:,\s*or\s+[^,]{{1,40}},\s*)?"
        rf"({copula_group})\b(.*)$",
        re.IGNORECASE,
    )
    m_lead = lead_pat.match(s_clean)
    if m_lead:
        verb_used = m_lead.group(2).strip().lower()
        after_pred = m_lead.group(3)
        if verb_used in ("was", "were") and _PASSIVE_PAST_EVENT_RE.match(after_pred):
            return False, 0.0
        if not _INV_NAMING_AFTER_COPULA_RE.match(after_pred):
            return True, 1.0

    # Allow up to 2 direct adjectival modifiers right before target ONLY when not preceded by preposition/conjunction
    # (e.g., "A vascular plant is..." OK, "body of an animal or plant are known as..." REJECTED)
    mod_lead_pat = re.compile(
        rf"^(?:(?:in\s+[a-z]+,\s+|generally,?\s+|broadly,?\s+)?)"
        rf"(?:(?:the|a|an)\s+)?((?:[A-Za-z'-]+\s+){{1,2}})({escaped_phrase}(?:s|es)?)\s*"
        rf"(?:\([^)]{{1,80}}\)\s*)?({copula_group})\b(.*)$",
        re.IGNORECASE,
    )
    m_mod = mod_lead_pat.match(s_clean)
    if m_mod:
        prefix_mods = m_mod.group(1)
        verb_used = m_mod.group(3).strip().lower()
        after_pred = m_mod.group(4)
        mod_words = {w.lower() for w in _WORD_RE.findall(prefix_mods)}
        bad_mod_words = {
            "of", "or", "and", "in", "on", "at", "from", "for", "by", "to", "with",
            "into", "between", "among", "about", "as", "than", "like", "include", "includes",
            "including", "such", "that", "which", "who", "where", "when",
        }
        if not (verb_used in ("was", "were") and _PASSIVE_PAST_EVENT_RE.match(after_pred)):
            if not (mod_words & bad_mod_words) and not _INV_NAMING_AFTER_COPULA_RE.match(after_pred):
                return True, 0.92

    # Secondary pattern: exact phrase in genuine subject position followed by definitional predicate.
    # Rejects object-of-preposition ("of an animal or plant are..."), list items, relative clauses,
    # and inverted naming clauses ("...are known as somatic cells").
    mid_pat = re.compile(
        rf"\b({escaped_phrase}(?:s|es)?)\b\s*(?:\([^)]{{1,60}}\)\s*)?(?:,\s*[^,]{{1,45}},\s*)?"
        rf"(is|are|refers?\s+to|is\s+defined\s+as|defined\s+as|means?|describes?|consists?\s+of|"
        rf"involves?|represents?|encompasses?|comprises?)\b(.*)$",
        re.IGNORECASE,
    )
    for m in mid_pat.finditer(s_clean):
        before = s_low[: m.start(1)]
        after_pred = m.group(3)
        if _INV_NAMING_AFTER_COPULA_RE.match(after_pred):
            continue
        if _PREP_OR_CONJ_BEFORE_TARGET_RE.search(before):
            continue
        if _CLAUSE_SEPARATOR_RE.search(before):
            continue
        # Only accept if close to sentence start (subject of main clause or short appositive framing)
        if before.count(",") <= 1 and len(before.strip()) <= max(45, int(len(s_low) * 0.35)):
            # Require clause start or comma/semicolon break directly before optional article/modifier
            if not before.strip() or re.search(r"[,;:]\s*(?:the|a|an)?\s*$", before) or re.match(r"^(?:the|a|an|most|all|many|some)\s+$", before.strip()):
                return True, 0.85

    # Tertiary: multi-word exact phrase right at the beginning of a definitional sentence
    if len(t_terms) >= 2 and re.match(rf"^(?:the|a|an)?\s*{escaped_phrase}\b", s_low) and _DEF_PREDICATE_RE.search(s_clean[:140]):
        return True, 0.70

    return False, 0.0


def _best_definition_signal(question: str, text: str, title: str = "") -> Tuple[bool, float]:
    """Return `(has_definition_sentence, best_score)` for a candidate passage."""
    target = _extract_definition_target(question)
    if not target:
        return False, 0.0
    t_terms = _query_terms(target)
    title_low = (title or "").lower().strip()
    title_words = [w.lower().strip("'-’") for w in _WORD_RE.findall(title_low)]
    # Exact title match boost (e.g., Wikipedia article literally titled "Science", "Law", "Fertilization")
    exact_title_hit = (
        title_low == target
        or title_low == f"the {target}"
        or (len(t_terms) >= 1 and title_words == t_terms)
    )
    best_ok = False
    best_sc = 0.0
    for sent in split_sentences(text):
        ok, sc = _sentence_is_definitional(sent, target)
        if sc > best_sc:
            best_sc = sc
            best_ok = ok
    if exact_title_hit and best_ok:
        return True, min(1.0, best_sc + 0.15)
    if exact_title_hit and not best_ok and len(text.strip()) >= 40:
        # Even if sentence phrasing is unusual (e.g. "Science — the study of..."), exact title + body mentioning target qualifies lightly
        body_words = {w.lower().strip("'-’") for w in _WORD_RE.findall(text.lower())}
        if all(t in body_words or _stem_light(t) in {_stem_light(w) for w in body_words} for t in t_terms):
            return True, 0.72
    # Qualified head-noun title match for compound queries such as "What is a television episode?" -> article "Episode"
    if (not best_ok) and len(t_terms) >= 2 and title_words and title_words[-1] == t_terms[-1] and len(title_words) == 1:
        body_words = {w.lower().strip("'-’") for w in _WORD_RE.findall(text.lower())}
        body_stems = {_stem_light(w) for w in body_words}
        modifiers = t_terms[:-1]
        if all(m in body_words or _stem_light(m) in body_stems for m in modifiers):
            head_best = 0.0
            for sent in split_sentences(text):
                ok_h, sc_h = _sentence_is_definitional(sent, title_words[0])
                if ok_h and sc_h > head_best:
                    head_best = sc_h
            if head_best > 0.0:
                return True, round(min(0.88, head_best * 0.85), 4)
    return best_ok, round(best_sc, 4)


def _classify_passage_sense(term: str, passage_text: str, title: str = "", subject: str = "") -> str:
    """Identify which meaning of a known ambiguous term a passage belongs to."""
    senses = _AMBIGUOUS_TERM_SENSES.get(term.lower())
    if not senses:
        return ""
    blob = f"{title} {subject} {passage_text}".lower()
    words = set(_WORD_RE.findall(blob))
    best_label = ""
    best_hits = 0
    for label, kws in senses:
        hits = sum(1 for kw in kws if (kw in blob if " " in kw else kw in words))
        if hits > best_hits:
            best_hits = hits
            best_label = label
    return best_label if best_hits >= 1 else ""


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class KnowledgeChunk:
    """A single indexed passage belonging to a stored document."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    heading: str
    text: str
    char_start: int
    char_end: int
    word_count: int
    content_sha256: str
    subject: str
    topic: str
    source_name: str
    license: str
    attribution: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeDocument:
    """Stored document record with provenance, licensing, quality, and classification metadata."""

    doc_id: str
    title: str
    subject: str
    topic: str
    source_name: str
    source_url: str
    license: str
    attribution: str
    language: str
    version: str
    content_sha256: str
    raw_text: str
    word_count: int
    char_count: int
    chunk_count: int
    metadata: Dict[str, Any]
    file_path: Optional[str]
    created_at_utc: str
    updated_at_utc: str
    category_id: str = "general_knowledge"
    author_publisher: str = ""
    publication_date: str = ""
    source_quality_score: float = 0.75
    freshness_status: str = "unknown"
    import_date_utc: str = ""

    def to_dict(self, include_text: bool = True) -> Dict[str, Any]:
        data = {
            "doc_id": self.doc_id,
            "title": self.title,
            "subject": self.subject,
            "category_id": self.category_id,
            "topic": self.topic,
            "source_name": self.source_name,
            "author_publisher": self.author_publisher,
            "publication_date": self.publication_date,
            "source_url": self.source_url,
            "license": self.license,
            "attribution": self.attribution,
            "language": self.language,
            "version": self.version,
            "source_quality_score": self.source_quality_score,
            "freshness_status": self.freshness_status,
            "content_sha256": self.content_sha256,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "chunk_count": self.chunk_count,
            "metadata": dict(self.metadata),
            "file_path": self.file_path,
            "import_date_utc": self.import_date_utc or self.created_at_utc,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
        }
        if include_text:
            data["raw_text"] = self.raw_text
        return data


@dataclass
class RetrievedPassage:
    """Single ranked retrieval hit with full source attribution and scoring breakdown."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    heading: str
    subject: str
    topic: str
    text: str
    snippet: str
    source_name: str
    source_url: str
    license: str
    attribution: str
    bm25_raw: float
    bm25_score: float
    tfidf_score: float
    phrase_bonus: float
    combined_score: float
    matched_terms: List[str]
    neighbor_before: Optional[str] = None
    neighbor_after: Optional[str] = None
    category_id: str = "general_knowledge"
    retrieval_confidence: float = 0.0
    author_publisher: str = ""
    publication_date: str = ""
    definition_match: bool = False
    title_match: float = 0.0
    term_coverage: float = 0.0
    preferred_category_match: bool = False
    sense_label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConflictNotice:
    """Potential disagreement detected between two retrieved evidence passages."""

    conflict_type: str  # "numeric_divergence" or "polarity_conflict"
    shared_terms: List[str]
    description: str
    passage_a: Dict[str, str]
    passage_b: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeAnswer:
    """Evidence-based response distinguishing retrieved evidence from generated text."""

    question: str
    concepts: List[str]
    answer: str
    answer_mode: str  # "model_grounded", "extractive_fallback", "extractive_only", "insufficient_evidence"
    evidence_status: str  # "sufficient", "partial", "insufficient"
    model_used: bool
    model_output_raw: Optional[str]
    model_fallback_reason: Optional[str]
    grounding_score: float
    retrieved_evidence: List[RetrievedPassage]
    sources: List[Dict[str, str]]
    conflicts: List[ConflictNotice]
    isolated_doc_ids: Optional[List[str]]
    retrieval_config: Dict[str, Any]
    notes: List[str] = field(default_factory=list)
    retrieval_confidence: float = 0.0
    related_topics: List[str] = field(default_factory=list)
    multi_doc_synthesis: Optional[Dict[str, Any]] = None
    original_query: Optional[str] = None
    normalized_query: Optional[str] = None
    diagnostics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "original_query": self.original_query or self.question,
            "normalized_query": self.normalized_query,
            "concepts": list(self.concepts),
            "answer": self.answer,
            "answer_mode": self.answer_mode,
            "evidence_status": self.evidence_status,
            "model_used": self.model_used,
            "model_output_raw": self.model_output_raw,
            "model_fallback_reason": self.model_fallback_reason,
            "grounding_score": self.grounding_score,
            "retrieval_confidence": self.retrieval_confidence,
            "retrieved_evidence": [p.to_dict() for p in self.retrieved_evidence],
            "sources": list(self.sources),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "related_topics": list(self.related_topics),
            "multi_doc_synthesis": self.multi_doc_synthesis,
            "isolated_doc_ids": list(self.isolated_doc_ids) if self.isolated_doc_ids is not None else None,
            "retrieval_config": dict(self.retrieval_config),
            "notes": list(self.notes),
            "diagnostics": dict(self.diagnostics) if self.diagnostics is not None else None,
        }


def chunk_text(
    text: str,
    target_chars: int = 750,
    overlap_chars: int = 120,
    default_heading: str = "",
) -> List[Dict[str, Any]]:
    """Split text into sentence- and heading-aware overlapping chunks."""
    if target_chars < 100:
        raise ValueError("target_chars must be >= 100.")
    if overlap_chars < 0 or overlap_chars >= target_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < target_chars.")

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    # Detect Markdown-style section headers to preserve heading context per chunk.
    sections: List[Tuple[str, str]] = []
    current_heading = default_heading.strip()
    buffer_lines: List[str] = []

    for line in cleaned.split("\n"):
        heading_match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if heading_match:
            if buffer_lines:
                body = "\n".join(buffer_lines).strip()
                if body:
                    sections.append((current_heading, body))
                buffer_lines = []
            current_heading = heading_match.group(2).strip()
        else:
            buffer_lines.append(line)
    if buffer_lines:
        body = "\n".join(buffer_lines).strip()
        if body:
            sections.append((current_heading, body))

    if not sections:
        sections = [(default_heading.strip(), cleaned)]

    chunks: List[Dict[str, Any]] = []
    search_cursor = 0

    for heading, body in sections:
        if len(body) <= target_chars:
            pos = cleaned.find(body, search_cursor)
            if pos == -1:
                pos = cleaned.find(body)
            char_start = max(0, pos)
            char_end = char_start + len(body)
            search_cursor = max(search_cursor, char_start)
            chunks.append(
                {
                    "heading": heading,
                    "text": body,
                    "char_start": char_start,
                    "char_end": char_end,
                    "word_count": len(_WORD_RE.findall(body)),
                    "content_sha256": normalize_content_hash(body),
                }
            )
            continue

        sentences = split_sentences(body)
        if not sentences:
            sentences = [body]

        cur_parts: List[str] = []
        cur_len = 0
        for sent in sentences:
            sent_len = len(sent)
            if cur_parts and (cur_len + 1 + sent_len) > target_chars:
                chunk_str = " ".join(cur_parts).strip()
                pos = cleaned.find(chunk_str, search_cursor)
                if pos == -1:
                    pos = search_cursor
                chunks.append(
                    {
                        "heading": heading,
                        "text": chunk_str,
                        "char_start": pos,
                        "char_end": pos + len(chunk_str),
                        "word_count": len(_WORD_RE.findall(chunk_str)),
                        "content_sha256": normalize_content_hash(chunk_str),
                    }
                )
                # Build sentence-aligned overlap tail
                if overlap_chars > 0:
                    tail: List[str] = []
                    tail_len = 0
                    for prev in reversed(cur_parts):
                        if tail_len + len(prev) > overlap_chars and tail:
                            break
                        tail.insert(0, prev)
                        tail_len += len(prev) + 1
                    cur_parts = tail
                    cur_len = sum(len(p) for p in cur_parts) + max(0, len(cur_parts) - 1)
                else:
                    cur_parts = []
                    cur_len = 0

            # Guard against single extraordinarily long sentence
            if sent_len > target_chars and not cur_parts:
                step = max(1, target_chars - overlap_chars)
                for offset in range(0, sent_len, step):
                    piece = sent[offset : offset + target_chars].strip()
                    if not piece:
                        continue
                    pos = cleaned.find(piece, search_cursor)
                    if pos == -1:
                        pos = search_cursor
                    chunks.append(
                        {
                            "heading": heading,
                            "text": piece,
                            "char_start": pos,
                            "char_end": pos + len(piece),
                            "word_count": len(_WORD_RE.findall(piece)),
                            "content_sha256": normalize_content_hash(piece),
                        }
                    )
                    if offset + target_chars >= sent_len:
                        break
                continue

            cur_parts.append(sent)
            cur_len += sent_len + (1 if len(cur_parts) > 1 else 0)

        if cur_parts:
            chunk_str = " ".join(cur_parts).strip()
            pos = cleaned.find(chunk_str, search_cursor)
            if pos == -1:
                pos = search_cursor
            chunks.append(
                {
                    "heading": heading,
                    "text": chunk_str,
                    "char_start": pos,
                    "char_end": pos + len(chunk_str),
                    "word_count": len(_WORD_RE.findall(chunk_str)),
                    "content_sha256": normalize_content_hash(chunk_str),
                }
            )

    return chunks


class KnowledgeDatabase:
    """Persistent SQLite + FTS5 knowledge store for Brainstine."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        enable_wal: bool = True,
    ) -> None:
        self.db_path = resolve_knowledge_db_path(db_path)
        self._is_memory = str(self.db_path) == ":memory:"
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._enable_wal = enable_wal and not self._is_memory
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("PRAGMA busy_timeout = 10000;")
        if self._enable_wal:
            current_mode = str(cur.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            if current_mode != "wal":
                cur.execute("PRAGMA journal_mode = WAL;")
                cur.execute("PRAGMA synchronous = NORMAL;")
                self._conn.commit()
            else:
                cur.execute("PRAGMA synchronous = NORMAL;")

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        # Verify FTS5 availability cleanly in memory without mutating the persistent DB file.
        try:
            probe_conn = sqlite3.connect(":memory:")
            probe_conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(x);")
            probe_conn.close()
        except sqlite3.OperationalError as exc:
            raise KnowledgeError(
                f"SQLite FTS5 extension is required by Brainstine KnowledgeDatabase: {exc}"
            ) from exc

        existing_tables = {
            r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        if {"schema_meta", "documents", "chunks", "chunks_fts", "knowledge_categories"}.issubset(existing_tables):
            row = cur.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            if row and str(row[0]) == str(SCHEMA_VERSION):
                return

        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS knowledge_categories (
                category_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                parent_category TEXT,
                keywords_json TEXT NOT NULL DEFAULT '[]',
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                subject TEXT NOT NULL,
                category_id TEXT NOT NULL DEFAULT 'general_knowledge',
                topic TEXT NOT NULL,
                source_name TEXT NOT NULL,
                author_publisher TEXT NOT NULL DEFAULT '',
                publication_date TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL,
                license TEXT NOT NULL,
                attribution TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'en',
                version TEXT NOT NULL DEFAULT '1.0',
                source_quality_score REAL NOT NULL DEFAULT 0.75,
                freshness_status TEXT NOT NULL DEFAULT 'undated',
                content_sha256 TEXT NOT NULL UNIQUE,
                minhash_json TEXT NOT NULL DEFAULT '[]',
                raw_text TEXT NOT NULL,
                word_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                file_path TEXT,
                import_date_utc TEXT NOT NULL DEFAULT '',
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_documents_subject ON documents(subject);
            CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_name);
            CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(content_sha256);

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                content_sha256 TEXT NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                source_name TEXT NOT NULL,
                license TEXT NOT NULL,
                attribution TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_subject ON chunks(subject);
            CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_name);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                doc_id UNINDEXED,
                title,
                subject,
                topic,
                heading,
                text,
                source_name,
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                normalized_name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                frequency INTEGER NOT NULL DEFAULT 1,
                UNIQUE(normalized_name, entity_type)
            );

            CREATE INDEX IF NOT EXISTS idx_entities_norm ON entities(normalized_name);
            CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);

            CREATE TABLE IF NOT EXISTS document_entities (
                doc_id TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                mentions INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (doc_id, entity_id),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE,
                FOREIGN KEY (entity_id) REFERENCES entities(entity_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS topic_relations (
                source_term TEXT NOT NULL,
                relation TEXT NOT NULL,
                target_term TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (source_term, relation, target_term, doc_id),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_topic_rel_src ON topic_relations(source_term);
            CREATE INDEX IF NOT EXISTS idx_topic_rel_tgt ON topic_relations(target_term);

            CREATE TABLE IF NOT EXISTS file_imports (
                file_path TEXT PRIMARY KEY,
                file_sha256 TEXT NOT NULL,
                source_name TEXT NOT NULL,
                last_imported_utc TEXT NOT NULL,
                documents_added INTEGER NOT NULL DEFAULT 0,
                duplicates_skipped INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS ingestion_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                source_name TEXT NOT NULL,
                file_path TEXT,
                file_format TEXT,
                license TEXT NOT NULL,
                records_read INTEGER NOT NULL,
                documents_added INTEGER NOT NULL,
                duplicates_skipped INTEGER NOT NULL,
                errors INTEGER NOT NULL,
                notes TEXT
            );
            """
        )

        # Idempotent migration for pre-v2.0 SQLite databases
        existing_cols = {
            r[1] for r in cur.execute("PRAGMA table_info(documents);").fetchall()
        }
        migrations = (
            ("category_id", "TEXT NOT NULL DEFAULT 'general_knowledge'"),
            ("author_publisher", "TEXT NOT NULL DEFAULT ''"),
            ("publication_date", "TEXT NOT NULL DEFAULT ''"),
            ("source_quality_score", "REAL NOT NULL DEFAULT 0.75"),
            ("freshness_status", "TEXT NOT NULL DEFAULT 'undated'"),
            ("import_date_utc", "TEXT NOT NULL DEFAULT ''"),
        )
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                cur.execute(f"ALTER TABLE documents ADD COLUMN {col_name} {col_def};")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category_id);")

        now = _utc_now_iso()
        # Seed all 18 extensible core categories
        for cat in DEFAULT_KNOWLEDGE_CATEGORIES:
            cur.execute(
                """
                INSERT OR IGNORE INTO knowledge_categories (
                    category_id, display_name, description, parent_category, keywords_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    cat["category_id"],
                    cat["display_name"],
                    cat["description"],
                    cat["parent_category"],
                    json.dumps(list(cat["keywords"])),
                    now,
                ),
            )

        # Backfill category_id & import_date_utc for legacy v1.0 rows if any
        legacy_rows = cur.execute(
            "SELECT doc_id, subject, created_at_utc, import_date_utc FROM documents WHERE category_id = 'general_knowledge' OR import_date_utc = ''"
        ).fetchall()
        for r in legacy_rows:
            mapped_cat = resolve_category_id(r["subject"])
            imp_date = r["import_date_utc"] or r["created_at_utc"]
            cur.execute(
                "UPDATE documents SET category_id = ?, import_date_utc = ? WHERE doc_id = ?",
                (mapped_cat, imp_date, r["doc_id"]),
            )

        cur.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
            ("schema_version", SCHEMA_VERSION),
        )
        cur.execute(
            "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
            ("created_at_utc", now),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "KnowledgeDatabase":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _find_near_duplicate(
        self,
        sig: List[int],
        text: str,
        threshold: float = 0.85,
        exclude_doc_id: Optional[str] = None,
    ) -> Optional[str]:
        if not sig:
            return None
        cur = self._conn.cursor()
        rows = cur.execute(
            "SELECT doc_id, minhash_json, raw_text FROM documents WHERE minhash_json != '[]'"
        ).fetchall()
        shingles_a: Optional[Set[str]] = None
        for row in rows:
            if exclude_doc_id and row["doc_id"] == exclude_doc_id:
                continue
            try:
                other_sig = json.loads(row["minhash_json"])
            except Exception:
                continue
            if _minhash_similarity(sig, other_sig) >= max(0.6, threshold - 0.12):
                if shingles_a is None:
                    shingles_a = _extract_shingles(text, shingle_size=5)
                shingles_b = _extract_shingles(row["raw_text"], shingle_size=5)
                if _jaccard_similarity(shingles_a, shingles_b) >= threshold:
                    return str(row["doc_id"])
        return None

    def _generate_doc_id(self, source_name: str, content_sha256: str) -> str:
        safe_src = re.sub(r"[^a-z0-9_-]+", "_", source_name.lower()).strip("_") or "doc"
        return f"{safe_src[:28]}_{content_sha256[:12]}"

    def _index_entities_and_relations(
        self,
        cur: sqlite3.Cursor,
        doc_id: str,
        title: str,
        subject: str,
        text: str,
    ) -> None:
        """Persist locally extracted entities and concept-relation edges for a document."""
        cur.execute("DELETE FROM document_entities WHERE doc_id = ?", (doc_id,))
        cur.execute("DELETE FROM topic_relations WHERE doc_id = ?", (doc_id,))

        ents = extract_entities(text, title=title)
        for ent in ents:
            ent_id = hashlib.sha256(f"{ent['entity_type']}:{ent['normalized_name']}".encode("utf-8")).hexdigest()[:16]
            cur.execute(
                """
                INSERT INTO entities (entity_id, name, normalized_name, entity_type, frequency)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(normalized_name, entity_type) DO UPDATE SET frequency = frequency + excluded.frequency
                """,
                (ent_id, ent["name"], ent["normalized_name"], ent["entity_type"], int(ent["mentions"])),
            )
            cur.execute(
                "INSERT OR REPLACE INTO document_entities (doc_id, entity_id, mentions) VALUES (?, ?, ?)",
                (doc_id, ent_id, int(ent["mentions"])),
            )

        rels = extract_topic_relations(text, title=title, subject=subject)
        for src_term, rel_name, tgt_term, weight in rels:
            cur.execute(
                """
                INSERT OR REPLACE INTO topic_relations (source_term, relation, target_term, doc_id, weight)
                VALUES (?, ?, ?, ?, ?)
                """,
                (src_term, rel_name, tgt_term, doc_id, float(weight)),
            )

    def register_category(
        self,
        category_id: str,
        display_name: str,
        *,
        description: str = "",
        parent_category: Optional[str] = None,
        keywords: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Dynamically add or update a knowledge category without redesigning the schema."""
        cid = re.sub(r"[^a-z0-9_]+", "_", category_id.strip().lower()).strip("_")
        if not cid:
            raise ValueError("category_id must be non-empty alphanumeric/underscore.")
        if not display_name.strip():
            raise ValueError("display_name must be non-empty.")
        now = _utc_now_iso()
        kw_list = [str(k).strip().lower() for k in (keywords or []) if str(k).strip()]
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO knowledge_categories (
                    category_id, display_name, description, parent_category, keywords_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(category_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    description = excluded.description,
                    parent_category = excluded.parent_category,
                    keywords_json = excluded.keywords_json
                """,
                (cid, display_name.strip(), description.strip(), parent_category, json.dumps(kw_list), now),
            )
        return {
            "category_id": cid,
            "display_name": display_name.strip(),
            "description": description.strip(),
            "parent_category": parent_category,
            "keywords": kw_list,
        }

    def list_categories(self, include_counts: bool = True) -> List[Dict[str, Any]]:
        """List all registered knowledge categories with optional document counts."""
        rows = self._conn.execute(
            "SELECT category_id, display_name, description, parent_category, keywords_json, created_at_utc "
            "FROM knowledge_categories ORDER BY category_id ASC"
        ).fetchall()
        counts: Dict[str, int] = {}
        if include_counts:
            counts = {
                r["category_id"]: int(r["cnt"])
                for r in self._conn.execute(
                    "SELECT category_id, COUNT(*) AS cnt FROM documents GROUP BY category_id"
                ).fetchall()
            }
        out: List[Dict[str, Any]] = []
        for r in rows:
            try:
                kws = json.loads(r["keywords_json"])
            except Exception:
                kws = []
            entry: Dict[str, Any] = {
                "category_id": r["category_id"],
                "display_name": r["display_name"],
                "description": r["description"],
                "parent_category": r["parent_category"],
                "keywords": kws if isinstance(kws, list) else [],
                "created_at_utc": r["created_at_utc"],
            }
            if include_counts:
                entry["document_count"] = counts.get(r["category_id"], 0)
            out.append(entry)
        return out

    def add_document(
        self,
        text: str,
        *,
        title: str = "",
        source_name: str,
        license: str,
        attribution: str,
        source_url: str = "file://local",
        subject: Optional[str] = None,
        category_id: Optional[str] = None,
        topic: Optional[str] = None,
        author_publisher: str = "",
        publication_date: str = "",
        source_quality_score: Optional[float] = None,
        language: str = "en",
        version: str = "1.0",
        doc_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        file_path: Optional[str] = None,
        target_chunk_chars: int = 750,
        overlap_chunk_chars: int = 120,
        near_duplicate_threshold: Optional[float] = 0.85,
        skip_duplicates: bool = False,
        min_chars: int = 10,
    ) -> Tuple[Optional[KnowledgeDocument], str]:
        """Validate, deduplicate, chunk, persist, entity-index, and FTS5-index a document.

        Returns ``(document, status)`` where status is ``"added"``,
        ``"skipped_exact_duplicate"``, or ``"skipped_near_duplicate"``.
        """
        if not source_name or not source_name.strip():
            raise KnowledgeLicenseError("source_name must be non-empty.")
        if not attribution or not attribution.strip():
            raise KnowledgeLicenseError(f"attribution must be non-empty for source {source_name!r}.")
        if not source_url or not source_url.strip():
            raise KnowledgeLicenseError(f"source_url must be non-empty for source {source_name!r}.")

        validated_license = _validate_license_strict(license, source_name=source_name)
        cleaned = _clean_knowledge_text(text, min_chars=min_chars)
        if not cleaned:
            raise KnowledgeIngestionError(
                f"Document text is empty, corrupted, or shorter than {min_chars} characters."
            )

        content_hash = normalize_content_hash(cleaned)
        cur = self._conn.cursor()

        # 1. Exact duplicate check
        existing = cur.execute(
            "SELECT doc_id FROM documents WHERE content_sha256 = ?", (content_hash,)
        ).fetchone()
        if existing:
            if skip_duplicates:
                return None, "skipped_exact_duplicate"
            raise DuplicateDocumentError(
                f"Exact duplicate of existing document {existing['doc_id']!r} (sha256={content_hash[:12]})."
            )

        # 2. Near-duplicate check (MinHash + exact shingle Jaccard verification)
        shingles = _extract_shingles(cleaned, shingle_size=5)
        sig = _compute_minhash_sig(shingles, num_perm=32) if len(shingles) >= 8 else []
        if near_duplicate_threshold is not None and sig:
            dup_id = self._find_near_duplicate(sig, cleaned, threshold=near_duplicate_threshold)
            if dup_id is not None:
                if skip_duplicates:
                    return None, "skipped_near_duplicate"
                raise DuplicateDocumentError(
                    f"Near-duplicate of existing document {dup_id!r} (threshold={near_duplicate_threshold})."
                )

        resolved_doc_id = (doc_id or self._generate_doc_id(source_name, content_hash)).strip()
        if not resolved_doc_id:
            raise ValueError("doc_id must be non-empty.")

        resolved_subject = (subject or "").strip().lower() or classify_subject(cleaned, title=title)
        resolved_category = resolve_category_id(category_id or resolved_subject)
        resolved_title = title.strip() or infer_topic(cleaned)
        resolved_topic = (topic or "").strip() or infer_topic(cleaned, title=title)
        meta_dict = dict(metadata) if metadata else {}
        resolved_author = (author_publisher or str(meta_dict.get("author") or meta_dict.get("publisher") or "")).strip()
        resolved_pub_date = (publication_date or str(meta_dict.get("publication_date") or meta_dict.get("date") or "")).strip()
        resolved_quality = _infer_source_quality_score(
            validated_license,
            source_url.strip(),
            attribution.strip(),
            author_publisher=resolved_author,
            publication_date=resolved_pub_date,
            explicit_score=source_quality_score,
        )
        freshness = _compute_freshness_status(resolved_pub_date)

        chunks_raw = chunk_text(
            cleaned,
            target_chars=target_chunk_chars,
            overlap_chars=overlap_chunk_chars,
            default_heading=resolved_title if title.strip() else "",
        )
        now = _utc_now_iso()
        word_count = len(_WORD_RE.findall(cleaned))
        char_count = len(cleaned)
        meta_json = json.dumps(meta_dict, ensure_ascii=False)

        with self._conn:
            # Ensure custom category exists if explicitly supplied
            cur.execute(
                """
                INSERT OR IGNORE INTO knowledge_categories (
                    category_id, display_name, description, parent_category, keywords_json, created_at_utc
                ) VALUES (?, ?, '', NULL, '[]', ?)
                """,
                (resolved_category, resolved_category.replace("_", " ").title(), now),
            )
            cur.execute(
                """
                INSERT INTO documents (
                    doc_id, title, subject, category_id, topic, source_name,
                    author_publisher, publication_date, source_url, license,
                    attribution, language, version, source_quality_score, freshness_status,
                    content_sha256, minhash_json, raw_text, word_count, char_count,
                    chunk_count, metadata_json, file_path, import_date_utc,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_doc_id,
                    resolved_title,
                    resolved_subject,
                    resolved_category,
                    resolved_topic,
                    source_name.strip(),
                    resolved_author,
                    resolved_pub_date,
                    source_url.strip(),
                    validated_license,
                    attribution.strip(),
                    language.strip() or "en",
                    version.strip() or "1.0",
                    resolved_quality,
                    freshness,
                    content_hash,
                    json.dumps(sig),
                    cleaned,
                    word_count,
                    char_count,
                    len(chunks_raw),
                    meta_json,
                    file_path,
                    now,
                    now,
                    now,
                ),
            )
            for idx, ch in enumerate(chunks_raw):
                chunk_id = f"{resolved_doc_id}#c{idx:04d}"
                cur.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, chunk_index, heading, text, char_start, char_end,
                        word_count, content_sha256, subject, topic, source_name, license, attribution
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        resolved_doc_id,
                        idx,
                        ch["heading"],
                        ch["text"],
                        ch["char_start"],
                        ch["char_end"],
                        ch["word_count"],
                        ch["content_sha256"],
                        resolved_subject,
                        resolved_topic,
                        source_name.strip(),
                        validated_license,
                        attribution.strip(),
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO chunks_fts (
                        chunk_id, doc_id, title, subject, topic, heading, text, source_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        resolved_doc_id,
                        resolved_title,
                        resolved_subject,
                        resolved_topic,
                        ch["heading"],
                        ch["text"],
                        source_name.strip(),
                    ),
                )
            self._index_entities_and_relations(cur, resolved_doc_id, resolved_title, resolved_subject, cleaned)

        doc = self.get_document(resolved_doc_id)
        return doc, "added"

    def update_document(
        self,
        doc_id: str,
        *,
        text: Optional[str] = None,
        title: Optional[str] = None,
        subject: Optional[str] = None,
        topic: Optional[str] = None,
        license: Optional[str] = None,
        attribution: Optional[str] = None,
        source_url: Optional[str] = None,
        version: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        target_chunk_chars: int = 750,
        overlap_chunk_chars: int = 120,
    ) -> KnowledgeDocument:
        """Atomically update a document, re-chunk its passages, and rebuild its FTS5 entries."""
        existing = self.get_document(doc_id)
        if existing is None:
            raise KeyError(f"Document {doc_id!r} not found.")

        new_text = existing.raw_text if text is None else (_clean_knowledge_text(text) or "")
        if not new_text:
            raise KnowledgeIngestionError("Updated document text cannot be empty or corrupted.")

        new_hash = normalize_content_hash(new_text)
        cur = self._conn.cursor()
        dup = cur.execute(
            "SELECT doc_id FROM documents WHERE content_sha256 = ? AND doc_id != ?",
            (new_hash, doc_id),
        ).fetchone()
        if dup:
            raise DuplicateDocumentError(
                f"Updated text duplicates existing document {dup['doc_id']!r}."
            )

        new_license = (
            _validate_license_strict(license, source_name=existing.source_name)
            if license is not None
            else existing.license
        )
        new_title = title.strip() if title is not None else existing.title
        new_subject = (
            subject.strip().lower()
            if subject is not None
            else existing.subject
        )
        new_topic = topic.strip() if topic is not None else existing.topic
        new_attr = attribution.strip() if attribution is not None else existing.attribution
        if not new_attr:
            raise KnowledgeLicenseError("attribution must be non-empty.")
        new_url = source_url.strip() if source_url is not None else existing.source_url
        new_ver = version.strip() if version is not None else existing.version
        new_meta = metadata if metadata is not None else existing.metadata

        shingles = _extract_shingles(new_text, shingle_size=5)
        sig = _compute_minhash_sig(shingles, num_perm=32) if len(shingles) >= 8 else []
        chunks_raw = chunk_text(
            new_text,
            target_chars=target_chunk_chars,
            overlap_chars=overlap_chunk_chars,
            default_heading=new_title,
        )
        now = _utc_now_iso()

        with self._conn:
            cur.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            cur.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur.execute(
                """
                UPDATE documents
                SET title = ?, subject = ?, topic = ?, source_url = ?, license = ?,
                    attribution = ?, version = ?, content_sha256 = ?, minhash_json = ?,
                    raw_text = ?, word_count = ?, char_count = ?, chunk_count = ?,
                    metadata_json = ?, updated_at_utc = ?
                WHERE doc_id = ?
                """,
                (
                    new_title,
                    new_subject,
                    new_topic,
                    new_url,
                    new_license,
                    new_attr,
                    new_ver,
                    new_hash,
                    json.dumps(sig),
                    new_text,
                    len(_WORD_RE.findall(new_text)),
                    len(new_text),
                    len(chunks_raw),
                    json.dumps(new_meta, ensure_ascii=False),
                    now,
                    doc_id,
                ),
            )
            for idx, ch in enumerate(chunks_raw):
                chunk_id = f"{doc_id}#c{idx:04d}"
                cur.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, chunk_index, heading, text, char_start, char_end,
                        word_count, content_sha256, subject, topic, source_name, license, attribution
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        doc_id,
                        idx,
                        ch["heading"],
                        ch["text"],
                        ch["char_start"],
                        ch["char_end"],
                        ch["word_count"],
                        ch["content_sha256"],
                        new_subject,
                        new_topic,
                        existing.source_name,
                        new_license,
                        new_attr,
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO chunks_fts (
                        chunk_id, doc_id, title, subject, topic, heading, text, source_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        doc_id,
                        new_title,
                        new_subject,
                        new_topic,
                        ch["heading"],
                        ch["text"],
                        existing.source_name,
                    ),
                )
            cur.execute(
                "UPDATE documents SET category_id = ? WHERE doc_id = ?",
                (resolve_category_id(new_subject), doc_id),
            )
            self._index_entities_and_relations(cur, doc_id, new_title, new_subject, new_text)

        updated = self.get_document(doc_id)
        assert updated is not None
        return updated

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document, cascade its chunks, and remove its FTS5 index entries."""
        cur = self._conn.cursor()
        with self._conn:
            cur.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            res = cur.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return res.rowcount > 0

    def _row_to_document(self, row: sqlite3.Row) -> KnowledgeDocument:
        try:
            meta = json.loads(row["metadata_json"])
        except Exception:
            meta = {}
        keys = row.keys()
        return KnowledgeDocument(
            doc_id=row["doc_id"],
            title=row["title"],
            subject=row["subject"],
            topic=row["topic"],
            source_name=row["source_name"],
            source_url=row["source_url"],
            license=row["license"],
            attribution=row["attribution"],
            language=row["language"],
            version=row["version"],
            content_sha256=row["content_sha256"],
            raw_text=row["raw_text"],
            word_count=int(row["word_count"]),
            char_count=int(row["char_count"]),
            chunk_count=int(row["chunk_count"]),
            metadata=meta if isinstance(meta, dict) else {},
            file_path=row["file_path"],
            created_at_utc=row["created_at_utc"],
            updated_at_utc=row["updated_at_utc"],
            category_id=row["category_id"] if "category_id" in keys else resolve_category_id(row["subject"]),
            author_publisher=row["author_publisher"] if "author_publisher" in keys else "",
            publication_date=row["publication_date"] if "publication_date" in keys else "",
            source_quality_score=float(row["source_quality_score"]) if "source_quality_score" in keys else 0.75,
            freshness_status=row["freshness_status"] if "freshness_status" in keys else "undated",
            import_date_utc=row["import_date_utc"] if "import_date_utc" in keys else row["created_at_utc"],
        )

    def get_document(self, doc_id: str) -> Optional[KnowledgeDocument]:
        row = self._conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_chunks(self, doc_id: str) -> List[KnowledgeChunk]:
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC", (doc_id,)
        ).fetchall()
        return [
            KnowledgeChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                chunk_index=int(r["chunk_index"]),
                heading=r["heading"],
                text=r["text"],
                char_start=int(r["char_start"]),
                char_end=int(r["char_end"]),
                word_count=int(r["word_count"]),
                content_sha256=r["content_sha256"],
                subject=r["subject"],
                topic=r["topic"],
                source_name=r["source_name"],
                license=r["license"],
                attribution=r["attribution"],
            )
            for r in rows
        ]

    def list_documents(
        self,
        *,
        subject: Optional[str] = None,
        category_id: Optional[str] = None,
        source_name: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[KnowledgeDocument]:
        clauses: List[str] = []
        params: List[Any] = []
        if subject:
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(subject.strip())
        if category_id:
            clauses.append("LOWER(category_id) = LOWER(?)")
            params.append(resolve_category_id(category_id))
        if source_name:
            clauses.append("source_name = ?")
            params.append(source_name.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([max(1, int(limit)), max(0, int(offset))])
        rows = self._conn.execute(
            f"SELECT * FROM documents {where} ORDER BY created_at_utc DESC, doc_id ASC LIMIT ? OFFSET ?",
            params,
        ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def log_ingestion(
        self,
        *,
        source_name: str,
        file_path: Optional[str],
        file_format: Optional[str],
        license: str,
        records_read: int,
        documents_added: int,
        duplicates_skipped: int,
        errors: int,
        notes: str = "",
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO ingestion_log (
                    timestamp_utc, source_name, file_path, file_format, license,
                    records_read, documents_added, duplicates_skipped, errors, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now_iso(),
                    source_name,
                    file_path,
                    file_format,
                    license,
                    int(records_read),
                    int(documents_added),
                    int(duplicates_skipped),
                    int(errors),
                    notes,
                ),
            )

    def get_stats(self) -> Dict[str, Any]:
        doc_count = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        fts_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
        total_words = int(
            self._conn.execute("SELECT COALESCE(SUM(word_count), 0) FROM documents").fetchone()[0]
        )
        subjects = {
            r["subject"]: int(r["cnt"])
            for r in self._conn.execute(
                "SELECT subject, COUNT(*) AS cnt FROM documents GROUP BY subject ORDER BY cnt DESC, subject ASC"
            ).fetchall()
        }
        sources = {
            r["source_name"]: int(r["cnt"])
            for r in self._conn.execute(
                "SELECT source_name, COUNT(*) AS cnt FROM documents GROUP BY source_name ORDER BY cnt DESC, source_name ASC"
            ).fetchall()
        }
        licenses = {
            r["license"]: int(r["cnt"])
            for r in self._conn.execute(
                "SELECT license, COUNT(*) AS cnt FROM documents GROUP BY license ORDER BY cnt DESC, license ASC"
            ).fetchall()
        }
        categories = {
            r["category_id"]: int(r["cnt"])
            for r in self._conn.execute(
                "SELECT category_id, COUNT(*) AS cnt FROM documents GROUP BY category_id ORDER BY cnt DESC, category_id ASC"
            ).fetchall()
        }
        registered_category_count = int(
            self._conn.execute("SELECT COUNT(*) FROM knowledge_categories").fetchone()[0]
        )
        entity_count = int(self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0])
        relation_count = int(self._conn.execute("SELECT COUNT(*) FROM topic_relations").fetchone()[0])
        size_bytes = self.db_path.stat().st_size if (not self._is_memory and self.db_path.is_file()) else 0
        schema_ver_row = self._conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        return {
            "db_path": str(self.db_path),
            "schema_version": schema_ver_row[0] if schema_ver_row else SCHEMA_VERSION,
            "document_count": doc_count,
            "chunk_count": chunk_count,
            "fts_row_count": fts_count,
            "fts_in_sync": chunk_count == fts_count,
            "total_words": total_words,
            "registered_category_count": registered_category_count,
            "entity_count": entity_count,
            "relation_count": relation_count,
            "categories": categories,
            "subjects": subjects,
            "sources": sources,
            "licenses": licenses,
            "db_size_bytes": size_bytes,
            "wal_enabled": self._enable_wal,
        }

    def get_entities(
        self,
        *,
        entity_type: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Return top locally extracted entities stored in the database."""
        if entity_type:
            rows = self._conn.execute(
                "SELECT name, normalized_name, entity_type, frequency FROM entities "
                "WHERE entity_type = ? ORDER BY frequency DESC, name ASC LIMIT ?",
                (entity_type.strip(), max(1, int(limit))),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT name, normalized_name, entity_type, frequency FROM entities "
                "ORDER BY frequency DESC, name ASC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "name": r["name"],
                "normalized_name": r["normalized_name"],
                "entity_type": r["entity_type"],
                "frequency": int(r["frequency"]),
            }
            for r in rows
        ]

    def get_entity_graph(self, entity_name: str, limit: int = 20) -> Dict[str, Any]:
        """Return documents and related concepts connected to an extracted entity."""
        norm = entity_name.strip().lower()
        doc_rows = self._conn.execute(
            """
            SELECT d.doc_id, d.title, d.category_id, d.subject, d.source_name, de.mentions
            FROM entities e
            JOIN document_entities de ON de.entity_id = e.entity_id
            JOIN documents d ON d.doc_id = de.doc_id
            WHERE e.normalized_name = ? OR e.normalized_name LIKE ?
            ORDER BY de.mentions DESC, d.title ASC
            LIMIT ?
            """,
            (norm, f"%{norm}%", max(1, int(limit))),
        ).fetchall()
        docs = [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "category_id": r["category_id"],
                "subject": r["subject"],
                "source_name": r["source_name"],
                "mentions": int(r["mentions"]),
            }
            for r in doc_rows
        ]
        related = self.get_related_topics(entity_name, limit=min(10, limit))
        return {"entity": entity_name, "documents": docs, "related_topics": related}

    def get_related_topics(
        self,
        topic_or_query: str,
        limit: int = 10,
        *,
        evidence_doc_ids: Optional[Sequence[str]] = None,
        min_weight: float = 0.45,
    ) -> List[Dict[str, Any]]:
        """Discover genuinely related topics from `topic_relations`.

        Uses exact normalized concept matching (no loose LIKE substring matching that
        previously mapped 'science' -> 'earth_science' -> unrelated geology terms) and
        filters out filler adjectives, internal underscore keys, and weak relations.
        When `evidence_doc_ids` is supplied, restricts relationships to supporting
        evidence documents so unrelated corpus terms cannot leak in.
        """
        terms = [t for t in _query_terms(topic_or_query) if len(t) >= 3]
        if not terms:
            return []
        doc_id_set = [str(d) for d in evidence_doc_ids if str(d).strip()] if evidence_doc_ids is not None else None
        if doc_id_set is not None and not doc_id_set:
            return []

        agg: Dict[str, Dict[str, Any]] = {}
        query_set = set(terms)
        query_stems = {_stem_light(t) for t in terms}

        for term in terms[:6]:
            stem = _stem_light(term)
            params: List[Any] = [term, term, stem, stem, float(min_weight)]
            doc_clause = ""
            if doc_id_set:
                ph = ",".join("?" for _ in doc_id_set)
                doc_clause = f"AND r.doc_id IN ({ph})"
                params.extend(doc_id_set)
            rows = self._conn.execute(
                f"""
                SELECT r.source_term, r.relation, r.target_term, r.weight, r.doc_id,
                       d.source_quality_score
                FROM topic_relations r
                JOIN documents d ON d.doc_id = r.doc_id
                WHERE (r.source_term = ? OR r.target_term = ? OR r.source_term = ? OR r.target_term = ?)
                  AND r.weight >= ?
                  AND r.relation != 'in_domain'
                  {doc_clause}
                ORDER BY r.weight DESC, d.source_quality_score DESC
                LIMIT 80
                """,
                params,
            ).fetchall()
            for r in rows:
                s = str(r["source_term"]).strip().lower()
                t = str(r["target_term"]).strip().lower()
                rel = str(r["relation"])
                w = float(r["weight"])
                qual = float(r["source_quality_score"]) if r["source_quality_score"] is not None else 0.7
                candidates: List[str] = []
                if s == term or s == stem:
                    candidates.append(t)
                if t == term or t == stem:
                    candidates.append(s)
                for cand in candidates:
                    if not _is_valid_topic_term(cand):
                        continue
                    cand_toks = cand.split()
                    if cand in query_set or all(_stem_light(ct) in query_stems for ct in cand_toks):
                        continue
                    rel_bonus = 1.25 if rel in ("is_a", "part_of", "causes", "used_for", "written_by") else 1.0
                    edge_score = w * rel_bonus * (0.6 + 0.4 * qual)
                    slot = agg.get(cand)
                    if slot is None:
                        agg[cand] = {
                            "topic": cand,
                            "score": edge_score,
                            "relations": {rel},
                            "doc_ids": {r["doc_id"]},
                        }
                    else:
                        slot["score"] += edge_score * 0.65
                        slot["relations"].add(rel)
                        slot["doc_ids"].add(r["doc_id"])

        # Require either strong direct relation or evidence-document support
        ranked = sorted(
            (v for v in agg.values() if v["score"] >= 0.45),
            key=lambda x: (-x["score"], -len(x["doc_ids"]), x["topic"]),
        )
        return [
            {
                "topic": item["topic"],
                "score": round(item["score"], 3),
                "relations": sorted(item["relations"]),
                "supporting_doc_count": len(item["doc_ids"]),
            }
            for item in ranked[: max(1, int(limit))]
        ]

    def audit_duplicates(self) -> Dict[str, Any]:
        """Inspect the store for duplicate SHA-256 hashes or duplicate normalized chunk text."""
        dup_doc_hashes = self._conn.execute(
            "SELECT content_sha256, COUNT(*) AS cnt FROM documents GROUP BY content_sha256 HAVING cnt > 1"
        ).fetchall()
        dup_chunks = self._conn.execute(
            "SELECT content_sha256, COUNT(*) AS cnt FROM chunks GROUP BY content_sha256 HAVING cnt > 1"
        ).fetchall()
        return {
            "duplicate_document_hashes": [
                {"content_sha256": r["content_sha256"], "count": int(r["cnt"])} for r in dup_doc_hashes
            ],
            "duplicate_chunk_hashes": len(dup_chunks),
            "clean": len(dup_doc_hashes) == 0,
        }

    def get_knowledge_coverage_report(
        self,
        expected_topics: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Generate a comprehensive knowledge coverage, freshness, quality, and gap report."""
        cats = self.list_categories(include_counts=True)
        populated = [c for c in cats if c.get("document_count", 0) > 0]
        empty_cats = [c for c in cats if c.get("document_count", 0) == 0]
        freshness_counts = {
            r["freshness_status"]: int(r["cnt"])
            for r in self._conn.execute(
                "SELECT freshness_status, COUNT(*) AS cnt FROM documents GROUP BY freshness_status"
            ).fetchall()
        }
        quality_row = self._conn.execute(
            "SELECT AVG(source_quality_score), MIN(source_quality_score), MAX(source_quality_score) FROM documents"
        ).fetchone()
        avg_q = round(float(quality_row[0]), 3) if quality_row and quality_row[0] is not None else 0.0
        min_q = round(float(quality_row[1]), 3) if quality_row and quality_row[1] is not None else 0.0
        max_q = round(float(quality_row[2]), 3) if quality_row and quality_row[2] is not None else 0.0

        missing_expected_topics: List[str] = []
        covered_expected_topics: List[str] = []
        if expected_topics:
            retriever = KnowledgeRetriever(self)
            for topic in expected_topics:
                q_terms = _query_terms(str(topic))
                hits = retriever.search(str(topic), top_k=1)
                if hits and q_terms:
                    term_cov = len(hits[0].matched_terms) / float(len(q_terms))
                    if hits[0].combined_score >= 0.45 and term_cov >= 0.60:
                        covered_expected_topics.append(str(topic))
                    else:
                        missing_expected_topics.append(str(topic))
                else:
                    missing_expected_topics.append(str(topic))

        stats = self.get_stats()
        return {
            "schema_version": stats["schema_version"],
            "document_count": stats["document_count"],
            "chunk_count": stats["chunk_count"],
            "total_words": stats["total_words"],
            "entity_count": stats["entity_count"],
            "relation_count": stats["relation_count"],
            "registered_categories": len(cats),
            "populated_categories": len(populated),
            "coverage_ratio": round(len(populated) / float(max(1, len(cats))), 3),
            "empty_categories": [
                {"category_id": c["category_id"], "display_name": c["display_name"]}
                for c in empty_cats
            ],
            "category_breakdown": [
                {
                    "category_id": c["category_id"],
                    "display_name": c["display_name"],
                    "document_count": c.get("document_count", 0),
                }
                for c in sorted(cats, key=lambda x: (-x.get("document_count", 0), x["category_id"]))
            ],
            "freshness_breakdown": freshness_counts,
            "source_quality": {"mean": avg_q, "min": min_q, "max": max_q},
            "duplicate_audit": self.audit_duplicates(),
            "covered_expected_topics": covered_expected_topics,
            "missing_expected_topics": missing_expected_topics,
        }

    def check_integrity(self) -> Dict[str, Any]:
        """Run SQLite PRAGMA integrity_check, foreign key check, and FTS5 parity audit."""
        integrity_rows = [r[0] for r in self._conn.execute("PRAGMA integrity_check;").fetchall()]
        fk_rows = [tuple(r) for r in self._conn.execute("PRAGMA foreign_key_check;").fetchall()]
        chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        fts_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
        orphan_fts = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)"
            ).fetchone()[0]
        )
        missing_fts = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks_fts)"
            ).fetchone()[0]
        )
        ok = (
            integrity_rows == ["ok"]
            and not fk_rows
            and chunk_count == fts_count
            and orphan_fts == 0
            and missing_fts == 0
        )
        return {
            "ok": ok,
            "db_path": str(self.db_path),
            "sqlite_integrity": integrity_rows,
            "foreign_key_errors": fk_rows,
            "chunk_count": chunk_count,
            "fts_row_count": fts_count,
            "orphan_fts_rows": orphan_fts,
            "missing_fts_rows": missing_fts,
            "checked_at_utc": _utc_now_iso(),
        }

    def rebuild_fts_index(self) -> int:
        """Rebuild the FTS5 table cleanly from the authoritative documents & chunks tables."""
        with self._conn:
            self._conn.execute("DELETE FROM chunks_fts")
            rows = self._conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, d.title, c.subject, c.topic, c.heading, c.text, c.source_name
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                ORDER BY c.doc_id, c.chunk_index
                """
            ).fetchall()
            self._conn.executemany(
                """
                INSERT INTO chunks_fts (
                    chunk_id, doc_id, title, subject, topic, heading, text, source_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [tuple(r) for r in rows],
            )
            self._conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize');")
        return len(rows)

    def backup(self, dest_path: Union[str, Path]) -> Dict[str, Any]:
        """Create a consistent SQLite online backup with SHA-256 verification manifest."""
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_name(f".{target.name}.tmp")
        if tmp_target.exists():
            tmp_target.unlink()

        dest_conn = sqlite3.connect(str(tmp_target))
        try:
            self._conn.backup(dest_conn)
            dest_conn.commit()
            check_res = [r[0] for r in dest_conn.execute("PRAGMA integrity_check;").fetchall()]
            if check_res != ["ok"]:
                raise KnowledgeError(f"Backup integrity check failed: {check_res}")
        finally:
            dest_conn.close()

        tmp_target.replace(target)
        sha256 = _compute_file_sha256(target)
        manifest = {
            "backup_path": str(target),
            "source_db_path": str(self.db_path),
            "sha256": sha256,
            "size_bytes": target.stat().st_size,
            "schema_version": SCHEMA_VERSION,
            "document_count": self.get_stats()["document_count"],
            "created_at_utc": _utc_now_iso(),
        }
        manifest_path = target.with_suffix(target.suffix + ".manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return {**manifest, "manifest_path": str(manifest_path)}

    @staticmethod
    def restore(backup_path: Union[str, Path], dest_path: Union[str, Path], verify_manifest: bool = True) -> Dict[str, Any]:
        """Verify and atomically restore a SQLite backup to `dest_path`."""
        src = Path(backup_path)
        if not src.is_file():
            raise FileNotFoundError(f"Backup file not found: {src}")

        manifest_path = src.with_suffix(src.suffix + ".manifest.json")
        if verify_manifest and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = str(manifest.get("sha256", "")).lower()
            actual = _compute_file_sha256(src).lower()
            if expected and actual != expected:
                raise KnowledgeError(
                    f"Backup checksum mismatch for {src}: expected {expected}, got {actual}."
                )

        # Verify SQLite structural integrity before overwriting target
        probe_conn = sqlite3.connect(str(src))
        try:
            check_res = [r[0] for r in probe_conn.execute("PRAGMA integrity_check;").fetchall()]
            if check_res != ["ok"]:
                raise KnowledgeError(f"Refusing to restore corrupt backup {src}: {check_res}")
            target = Path(dest_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_target = target.with_name(f".{target.name}.restore.tmp")
            if tmp_target.exists():
                tmp_target.unlink()
            dest_conn = sqlite3.connect(str(tmp_target))
            try:
                probe_conn.backup(dest_conn)
                dest_conn.commit()
            finally:
                dest_conn.close()
            # Clean stale WAL/SHM files next to target before atomic replace
            for suffix in ("-wal", "-shm"):
                side = Path(str(target) + suffix)
                if side.exists():
                    side.unlink()
            tmp_target.replace(target)
        finally:
            probe_conn.close()

        with KnowledgeDatabase(target) as restored_db:
            report = restored_db.check_integrity()
            stats = restored_db.get_stats()
        return {
            "restored_to": str(target),
            "source_backup": str(src),
            "integrity": report,
            "stats": stats,
        }


# ---------------------------------------------------------------------------
# PDF extraction (optional pypdf/PyPDF2/fitz + built-in pure-Python fallback)
# ---------------------------------------------------------------------------

def _decode_pdf_literal_string(raw: bytes) -> str:
    """Decode a PDF literal string inside (...) handling common escape sequences."""
    out = bytearray()
    i = 0
    n = len(raw)
    escapes = {b"n": 10, b"r": 13, b"t": 9, b"b": 8, b"f": 12, b"(": 40, b")": 41, b"\\": 92}
    while i < n:
        ch = raw[i : i + 1]
        if ch == b"\\" and i + 1 < n:
            nxt = raw[i + 1 : i + 2]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if nxt in (b"\r", b"\n"):
                i += 2
                if nxt == b"\r" and i < n and raw[i : i + 1] == b"\n":
                    i += 1
                continue
            if b"0" <= nxt <= b"7":
                oct_digits = raw[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
        out.extend(ch)
        i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="replace")


def _extract_pdf_text_operators(content: bytes) -> List[str]:
    """Extract text runs from PDF content stream operators (Tj, TJ, ', \")."""
    chunks: List[str] = []
    # 1. Parenthesized literal strings followed by Tj / ' / "
    for match in re.finditer(rb"\(((?:\\.|[^\\()])*)\)\s*(?:Tj|'|\")(?=\s|$)", content):
        decoded = _decode_pdf_literal_string(match.group(1)).strip()
        if decoded:
            chunks.append(decoded)
    # 2. Arrays followed by TJ
    for arr_match in re.finditer(rb"\[(.*?)\]\s*TJ", content, flags=re.DOTALL):
        arr_body = arr_match.group(1)
        parts: List[str] = []
        for elem in re.finditer(rb"\(((?:\\.|[^\\()])*)\)|(-?\d+(?:\.\d+)?)", arr_body):
            if elem.group(1) is not None:
                parts.append(_decode_pdf_literal_string(elem.group(1)))
            elif elem.group(2) is not None:
                try:
                    if float(elem.group(2)) < -180:
                        parts.append(" ")
                except ValueError:
                    pass
        joined = "".join(parts).strip()
        if joined:
            chunks.append(joined)
    return chunks


def extract_text_from_pdf(path: Union[str, Path]) -> str:
    """Extract text from supported non-encrypted text-based PDF files.

    Uses `pypdf`, `PyPDF2`, or `fitz` when installed, and falls back cleanly to a
    lightweight pure-Python FlateDecode/PDF text-operator parser for minimal or
    non-standard unencrypted text PDFs. Encrypted, invalid-header, or scanned
    image-only PDFs raise `KnowledgeIngestionError` with a clear diagnostic message.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise KnowledgeIngestionError(f"PDF file not found: {pdf_path}")

    raw_bytes = pdf_path.read_bytes()
    if not raw_bytes.startswith(b"%PDF"):
        raise KnowledgeIngestionError(f"File {pdf_path} does not have a valid %PDF header.")

    if re.search(rb"/Encrypt\b", raw_bytes):
        raise KnowledgeIngestionError(f"PDF {pdf_path} is encrypted and cannot be ingested.")

    # Optional third-party libraries if available in runtime
    lib_errors: List[str] = []
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(pdf_path))
            if getattr(reader, "is_encrypted", False):
                raise KnowledgeIngestionError(f"PDF {pdf_path} is encrypted and cannot be ingested.")
            pages_text = [p.extract_text() or "" for p in reader.pages]
            combined = "\n\n".join(t.strip() for t in pages_text if t.strip())
            if combined:
                return combined
        except KnowledgeIngestionError:
            raise
        except ImportError:
            continue
        except Exception as exc:
            # Record parser error and continue to next backend / pure-Python fallback
            lib_errors.append(f"{mod_name}: {exc}")
            continue

    try:
        fitz_mod = __import__("fitz")
        with fitz_mod.open(str(pdf_path)) as doc:
            if getattr(doc, "is_encrypted", False):
                raise KnowledgeIngestionError(f"PDF {pdf_path} is encrypted and cannot be ingested.")
            combined = "\n\n".join(page.get_text("text").strip() for page in doc if page.get_text("text").strip())
            if combined:
                return combined
    except KnowledgeIngestionError:
        raise
    except ImportError:
        pass
    except Exception as exc:
        lib_errors.append(f"fitz: {exc}")

    # Pure-Python stdlib fallback for uncompressed and FlateDecode text-based PDFs
    extracted: List[str] = []
    for stream_match in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", raw_bytes, flags=re.DOTALL):
        payload = stream_match.group(1)
        header_window = raw_bytes[max(0, stream_match.start() - 256) : stream_match.start()]
        data = payload
        if b"/FlateDecode" in header_window or b"/Fl " in header_window:
            try:
                data = zlib.decompress(payload)
            except zlib.error:
                # Retry after stripping a single trailing CR/LF if present
                try:
                    data = zlib.decompress(payload.rstrip(b"\r\n"))
                except zlib.error:
                    continue
        if b"BT" in data and (b"Tj" in data or b"TJ" in data):
            extracted.extend(_extract_pdf_text_operators(data))

    if not extracted:
        detail = f" (parser errors: {'; '.join(lib_errors)})" if lib_errors else ""
        raise KnowledgeIngestionError(
            f"No extractable text found in PDF {pdf_path}{detail}. "
            "Scanned/image-only PDFs or unsupported stream encodings require OCR or pypdf."
        )

    return "\n".join(extracted).strip()


# ---------------------------------------------------------------------------
# Multi-format ingestion (TXT, Markdown, JSON, JSONL, CSV, PDF)
# ---------------------------------------------------------------------------

SUPPORTED_INGEST_EXTENSIONS = (".txt", ".text", ".md", ".markdown", ".json", ".jsonl", ".ndjson", ".csv", ".pdf")


def _extract_markdown_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line.strip())
        if m:
            return m.group(1).strip()
    return fallback


def extract_records_from_file(
    input_path: Union[str, Path],
    *,
    file_format: Optional[str] = None,
    text_field: str = "text",
    title_field: str = "title",
    subject_field: str = "subject",
    topic_field: str = "topic",
    license_field: str = "license",
    txt_mode: str = "document",
) -> Tuple[str, List[Dict[str, Any]]]:
    """Read normalized candidate document records from TXT/MD/JSON/JSONL/CSV/PDF."""
    src_path = Path(input_path)
    if not src_path.is_file():
        raise KnowledgeIngestionError(f"Input file not found: {src_path}")

    ext = (file_format or src_path.suffix).lower().lstrip(".")
    records: List[Dict[str, Any]] = []

    if ext in ("txt", "text"):
        raw = src_path.read_text(encoding="utf-8", errors="replace")
        if txt_mode == "paragraphs":
            paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
            for i, para in enumerate(paras, 1):
                records.append({"text": para, "title": f"{src_path.stem} (Part {i})", "metadata": {}})
        elif txt_mode == "lines":
            for i, line in enumerate(raw.splitlines(), 1):
                if line.strip():
                    records.append({"text": line.strip(), "title": f"{src_path.stem} (Line {i})", "metadata": {}})
        else:
            if raw.strip():
                records.append({"text": raw, "title": src_path.stem.replace("_", " ").title(), "metadata": {}})
        return "txt", records

    if ext in ("md", "markdown"):
        raw = src_path.read_text(encoding="utf-8", errors="replace")
        title = _extract_markdown_title(raw, src_path.stem.replace("_", " ").title())
        if raw.strip():
            records.append({"text": raw, "title": title, "metadata": {"format": "markdown"}})
        return "markdown", records

    if ext == "pdf":
        text = extract_text_from_pdf(src_path)
        records.append(
            {
                "text": text,
                "title": src_path.stem.replace("_", " ").title(),
                "metadata": {"format": "pdf"},
            }
        )
        return "pdf", records

    def _dict_to_rec(obj: Dict[str, Any], idx: int) -> Dict[str, Any]:
        txt = obj.get(text_field)
        if not isinstance(txt, str) or not txt.strip():
            raise KnowledgeIngestionError(f"Record #{idx} missing non-empty string field {text_field!r}.")
        subj = obj.get(subject_field) or obj.get("domain")
        top = obj.get(topic_field) or obj.get("category")
        extra_meta = {
            k: v for k, v in obj.items()
            if k not in {text_field, title_field, subject_field, topic_field, license_field, "doc_id"}
        }
        return {
            "doc_id": obj.get("doc_id"),
            "text": txt,
            "title": str(obj.get(title_field) or "").strip(),
            "subject": str(subj).strip() if subj else None,
            "category_id": str(obj.get("category_id")).strip() if obj.get("category_id") else None,
            "topic": str(top).strip() if top else None,
            "author_publisher": str(obj.get("author_publisher") or obj.get("author") or obj.get("publisher") or "").strip(),
            "publication_date": str(obj.get("publication_date") or obj.get("date") or "").strip(),
            "source_quality_score": float(obj["source_quality_score"]) if obj.get("source_quality_score") is not None else None,
            "license": str(obj.get(license_field)).strip() if obj.get(license_field) else None,
            "attribution": str(obj.get("attribution")).strip() if obj.get("attribution") else None,
            "source_url": str(obj.get("source_url")).strip() if obj.get("source_url") else None,
            "metadata": extra_meta,
        }

    if ext == "json":
        try:
            payload = json.loads(src_path.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise KnowledgeIngestionError(f"Invalid JSON in {src_path}: {exc}") from exc
        if isinstance(payload, list):
            for idx, item in enumerate(payload, 1):
                if isinstance(item, str):
                    records.append({"text": item, "title": f"{src_path.stem} #{idx}", "metadata": {}})
                elif isinstance(item, dict):
                    records.append(_dict_to_rec(item, idx))
                else:
                    raise KnowledgeIngestionError(f"JSON item #{idx} must be a string or object.")
        elif isinstance(payload, dict):
            records.append(_dict_to_rec(payload, 1))
        else:
            raise KnowledgeIngestionError(f"Unsupported JSON root type in {src_path}: {type(payload).__name__}.")
        return "json", records

    if ext in ("jsonl", "ndjson"):
        with src_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise KnowledgeIngestionError(f"Malformed JSONL in {src_path} line {line_no}: {exc}") from exc
                if isinstance(obj, str):
                    records.append({"text": obj, "title": f"{src_path.stem} #{line_no}", "metadata": {}})
                elif isinstance(obj, dict):
                    records.append(_dict_to_rec(obj, line_no))
                else:
                    raise KnowledgeIngestionError(f"JSONL line {line_no} must be a string or object.")
        return "jsonl", records

    if ext == "csv":
        with src_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or text_field not in reader.fieldnames:
                raise KnowledgeIngestionError(
                    f"CSV {src_path} missing required text column {text_field!r}; found {reader.fieldnames}."
                )
            for idx, row in enumerate(reader, 1):
                if not row.get(text_field, "").strip():
                    continue
                records.append(_dict_to_rec(row, idx))
        return "csv", records

    raise KnowledgeIngestionError(
        f"Unsupported format {ext!r} for {src_path}. Supported: {', '.join(SUPPORTED_INGEST_EXTENSIONS)}."
    )


def ingest_file(
    db: KnowledgeDatabase,
    input_path: Union[str, Path],
    *,
    source_name: str,
    license: str,
    attribution: str,
    source_url: Optional[str] = None,
    subject: Optional[str] = None,
    topic: Optional[str] = None,
    language: str = "en",
    version: str = "1.0",
    file_format: Optional[str] = None,
    text_field: str = "text",
    title_field: str = "title",
    subject_field: str = "subject",
    topic_field: str = "topic",
    txt_mode: str = "document",
    target_chunk_chars: int = 750,
    overlap_chunk_chars: int = 120,
    near_duplicate_threshold: Optional[float] = 0.85,
    skip_duplicates: bool = True,
    min_chars: int = 10,
) -> Dict[str, Any]:
    """Ingest a supported file into `KnowledgeDatabase` with strict licensing & provenance."""
    # Validate default license immediately so invalid licenses fail fast even on empty files.
    default_license = _validate_license_strict(license, source_name=source_name)
    src_path = Path(input_path).resolve()
    resolved_url = source_url or f"file://{src_path}"

    fmt, records = extract_records_from_file(
        src_path,
        file_format=file_format,
        text_field=text_field,
        title_field=title_field,
        subject_field=subject_field,
        topic_field=topic_field,
        txt_mode=txt_mode,
    )

    added_ids: List[str] = []
    skipped_exact = 0
    skipped_near = 0
    errors: List[str] = []

    for idx, rec in enumerate(records, 1):
        rec_license = rec.get("license") or default_license
        rec_attr = rec.get("attribution") or attribution
        rec_url = rec.get("source_url") or resolved_url
        try:
            doc, status = db.add_document(
                rec["text"],
                title=rec.get("title") or "",
                source_name=source_name,
                license=rec_license,
                attribution=rec_attr,
                source_url=rec_url,
                subject=rec.get("subject") or subject,
                category_id=rec.get("category_id"),
                topic=rec.get("topic") or topic,
                author_publisher=rec.get("author_publisher") or "",
                publication_date=rec.get("publication_date") or "",
                source_quality_score=rec.get("source_quality_score"),
                language=language,
                version=version,
                doc_id=rec.get("doc_id"),
                metadata=rec.get("metadata") or {},
                file_path=str(src_path),
                target_chunk_chars=target_chunk_chars,
                overlap_chunk_chars=overlap_chunk_chars,
                near_duplicate_threshold=near_duplicate_threshold,
                skip_duplicates=skip_duplicates,
                min_chars=min_chars,
            )
            if status == "added" and doc is not None:
                added_ids.append(doc.doc_id)
            elif status == "skipped_exact_duplicate":
                skipped_exact += 1
            elif status == "skipped_near_duplicate":
                skipped_near += 1
        except (KnowledgeLicenseError, DuplicateDocumentError):
            raise
        except Exception as exc:
            errors.append(f"record #{idx}: {exc}")

    db.log_ingestion(
        source_name=source_name,
        file_path=str(src_path),
        file_format=fmt,
        license=default_license,
        records_read=len(records),
        documents_added=len(added_ids),
        duplicates_skipped=skipped_exact + skipped_near,
        errors=len(errors),
    )
    return {
        "file_path": str(src_path),
        "format": fmt,
        "source_name": source_name,
        "license": default_license,
        "records_read": len(records),
        "documents_added": len(added_ids),
        "added_doc_ids": added_ids,
        "skipped_exact_duplicates": skipped_exact,
        "skipped_near_duplicates": skipped_near,
        "errors": errors,
    }


def incremental_ingest_file(
    db: KnowledgeDatabase,
    input_path: Union[str, Path],
    *,
    source_name: str,
    license: str,
    attribution: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Skip unchanged files using SHA-256 tracking; ingest only new or modified files."""
    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise KnowledgeIngestionError(f"Input file not found: {src_path}")
    file_sha = _compute_file_sha256(src_path)
    existing = db._conn.execute(
        "SELECT file_sha256, last_imported_utc FROM file_imports WHERE file_path = ?",
        (str(src_path),),
    ).fetchone()
    if existing and existing["file_sha256"] == file_sha:
        return {
            "file_path": str(src_path),
            "status": "skipped_unchanged",
            "file_sha256": file_sha,
            "last_imported_utc": existing["last_imported_utc"],
            "documents_added": 0,
            "skipped_exact_duplicates": 0,
            "skipped_near_duplicates": 0,
            "errors": [],
        }

    kwargs.setdefault("skip_duplicates", True)
    report = ingest_file(
        db,
        src_path,
        source_name=source_name,
        license=license,
        attribution=attribution,
        **kwargs,
    )
    now = _utc_now_iso()
    with db._conn:
        db._conn.execute(
            """
            INSERT OR REPLACE INTO file_imports (
                file_path, file_sha256, source_name, last_imported_utc, documents_added, duplicates_skipped
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(src_path),
                file_sha,
                source_name,
                now,
                int(report["documents_added"]),
                int(report["skipped_exact_duplicates"] + report["skipped_near_duplicates"]),
            ),
        )
    report["status"] = "imported"
    report["file_sha256"] = file_sha
    return report


def ingest_directory(
    db: KnowledgeDatabase,
    dir_path: Union[str, Path],
    *,
    source_name: str,
    license: str,
    attribution: str,
    subject: Optional[str] = None,
    recursive: bool = True,
    skip_duplicates: bool = True,
    txt_mode: str = "document",
) -> Dict[str, Any]:
    """Batch-ingest all supported documents inside a directory."""
    root = Path(dir_path)
    if not root.is_dir():
        raise KnowledgeIngestionError(f"Directory not found: {root}")
    pattern = "**/*" if recursive else "*"
    files = sorted(
        p for p in root.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_INGEST_EXTENSIONS
    )
    file_reports: List[Dict[str, Any]] = []
    total_added = 0
    total_skipped = 0
    total_errors = 0
    for f in files:
        try:
            rep = ingest_file(
                db,
                f,
                source_name=source_name,
                license=license,
                attribution=attribution,
                subject=subject,
                skip_duplicates=skip_duplicates,
                txt_mode=txt_mode,
            )
            file_reports.append(rep)
            total_added += rep["documents_added"]
            total_skipped += rep["skipped_exact_duplicates"] + rep["skipped_near_duplicates"]
            total_errors += len(rep["errors"])
        except Exception as exc:
            file_reports.append({"file_path": str(f), "documents_added": 0, "errors": [str(exc)]})
            total_errors += 1
    return {
        "directory": str(root),
        "files_discovered": len(files),
        "total_documents_added": total_added,
        "total_duplicates_skipped": total_skipped,
        "total_errors": total_errors,
        "files": file_reports,
    }


# ---------------------------------------------------------------------------
# Internal Information Retrieval (SQLite FTS5 BM25 + optional TF-IDF rerank)
# ---------------------------------------------------------------------------

def _make_snippet(text: str, query_terms: Sequence[str], max_chars: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    lower = cleaned.lower()
    first_hit = -1
    for term in query_terms:
        idx = lower.find(term)
        if idx != -1 and (first_hit == -1 or idx < first_hit):
            first_hit = idx
    if first_hit == -1:
        return cleaned[: max_chars - 3].rstrip() + "..."
    start = max(0, first_hit - max_chars // 3)
    end = min(len(cleaned), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(cleaned) else ""
    return prefix + cleaned[start:end].strip() + suffix


class KnowledgeRetriever:
    """Dual-stage local retriever: SQLite FTS5 BM25 + lightweight TF-IDF cosine reranking."""

    def __init__(self, db: KnowledgeDatabase) -> None:
        self.db = db

    def _compute_tfidf_scores(
        self,
        query: str,
        candidates: Sequence[sqlite3.Row],
        *,
        corpus_total_chunks: int,
    ) -> List[float]:
        q_toks = _tfidf_tokens(query)
        if not q_toks or not candidates:
            return [0.0 for _ in candidates]

        cand_toks = [
            _tfidf_tokens(f"{r['title']} {r['heading']} {r['subject']} {r['topic']} {r['text']}")
            for r in candidates
        ]
        # Compute document frequency over candidate pool (plus global fallback) for fast local IDF
        df: Counter[str] = Counter()
        for toks in cand_toks:
            for t in set(toks):
                df[t] += 1

        n_docs = max(len(candidates), 1)
        idf: Dict[str, float] = {}
        for t in set(q_toks):
            # Smooth IDF blending candidate discrimination with corpus awareness
            doc_freq = df.get(t, 0)
            idf[t] = math.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0
            if corpus_total_chunks > n_docs and doc_freq == 0:
                idf[t] *= 0.5

        q_tf = Counter(q_toks)
        q_vec = {t: (1.0 + math.log(cnt)) * idf.get(t, 1.0) for t, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores: List[float] = []
        for toks in cand_toks:
            if not toks:
                scores.append(0.0)
                continue
            d_tf = Counter(toks)
            dot = 0.0
            d_sq = 0.0
            for t, cnt in d_tf.items():
                weight = (1.0 + math.log(cnt)) * idf.get(t, 1.0)
                d_sq += weight * weight
                if t in q_vec:
                    dot += weight * q_vec[t]
            d_norm = math.sqrt(d_sq) or 1.0
            scores.append(dot / (q_norm * d_norm))
        return scores

    def _fetch_neighbors(self, doc_id: str, chunk_index: int) -> Tuple[Optional[str], Optional[str]]:
        before = self.db._conn.execute(
            "SELECT text FROM chunks WHERE doc_id = ? AND chunk_index = ?",
            (doc_id, chunk_index - 1),
        ).fetchone()
        after = self.db._conn.execute(
            "SELECT text FROM chunks WHERE doc_id = ? AND chunk_index = ?",
            (doc_id, chunk_index + 1),
        ).fetchone()
        return (before["text"] if before else None, after["text"] if after else None)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        subject: Optional[str] = None,
        subjects: Optional[Sequence[str]] = None,
        category_id: Optional[str] = None,
        category_ids: Optional[Sequence[str]] = None,
        preferred_categories: Optional[Sequence[str]] = None,
        preferred_subjects: Optional[Sequence[str]] = None,
        source_name: Optional[str] = None,
        doc_ids: Optional[Sequence[str]] = None,
        use_tfidf: bool = True,
        bm25_weight: float = 0.55,
        tfidf_weight: float = 0.45,
        candidate_pool_size: int = 40,
        dedup_threshold: float = 0.85,
        include_neighbors: bool = False,
        min_score: float = 0.0,
        max_chunks_per_doc: Optional[int] = None,
    ) -> List[RetrievedPassage]:
        """Search the SQLite FTS5 index with strict relevance validation and TF-IDF reranking.

        OR-based FTS5 matching is used strictly for candidate discovery, supplemented by
        exact-title discovery for definition/topic queries. Every candidate is then re-scored
        on uninflated BM25 saturation, TF-IDF similarity, exact body/title concept coverage
        (never counting accidental `subject` column stem hits as body evidence), phrase
        proximity, category relevance, and sentence-level definitional evidence.
        """
        if not isinstance(query, str) or not query.strip():
            return []
        original_query = query.strip()
        normalized_query, norm_notes = _normalize_query_text(original_query, self.db)
        query = normalized_query
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Explicit empty doc_ids list enforces strict isolation (zero documents permitted).
        if doc_ids is not None and len(doc_ids) == 0:
            return []

        def_target = _extract_definition_target(query)
        terms = _query_terms(def_target if def_target else query)
        if not terms:
            terms = _query_terms(query)
        escaped = [_escape_fts5_term(t) for t in terms]
        escaped = [e for e in escaped if e]
        if not escaped:
            return []

        base_filters: List[str] = []
        base_params: List[Any] = []

        if subject:
            base_filters.append("LOWER(c.subject) = LOWER(?)")
            base_params.append(subject.strip())
        elif subjects:
            sub_list = [s.strip().lower() for s in subjects if str(s).strip()]
            if sub_list:
                ph = ",".join("?" for _ in sub_list)
                base_filters.append(f"LOWER(c.subject) IN ({ph})")
                base_params.extend(sub_list)

        if category_id:
            base_filters.append("LOWER(d.category_id) = LOWER(?)")
            base_params.append(resolve_category_id(category_id))
        elif category_ids:
            cat_list = [resolve_category_id(c) for c in category_ids if str(c).strip()]
            if cat_list:
                ph = ",".join("?" for _ in cat_list)
                base_filters.append(f"LOWER(d.category_id) IN ({ph})")
                base_params.extend(cat_list)

        if source_name:
            base_filters.append("c.source_name = ?")
            base_params.append(source_name.strip())
        if doc_ids is not None:
            placeholders = ",".join("?" for _ in doc_ids)
            base_filters.append(f"c.doc_id IN ({placeholders})")
            base_params.extend(list(doc_ids))

        pref_cats = {resolve_category_id(c) for c in (preferred_categories or ()) if str(c).strip()}
        pref_subjs = {str(s).strip().lower() for s in (preferred_subjects or ()) if str(s).strip()}

        # Stage 1a: OR-based FTS5 candidate discovery
        fts_query = " OR ".join(escaped)
        filters = ["chunks_fts MATCH ?", *base_filters]
        params: List[Any] = [fts_query, *base_params]
        where_sql = " AND ".join(filters)
        limit_pool = max(int(candidate_pool_size), int(top_k) * 5)

        select_cols = """
                c.chunk_id,
                c.doc_id,
                c.chunk_index,
                d.title,
                c.heading,
                c.subject,
                d.category_id,
                d.author_publisher,
                d.publication_date,
                c.topic,
                c.text,
                c.source_name,
                d.source_url,
                c.license,
                c.attribution,
                d.source_quality_score
        """
        sql = f"""
            SELECT
                {select_cols},
                bm25(chunks_fts, 0.0, 0.0, 3.0, 0.6, 1.8, 1.4, 1.0, 0.2) AS bm25_raw
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE {where_sql}
            ORDER BY bm25_raw ASC
            LIMIT ?
        """
        params.append(limit_pool)
        rows = list(self.db._conn.execute(sql, params).fetchall())
        seen_chunk_ids: Set[str] = {str(r["chunk_id"]) for r in rows}

        # Stage 1b: Exact-title / phrase candidate supplement so exact encyclopedic entries
        # (e.g., "Science", "Law", "Fertilization", "Computer") are never crowded out of the pool.
        target_phrase = (def_target or " ".join(terms)).strip().lower()
        title_where = " AND ".join(
            ["(LOWER(d.title) = ? OR LOWER(d.title) = ? OR LOWER(d.title) LIKE ?)", *base_filters]
        )
        title_params: List[Any] = [
            target_phrase,
            f"the {target_phrase}",
            f"{target_phrase}%",
            *base_params,
            12,
        ]
        extra_rows = self.db._conn.execute(
            f"""
            SELECT {select_cols}, -4.0 AS bm25_raw
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE {title_where}
            ORDER BY (CASE WHEN LOWER(d.title) = ? THEN 0 ELSE 1 END), c.chunk_index ASC
            LIMIT ?
            """,
            title_params[:3] + title_params[3:-1] + [target_phrase, title_params[-1]],
        ).fetchall()
        for er in extra_rows:
            cid = str(er["chunk_id"])
            if cid not in seen_chunk_ids:
                seen_chunk_ids.add(cid)
                rows.append(er)

        if not rows:
            return []

        corpus_total = int(self.db._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

        # SQLite FTS5 bm25() returns negative scores where more negative = better match.
        # Use absolute saturation blending so a lone weak incidental hit cannot pretend to be 1.0!
        raw_bm25_pos = [max(0.0, -float(r["bm25_raw"])) for r in rows]
        max_bm25 = max(raw_bm25_pos) if raw_bm25_pos else 1.0
        norm_bm25 = [
            0.55 * (val / max_bm25 if max_bm25 > 0 else 0.0) + 0.45 * (val / (val + 2.5))
            for val in raw_bm25_pos
        ]

        tfidf_scores = (
            self._compute_tfidf_scores(" ".join(terms), rows, corpus_total_chunks=corpus_total)
            if use_tfidf
            else [0.0 for _ in rows]
        )

        bigrams = [f"{terms[i]} {terms[i+1]}" for i in range(len(terms) - 1)]
        target_is_bare_ambig = def_target in _AMBIGUOUS_TERM_SENSES if def_target else False

        scored_items: List[Tuple[float, RetrievedPassage]] = []
        for row, bm_raw, bm_norm, tf_sc in zip(rows, raw_bm25_pos, norm_bm25, tfidf_scores):
            title_str = str(row["title"] or "")
            heading_str = str(row["heading"] or "")
            topic_str = str(row["topic"] or "")
            text_str = str(row["text"] or "")
            subj_str = str(row["subject"] or "")
            cat_str = str(row["category_id"] or resolve_category_id(subj_str))
            src_qual = float(row["source_quality_score"]) if "source_quality_score" in row.keys() and row["source_quality_score"] is not None else 0.7

            # Strictly measure concept matches in title/heading/text — NOT accidental `subject` column stem matches!
            body_text = f"{title_str} {heading_str} {text_str}".lower()
            body_words = {w.lower().strip("'-’") for w in _WORD_RE.findall(body_text)}
            body_stems = set(_tfidf_tokens(body_text))
            title_low = title_str.lower().strip()
            title_words_list = [w.lower().strip("'-’") for w in _WORD_RE.findall(title_low)]
            title_words = set(title_words_list)
            title_stems = set(_tfidf_tokens(f"{title_str} {heading_str}"))

            # Match query terms carefully (word boundary or safe non-destructive stem)
            matched: List[str] = []
            exact_hits = 0
            for t in terms:
                t_stem = _stem_light(t)
                is_exact = t in body_words
                is_stem = (not is_exact) and (t_stem in body_stems) and (len(t_stem) >= 3)
                if is_exact:
                    matched.append(t)
                    exact_hits += 1
                elif is_stem:
                    matched.append(t)

            term_coverage = len(matched) / float(len(terms)) if terms else 0.0
            exact_coverage = exact_hits / float(len(terms)) if terms else 0.0

            # Exclude pure subject-only accidents when the term doesn't even appear in title/body
            if not matched:
                continue

            # Title relevance score in [0.0, 1.0]
            # Auto-generated comma-separated fallback titles (e.g. "heat, never, law") must NOT count as strong title matches!
            is_keyword_title = "," in title_low and len(title_low.split(",")) >= 2
            title_content_words = _query_terms(title_low)
            if not is_keyword_title and (title_low == target_phrase or title_low == f"the {target_phrase}" or title_content_words == terms):
                title_match = 1.0
            elif not is_keyword_title and len(terms) >= 1 and re.search(rf"\b{_phrase_regex(terms)}\b", title_low) and len(title_low) <= len(target_phrase) + 28:
                title_match = 0.85
            elif not is_keyword_title and len(terms) >= 2 and title_content_words and [_stem_light(w) for w in title_content_words] == [_stem_light(t) for t in terms if t not in ("first", "second", "third")]:
                # Matches e.g. "Newton's laws of motion" for "Newton's first law of motion"
                title_match = 0.82
            else:
                t_overlap = sum(1 for t in terms if t in title_words or _stem_light(t) in title_stems)
                title_match = round((t_overlap / float(len(terms))) * (0.35 if is_keyword_title else 0.65), 4) if terms else 0.0

            # Phrase matching in body/title (tolerates short connectors like "of", "the")
            phrase_bonus = 0.0
            if len(terms) >= 2:
                phrase_pat = re.compile(rf"\b{_phrase_regex(terms)}\b", re.IGNORECASE)
                if not is_keyword_title and phrase_pat.search(title_low):
                    phrase_bonus = 0.24
                elif phrase_pat.search(body_text):
                    phrase_bonus = 0.16
                elif bigrams and any(bg in body_text for bg in bigrams):
                    phrase_bonus = 0.07

            # Category / subject soft relevance boost (never overrides exact content evidence)
            pref_match = False
            cat_bonus = 0.0
            if pref_subjs and subj_str.lower() in pref_subjs:
                pref_match = True
                cat_bonus += 0.10
            if pref_cats and resolve_category_id(cat_str) in pref_cats:
                pref_match = True
                cat_bonus += 0.06

            # Definition-specific sentence relevance (crucial for "What is X?" queries)
            def_match = False
            def_score = 0.0
            if def_target:
                def_match, def_score = _best_definition_signal(query, text_str, title=title_str)

            # Ambiguous term sense classification
            sense_label = _classify_passage_sense(def_target, text_str, title=title_str, subject=subj_str) if (def_target and target_is_bare_ambig) else ""

            # Incidental-mention penalty for definition queries:
            # e.g., "...cooking, carpentry, travel, and science alike" must NOT score high as a definition of science.
            incidental_penalty = 0.0
            if def_target and not def_match and title_match < 0.8:
                # Only 1-2 mentions and no definitional sentence
                mentions = sum(1 for w in _WORD_RE.findall(text_str.lower()) if w == def_target or _stem_light(w) == _stem_light(def_target))
                if len(terms) == 1 and mentions <= 2:
                    incidental_penalty = 0.30
                elif len(terms) >= 2 and term_coverage < 1.0:
                    incidental_penalty = 0.28
                else:
                    incidental_penalty = 0.15
                if def_target == "law" and sense_label == "Scientific / Physical Law":
                    incidental_penalty = max(incidental_penalty, 0.35)

            # Base lexical relevance score
            base_score = (bm25_weight * bm_norm + tfidf_weight * tf_sc) if use_tfidf else bm_norm
            # Strongly reward real definitional & title evidence for definition queries
            if def_target:
                def_boost = (0.34 * def_score) + (0.28 * title_match)
                coverage_factor = 0.40 + 0.60 * term_coverage
                raw_combined = (base_score * 0.62 + def_boost + phrase_bonus + cat_bonus - incidental_penalty) * coverage_factor
            else:
                title_boost = 0.22 * title_match
                exact_bonus = 0.10 * exact_coverage
                coverage_factor = 0.45 + 0.55 * term_coverage
                raw_combined = (base_score * 0.80 + title_boost + phrase_bonus + exact_bonus + cat_bonus) * coverage_factor

            # Light source-quality factor (does not elevate irrelevant docs)
            combined = max(0.0, raw_combined * (0.90 + 0.10 * src_qual))
            if combined < min_score:
                continue

            # Honest calibrated retrieval confidence in [0.0, 1.0]:
            # Never claims high confidence when a passage is an incidental single-word match.
            if def_target and not def_match and title_match < 0.8:
                confidence = min(0.32, max(0.0, 0.45 * combined + 0.15 * exact_coverage))
            else:
                confidence = max(
                    0.0,
                    min(
                        0.96,
                        0.45 * min(1.0, combined)
                        + 0.25 * term_coverage
                        + 0.15 * title_match
                        + (0.15 * def_score if def_target else 0.15 * exact_coverage),
                    ),
                )

            # Preference for Legal System on bare "What is law?" while keeping Scientific Law clearly labeled
            passage = RetrievedPassage(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                chunk_index=int(row["chunk_index"]),
                title=title_str,
                heading=heading_str,
                subject=subj_str,
                topic=topic_str,
                text=text_str,
                snippet=_make_snippet(text_str, terms),
                source_name=row["source_name"],
                source_url=row["source_url"],
                license=row["license"],
                attribution=row["attribution"],
                bm25_raw=round(bm_raw, 4),
                bm25_score=round(bm_norm, 4),
                tfidf_score=round(tf_sc, 4),
                phrase_bonus=round(phrase_bonus, 4),
                combined_score=round(combined, 4),
                matched_terms=matched,
                category_id=cat_str,
                retrieval_confidence=round(confidence, 4),
                author_publisher=row["author_publisher"] if "author_publisher" in row.keys() else "",
                publication_date=row["publication_date"] if "publication_date" in row.keys() else "",
                definition_match=bool(def_match),
                title_match=round(title_match, 4),
                term_coverage=round(term_coverage, 4),
                preferred_category_match=pref_match,
                sense_label=sense_label,
            )
            scored_items.append((combined, passage))

        scored_items.sort(
            key=lambda item: (
                -(1 if item[1].definition_match else 0) if def_target else 0,
                -item[0],
                -item[1].title_match,
                -item[1].bm25_raw,
                item[1].chunk_id,
            )
        )

        # Duplicate-result filtering across retrieved chunks (+ optional doc_id cap)
        results: List[RetrievedPassage] = []
        seen_hashes: Set[str] = set()
        seen_shingles: List[Set[str]] = []
        doc_chunk_counts: Dict[str, int] = {}

        for _, p in scored_items:
            if max_chunks_per_doc is not None and max_chunks_per_doc > 0:
                if doc_chunk_counts.get(p.doc_id, 0) >= max_chunks_per_doc:
                    continue
            h = normalize_content_hash(p.text)
            if h in seen_hashes:
                continue
            p_shingles = _extract_shingles(p.text, shingle_size=4)
            is_dup = False
            if p_shingles:
                for prev in seen_shingles:
                    if _jaccard_similarity(p_shingles, prev) >= dedup_threshold:
                        is_dup = True
                        break
            if is_dup:
                continue
            seen_hashes.add(h)
            if p_shingles:
                seen_shingles.append(p_shingles)
            doc_chunk_counts[p.doc_id] = doc_chunk_counts.get(p.doc_id, 0) + 1
            if include_neighbors:
                nb_before, nb_after = self._fetch_neighbors(p.doc_id, p.chunk_index)
                p.neighbor_before = nb_before
                p.neighbor_after = nb_after
            results.append(p)
            if len(results) >= top_k:
                break

        return results


# ---------------------------------------------------------------------------
# Conflict detection, output quality gating, and evidence-based answer builder
# ---------------------------------------------------------------------------

def detect_evidence_conflicts(passages: Sequence[RetrievedPassage]) -> List[ConflictNotice]:
    """Detect potential numeric divergences or polarity disagreements across retrieved passages."""
    if len(passages) < 2:
        return []

    conflicts: List[ConflictNotice] = []
    seen_pairs: Set[Tuple[str, str, str]] = set()

    for i in range(len(passages)):
        for j in range(i + 1, len(passages)):
            a, b = passages[i], passages[j]
            if a.doc_id == b.doc_id:
                continue
            toks_a = set(_content_tokens(a.text))
            toks_b = set(_content_tokens(b.text))
            shared = sorted(toks_a & toks_b)
            if len(shared) < 2:
                continue
            union_len = max(1, len(toks_a | toks_b))
            overlap_ratio = len(shared) / float(union_len)

            # 1. Numeric divergence for passages discussing closely matching entities + units
            if overlap_ratio >= 0.25:
                nums_a = {(val.replace(",", ""), unit.lower()) for val, unit in _NUMBER_UNIT_RE.findall(a.text) if unit}
                nums_b = {(val.replace(",", ""), unit.lower()) for val, unit in _NUMBER_UNIT_RE.findall(b.text) if unit}
                units_a = {u for _, u in nums_a}
                units_b = {u for _, u in nums_b}
                shared_units = units_a & units_b
                for unit in sorted(shared_units):
                    vals_a = {v for v, u in nums_a if u == unit}
                    vals_b = {v for v, u in nums_b if u == unit}
                    if vals_a and vals_b and vals_a.isdisjoint(vals_b):
                        key = (a.chunk_id, b.chunk_id, f"num:{unit}")
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            conflicts.append(
                                ConflictNotice(
                                    conflict_type="numeric_divergence",
                                    shared_terms=shared[:6],
                                    description=(
                                        f"Sources report different values in '{unit}': "
                                        f"{sorted(vals_a)} ({a.source_name}) vs {sorted(vals_b)} ({b.source_name})."
                                    ),
                                    passage_a={"doc_id": a.doc_id, "source": a.source_name, "title": a.title},
                                    passage_b={"doc_id": b.doc_id, "source": b.source_name, "title": b.title},
                                )
                            )
                        break

            # 2. Polarity / negation disagreement on closely aligned sentences
            if overlap_ratio >= 0.35:
                sents_a = split_sentences(a.text)
                sents_b = split_sentences(b.text)
                for sa in sents_a:
                    sa_toks = set(_content_tokens(sa))
                    if len(sa_toks) < 3:
                        continue
                    neg_a = bool(_NEGATION_RE.search(sa))
                    for sb in sents_b:
                        sb_toks = set(_content_tokens(sb))
                        if len(sb_toks) < 3:
                            continue
                        neg_b = bool(_NEGATION_RE.search(sb))
                        if neg_a == neg_b:
                            continue
                        s_shared = sa_toks & sb_toks
                        s_ratio = len(s_shared) / float(max(1, min(len(sa_toks), len(sb_toks))))
                        if s_ratio >= 0.65 and len(s_shared) >= 3:
                            key = (a.chunk_id, b.chunk_id, "polarity")
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                conflicts.append(
                                    ConflictNotice(
                                        conflict_type="polarity_conflict",
                                        shared_terms=sorted(s_shared)[:6],
                                        description=(
                                            f"One passage uses negation while another asserts the concept positively "
                                            f"({a.title} vs {b.title})."
                                        ),
                                        passage_a={"doc_id": a.doc_id, "source": a.source_name, "title": a.title},
                                        passage_b={"doc_id": b.doc_id, "source": b.source_name, "title": b.title},
                                    )
                                )
                            break
                    if (a.chunk_id, b.chunk_id, "polarity") in seen_pairs:
                        break

    return conflicts


def assess_generated_answer(
    candidate_text: str,
    evidence_passages: Sequence[RetrievedPassage],
    *,
    min_grounding_ratio: float = 0.50,
) -> Tuple[bool, float, Optional[str]]:
    """Reject empty, repetitive, corrupted, special-token-leaking, or ungrounded model outputs."""
    if not isinstance(candidate_text, str) or not candidate_text.strip():
        return False, 0.0, "model_returned_empty_output"

    text = candidate_text.strip()

    # Special token leak check
    for marker in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "[SYSTEM]", "[USER]", "[ASSISTANT]", "[END_TURN]"):
        if marker in text:
            return False, 0.0, f"model_leaked_special_token:{marker}"

    # Very short fragment check
    words = _WORD_RE.findall(text)
    if len(words) < 4:
        return False, 0.0, "model_output_too_short_or_fragmented"

    # Degenerate character run (e.g. "NNNNNNNNNN")
    if re.search(r"(.)\1{6,}", text):
        return False, 0.0, "model_output_character_looping"

    # Adjacent word repetition (e.g. "the the the")
    low_words = [w.lower() for w in words]
    adj_repeats = sum(1 for i in range(1, len(low_words)) if low_words[i] == low_words[i - 1])
    if len(low_words) >= 4 and (adj_repeats / float(len(low_words) - 1)) >= 0.30:
        return False, 0.0, "model_output_repetitive_tokens"

    # Repeated 3-gram loop check
    if len(low_words) >= 9:
        trigrams = [tuple(low_words[i : i + 3]) for i in range(len(low_words) - 2)]
        rep_ratio = (len(trigrams) - len(set(trigrams))) / float(len(trigrams))
        if rep_ratio >= 0.35:
            return False, 0.0, "model_output_repetitive_ngrams"

    # Non-printable / corruption density check
    weird_chars = sum(1 for ch in text if ord(ch) > 127 and ch not in "°–—‘’“”•±×÷≤≥≠²³µ")
    if len(text) > 0 and (weird_chars / float(len(text))) > 0.15:
        return False, 0.0, "model_output_corrupted_characters"

    # Strict lexical ratio check (rejects "NNthe and [RU" style noise)
    noise_tokens = sum(1 for w in words if len(w) == 1 and w.lower() not in ("a", "i") and not w.isdigit())
    if (noise_tokens / float(len(words))) > 0.25:
        return False, 0.0, "model_output_fragmented_subwords"

    # Verify grounding against retrieved evidence sentences
    evidence_sentences: List[str] = []
    for p in evidence_passages:
        evidence_sentences.extend(split_sentences(p.text))

    claim_sents = split_sentences(text) or [text]
    grounded_count = 0
    for s in claim_sents:
        ok, _, _ = verify_claim_grounding(s, evidence_sentences, min_token_overlap=0.45)
        if ok:
            grounded_count += 1
    grounding_ratio = grounded_count / float(len(claim_sents))
    if grounding_ratio < min_grounding_ratio:
        return False, round(grounding_ratio, 4), "model_output_insufficiently_grounded"

    return True, round(grounding_ratio, 4), None


def _select_best_evidence_sentences(
    question: str,
    passages: Sequence[RetrievedPassage],
    max_sentences: int = 4,
) -> List[Tuple[str, RetrievedPassage]]:
    """Select the most directly relevant verbatim sentences from retrieved passages.

    For definition questions, strongly prioritizes sentences that actually define the
    target concept and rejects incidental passing mentions.
    """
    def_target = _extract_definition_target(question)
    intent_name = classify_query_intent(question)
    q_stems = set(_tfidf_tokens(def_target if def_target else question))
    q_exact = set(_query_terms(def_target if def_target else question))
    scored: List[Tuple[float, int, str, RetrievedPassage]] = []
    seen_norm: Set[str] = set()

    for p_rank, passage in enumerate(passages):
        for s_idx, sent in enumerate(split_sentences(passage.text)):
            norm = " ".join(sent.lower().split())
            if len(norm) < 18 or norm in seen_norm:
                continue
            seen_norm.add(norm)
            s_stems = set(_tfidf_tokens(sent))
            if not s_stems:
                continue
            s_words = {w.lower().strip("'-’") for w in _WORD_RE.findall(sent)}
            stem_overlap = len(q_stems & s_stems) / float(max(1, len(q_stems)))
            exact_overlap = len(q_exact & s_words) / float(max(1, len(q_exact)))
            is_authoritative_lead_followup = bool(
                def_target
                and passage.chunk_index == 0
                and passage.title_match >= 0.85
                and passage.definition_match
                and s_idx == 1
            )
            if exact_overlap == 0.0 and stem_overlap == 0.0 and not is_authoritative_lead_followup:
                continue
            def_bonus = 0.0
            if def_target:
                is_def, d_sc = _sentence_is_definitional(sent, def_target)
                # Also accept exact head-noun sentence from a matching single-word article title (e.g. "Episode")
                if (not is_def) and passage.title and len(def_target.split()) >= 2:
                    t_single = _query_terms(passage.title)
                    dt_terms = _query_terms(def_target)
                    if len(t_single) == 1 and dt_terms and t_single[0] == dt_terms[-1]:
                        is_def, d_sc = _sentence_is_definitional(sent, t_single[0])
                        if is_def:
                            d_sc *= 0.90
                if is_def:
                    def_bonus = 1.15 * d_sc
                    # Strongly prefer canonical unmodified lead definitions ("Science is...", "The scientific method is...")
                    lead_exact_pat = rf"^(?:(?:the|a|an)\s+)?{_phrase_regex(list(q_exact))}(?:\s*\([^)]{{1,60}}\))?\s*(?:,|or\s+\w+\s*,)?\s*(?:is|are|refers?\s+to|means?)\b"
                    if re.match(lead_exact_pat, sent.strip(), re.IGNORECASE):
                        def_bonus += 0.42
                    if passage.chunk_index == 0 and s_idx == 0:
                        def_bonus += 0.28
                    # Demote subordinate concessive openings ("While...", "Although...") behind direct definitions
                    if re.match(r"^(?:while|although|though|despite|however|unlike|whereas)\b", sent.strip(), re.IGNORECASE):
                        def_bonus -= 0.30
                elif s_idx == 0 and passage.title_match >= 0.85:
                    def_bonus = 0.40
                elif is_authoritative_lead_followup:
                    def_bonus = 1.45
                else:
                    # Demote incidental sentences that merely contain the word in passing
                    def_bonus = -0.35
                if def_target == "law" and _SCIENTIFIC_LAW_MODIFIER_RE.search(sent.lower()):
                    def_bonus = -0.60
            elif intent_name in ("explanation", "causal", "procedural") and _EXPLANATORY_SENTENCE_RE.search(sent):
                def_bonus = 0.24
            elif re.search(r"\b(?:is|are|refers to|defined as|means)\b", sent.lower()) and question.lower().startswith("what"):
                def_bonus = 0.18
            score = (
                0.50 * stem_overlap
                + 0.80 * exact_overlap
                + def_bonus
                + 0.35 * passage.combined_score
                + (0.55 * passage.title_match if def_target else 0.0)
                - (0.45 if (def_target and passage.title_match == 0.0) else 0.0)
                - 0.03 * p_rank
                - 0.008 * s_idx
                - 0.02 * passage.chunk_index
            )
            scored.append((score, s_idx, sent, passage))

    scored.sort(key=lambda item: (-item[0], item[1]))
    has_dedicated_article = bool(
        def_target and any(p.title_match >= 0.85 and p.definition_match for p in passages)
    )
    chosen: List[Tuple[str, RetrievedPassage]] = []
    for sc, _, sent, p in scored:
        if def_target and sc < 0.20 and chosen:
            break
        # Do not append unrelated zero-title-match passages when a dedicated exact-title article already exists
        if has_dedicated_article and p.title_match == 0.0 and len(chosen) >= 1:
            continue
        chosen.append((sent, p))
        if len(chosen) >= max_sentences:
            break
    return chosen


def _unique_sources(passages: Sequence[RetrievedPassage]) -> List[Dict[str, str]]:
    seen: Set[str] = set()
    out: List[Dict[str, str]] = []
    for p in passages:
        if p.doc_id in seen:
            continue
        seen.add(p.doc_id)
        out.append(
            {
                "doc_id": p.doc_id,
                "title": p.title,
                "subject": p.subject,
                "source_name": p.source_name,
                "source_url": p.source_url,
                "license": p.license,
                "attribution": p.attribution,
            }
        )
    return out


GeneratorFn = Callable[[str, str], str]


class KnowledgeEngine:
    """High-level interface connecting Brainstine's SQLite KnowledgeDatabase to answer generation."""

    def __init__(
        self,
        db: Optional[KnowledgeDatabase] = None,
        db_path: Optional[Union[str, Path]] = None,
        generator_fn: Optional[GeneratorFn] = None,
    ) -> None:
        self._owns_db = db is None
        self.db = db if db is not None else KnowledgeDatabase(db_path=db_path)
        self.retriever = KnowledgeRetriever(self.db)
        self.generator_fn = generator_fn

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def attach_model(self, model: Any, tokenizer: Any, max_new_tokens: int = 64, temperature: float = 0.0) -> None:
        """Attach a local BrainstineLM + BrainstineTokenizer without introducing external services."""
        def _local_generate(system_prompt: str, user_prompt: str) -> str:
            from .instruction_trainer import generate_instruction_reply

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            out = generate_instruction_reply(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                repetition_penalty=1.2,
                do_sample=(temperature > 0.0),
            )
            return str(out.get("reply", ""))

        self.generator_fn = _local_generate

    def identify_concepts(self, question: str) -> List[str]:
        """Extract key query concepts without forcing summarization."""
        terms = _query_terms(question)
        return terms[:8]

    def retrieve(
        self,
        question: str,
        *,
        top_k: int = 5,
        subject: Optional[str] = None,
        subjects: Optional[Sequence[str]] = None,
        category_id: Optional[str] = None,
        category_ids: Optional[Sequence[str]] = None,
        preferred_categories: Optional[Sequence[str]] = None,
        preferred_subjects: Optional[Sequence[str]] = None,
        source_name: Optional[str] = None,
        doc_ids: Optional[Sequence[str]] = None,
        use_tfidf: bool = True,
        include_neighbors: bool = False,
        max_chunks_per_doc: Optional[int] = None,
    ) -> List[RetrievedPassage]:
        """Retrieve ranked, deduplicated evidence passages with source metadata."""
        return self.retriever.search(
            question,
            top_k=top_k,
            subject=subject,
            subjects=subjects,
            category_id=category_id,
            category_ids=category_ids,
            preferred_categories=preferred_categories,
            preferred_subjects=preferred_subjects,
            source_name=source_name,
            doc_ids=doc_ids,
            use_tfidf=use_tfidf,
            include_neighbors=include_neighbors,
            max_chunks_per_doc=max_chunks_per_doc,
        )

    def _evaluate_sufficiency(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> str:
        if not passages:
            return "insufficient"
        def_target = _extract_definition_target(question)
        concepts = _query_terms(def_target if def_target else question)
        if not concepts:
            return "insufficient"

        top = passages[0]
        # Strict gate for definition questions ("What is science?", "What is law?", "What is fertilization?")
        if def_target:
            has_def_hit = any(p.definition_match and p.term_coverage >= 0.80 for p in passages[:3])
            has_strong_title = any(
                p.title_match >= 0.80
                and p.term_coverage >= 0.80
                and not (def_target == "law" and p.sense_label == "Scientific / Physical Law")
                for p in passages[:2]
            )
            if has_def_hit and (top.combined_score >= 0.42 or top.title_match >= 0.80):
                return "sufficient"
            if has_strong_title and top.combined_score >= 0.35:
                return "sufficient"
            if has_def_hit and top.combined_score >= 0.28:
                return "partial"
            # Bare ambiguous term where multiple distinct meanings appeared without an exact umbrella definition
            if def_target in _AMBIGUOUS_TERM_SENSES:
                distinct_senses = {p.sense_label for p in passages if p.sense_label and p.combined_score >= 0.20}
                if len(distinct_senses) >= 2:
                    return "partial"
            # Do NOT classify incidental single-word mentions (e.g., "science" in arithmetic passage) as sufficient or partial!
            return "insufficient"

        # General multi-concept / factual questions
        all_matched: Set[str] = set()
        best_single_coverage = 0.0
        for p in passages[:3]:
            if p.combined_score >= 0.20:
                all_matched.update(p.matched_terms)
                best_single_coverage = max(
                    best_single_coverage,
                    len(set(p.matched_terms)) / float(len(concepts)),
                )
        coverage = len(all_matched) / float(len(concepts))
        if top.combined_score >= 0.45 and coverage >= 0.60 and best_single_coverage >= 0.50:
            return "sufficient"
        if len(concepts) >= 2 and (coverage < 0.50 or best_single_coverage < 0.50):
            return "insufficient"
        if top.combined_score >= 0.28 and len(all_matched) >= 1 and best_single_coverage >= 0.50:
            return "partial"
        return "insufficient"

    def _build_evidence_context(self, passages: Sequence[RetrievedPassage], max_chars: int = 2400) -> str:
        blocks: List[str] = []
        used = 0
        for idx, p in enumerate(passages, 1):
            block = f"[{idx}] ({p.title} | Source: {p.source_name} | License: {p.license})\n{p.text}"
            if used + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            used += len(block) + 2
        return "\n\n".join(blocks)

    def _build_extractive_answer(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
        conflicts: Sequence[ConflictNotice],
        evidence_status: str,
        max_sentences: int = 4,
    ) -> str:
        def_target = _extract_definition_target(question)
        sense_groups: Dict[str, List[RetrievedPassage]] = {}
        if def_target and def_target in _AMBIGUOUS_TERM_SENSES:
            for p in passages:
                if p.sense_label:
                    sense_groups.setdefault(p.sense_label, []).append(p)

        if len(sense_groups) >= 2:
            lines = [
                f"'{def_target.title()}' has multiple meanings in the internal knowledge base (extractive evidence):"
            ]
            for sense_name in sense_groups:
                group_p = sense_groups[sense_name]
                chosen_g = _select_best_evidence_sentences(question, group_p, max_sentences=2)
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
            return "\n".join(lines)

        chosen = _select_best_evidence_sentences(question, passages, max_sentences=max_sentences)
        if not chosen:
            chosen = [(p.snippet, p) for p in passages[:2]]

        header = (
            "Extractive answer from internal knowledge base (no unverified model claims added):"
            if evidence_status == "sufficient"
            else "Partial evidence found in internal knowledge base (answer may be incomplete):"
        )
        lines = [header]
        for sent, p in chosen:
            lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")

        if conflicts:
            lines.append("")
            lines.append("Note — potentially conflicting evidence detected across sources:")
            for c in conflicts:
                lines.append(f"- {c.description}")
        if def_target == "law" and len(sense_groups) == 1 and "Legal System" in sense_groups:
            sci_row = self.db._conn.execute(
                "SELECT title FROM documents WHERE category_id = 'physics_chemistry' AND LOWER(title) LIKE '%law%' AND title NOT LIKE '%,%' ORDER BY source_quality_score DESC LIMIT 3"
            ).fetchall()
            if sci_row:
                examples = ", ".join(str(r["title"]) for r in sci_row)
                lines.append("")
                lines.append(f"Disambiguation: 'law' can also refer to scientific or physical laws in this knowledge base (e.g., {examples}). Specify the branch or named law if you meant science.")
        return "\n".join(lines)

    def answer(
        self,
        question: str,
        *,
        top_k: int = 4,
        subject: Optional[str] = None,
        subjects: Optional[Sequence[str]] = None,
        category_id: Optional[str] = None,
        category_ids: Optional[Sequence[str]] = None,
        preferred_categories: Optional[Sequence[str]] = None,
        preferred_subjects: Optional[Sequence[str]] = None,
        source_name: Optional[str] = None,
        doc_ids: Optional[Sequence[str]] = None,
        use_tfidf: bool = True,
        use_model: bool = True,
        include_neighbors: bool = False,
        max_extractive_sentences: int = 4,
    ) -> KnowledgeAnswer:
        """Full knowledge pipeline: route/concepts -> retrieve -> relevance gate -> relations -> conflicts -> grounded answer."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        original_query = question.strip()
        normalized_query, norm_notes = _normalize_query_text(original_query, self.db)
        q = normalized_query
        query_intent = classify_query_intent(q)
        def_target = _extract_definition_target(q)
        comp_subjects = _extract_comparison_subjects(q) if query_intent == "comparison" else None
        concepts = self.identify_concepts(def_target if def_target else q)
        is_summary_request = bool(_SUMMARY_INTENT_RE.search(q))
        notes: List[str] = list(norm_notes)

        # Dual-subject comparison retrieval: retrieve dedicated evidence for BOTH subjects!
        if comp_subjects is not None:
            subj_a, subj_b = comp_subjects
            per_side_k = max(2, (top_k + 1) // 2)
            hits_a = self.retriever.search(
                f"What is {subj_a}?",
                top_k=per_side_k,
                subject=subject,
                subjects=subjects,
                category_id=category_id,
                category_ids=category_ids,
                preferred_categories=preferred_categories,
                preferred_subjects=preferred_subjects,
                source_name=source_name,
                doc_ids=doc_ids,
                use_tfidf=use_tfidf,
                include_neighbors=include_neighbors,
            )
            hits_b = self.retriever.search(
                f"What is {subj_b}?",
                top_k=per_side_k,
                subject=subject,
                subjects=subjects,
                category_id=category_id,
                category_ids=category_ids,
                preferred_categories=preferred_categories,
                preferred_subjects=preferred_subjects,
                source_name=source_name,
                doc_ids=doc_ids,
                use_tfidf=use_tfidf,
                include_neighbors=include_neighbors,
            )
            good_a = [p for p in hits_a if p.definition_match or p.title_match >= 0.80 or p.combined_score >= 0.30]
            good_b = [p for p in hits_b if p.definition_match or p.title_match >= 0.80 or p.combined_score >= 0.30]
            merged_comp: List[RetrievedPassage] = []
            seen_comp_ids: Set[str] = set()
            for p in (*good_a, *good_b):
                if p.chunk_id not in seen_comp_ids:
                    seen_comp_ids.add(p.chunk_id)
                    merged_comp.append(p)
            comp_status = "sufficient" if (good_a and good_b) else ("partial" if (good_a or good_b) else "insufficient")
            comp_retrieval_cfg = {
                "top_k": top_k,
                "query_intent": query_intent,
                "comparison_subjects": [subj_a, subj_b],
                "subject": subject,
                "category_id": category_id,
                "source_name": source_name,
                "doc_ids": list(doc_ids) if doc_ids is not None else None,
                "use_tfidf": use_tfidf,
            }
            if comp_status == "insufficient":
                return KnowledgeAnswer(
                    question=original_query,
                    original_query=original_query,
                    normalized_query=normalized_query,
                    concepts=[subj_a, subj_b],
                    answer=(
                        f"Insufficient evidence in the internal knowledge database to compare "
                        f"'{subj_a}' and '{subj_b}'. Brainstine will not invent unsupported facts."
                    ),
                    answer_mode="insufficient_evidence",
                    evidence_status="insufficient",
                    model_used=False,
                    model_output_raw=None,
                    model_fallback_reason=None,
                    grounding_score=0.0,
                    retrieval_confidence=0.0,
                    retrieved_evidence=[],
                    sources=[],
                    conflicts=[],
                    related_topics=[],
                    multi_doc_synthesis=None,
                    isolated_doc_ids=list(doc_ids) if doc_ids is not None else None,
                    retrieval_config=comp_retrieval_cfg,
                    notes=["Dual-subject comparison found insufficient evidence for both subjects."],
                )
            lines = [
                f"Comparison of '{subj_a}' and '{subj_b}' from internal knowledge base (extractive evidence):"
                if comp_status == "sufficient"
                else f"Partial comparison of '{subj_a}' and '{subj_b}' (missing direct evidence for one subject):"
            ]
            for label, grp in ((subj_a, good_a), (subj_b, good_b)):
                lines.append(f"\n[{label.title()}]")
                if not grp:
                    lines.append(f"- Insufficient direct evidence found for '{label}'.")
                else:
                    chosen_g = _select_best_evidence_sentences(f"What is {label}?", grp, max_sentences=2)
                    if not chosen_g:
                        chosen_g = [(grp[0].snippet, grp[0])]
                    for sent, p in chosen_g:
                        lines.append(f"- {sent} [Source: {p.title} — {p.source_name}, {p.license}]")
            comp_sources = _unique_sources(merged_comp)
            comp_conflicts = detect_evidence_conflicts(merged_comp)
            comp_conf = round(max((p.retrieval_confidence for p in merged_comp), default=0.0), 4)
            return KnowledgeAnswer(
                question=original_query,
                original_query=original_query,
                normalized_query=normalized_query,
                concepts=[subj_a, subj_b],
                answer="\n".join(lines),
                answer_mode="extractive_only",
                evidence_status=comp_status,
                model_used=False,
                model_output_raw=None,
                model_fallback_reason=None,
                grounding_score=1.0,
                retrieval_confidence=comp_conf,
                retrieved_evidence=merged_comp,
                sources=comp_sources,
                conflicts=comp_conflicts,
                related_topics=[],
                multi_doc_synthesis={
                    "document_count": len({p.doc_id for p in merged_comp}),
                    "categories_covered": sorted({p.category_id for p in merged_comp}),
                    "conflict_count": len(comp_conflicts),
                    "comparison_subjects": [subj_a, subj_b],
                },
                isolated_doc_ids=list(doc_ids) if doc_ids is not None else None,
                retrieval_config=comp_retrieval_cfg,
                notes=["Dual-subject comparison retrieval executed."],
            )

        raw_passages = self.retriever.search(
            q,
            top_k=max(top_k, 6) if (def_target and def_target in _AMBIGUOUS_TERM_SENSES) else top_k,
            subject=subject,
            subjects=subjects,
            category_id=category_id,
            category_ids=category_ids,
            preferred_categories=preferred_categories,
            preferred_subjects=preferred_subjects,
            source_name=source_name,
            doc_ids=doc_ids,
            use_tfidf=use_tfidf,
            include_neighbors=include_neighbors,
        )
        # Drop weak incidental tail passages so unrelated entries never pollute answers or citations
        passages = [
            p for p in raw_passages
            if p.matched_terms and (
                p.definition_match
                or p.title_match >= 0.80
                or p.combined_score >= 0.24
                or (def_target and def_target in _AMBIGUOUS_TERM_SENSES and p.sense_label and p.combined_score >= 0.18)
            )
        ][:max(top_k, 4 if (def_target and def_target in _AMBIGUOUS_TERM_SENSES) else top_k)]

        # When a definition query has a dedicated exact-title article (and isn't a known multi-sense ambiguous word),
        # exclude zero-title-match incidental documents so unrelated material (e.g. Agriculture for "What is a plant?") is not mixed in.
        if (
            def_target
            and def_target not in _AMBIGUOUS_TERM_SENSES
            and any(p.title_match >= 0.85 and p.definition_match for p in passages)
        ):
            dedicated_passages = [p for p in passages if p.title_match >= 0.85]
            if len(dedicated_passages) >= 2 or (len(dedicated_passages) == 1 and len(dedicated_passages[0].text) >= 220):
                passages = dedicated_passages

        evidence_status = self._evaluate_sufficiency(q, passages)
        conflicts = detect_evidence_conflicts(passages) if (evidence_status != "insufficient" and passages) else []
        sources = _unique_sources(passages) if evidence_status != "insufficient" else []
        if evidence_status != "insufficient" and passages:
            evidence_doc_ids = [p.doc_id for p in passages if p.definition_match or p.combined_score >= 0.30]
            related_hits = self.db.get_related_topics(
                def_target if def_target else q,
                limit=6,
                evidence_doc_ids=evidence_doc_ids or [p.doc_id for p in passages],
            )
            related_topics = [r["topic"] for r in related_hits]
        else:
            related_topics = []
        top_conf = round(max((p.retrieval_confidence for p in passages), default=0.0), 4)

        distinct_docs = sorted({p.doc_id for p in passages})
        multi_doc_synthesis = {
            "document_count": len(distinct_docs),
            "categories_covered": sorted({p.category_id for p in passages}),
            "conflict_count": len(conflicts),
            "grouped_sources": [
                {"doc_id": s["doc_id"], "title": s["title"], "source_name": s["source_name"]}
                for s in sources
            ],
        } if (evidence_status != "insufficient" and len(distinct_docs) > 1) else None

        retrieval_cfg = {
            "top_k": top_k,
            "query_intent": query_intent,
            "subject": subject,
            "subjects": list(subjects) if subjects else None,
            "category_id": category_id,
            "category_ids": list(category_ids) if category_ids else None,
            "preferred_categories": list(preferred_categories) if preferred_categories else None,
            "preferred_subjects": list(preferred_subjects) if preferred_subjects else None,
            "source_name": source_name,
            "doc_ids": list(doc_ids) if doc_ids is not None else None,
            "use_tfidf": use_tfidf,
            "summary_requested": is_summary_request,
        }

        db_stats = self.db.get_stats()
        db_docs = int(db_stats.get("document_count", 0))
        db_sha256 = _get_db_file_sha256(self.db.db_path)

        def _build_diagnostics(
            final_ans_text: str,
            used_model: bool,
            chosen_sentences: Sequence[str],
            sufficiency_decision: str,
        ) -> Dict[str, Any]:
            return {
                "original_query": original_query,
                "normalized_query": normalized_query,
                "normalization_notes": list(norm_notes),
                "detected_intent": query_intent,
                "definition_target": def_target,
                "preferred_subjects": list(preferred_subjects) if preferred_subjects else [],
                "preferred_categories": list(preferred_categories) if preferred_categories else [],
                "database_path": str(self.db.db_path),
                "database_sha256": db_sha256,
                "database_document_count": db_docs,
                "exact_title_matches": [
                    p.title for p in raw_passages if p.title_match >= 0.85
                ],
                "top_retrieved_titles": [p.title for p in passages],
                "top_retrieved_scores": [
                    {
                        "title": p.title,
                        "chunk_id": p.chunk_id,
                        "combined_score": round(p.combined_score, 4),
                        "title_match": round(p.title_match, 4),
                        "definition_match": bool(p.definition_match),
                        "category_id": p.category_id,
                    }
                    for p in raw_passages[:6]
                ],
                "evidence_sufficiency_decision": sufficiency_decision,
                "selected_evidence_sentences": list(chosen_sentences),
                "final_answer": final_ans_text,
                "model_used": used_model,
            }

        if evidence_status == "insufficient" or not passages:
            if db_docs == 0:
                msg = (
                    "The internal knowledge database is currently empty. "
                    "Import permitted documents before requesting grounded answers."
                )
            elif doc_ids is not None:
                msg = (
                    f"Insufficient evidence in the selected document(s) to answer: '{q}'. "
                    "Brainstine will not invent unsupported facts."
                )
            else:
                msg = (
                    f"Insufficient evidence in the internal knowledge database to answer: '{q}'. "
                    "Brainstine will not invent unsupported facts or present incidental mentions as an answer."
                )
            return KnowledgeAnswer(
                question=original_query,
                original_query=original_query,
                normalized_query=normalized_query,
                concepts=concepts,
                answer=msg,
                answer_mode="insufficient_evidence",
                evidence_status="insufficient",
                model_used=False,
                model_output_raw=None,
                model_fallback_reason=None,
                grounding_score=0.0,
                retrieval_confidence=0.0 if not passages else min(0.32, top_conf),
                retrieved_evidence=[],
                sources=[],
                conflicts=[],
                related_topics=[],
                multi_doc_synthesis=None,
                isolated_doc_ids=list(doc_ids) if doc_ids is not None else None,
                retrieval_config=retrieval_cfg,
                notes=["Refused to present weak or incidental mentions as grounded evidence."],
                diagnostics=_build_diagnostics(msg, False, [], "insufficient"),
            )

        # Do NOT automatically summarize unless explicitly requested.
        if is_summary_request and len(passages) > 0:
            notes.append("Explicit summarization intent detected.")

        model_raw: Optional[str] = None
        fallback_reason: Optional[str] = None
        selected_pairs = _select_best_evidence_sentences(
            q, passages, max_sentences=max_extractive_sentences
        )
        selected_sents = [sent for sent, _ in selected_pairs]

        if use_model and self.generator_fn is not None:
            context_block = self._build_evidence_context(passages)
            sys_prompt = (
                "You are Brainstine. Answer the user's question strictly using the provided "
                "internal evidence passages. Cite sources and do not invent facts outside the evidence."
            )
            usr_prompt = f"Evidence:\n{context_block}\n\nQuestion: {q}\nAnswer concisely:"
            try:
                model_raw = self.generator_fn(sys_prompt, usr_prompt)
            except Exception as exc:
                fallback_reason = f"model_inference_error:{exc}"
                model_raw = None

            if fallback_reason is None and model_raw is not None:
                ok, g_score, reason = assess_generated_answer(model_raw, passages)
                if ok:
                    final_answer = model_raw.strip()
                    if conflicts:
                        conflict_lines = "\n".join(f"- {c.description}" for c in conflicts)
                        final_answer += f"\n\nConflicting evidence notice:\n{conflict_lines}"
                    return KnowledgeAnswer(
                        question=original_query,
                        original_query=original_query,
                        normalized_query=normalized_query,
                        concepts=concepts,
                        answer=final_answer,
                        answer_mode="model_grounded",
                        evidence_status=evidence_status,
                        model_used=True,
                        model_output_raw=model_raw,
                        model_fallback_reason=None,
                        grounding_score=g_score,
                        retrieval_confidence=top_conf,
                        retrieved_evidence=passages,
                        sources=sources,
                        conflicts=conflicts,
                        related_topics=related_topics,
                        multi_doc_synthesis=multi_doc_synthesis,
                        isolated_doc_ids=list(doc_ids) if doc_ids is not None else None,
                        retrieval_config=retrieval_cfg,
                        notes=notes + ["Model output passed coherence and evidence-grounding checks."],
                        diagnostics=_build_diagnostics(final_answer, True, selected_sents, evidence_status),
                    )
                fallback_reason = reason

        # Honest extractive answer clearly distinguished from model-generated explanation.
        extractive = self._build_extractive_answer(
            q, passages, conflicts, evidence_status, max_sentences=max_extractive_sentences
        )
        mode = "extractive_fallback" if (use_model and self.generator_fn is not None) else "extractive_only"
        if fallback_reason:
            notes.append(
                f"Model output rejected ({fallback_reason}); returned clearly identified extractive evidence instead."
            )
        else:
            notes.append("Returned direct extractive evidence from retrieved passages.")

        return KnowledgeAnswer(
            question=original_query,
            original_query=original_query,
            normalized_query=normalized_query,
            concepts=concepts,
            answer=extractive,
            answer_mode=mode,
            evidence_status=evidence_status,
            model_used=False,
            model_output_raw=model_raw,
            model_fallback_reason=fallback_reason,
            grounding_score=1.0,
            retrieval_confidence=top_conf,
            retrieved_evidence=passages,
            sources=sources,
            conflicts=conflicts,
            related_topics=related_topics,
            multi_doc_synthesis=multi_doc_synthesis,
            isolated_doc_ids=list(doc_ids) if doc_ids is not None else None,
            retrieval_config=retrieval_cfg,
            notes=notes,
            diagnostics=_build_diagnostics(extractive, False, selected_sents, evidence_status),
        )


# ---------------------------------------------------------------------------
# Retrieval Precision / Recall / MRR evaluation
# ---------------------------------------------------------------------------

def evaluate_retrieval(
    retriever: KnowledgeRetriever,
    labelled_queries: Sequence[Dict[str, Any]],
    *,
    k: int = 3,
    use_tfidf: bool = True,
) -> Dict[str, Any]:
    """Evaluate Precision@K, Recall@K, Hit@K, and MRR on labelled test queries.

    Each item in `labelled_queries` must contain:
      - ``query``: str
      - ``relevant_doc_ids``: list[str] (or ``relevant_substrings``: list[str] matched against doc title/text)
      - optional ``subject``: str
    """
    if not labelled_queries:
        raise ValueError("labelled_queries must be non-empty.")

    precisions: List[float] = []
    precisions_at_1: List[float] = []
    recalls: List[float] = []
    mrrs: List[float] = []
    hits: List[float] = []
    details: List[Dict[str, Any]] = []

    for item in labelled_queries:
        query = str(item["query"])
        subject = item.get("subject")
        rel_ids = set(item.get("relevant_doc_ids") or [])
        rel_subs = [s.lower() for s in (item.get("relevant_substrings") or [])]

        results = retriever.search(query, top_k=k, subject=subject, use_tfidf=use_tfidf)
        retrieved_ids = [r.doc_id for r in results]

        def _is_relevant(p: RetrievedPassage) -> bool:
            if p.doc_id in rel_ids:
                return True
            if rel_subs:
                blob = f"{p.title} {p.topic} {p.text}".lower()
                return any(sub in blob for sub in rel_subs)
            return False

        rel_flags = [_is_relevant(r) for r in results]
        tp = sum(1 for f in rel_flags if f)
        unique_rel_docs = len({r.doc_id for r, f in zip(results, rel_flags) if f})
        prec = tp / float(max(1, k))
        p_at_1 = 1.0 if (rel_flags and rel_flags[0]) else 0.0
        total_rel = len(rel_ids) if rel_ids else len(rel_subs)
        rec = (min(unique_rel_docs, total_rel) / float(total_rel)) if total_rel > 0 else 0.0
        hit = 1.0 if tp > 0 else 0.0
        rr = 0.0
        for rank_idx, flag in enumerate(rel_flags, 1):
            if flag:
                rr = 1.0 / float(rank_idx)
                break

        precisions.append(prec)
        precisions_at_1.append(p_at_1)
        recalls.append(rec)
        hits.append(hit)
        mrrs.append(rr)
        details.append(
            {
                "query": query,
                "subject": subject,
                "retrieved_doc_ids": retrieved_ids,
                "relevant_hits": tp,
                "unique_relevant_docs": unique_rel_docs,
                "precision_at_1": p_at_1,
                "precision_at_k": round(prec, 4),
                "recall_at_k": round(rec, 4),
                "hit_at_k": hit,
                "reciprocal_rank": round(rr, 4),
                "top_score": results[0].combined_score if results else 0.0,
            }
        )

    n = float(len(labelled_queries))
    return {
        "k": k,
        "use_tfidf": use_tfidf,
        "query_count": len(labelled_queries),
        "mean_precision_at_1": round(sum(precisions_at_1) / n, 4),
        "mean_precision_at_k": round(sum(precisions) / n, 4),
        "mean_recall_at_k": round(sum(recalls) / n, 4),
        "hit_rate_at_k": round(sum(hits) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "queries": details,
    }
