#!/usr/bin/env python3
"""LIGHTNING (formerly Brainstine) 1-Billion-Token Resumable Streaming Corpus Acquisition Pipeline.

Builds `data/corpus_1b_v1/` incrementally on top of the immutable Phase 19
snapshot (`data/corpus_phase19_v1`, 21,674,599 verified unique train tokens)
without modifying ANY historical Phase 10-20 files.

Strict guarantees:
  - Uses ONLY legally approved open-license sources (CC-BY-SA-4.0 / CC0-1.0 / CC-BY-4.0).
  - Pre-loads all 6,419 Phase 19 hashes (and locks Phase 18 val/test) so zero
    duplicate documents or held-out leakage can enter the training set.
  - Tracks exact unique training tokens separately from validation, test, and
    rejected/duplicate counts.
  - Saves resumable `acquisition_state.json`, per-record JSONL provenance, and
    immutable SHA-256 progress manifests after every run.
  - Never fabricates completion: reports exact remaining tokens toward 1,000,000,000.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import random
import re
import sqlite3
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.corpus_engineering import clean_educational_text
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

TARGET_1B_TOKENS = 1_000_000_000
TARGET_V3_15K_TOKENS = 120_000_000
TARGET_V2_30K_TOKENS = 100_000_000
PHASE19_DIR = ROOT / "data" / "corpus_phase19_v1"
PHASE19_MANIFEST = PHASE19_DIR / "shards" / "manifest.json"
PHASE19_LEDGER = PHASE19_DIR / "shards" / ".dedup_ledger.sqlite"
DEFAULT_OUT_DIR = ROOT / "data" / "corpus_1b_v1"
V3_15K_TOK_PATH = ROOT / "data" / "phase8_3" / "tokenizers" / "tokenizer_v3_15k.json"
V3_15K_META_PATH = ROOT / "data" / "phase8_3" / "tokenizers" / "tokenizer_v3_15k.meta.json"
V2_30K_TOK_PATH = ROOT / "data" / "phase8_3" / "tokenizers" / "tokenizer_v2_30k.json"
V2_30K_META_PATH = ROOT / "data" / "phase8_3" / "tokenizers" / "tokenizer_v2_30k.meta.json"
LEGACY_V3_4K_TOK_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
V3_15K_EXPECTED_VOCAB_SHA = "ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553"
V2_30K_EXPECTED_VOCAB_SHA = "ba8c9425647e3e464ea0be1e23741444cb28963749793bc327e1b1842209ccf5"
USER_AGENT = "LIGHTNING/2.5 (formerly Brainstine-Model-Lab; open-source research)"

# High-value educational categories spanning STEM, programming, engineering, humanities,
# economics, logic/reasoning, language, history, geography, literature, and general knowledge.
CATEGORY_PLAN: List[Tuple[str, str, str]] = [
    ("mathematics", "en.wikipedia.org", "Category:Mathematics"),
    ("mathematics", "en.wikipedia.org", "Category:Calculus"),
    ("mathematics", "en.wikipedia.org", "Category:Linear_algebra"),
    ("mathematics", "en.wikipedia.org", "Category:Abstract_algebra"),
    ("mathematics", "en.wikipedia.org", "Category:Real_analysis"),
    ("mathematics", "en.wikipedia.org", "Category:Complex_analysis"),
    ("mathematics", "en.wikipedia.org", "Category:Number_theory"),
    ("mathematics", "en.wikipedia.org", "Category:Probability_theory"),
    ("mathematics", "en.wikipedia.org", "Category:Geometry"),
    ("mathematics", "en.wikipedia.org", "Category:Topology"),
    ("mathematics", "en.wikipedia.org", "Category:Differential_equations"),
    ("mathematics", "en.wikipedia.org", "Category:Combinatorics"),
    ("mathematics", "en.wikipedia.org", "Category:Graph_theory"),
    ("mathematics", "en.wikipedia.org", "Category:Numerical_analysis"),
    ("physics", "en.wikipedia.org", "Category:Physics"),
    ("physics", "en.wikipedia.org", "Category:Classical_mechanics"),
    ("physics", "en.wikipedia.org", "Category:Quantum_mechanics"),
    ("physics", "en.wikipedia.org", "Category:Electromagnetism"),
    ("physics", "en.wikipedia.org", "Category:Thermodynamics"),
    ("physics", "en.wikipedia.org", "Category:Statistical_mechanics"),
    ("physics", "en.wikipedia.org", "Category:Optics"),
    ("physics", "en.wikipedia.org", "Category:Astrophysics"),
    ("physics", "en.wikipedia.org", "Category:Condensed_matter_physics"),
    ("physics", "en.wikipedia.org", "Category:Nuclear_physics"),
    ("physics", "en.wikipedia.org", "Category:Particle_physics"),
    ("chemistry", "en.wikipedia.org", "Category:Chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Organic_chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Physical_chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Biochemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Inorganic_chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Analytical_chemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Electrochemistry"),
    ("chemistry", "en.wikipedia.org", "Category:Polymer_chemistry"),
    ("biology", "en.wikipedia.org", "Category:Biology"),
    ("biology", "en.wikipedia.org", "Category:Molecular_biology"),
    ("biology", "en.wikipedia.org", "Category:Cell_biology"),
    ("biology", "en.wikipedia.org", "Category:Genetics"),
    ("biology", "en.wikipedia.org", "Category:Evolutionary_biology"),
    ("biology", "en.wikipedia.org", "Category:Neuroscience"),
    ("biology", "en.wikipedia.org", "Category:Ecology"),
    ("biology", "en.wikipedia.org", "Category:Microbiology"),
    ("biology", "en.wikipedia.org", "Category:Immunology"),
    ("computer_science", "en.wikipedia.org", "Category:Computer_science"),
    ("computer_science", "en.wikipedia.org", "Category:Algorithms"),
    ("computer_science", "en.wikipedia.org", "Category:Data_structures"),
    ("computer_science", "en.wikipedia.org", "Category:Operating_systems"),
    ("computer_science", "en.wikipedia.org", "Category:Computer_networks"),
    ("computer_science", "en.wikipedia.org", "Category:Database_management_systems"),
    ("computer_science", "en.wikipedia.org", "Category:Artificial_intelligence"),
    ("computer_science", "en.wikipedia.org", "Category:Machine_learning"),
    ("computer_science", "en.wikipedia.org", "Category:Cryptography"),
    ("computer_science", "en.wikipedia.org", "Category:Distributed_computing"),
    ("programming", "en.wikipedia.org", "Category:Programming_languages"),
    ("programming", "en.wikipedia.org", "Category:Software_engineering"),
    ("programming", "en.wikipedia.org", "Category:Compilers"),
    ("programming", "en.wikipedia.org", "Category:Computer_programming"),
    ("engineering", "en.wikipedia.org", "Category:Electrical_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Mechanical_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Civil_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Chemical_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Aerospace_engineering"),
    ("engineering", "en.wikipedia.org", "Category:Control_theory"),
    ("engineering", "en.wikipedia.org", "Category:Robotics"),
    ("engineering", "en.wikipedia.org", "Category:Signal_processing"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Logic"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Mathematical_logic"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Epistemology"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Game_theory"),
    ("logic_reasoning", "en.wikipedia.org", "Category:Decision_theory"),
    ("history", "en.wikipedia.org", "Category:History_of_science"),
    ("history", "en.wikipedia.org", "Category:Ancient_history"),
    ("history", "en.wikipedia.org", "Category:World_history"),
    ("history", "en.wikipedia.org", "Category:Economic_history"),
    ("history", "en.wikipedia.org", "Category:History_of_technology"),
    ("geography", "en.wikipedia.org", "Category:Physical_geography"),
    ("geography", "en.wikipedia.org", "Category:Geology"),
    ("geography", "en.wikipedia.org", "Category:Climatology"),
    ("geography", "en.wikipedia.org", "Category:Oceanography"),
    ("geography", "en.wikipedia.org", "Category:Meteorology"),
    ("economics", "en.wikipedia.org", "Category:Economics"),
    ("economics", "en.wikipedia.org", "Category:Macroeconomics"),
    ("economics", "en.wikipedia.org", "Category:Microeconomics"),
    ("economics", "en.wikipedia.org", "Category:Econometrics"),
    ("language", "en.wikipedia.org", "Category:Linguistics"),
    ("language", "en.wikipedia.org", "Category:English_grammar"),
    ("language", "en.wikipedia.org", "Category:Semantics"),
    ("language", "en.wikipedia.org", "Category:Phonology"),
    ("literature", "en.wikipedia.org", "Category:Literary_theory"),
    ("literature", "en.wikipedia.org", "Category:World_literature"),
    ("literature", "en.wikipedia.org", "Category:Classical_literature"),
    ("general_knowledge", "simple.wikipedia.org", "Category:Science"),
    ("general_knowledge", "simple.wikipedia.org", "Category:Mathematics"),
    ("general_knowledge", "simple.wikipedia.org", "Category:History"),
    ("general_knowledge", "simple.wikipedia.org", "Category:Geography"),
    ("general_knowledge", "en.wikibooks.org", "Category:Book:Mathematics"),
    ("general_knowledge", "en.wikibooks.org", "Category:Book:Physics"),
    ("general_knowledge", "en.wikibooks.org", "Category:Book:Computing"),
    ("medicine_health", "en.wikipedia.org", "Category:Medicine"),
    ("medicine_health", "en.wikipedia.org", "Category:Human_anatomy"),
    ("medicine_health", "en.wikipedia.org", "Category:Physiology"),
    ("medicine_health", "en.wikipedia.org", "Category:Public_health"),
    ("medicine_health", "en.wikipedia.org", "Category:Pharmacology"),
    ("medicine_health", "en.wikipedia.org", "Category:Nutrition"),
    ("finance", "en.wikipedia.org", "Category:Finance"),
    ("finance", "en.wikipedia.org", "Category:Corporate_finance"),
    ("finance", "en.wikipedia.org", "Category:Financial_markets"),
    ("business", "en.wikipedia.org", "Category:Business"),
    ("business", "en.wikipedia.org", "Category:Management"),
    ("business", "en.wikipedia.org", "Category:Marketing"),
    ("law", "en.wikipedia.org", "Category:Law"),
    ("law", "en.wikipedia.org", "Category:Constitutional_law"),
    ("law", "en.wikipedia.org", "Category:International_law"),
    ("law", "en.wikipedia.org", "Category:Contract_law"),
    ("philosophy", "en.wikipedia.org", "Category:Philosophy"),
    ("philosophy", "en.wikipedia.org", "Category:Ethics"),
    ("philosophy", "en.wikipedia.org", "Category:Philosophy_of_science"),
    ("philosophy", "en.wikipedia.org", "Category:Metaphysics"),
    ("social_sciences", "en.wikipedia.org", "Category:Sociology"),
    ("social_sciences", "en.wikipedia.org", "Category:Psychology"),
    ("social_sciences", "en.wikipedia.org", "Category:Political_science"),
    ("social_sciences", "en.wikipedia.org", "Category:Anthropology"),
    ("everyday_knowledge", "simple.wikipedia.org", "Category:Everyday_life"),
    ("everyday_knowledge", "simple.wikipedia.org", "Category:Technology"),
    ("everyday_knowledge", "simple.wikipedia.org", "Category:Health"),
    ("everyday_knowledge", "en.wikipedia.org", "Category:Cooking"),
    # Canonical 49-subject expansion (fills all remaining gaps across all 6 pillars)
    ("statistics", "en.wikipedia.org", "Category:Statistics"),
    ("statistics", "en.wikipedia.org", "Category:Statistical_inference"),
    ("botany", "en.wikipedia.org", "Category:Botany"),
    ("botany", "en.wikipedia.org", "Category:Plant_physiology"),
    ("zoology", "en.wikipedia.org", "Category:Zoology"),
    ("astronomy", "en.wikipedia.org", "Category:Astronomy"),
    ("astronomy", "en.wikipedia.org", "Category:Cosmology"),
    ("earth_science", "en.wikipedia.org", "Category:Earth_sciences"),
    ("environmental_science", "en.wikipedia.org", "Category:Environmental_science"),
    ("software_engineering", "en.wikipedia.org", "Category:Software_architecture"),
    ("artificial_intelligence", "en.wikipedia.org", "Category:Natural_language_processing"),
    ("artificial_intelligence", "en.wikipedia.org", "Category:Computer_vision"),
    ("machine_learning", "en.wikipedia.org", "Category:Deep_learning"),
    ("robotics", "en.wikipedia.org", "Category:Robot_kinematics"),
    ("electrical_engineering", "en.wikipedia.org", "Category:Electronics"),
    ("electrical_engineering", "en.wikipedia.org", "Category:Semiconductor_devices"),
    ("mechanical_engineering", "en.wikipedia.org", "Category:Fluid_mechanics"),
    ("mechanical_engineering", "en.wikipedia.org", "Category:Materials_science"),
    ("civil_engineering", "en.wikipedia.org", "Category:Structural_engineering"),
    ("world_history", "en.wikipedia.org", "Category:Modern_history"),
    ("geography", "en.wikipedia.org", "Category:Human_geography"),
    ("psychology", "en.wikipedia.org", "Category:Cognitive_psychology"),
    ("sociology", "en.wikipedia.org", "Category:Social_institutions"),
    ("political_science", "en.wikipedia.org", "Category:Comparative_politics"),
    ("law_civics", "en.wikipedia.org", "Category:Jurisprudence"),
    ("entrepreneurship", "en.wikipedia.org", "Category:Entrepreneurship"),
    ("accounting", "en.wikipedia.org", "Category:Accounting"),
    ("agriculture", "en.wikipedia.org", "Category:Agriculture"),
    ("education", "en.wikipedia.org", "Category:Education"),
    ("communication", "en.wikipedia.org", "Category:Communication"),
    ("research_methodology", "en.wikipedia.org", "Category:Scientific_method"),
    ("english_language", "en.wikipedia.org", "Category:English_language"),
    ("grammar", "en.wikipedia.org", "Category:Grammar"),
    ("linguistics", "en.wikipedia.org", "Category:Syntax"),
    ("writing", "en.wikipedia.org", "Category:Writing"),
    ("art", "en.wikipedia.org", "Category:Art_history"),
    ("music_theory", "en.wikipedia.org", "Category:Music_theory"),
    ("design", "en.wikipedia.org", "Category:Graphic_design"),
    ("everyday_science", "simple.wikipedia.org", "Category:Biology"),
    ("problem_solving", "en.wikipedia.org", "Category:Problem_solving"),
    ("practical_technology", "simple.wikipedia.org", "Category:Computer_science"),
    ("digital_literacy", "en.wikipedia.org", "Category:Media_literacy"),
    ("everyday_mathematics", "simple.wikipedia.org", "Category:Geometry"),
]

ALLOWED_LICENSES = {"CC-BY-SA-4.0", "CC-BY-4.0", "CC0-1.0", "Public Domain"}


def _check_text_quality(text: str, min_chars: int = 600) -> Tuple[bool, str]:
    """Reject empty/short, repetitive, or heavily non-printable documents."""
    if not text or len(text) < min_chars:
        return False, "too_short"
    printable_ratio = sum(1 for ch in text if ch.isprintable() or ch in "\n\t") / max(1, len(text))
    if printable_ratio < 0.95:
        return False, "low_printable_ratio"
    ascii_ratio = sum(1 for ch in text if ord(ch) < 128) / max(1, len(text))
    if ascii_ratio < 0.85:
        return False, "non_ascii_heavy"
    words = text.lower().split()
    if len(words) < 80:
        return False, "too_few_words"
    if len(words) >= 60:
        ngrams = [tuple(words[i : i + 5]) for i in range(0, min(len(words) - 4, 400))]
        if ngrams:
            unique_ratio = len(set(ngrams)) / len(ngrams)
            if unique_ratio < 0.65:
                return False, "high_repetition"
    return True, "ok"


def _simhash64(text: str) -> int:
    """Fast deterministic 64-bit word-shingle SimHash for near-duplicate detection."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < 4:
        return 0
    weights = [0] * 64
    for i in range(0, min(len(tokens) - 2, 1200), 2):
        shingle = f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}".encode("utf-8")
        digest = int.from_bytes(hashlib.blake2b(shingle, digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if (digest & (1 << bit)) else -1
    sig = 0
    for bit, w in enumerate(weights):
        if w > 0:
            sig |= (1 << bit)
    return sig


def _is_near_duplicate(sig: int, seen_buckets: Dict[int, List[int]], max_hamming: int = 3) -> bool:
    """LSH-bucketed Hamming check across 4x16-bit bands (pigeonhole exact <=3 bits)."""
    if sig == 0:
        return False
    for band in range(4):
        key = (band << 16) | ((sig >> (band * 16)) & 0xFFFF)
        for existing in seen_buckets.get(key, ()):
            if (sig ^ existing).bit_count() <= max_hamming:
                return True
    for band in range(4):
        key = (band << 16) | ((sig >> (band * 16)) & 0xFFFF)
        seen_buckets.setdefault(key, []).append(sig)
    return False


def _ledger_hash_bytes(text: str) -> bytes:
    """Match Phase 19 `.dedup_ledger.sqlite` canonical SHA-256 key."""
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).digest()


def _norm_lower_sha256_bytes(text: str) -> bytes:
    """Case-insensitive whitespace-normalized SHA-256 key for anti-leakage matching."""
    return hashlib.sha256(" ".join(text.strip().lower().split()).encode("utf-8")).digest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_target_tokenizers(
    *,
    v3_15k_path: Path = V3_15K_TOK_PATH,
    v2_30k_path: Path = V2_30K_TOK_PATH,
    v3_15k_meta_path: Path = V3_15K_META_PATH,
    v2_30k_meta_path: Path = V2_30K_META_PATH,
    expected_v3_15k_vocab_sha: str = V3_15K_EXPECTED_VOCAB_SHA,
    expected_v2_30k_vocab_sha: str = V2_30K_EXPECTED_VOCAB_SHA,
) -> Dict[str, Any]:
    """Load and cryptographically verify both exact target tokenizers (never V3-4K fallback)."""
    if not v3_15k_path.is_file():
        raise FileNotFoundError(f"V3_15K_TOKENIZER_MISSING: {v3_15k_path}")
    if not v2_30k_path.is_file():
        raise FileNotFoundError(f"V2_30K_TOKENIZER_MISSING: {v2_30k_path}")

    tok_v3_15k = BrainstineTokenizer.load(v3_15k_path)
    tok_v2_30k = BrainstineTokenizerV4.load(v2_30k_path)

    if int(tok_v3_15k.vocab_size) != 15_000:
        raise ValueError(f"V3_15K_VOCAB_SIZE_MISMATCH: expected 15000, got {tok_v3_15k.vocab_size}")
    if int(tok_v2_30k.vocab_size) != 30_000:
        raise ValueError(f"V2_30K_VOCAB_SIZE_MISMATCH: expected 30000, got {tok_v2_30k.vocab_size}")

    v3_15k_file_sha = _sha256_file(v3_15k_path)
    v2_30k_file_sha = _sha256_file(v2_30k_path)
    if v3_15k_meta_path.is_file():
        m15 = json.loads(v3_15k_meta_path.read_text(encoding="utf-8"))
        if m15.get("artifact_sha256") and v3_15k_file_sha != m15["artifact_sha256"]:
            raise ValueError(f"V3_15K_ARTIFACT_SHA_MISMATCH: {v3_15k_file_sha} != {m15['artifact_sha256']}")
        if m15.get("vocab_sha256"):
            expected_v3_15k_vocab_sha = str(m15["vocab_sha256"])
    if v2_30k_meta_path.is_file():
        m30 = json.loads(v2_30k_meta_path.read_text(encoding="utf-8"))
        if m30.get("artifact_sha256") and v2_30k_file_sha != m30["artifact_sha256"]:
            raise ValueError(f"V2_30K_ARTIFACT_SHA_MISMATCH: {v2_30k_file_sha} != {m30['artifact_sha256']}")
        if m30.get("vocab_sha256"):
            expected_v2_30k_vocab_sha = str(m30["vocab_sha256"])

    if expected_v3_15k_vocab_sha and tok_v3_15k.vocab_sha256 != expected_v3_15k_vocab_sha:
        raise ValueError(
            f"V3_15K_VOCAB_SHA_MISMATCH: {tok_v3_15k.vocab_sha256} != {expected_v3_15k_vocab_sha}"
        )
    if expected_v2_30k_vocab_sha and tok_v2_30k.vocab_sha256 != expected_v2_30k_vocab_sha:
        raise ValueError(
            f"V2_30K_VOCAB_SHA_MISMATCH: {tok_v2_30k.vocab_sha256} != {expected_v2_30k_vocab_sha}"
        )

    return {
        "v3_15k": {
            "tokenizer": tok_v3_15k,
            "path": v3_15k_path,
            "vocab_size": int(tok_v3_15k.vocab_size),
            "vocab_sha256": tok_v3_15k.vocab_sha256,
            "file_sha256": v3_15k_file_sha,
        },
        "v2_30k": {
            "tokenizer": tok_v2_30k,
            "path": v2_30k_path,
            "vocab_size": int(tok_v2_30k.vocab_size),
            "vocab_sha256": tok_v2_30k.vocab_sha256,
            "file_sha256": v2_30k_file_sha,
        },
    }


def _http_get_json(url: str, timeout: int = 12, retries: int = 2) -> Dict[str, Any]:
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = min(float(retry_after), 8.0) if (retry_after and retry_after.isdigit()) else 1.5 * (attempt + 1)
                time.sleep(wait_s)
                continue
            raise
    return {}


def _strip_nested_braces(text: str, open_ch: str, close_ch: str) -> str:
    """Iteratively remove balanced double-brace/table blocks without catastrophic regex backtracking."""
    out: List[str] = []
    i = 0
    n = len(text)
    depth = 0
    olen = len(open_ch)
    clen = len(close_ch)
    while i < n:
        if text[i : i + olen] == open_ch:
            depth += 1
            i += olen
        elif depth > 0 and text[i : i + clen] == close_ch:
            depth -= 1
            i += clen
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


def strip_wikitext(raw: str) -> str:
    """Convert MediaWiki wikitext into clean plain educational prose."""
    if not raw:
        return ""
    s = raw
    # Drop HTML comments and <ref>...</ref> / <ref .../> blocks
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.DOTALL)
    s = re.sub(r"<ref\b[^>]*>.*?</ref>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<ref\b[^>]*/\s*>", " ", s, flags=re.IGNORECASE)
    # Replace <math>...</math> inner formula spacing cleanly before stripping remaining tags
    s = re.sub(r"</?math[^>]*>", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    # Drop templates {{...}} and wiki tables {|...|}
    s = _strip_nested_braces(s, "{|", "|}")
    s = _strip_nested_braces(s, "{{", "}}")
    # Drop File / Image / Category links (which can contain nested brackets)
    s = re.sub(r"\[\[(?:File|Image|Category|Special|Portal|Wikipedia):[^\n\]]*(?:\[\[[^\]]*\]\][^\n\]]*)*\]\]", " ", s, flags=re.IGNORECASE)
    # Convert internal wikilinks [[Target|Label]] -> Label and [[Target]] -> Target
    s = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    # Convert external links [https://... label] -> label
    s = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[https?://[^\s\]]+\]", " ", s)
    # Remove bold/italic markup
    s = re.sub(r"'{2,5}", "", s)
    # Strip trailing boilerplate sections early so clean_educational_text sees clean prose
    s = re.split(
        r"\n={2,4}\s*(?:See also|References|Notes|Citations|Further reading|External links|Bibliography|Sources)\s*={2,4}",
        s,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    # Convert remaining wiki headings == Heading == -> Heading (let clean_educational_text normalize too)
    s = re.sub(r"^(=+)\s*([^=]+?)\s*\1\s*$", r"\1 \2 \1", s, flags=re.MULTILINE)
    # Collapse excessive blank lines
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _list_category_titles(host: str, category: str, limit: int = 80, include_subcats: bool = True) -> List[str]:
    titles: List[str] = []
    subcats: List[str] = []
    seen_titles: Set[str] = set()
    cmcontinue: Optional[str] = None
    while len(titles) < limit:
        batch_lim = min(500, max(1, limit - len(titles)))
        q: Dict[str, str] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "page|subcat" if include_subcats else "page",
            "cmlimit": str(batch_lim),
            "format": "json",
        }
        if cmcontinue:
            q["cmcontinue"] = cmcontinue
        url = f"https://{host}/w/api.php?{urllib.parse.urlencode(q)}"
        try:
            data = _http_get_json(url)
            members = data.get("query", {}).get("categorymembers", [])
            for m in members:
                ns = int(m.get("ns", 0))
                t = m.get("title")
                if not t:
                    continue
                if ns == 0 and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
                elif ns == 14 and include_subcats and t not in subcats:
                    subcats.append(t)
            cmcontinue = (data.get("continue") or {}).get("cmcontinue")
            if not cmcontinue or not members:
                break
        except Exception:
            break
    if include_subcats and len(titles) < limit and subcats:
        for sc in subcats[:14]:
            if len(titles) >= limit:
                break
            sub_pages = _list_category_titles(host, sc, limit=min(160, limit - len(titles)), include_subcats=False)
            for t in sub_pages:
                if t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
                    if len(titles) >= limit:
                        break
    return titles[:limit]


def _parse_rightsinfo_license(rights_url: str, rights_text: str) -> Optional[str]:
    """Map MediaWiki siteinfo rightsinfo strictly to an approved license (never assume)."""
    blob = f"{rights_url} {rights_text}".lower()
    if "creativecommons.org/licenses/by-sa/4.0" in blob or "attribution-share alike 4.0" in blob or "attribution-sharealike 4.0" in blob:
        return "CC-BY-SA-4.0"
    if "creativecommons.org/licenses/by/4.0" in blob or "attribution 4.0" in blob:
        return "CC-BY-4.0"
    if "creativecommons.org/publicdomain/zero/1.0" in blob or "cc0" in blob:
        return "CC0-1.0"
    if "public domain" in blob:
        return "Public Domain"
    return None


def _verify_host_rightsinfo(host: str, cache: Dict[str, Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Query live MediaWiki meta=siteinfo&siprop=rightsinfo to verify permitted usage & attribution."""
    if host in cache:
        return cache[host]
    url = f"https://{host}/w/api.php?action=query&meta=siteinfo&siprop=rightsinfo&format=json"
    try:
        data = _http_get_json(url, timeout=12)
        ri = data.get("query", {}).get("rightsinfo", {})
        r_url = str(ri.get("url") or "").strip()
        r_text = str(ri.get("text") or "").strip()
        canonical = _parse_rightsinfo_license(r_url, r_text)
        if canonical and canonical in ALLOWED_LICENSES:
            ev = {
                "canonical_license": canonical,
                "rights_url": r_url,
                "rights_text": r_text,
                "verified_via": "mediawiki_siteinfo_rightsinfo",
                "host": host,
                "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            cache[host] = ev
            return ev
    except Exception:
        pass
    cache[host] = None
    return None


def _count_tokens_with_single_eos(tok: Any, text: str) -> Tuple[int, int]:
    """Return (total_tokens_with_1_eos_boundary, content_tokens_excl_eos) matching shard builder & loader."""
    ids = tok.encode(text, add_bos=False, add_eos=False)
    content_n = len(ids)
    eos_id = int(tok.eos_token_id)
    eos_added = 1 if (not ids or ids[-1] != eos_id) else 0
    return content_n + eos_added, content_n


def _fetch_revisions_batch(host: str, titles: List[str]) -> List[Dict[str, Any]]:
    """Fetch up to 20 full-page wikitext revisions + ids + timestamps + siteinfo rights per request."""
    if not titles:
        return []
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "meta": "siteinfo",
            "siprop": "rightsinfo",
            "prop": "revisions|info",
            "rvprop": "content|ids|timestamp",
            "rvslots": "main",
            "inprop": "url",
            "titles": "|".join(titles[:20]),
            "format": "json",
            "redirects": "1",
        }
    )
    url = f"https://{host}/w/api.php?{params}"
    try:
        data = _http_get_json(url, timeout=20)
        q_block = data.get("query", {})
        ri = q_block.get("rightsinfo", {}) or {}
        r_url = str(ri.get("url") or "").strip()
        r_text = str(ri.get("text") or "").strip()
        canonical_lic = _parse_rightsinfo_license(r_url, r_text)
        pages = q_block.get("pages", {})
        out: List[Dict[str, Any]] = []
        for pid, p in pages.items():
            if str(pid).startswith("-"):
                continue
            revs = p.get("revisions") or []
            if not revs:
                continue
            rev0 = revs[0] or {}
            revid = rev0.get("revid")
            parentid = rev0.get("parentid")
            rev_ts = str(rev0.get("timestamp") or "")
            raw_wt = ((rev0.get("slots") or {}).get("main") or {}).get("*", "")
            text = strip_wikitext(raw_wt)
            title = (p.get("title") or "").strip()
            fullurl = p.get("fullurl") or f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            if text and title:
                out.append({
                    "pageid": str(pid),
                    "revid": int(revid) if revid is not None else None,
                    "parentid": int(parentid) if parentid is not None else None,
                    "rev_timestamp": rev_ts,
                    "title": title,
                    "text": text,
                    "url": fullurl,
                    "host": host,
                    "rights_url": r_url,
                    "rights_text": r_text,
                    "verified_license": canonical_lic,
                })
        return out
    except Exception:
        return []


def _fetch_extract_batch(host: str, titles: List[str]) -> List[Dict[str, Any]]:
    if not titles:
        return []
    if len(titles) > 1:
        rev_res = _fetch_revisions_batch(host, titles[:20])
        if rev_res:
            return rev_res
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts|info",
            "explaintext": "1",
            "inprop": "url",
            "exlimit": "max",
            "titles": "|".join(titles[:20]),
            "format": "json",
            "redirects": "1",
        }
    )
    url = f"https://{host}/w/api.php?{params}"
    try:
        data = _http_get_json(url, timeout=15)
        pages = data.get("query", {}).get("pages", {})
        out: List[Dict[str, Any]] = []
        for pid, p in pages.items():
            if str(pid).startswith("-"):
                continue
            extract = (p.get("extract") or "").strip()
            title = (p.get("title") or "").strip()
            fullurl = p.get("fullurl") or f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            if extract and title:
                out.append({"pageid": str(pid), "title": title, "text": extract, "url": fullurl, "host": host})
        return out
    except Exception:
        return []


def _load_existing_ledger_hashes(p19_ledger: Path, new_ledger: Path) -> Tuple[Set[bytes], Dict[str, int]]:
    seen: Set[bytes] = set()
    counts: Dict[str, int] = {"p19_train": 0, "p19_val": 0, "p19_test": 0, "new_train": 0, "new_val": 0, "new_test": 0}
    if p19_ledger.is_file():
        con = sqlite3.connect(str(p19_ledger))
        for h, sp in con.execute("SELECT hash, split FROM doc_hashes").fetchall():
            seen.add(bytes(h))
            key = f"p19_{sp}"
            counts[key] = counts.get(key, 0) + 1
        con.close()
    if new_ledger.is_file():
        con = sqlite3.connect(str(new_ledger))
        for h, sp in con.execute("SELECT hash, split FROM doc_hashes").fetchall():
            seen.add(bytes(h))
            key = f"new_{sp}"
            counts[key] = counts.get(key, 0) + 1
        con.close()
    return seen, counts


def _preload_local_split_hashes(
    repo_root: Path,
    seen_hashes: Set[bytes],
    seen_norm_hashes: Set[bytes],
    simhash_buckets: Dict[int, List[int]],
) -> int:
    """Pre-load hashes from ALL approved local val/test/train JSONLs to prevent dupes & leakage."""
    from brainstine.phase8_2_corpus import LOCAL_APPROVED_SOURCES, _extract_doc_text

    preload_paths: List[Path] = [
        repo_root / "data/phase8_2/dedup/test_docs.jsonl",
        repo_root / "data/phase8_2/dedup/val_docs.jsonl",
        repo_root / "data/phase8_2/dedup/train_docs.jsonl",
    ]
    for spec in LOCAL_APPROVED_SOURCES:
        rel = spec["path"]
        if rel.endswith("wikimedia_1b_stream.jsonl"):
            continue
        p = repo_root / rel
        if p not in preload_paths:
            preload_paths.append(p)

    loaded = 0
    for fp in preload_paths:
        if not fp.is_file():
            continue
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = _extract_doc_text(rec)
                if not txt:
                    continue
                seen_hashes.add(_ledger_hash_bytes(txt))
                seen_norm_hashes.add(_norm_lower_sha256_bytes(txt))
                sh_raw = rec.get("simhash64")
                if isinstance(sh_raw, int) and sh_raw != 0:
                    sh = sh_raw
                elif isinstance(sh_raw, str) and len(sh_raw) <= 16:
                    try:
                        sh = int(sh_raw, 16)
                    except ValueError:
                        sh = _simhash64(txt)
                else:
                    sh = _simhash64(txt)
                if sh != 0:
                    for band in range(4):
                        bucket = simhash_buckets.setdefault((band << 16) | ((sh >> (band * 16)) & 0xFFFF), [])
                        if len(bucket) < 128:
                            bucket.append(sh)
                loaded += 1
    return loaded


def _init_new_ledger(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS doc_hashes (
            hash BLOB PRIMARY KEY,
            split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
            doc_id TEXT NOT NULL,
            source TEXT NOT NULL,
            source_url TEXT NOT NULL,
            license TEXT NOT NULL,
            subject TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            acquired_at_utc TEXT NOT NULL,
            token_count_v3_15k INTEGER NOT NULL DEFAULT 0,
            token_count_v2_30k INTEGER NOT NULL DEFAULT 0,
            norm_hash_hex TEXT NOT NULL DEFAULT ''
        ) WITHOUT ROWID
        """
    )
    existing_cols = {row[1] for row in con.execute("PRAGMA table_info(doc_hashes)").fetchall()}
    if "token_count_v3_15k" not in existing_cols:
        con.execute("ALTER TABLE doc_hashes ADD COLUMN token_count_v3_15k INTEGER NOT NULL DEFAULT 0")
    if "token_count_v2_30k" not in existing_cols:
        con.execute("ALTER TABLE doc_hashes ADD COLUMN token_count_v2_30k INTEGER NOT NULL DEFAULT 0")
    if "norm_hash_hex" not in existing_cols:
        con.execute("ALTER TABLE doc_hashes ADD COLUMN norm_hash_hex TEXT NOT NULL DEFAULT ''")
    con.commit()
    return con


def _recover_interrupted_stream_and_ledger(
    *,
    jsonl_path: Path,
    quarantine_path: Path,
    ledger_path: Path,
    tok_v3_15k: Any,
    tok_v2_30k: Any,
) -> Dict[str, Any]:
    """Heal truncated JSONL lines & reconcile stream records with SQLite ledger without double-counting."""
    con = _init_new_ledger(ledger_path)
    valid_records: List[Dict[str, Any]] = []
    quarantined = 0
    seen_stream_hashes: Set[bytes] = set()
    dup_stream_lines = 0

    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, raw_line in enumerate(fh, 1):
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    quarantined += 1
                    with quarantine_path.open("a", encoding="utf-8") as qf:
                        qf.write(json.dumps({"line": idx, "reason": "corrupt_json_line", "raw_prefix": s[:400]}) + "\n")
                    continue
                txt = str(rec.get("text") or "")
                lic = str(rec.get("license") or "").strip()
                if not txt or lic not in ALLOWED_LICENSES:
                    quarantined += 1
                    with quarantine_path.open("a", encoding="utf-8") as qf:
                        qf.write(json.dumps({"line": idx, "reason": "missing_text_or_unapproved_license", "doc_id": rec.get("doc_id")}) + "\n")
                    continue
                h_bytes = _ledger_hash_bytes(txt)
                if h_bytes in seen_stream_hashes:
                    dup_stream_lines += 1
                    continue
                seen_stream_hashes.add(h_bytes)
                valid_records.append(rec)

        if quarantined > 0 or dup_stream_lines > 0:
            tmp_jsonl = jsonl_path.with_name(jsonl_path.name + f".{os.getpid()}.tmp")
            with tmp_jsonl.open("w", encoding="utf-8") as out_f:
                for r in valid_records:
                    out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp_jsonl, jsonl_path)

    existing_rows = {
        bytes(r[0]): (int(r[1]), int(r[2]))
        for r in con.execute("SELECT hash, token_count_v3_15k, token_count_v2_30k FROM doc_hashes").fetchall()
    }
    reconciled_inserts = 0
    repaired_token_counts = 0
    for rec in valid_records:
        txt = str(rec["text"])
        h_bytes = _ledger_hash_bytes(txt)
        norm_hex = str(rec.get("normalized_sha256") or _norm_lower_sha256_bytes(txt).hex())
        n15 = int(rec.get("token_count_v3_15k") or 0)
        n30 = int(rec.get("token_count_v2_30k") or 0)
        if n15 <= 0:
            n15, _ = _count_tokens_with_single_eos(tok_v3_15k, txt)
        if n30 <= 0:
            n30, _ = _count_tokens_with_single_eos(tok_v2_30k, txt)
        if h_bytes not in existing_rows:
            split = str(rec.get("split") or "train")
            if split not in ("train", "val", "test"):
                split = "train"
            con.execute(
                """
                INSERT OR IGNORE INTO doc_hashes
                (hash, split, doc_id, source, source_url, license, subject, token_count,
                 acquired_at_utc, token_count_v3_15k, token_count_v2_30k, norm_hash_hex)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    h_bytes,
                    split,
                    str(rec.get("doc_id") or f"rec_{h_bytes.hex()[:12]}"),
                    str(rec.get("source") or "wikimedia_open"),
                    str(rec.get("source_url") or ""),
                    str(rec["license"]),
                    str(rec.get("subject") or "general_knowledge"),
                    n15,
                    str(rec.get("acquired_at_utc") or datetime.now(timezone.utc).isoformat()),
                    n15,
                    n30,
                    norm_hex,
                ),
            )
            reconciled_inserts += 1
        elif existing_rows[h_bytes] == (0, 0) or existing_rows[h_bytes][0] <= 0 or existing_rows[h_bytes][1] <= 0:
            con.execute(
                "UPDATE doc_hashes SET token_count_v3_15k=?, token_count_v2_30k=?, norm_hash_hex=? WHERE hash=?",
                (n15, n30, norm_hex, h_bytes),
            )
            repaired_token_counts += 1

    con.commit()
    con.close()
    return {
        "valid_stream_records": len(valid_records),
        "quarantined_corrupt_lines": quarantined,
        "deduped_stream_lines": dup_stream_lines,
        "reconciled_sqlite_inserts": reconciled_inserts,
        "repaired_sqlite_token_counts": repaired_token_counts,
    }


def compute_existing_local_corpus_accounting(
    *,
    repo_root: Path = ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    tok_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute (with mtime/size cache) unique existing approved base corpus totals under V3-15K and V2-30K."""
    from brainstine.phase8_2_corpus import LOCAL_APPROVED_SOURCES, collect_and_deduplicate_local_corpus

    if tok_bundle is None:
        tok_bundle = load_and_verify_target_tokenizers()
    v3_sha = tok_bundle["v3_15k"]["vocab_sha256"]
    v2_sha = tok_bundle["v2_30k"]["vocab_sha256"]
    cache_path = out_dir / "existing_base_accounting_cache.json"

    sig_parts = []
    for spec in LOCAL_APPROVED_SOURCES:
        if spec["path"].endswith("wikimedia_1b_stream.jsonl"):
            continue
        p = repo_root / spec["path"]
        if p.is_file():
            st = p.stat()
            sig_parts.append([spec["path"], int(st.st_size), int(st.st_mtime_ns)])
    sig_hash = hashlib.sha256(
        json.dumps({"v3": v3_sha, "v2": v2_sha, "files": sig_parts}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("signature_sha256") == sig_hash:
                return cached
        except Exception:
            pass

    # Temporarily compute without wikimedia_1b_stream.jsonl by filtering LOCAL_APPROVED_SOURCES clean slice
    res = collect_and_deduplicate_local_corpus(repo_root)
    docs_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        for d in res["docs_by_split"][sp]:
            if not str(d.get("source_file", "")).endswith("wikimedia_1b_stream.jsonl"):
                docs_by_split[sp].append(d)

    t15 = tok_bundle["v3_15k"]["tokenizer"]
    t30 = tok_bundle["v2_30k"]["tokenizer"]
    split_counts: Dict[str, Dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        docs = docs_by_split[sp]
        v3_tot = v3_content = 0
        v2_tot = v2_content = 0
        for d in docs:
            t_v3, c_v3 = _count_tokens_with_single_eos(t15, d["text"])
            t_v2, c_v2 = _count_tokens_with_single_eos(t30, d["text"])
            v3_tot += t_v3
            v3_content += c_v3
            v2_tot += t_v2
            v2_content += c_v2
        split_counts[sp] = {
            "unique_docs": len(docs),
            "eos_boundary_tokens": len(docs),
            "v3_15k_total_tokens": v3_tot,
            "v3_15k_content_tokens_excl_eos": v3_content,
            "v2_30k_total_tokens": v2_tot,
            "v2_30k_content_tokens_excl_eos": v2_content,
        }

    summary = {
        "schema_version": "brainstine_existing_base_accounting_v1",
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "signature_sha256": sig_hash,
        "excludes_wikimedia_stream": True,
        "eos_rule": "exactly_one_eos_per_document_no_double_eos",
        "splits": split_counts,
        "v3_15k_vocab_sha256": v3_sha,
        "v2_30k_vocab_sha256": v2_sha,
    }
    _atomic_write_json(cache_path, summary)
    return summary


def _assign_split(doc_hash_hex: str, val_frac: float = 0.05, test_frac: float = 0.05) -> str:
    bucket = int(doc_hash_hex[:8], 16) / float(0xFFFFFFFF)
    if bucket < val_frac:
        return "val"
    if bucket < val_frac + test_frac:
        return "test"
    return "train"


def acquire_batch(
    *,
    out_dir: Path,
    v3_15k_tok_path: Path = V3_15K_TOK_PATH,
    v2_30k_tok_path: Path = V2_30K_TOK_PATH,
    tok_path: Optional[Path] = None,
    include_legacy_v3_4k: bool = False,
    max_new_docs: int = 250,
    max_categories: int = 250,
    titles_per_category: int = 40,
    workers: int = 4,
    min_chars: int = 600,
    subjects_filter: Optional[Set[str]] = None,
    round_robin: bool = True,
    ignore_completed_for_missing: bool = True,
    preload_local_splits: bool = True,
    repo_root: Path = ROOT,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched_dir = out_dir / "fetched"
    fetched_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "acquisition_state.json"
    new_ledger_path = out_dir / ".dedup_ledger_1b.sqlite"
    jsonl_path = fetched_dir / "wikimedia_1b_stream.jsonl"
    reject_log_path = out_dir / "rejected_log.jsonl"
    quarantine_path = out_dir / "quarantined_records.jsonl"

    tok_bundle = load_and_verify_target_tokenizers(
        v3_15k_path=v3_15k_tok_path,
        v2_30k_path=v2_30k_tok_path,
    )
    tok_v3_15k = tok_bundle["v3_15k"]["tokenizer"]
    tok_v2_30k = tok_bundle["v2_30k"]["tokenizer"]
    v3_15k_sha = tok_bundle["v3_15k"]["vocab_sha256"]
    v2_30k_sha = tok_bundle["v2_30k"]["vocab_sha256"]

    recovery_stats = _recover_interrupted_stream_and_ledger(
        jsonl_path=jsonl_path,
        quarantine_path=quarantine_path,
        ledger_path=new_ledger_path,
        tok_v3_15k=tok_v3_15k,
        tok_v2_30k=tok_v2_30k,
    )

    existing_base = compute_existing_local_corpus_accounting(
        repo_root=repo_root,
        out_dir=out_dir,
        tok_bundle=tok_bundle,
    )
    base_train = existing_base["splits"]["train"]
    base_val = existing_base["splits"]["val"]
    base_test = existing_base["splits"]["test"]

    legacy_tok: Optional[BrainstineTokenizer] = None
    if include_legacy_v3_4k:
        lp = tok_path or LEGACY_V3_4K_TOK_PATH
        if lp.is_file():
            legacy_tok = BrainstineTokenizer.load(lp)

    p19_train_tokens = p19_val_tokens = p19_test_tokens = 0
    p19_manifest_sha: Optional[str] = None
    if PHASE19_MANIFEST.is_file():
        p19_manifest = json.loads(PHASE19_MANIFEST.read_text(encoding="utf-8"))
        p19_train_tokens = int(p19_manifest.get("total_train_tokens", 0))
        p19_val_tokens = int(p19_manifest.get("total_val_tokens", 0))
        p19_test_tokens = int(p19_manifest.get("total_test_tokens", 0))
        p19_manifest_sha = _sha256_file(PHASE19_MANIFEST)

    state: Dict[str, Any] = {
        "pipeline_version": "lightning_1b_acquisition_v5_120m_100m",
        "project_name": "LIGHTNING",
        "tokenizer_v3_15k_vocab_sha256": v3_15k_sha,
        "tokenizer_v2_30k_vocab_sha256": v2_30k_sha,
        "stale_tokenizer_state_reset": False,
        "historical_phase19_v3_4k_baseline": {
            "snapshot": "data/corpus_phase19_v1",
            "train_tokens_v3_4k_only": p19_train_tokens,
            "val_tokens_v3_4k_only": p19_val_tokens,
            "test_tokens_v3_4k_only": p19_test_tokens,
            "counted_toward_v3_15k_or_v2_30k_targets": False,
        },
        "newly_acquired_train_tokens_v3_15k": 0,
        "newly_acquired_val_tokens_v3_15k": 0,
        "newly_acquired_test_tokens_v3_15k": 0,
        "newly_acquired_train_tokens_v2_30k": 0,
        "newly_acquired_val_tokens_v2_30k": 0,
        "newly_acquired_test_tokens_v2_30k": 0,
        "newly_acquired_docs": 0,
        "documents_rejected_short_or_clean": 0,
        "documents_rejected_unverified_license": 0,
        "duplicates_skipped": 0,
        "completed_categories": [],
        "seen_titles": [],
        "subject_token_counts_v3_15k": {},
        "subject_token_counts_v2_30k": {},
        "runs": [],
    }
    if state_path.is_file():
        loaded_state = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(loaded_state, dict):
            prev_v3_sha = loaded_state.get("tokenizer_v3_15k_vocab_sha256")
            prev_v2_sha = loaded_state.get("tokenizer_v2_30k_vocab_sha256")
            tok_mismatch = (
                (prev_v3_sha and prev_v3_sha != v3_15k_sha)
                or (prev_v2_sha and prev_v2_sha != v2_30k_sha)
            )
            state.update(loaded_state)
            if tok_mismatch:
                state["completed_categories"] = []
                state["stale_tokenizer_state_reset"] = True
            state["tokenizer_v3_15k_vocab_sha256"] = v3_15k_sha
            state["tokenizer_v2_30k_vocab_sha256"] = v2_30k_sha
            state["pipeline_version"] = "lightning_1b_acquisition_v5_120m_100m"
            state["project_name"] = "LIGHTNING"
            state["historical_phase19_v3_4k_baseline"] = {
                "snapshot": "data/corpus_phase19_v1",
                "train_tokens_v3_4k_only": p19_train_tokens,
                "val_tokens_v3_4k_only": p19_val_tokens,
                "test_tokens_v3_4k_only": p19_test_tokens,
                "counted_toward_v3_15k_or_v2_30k_targets": False,
            }

    seen_hashes, _ = _load_existing_ledger_hashes(PHASE19_LEDGER, new_ledger_path)
    seen_norm_hashes: Set[bytes] = set()
    seen_titles: Set[str] = set()
    if jsonl_path.is_file() and jsonl_path.stat().st_size > 0:
        seen_titles.update(str(t) for t in state.get("seen_titles", []) if t)
    completed_cats: Set[str] = set(state.get("completed_categories", [])) if (jsonl_path.is_file() and jsonl_path.stat().st_size > 0) else set()
    simhash_buckets: Dict[int, List[int]] = {}
    if preload_local_splits:
        _preload_local_split_hashes(repo_root, seen_hashes, seen_norm_hashes, simhash_buckets)
    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as _efh:
            for _line in _efh:
                try:
                    _rec = json.loads(_line)
                    _txt = str(_rec.get("text") or "")
                    if _txt:
                        seen_hashes.add(_ledger_hash_bytes(_txt))
                        seen_norm_hashes.add(_norm_lower_sha256_bytes(_txt))
                    _sh = _rec.get("simhash64")
                    if isinstance(_sh, int) and _sh != 0:
                        for _b in range(4):
                            bucket = simhash_buckets.setdefault((_b << 16) | ((_sh >> (_b * 16)) & 0xFFFF), [])
                            if len(bucket) < 128:
                                bucket.append(_sh)
                    _src = _rec.get("source", "")
                    _host = {"simple_wikipedia_en": "simple.wikipedia.org", "wikibooks_en": "en.wikibooks.org"}.get(
                        _src, "en.wikipedia.org"
                    )
                    if _rec.get("title"):
                        seen_titles.add(f"{_host}:{_rec['title']}")
                except Exception:
                    continue

    con = _init_new_ledger(new_ledger_path)
    existing_subj_docs: Dict[str, int] = dict(
        con.execute("SELECT subject, COUNT(*) FROM doc_hashes WHERE split='train' GROUP BY subject").fetchall()
    )

    rights_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    verified_hosts: Set[str] = set()
    for _, host, _ in CATEGORY_PLAN[:max_categories]:
        if host not in rights_cache:
            ev = _verify_host_rightsinfo(host, rights_cache)
            if ev is not None:
                verified_hosts.add(host)

    selected_cats = [c for c in CATEGORY_PLAN[:max_categories] if c[1] in verified_hosts]
    if subjects_filter:
        selected_cats = [c for c in selected_cats if c[0] in subjects_filter]
    else:
        selected_cats = sorted(selected_cats, key=lambda c: (existing_subj_docs.get(c[0], 0), c[0]))

    cat_candidate_lists: List[Tuple[str, str, str, List[str]]] = []
    cats_exhausted_this_run: List[str] = []
    cats_visited_this_run: List[str] = []
    consecutive_cat_fails = 0
    total_available = 0

    for subj, host, cat in selected_cats:
        cat_key = f"{host}:{cat}"
        is_missing_subj = existing_subj_docs.get(subj, 0) == 0
        if cat_key in completed_cats and not (ignore_completed_for_missing and is_missing_subj):
            continue
        titles = _list_category_titles(host, cat, limit=titles_per_category)
        if titles:
            consecutive_cat_fails = 0
            cats_visited_this_run.append(cat_key)
        else:
            consecutive_cat_fails += 1
            if consecutive_cat_fails >= 6:
                break
            continue

        fresh = [t for t in titles if f"{host}:{t}" not in seen_titles or (ignore_completed_for_missing and is_missing_subj)]
        acquired_host_titles = {
            t for t in fresh if f"{host}:{t}" in seen_titles and not is_missing_subj
        }
        fresh = [t for t in fresh if t not in acquired_host_titles]
        if not fresh:
            cats_exhausted_this_run.append(cat_key)
            continue
        cat_candidate_lists.append((subj, host, cat_key, fresh))
        total_available += len(fresh)
        if not round_robin and total_available >= max_new_docs * 2:
            break
        if len(cat_candidate_lists) >= 24 and total_available >= int(max_new_docs * 1.5):
            break
        time.sleep(0.02)

    to_fetch: List[Tuple[str, str, str]] = []
    queued_keys: Set[str] = set()
    if round_robin and cat_candidate_lists:
        idx = 0
        while len(to_fetch) < max_new_docs:
            added_this_round = 0
            for subj, host, _cat_key, fresh in cat_candidate_lists:
                if idx < len(fresh):
                    t = fresh[idx]
                    t_key = f"{host}:{t}"
                    if t_key not in queued_keys:
                        queued_keys.add(t_key)
                        to_fetch.append((subj, host, t))
                        added_this_round += 1
                        if len(to_fetch) >= max_new_docs:
                            break
            if added_this_round == 0:
                break
            idx += 1
    else:
        for subj, host, _cat_key, fresh in cat_candidate_lists:
            for t in fresh:
                t_key = f"{host}:{t}"
                if t_key not in queued_keys:
                    queued_keys.add(t_key)
                    to_fetch.append((subj, host, t))
                    if len(to_fetch) >= max_new_docs:
                        break
            if len(to_fetch) >= max_new_docs:
                break

    for _subj, host, t in to_fetch:
        seen_titles.add(f"{host}:{t}")

    run_started = datetime.now(timezone.utc).isoformat()
    added_docs = 0
    added_train_v3_15k = added_val_v3_15k = added_test_v3_15k = 0
    added_train_v2_30k = added_val_v2_30k = added_test_v2_30k = 0
    rejected_count = 0
    rejected_lic_count = 0
    dup_count = 0
    reject_reasons: Counter[str] = Counter()

    batches_to_fetch: List[Tuple[str, List[Tuple[str, str]]]] = []
    by_host_queue: Dict[str, List[Tuple[str, str]]] = {}
    for subj, host, title in to_fetch:
        by_host_queue.setdefault(host, []).append((subj, title))
    for host, pairs in by_host_queue.items():
        for idx in range(0, len(pairs), 20):
            batches_to_fetch.append((host, pairs[idx : idx + 20]))

    def _fetch_batch_items(item: Tuple[str, List[Tuple[str, str]]]) -> List[Tuple[str, str, str, Optional[Dict[str, Any]]]]:
        host, pairs = item
        titles = [t for _, t in pairs]
        pages = _fetch_revisions_batch(host, titles)
        by_title = {p["title"].lower(): p for p in pages}
        results: List[Tuple[str, str, str, Optional[Dict[str, Any]]]] = []
        unmatched_pairs: List[Tuple[str, str]] = []
        for subj, title in pairs:
            p = by_title.get(title.lower())
            if p is not None:
                results.append((subj, host, title, p))
            else:
                unmatched_pairs.append((subj, title))
        used_urls = {r[3]["url"] for r in results if r[3]}
        leftover_pages = [p for p in pages if p["url"] not in used_urls]
        for (subj, title), p in zip(unmatched_pairs, leftover_pages):
            results.append((subj, host, title, p))
        for subj, title in unmatched_pairs[len(leftover_pages) :]:
            results.append((subj, host, title, None))
        return results

    with jsonl_path.open("a", encoding="utf-8") as fh, reject_log_path.open("a", encoding="utf-8") as rfh:
        def _log_reject(subj: str, host: str, title: str, reason: str, url: str = "") -> None:
            rfh.write(
                json.dumps(
                    {
                        "ts_utc": datetime.now(timezone.utc).isoformat(),
                        "subject": subj,
                        "host": host,
                        "title": title,
                        "url": url,
                        "reason": reason,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        with ThreadPoolExecutor(max_workers=max(1, min(workers, 8))) as pool:
            futs = [pool.submit(_fetch_batch_items, b) for b in batches_to_fetch]
            for fut in as_completed(futs):
                for subj, host, title, page in fut.result():
                    if not page:
                        rejected_count += 1
                        reject_reasons["fetch_empty"] += 1
                        _log_reject(subj, host, title, "fetch_empty")
                        continue

                    rev_id = page.get("revid")
                    if not rev_id:
                        rejected_count += 1
                        reject_reasons["missing_revision_id"] += 1
                        _log_reject(subj, host, page["title"], "missing_revision_id", page["url"])
                        continue

                    host_ev = rights_cache.get(host)
                    lic = page.get("verified_license") or (host_ev["canonical_license"] if host_ev else None)
                    if not lic or lic not in ALLOWED_LICENSES:
                        rejected_count += 1
                        rejected_lic_count += 1
                        reject_reasons["unverified_or_disallowed_license"] += 1
                        _log_reject(subj, host, page["title"], "unverified_or_disallowed_license", page["url"])
                        continue

                    lic_evidence = {
                        "rights_url": page.get("rights_url") or (host_ev["rights_url"] if host_ev else ""),
                        "rights_text": page.get("rights_text") or (host_ev["rights_text"] if host_ev else ""),
                        "verified_via": "mediawiki_siteinfo_rightsinfo",
                        "host": host,
                    }

                    raw_text = page["text"]
                    cleaned_res = clean_educational_text(raw_text)
                    cleaned = cleaned_res[0] if isinstance(cleaned_res, tuple) else cleaned_res
                    q_ok, q_reason = _check_text_quality(cleaned, min_chars=min_chars)
                    if not q_ok:
                        rejected_count += 1
                        reject_reasons[q_reason] += 1
                        _log_reject(subj, host, page["title"], q_reason, page["url"])
                        continue

                    h_bytes = _ledger_hash_bytes(cleaned)
                    norm_bytes = _norm_lower_sha256_bytes(cleaned)
                    if h_bytes in seen_hashes or norm_bytes in seen_norm_hashes:
                        dup_count += 1
                        reject_reasons["exact_dup"] += 1
                        _log_reject(subj, host, page["title"], "exact_dup", page["url"])
                        continue
                    sh64 = _simhash64(cleaned)
                    if _is_near_duplicate(sh64, simhash_buckets, max_hamming=3):
                        dup_count += 1
                        reject_reasons["near_dup_simhash"] += 1
                        _log_reject(subj, host, page["title"], "near_dup_simhash", page["url"])
                        continue
                    seen_hashes.add(h_bytes)
                    seen_norm_hashes.add(norm_bytes)
                    h_hex = h_bytes.hex()
                    norm_hex = norm_bytes.hex()

                    n_tok_v3_15k, c_tok_v3_15k = _count_tokens_with_single_eos(tok_v3_15k, cleaned)
                    n_tok_v2_30k, c_tok_v2_30k = _count_tokens_with_single_eos(tok_v2_30k, cleaned)
                    n_tok_legacy_v3_4k = (
                        _count_tokens_with_single_eos(legacy_tok, cleaned)[0]
                        if legacy_tok is not None else 0
                    )

                    split = _assign_split(h_hex, val_frac=0.05, test_frac=0.05)
                    src_name = {
                        "en.wikipedia.org": "wikipedia_en",
                        "simple.wikipedia.org": "simple_wikipedia_en",
                        "en.wikibooks.org": "wikibooks_en",
                    }.get(page["host"], "wikimedia_open")
                    doc_id = f"b1b_{src_name}_{h_hex[:16]}"
                    now = datetime.now(timezone.utc).isoformat()
                    attr_map = {
                        "en.wikipedia.org": f"Wikipedia contributors ({lic})",
                        "simple.wikipedia.org": f"Simple English Wikipedia contributors ({lic})",
                        "en.wikibooks.org": f"Wikibooks contributors ({lic})",
                    }
                    record = {
                        "doc_id": doc_id,
                        "title": page["title"],
                        "pageid": page["pageid"],
                        "revision_id": int(rev_id),
                        "parent_revision_id": page.get("parentid"),
                        "revision_timestamp": page.get("rev_timestamp", ""),
                        "subject": subj,
                        "domains": [subj],
                        "source": src_name,
                        "source_url": page["url"],
                        "license": lic,
                        "license_evidence": lic_evidence,
                        "attribution": attr_map.get(page["host"], f"Wikimedia contributors ({lic})"),
                        "content_sha256": h_hex,
                        "normalized_sha256": norm_hex,
                        "simhash64": sh64,
                        "split": split,
                        "token_count": n_tok_v3_15k,
                        "token_count_v3_15k": n_tok_v3_15k,
                        "token_count_v3_15k_content": c_tok_v3_15k,
                        "token_count_v2_30k": n_tok_v2_30k,
                        "token_count_v2_30k_content": c_tok_v2_30k,
                        "eos_boundary_tokens": 1,
                        "tokenizer_v3_15k_vocab_sha256": v3_15k_sha,
                        "tokenizer_v2_30k_vocab_sha256": v2_30k_sha,
                        "acquired_at_utc": now,
                        "verification_status": "verified_licensed_revision_exact_and_near_deduped",
                        "text": cleaned,
                    }
                    if legacy_tok is not None:
                        record["token_count_legacy_v3_4k"] = n_tok_legacy_v3_4k
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    con.execute(
                        """
                        INSERT OR IGNORE INTO doc_hashes
                        (hash, split, doc_id, source, source_url, license, subject, token_count,
                         acquired_at_utc, token_count_v3_15k, token_count_v2_30k, norm_hash_hex)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            h_bytes, split, doc_id, src_name, page["url"], lic, subj, n_tok_v3_15k,
                            now, n_tok_v3_15k, n_tok_v2_30k, norm_hex,
                        ),
                    )
                    added_docs += 1
                    if split == "train":
                        added_train_v3_15k += n_tok_v3_15k
                        added_train_v2_30k += n_tok_v2_30k
                    elif split == "val":
                        added_val_v3_15k += n_tok_v3_15k
                        added_val_v2_30k += n_tok_v2_30k
                    else:
                        added_test_v3_15k += n_tok_v3_15k
                        added_test_v2_30k += n_tok_v2_30k
                    if added_docs % 25 == 0:
                        fh.flush()
                        rfh.flush()
                        con.commit()
    con.commit()
    con.close()

    state["documents_rejected_short_or_clean"] = int(state.get("documents_rejected_short_or_clean", 0)) + rejected_count
    state["documents_rejected_unverified_license"] = int(state.get("documents_rejected_unverified_license", 0)) + rejected_lic_count
    state["duplicates_skipped"] = int(state.get("duplicates_skipped", 0)) + dup_count
    state["completed_categories"] = sorted(completed_cats | set(cats_exhausted_this_run))
    state["seen_titles"] = sorted(seen_titles)

    run_summary = {
        "started_at_utc": run_started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "docs_attempted": len(to_fetch),
        "docs_added": added_docs,
        "train_tokens_added_v3_15k": added_train_v3_15k,
        "val_tokens_added_v3_15k": added_val_v3_15k,
        "test_tokens_added_v3_15k": added_test_v3_15k,
        "train_tokens_added_v2_30k": added_train_v2_30k,
        "val_tokens_added_v2_30k": added_val_v2_30k,
        "test_tokens_added_v2_30k": added_test_v2_30k,
        "rejected_count": rejected_count,
        "rejected_unverified_license_count": rejected_lic_count,
        "duplicates_skipped": dup_count,
        "reject_reasons": dict(reject_reasons),
        "categories_visited": len(cats_visited_this_run),
        "recovery_on_start": recovery_stats,
    }

    con_sync = sqlite3.connect(str(new_ledger_path))
    sp_v3_15k = dict(
        con_sync.execute("SELECT split, COALESCE(SUM(token_count_v3_15k), 0) FROM doc_hashes GROUP BY split").fetchall()
    )
    sp_v2_30k = dict(
        con_sync.execute("SELECT split, COALESCE(SUM(token_count_v2_30k), 0) FROM doc_hashes GROUP BY split").fetchall()
    )
    new_docs_total = int(con_sync.execute("SELECT COUNT(*) FROM doc_hashes").fetchone()[0])
    new_train_docs = int(con_sync.execute("SELECT COUNT(*) FROM doc_hashes WHERE split='train'").fetchone()[0])
    subj_rows_15k = con_sync.execute(
        "SELECT subject, COALESCE(SUM(token_count_v3_15k), 0) FROM doc_hashes WHERE split='train' GROUP BY subject"
    ).fetchall()
    subj_rows_30k = con_sync.execute(
        "SELECT subject, COALESCE(SUM(token_count_v2_30k), 0) FROM doc_hashes WHERE split='train' GROUP BY subject"
    ).fetchall()
    subj_doc_rows = con_sync.execute("SELECT subject, COUNT(*) FROM doc_hashes WHERE split='train' GROUP BY subject").fetchall()
    lic_rows = dict(con_sync.execute("SELECT license, COUNT(*) FROM doc_hashes GROUP BY license").fetchall())
    con_sync.close()

    state["newly_acquired_train_tokens_v3_15k"] = int(sp_v3_15k.get("train", 0))
    state["newly_acquired_val_tokens_v3_15k"] = int(sp_v3_15k.get("val", 0))
    state["newly_acquired_test_tokens_v3_15k"] = int(sp_v3_15k.get("test", 0))
    state["newly_acquired_train_tokens_v2_30k"] = int(sp_v2_30k.get("train", 0))
    state["newly_acquired_val_tokens_v2_30k"] = int(sp_v2_30k.get("val", 0))
    state["newly_acquired_test_tokens_v2_30k"] = int(sp_v2_30k.get("test", 0))
    state["newly_acquired_docs"] = new_docs_total
    state["newly_acquired_train_docs"] = new_train_docs
    state["subject_token_counts_v3_15k"] = {str(s): int(t) for s, t in subj_rows_15k}
    state["subject_token_counts_v2_30k"] = {str(s): int(t) for s, t in subj_rows_30k}
    state.setdefault("runs", []).append(run_summary)
    _atomic_write_json(state_path, state)

    stream_sha = _sha256_file(jsonl_path) if jsonl_path.is_file() else None
    new_v3_15k_train = int(state["newly_acquired_train_tokens_v3_15k"])
    new_v2_30k_train = int(state["newly_acquired_train_tokens_v2_30k"])
    total_v3_15k_train = int(base_train["v3_15k_total_tokens"]) + new_v3_15k_train
    total_v2_30k_train = int(base_train["v2_30k_total_tokens"]) + new_v2_30k_train

    manifest = {
        "manifest_version": "brainstine_corpus_1b_progress_v4_dual_target",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "accounting_note": (
            "Tracks existing unique approved base train tokens + newly acquired stream unique train tokens separately under "
            "V3-15K (target 120M) and V2-30K (target 100M). Validation/test tokens, duplicates, rejected docs, and historical "
            "Phase 19 V3-4K tokens are strictly EXCLUDED from training targets. Each doc contributes exactly 1 EOS boundary token."
        ),
        "eos_verification": {
            "eos_per_doc": 1,
            "double_eos_protected": True,
            "matches_shard_builder_and_loader": True,
        },
        "existing_base_corpus": {
            "unique_train_docs": int(base_train["unique_docs"]),
            "v3_15k_train_tokens": int(base_train["v3_15k_total_tokens"]),
            "v3_15k_val_tokens": int(base_val["v3_15k_total_tokens"]),
            "v3_15k_test_tokens": int(base_test["v3_15k_total_tokens"]),
            "v2_30k_train_tokens": int(base_train["v2_30k_total_tokens"]),
            "v2_30k_val_tokens": int(base_val["v2_30k_total_tokens"]),
            "v2_30k_test_tokens": int(base_test["v2_30k_total_tokens"]),
        },
        "target_tokenizers": {
            "v3_15k": {
                "tokenizer_path": str(v3_15k_tok_path),
                "vocab_size": 15_000,
                "vocab_sha256": v3_15k_sha,
                "file_sha256": tok_bundle["v3_15k"]["file_sha256"],
                "immediate_target_train_tokens": TARGET_V3_15K_TOKENS,
                "existing_unique_train_tokens": int(base_train["v3_15k_total_tokens"]),
                "newly_acquired_train_tokens": new_v3_15k_train,
                "total_unique_approved_train_tokens": total_v3_15k_train,
                "validation_tokens_existing": int(base_val["v3_15k_total_tokens"]),
                "validation_tokens_stream": int(state["newly_acquired_val_tokens_v3_15k"]),
                "test_tokens_existing": int(base_test["v3_15k_total_tokens"]),
                "test_tokens_stream": int(state["newly_acquired_test_tokens_v3_15k"]),
                "remaining_shortfall_vs_120m": max(0, TARGET_V3_15K_TOKENS - total_v3_15k_train),
                "target_120m_met": total_v3_15k_train >= TARGET_V3_15K_TOKENS,
                "stream_only_shortfall_vs_120m": max(0, TARGET_V3_15K_TOKENS - new_v3_15k_train),
            },
            "v2_30k": {
                "tokenizer_path": str(v2_30k_tok_path),
                "vocab_size": 30_000,
                "vocab_sha256": v2_30k_sha,
                "file_sha256": tok_bundle["v2_30k"]["file_sha256"],
                "immediate_target_train_tokens": TARGET_V2_30K_TOKENS,
                "existing_unique_train_tokens": int(base_train["v2_30k_total_tokens"]),
                "newly_acquired_train_tokens": new_v2_30k_train,
                "total_unique_approved_train_tokens": total_v2_30k_train,
                "validation_tokens_existing": int(base_val["v2_30k_total_tokens"]),
                "validation_tokens_stream": int(state["newly_acquired_val_tokens_v2_30k"]),
                "test_tokens_existing": int(base_test["v2_30k_total_tokens"]),
                "test_tokens_stream": int(state["newly_acquired_test_tokens_v2_30k"]),
                "remaining_shortfall_vs_100m": max(0, TARGET_V2_30K_TOKENS - total_v2_30k_train),
                "target_100m_met": total_v2_30k_train >= TARGET_V2_30K_TOKENS,
                "stream_only_shortfall_vs_100m": max(0, TARGET_V2_30K_TOKENS - new_v2_30k_train),
            },
        },
        "historical_phase19_v3_4k_baseline": {
            "train_tokens_v3_4k_only": p19_train_tokens,
            "val_tokens_v3_4k_only": p19_val_tokens,
            "test_tokens_v3_4k_only": p19_test_tokens,
            "manifest_sha256": p19_manifest_sha,
            "counted_toward_v3_15k_or_v2_30k_targets": False,
        },
        "documents_acquired_new": int(state["newly_acquired_docs"]),
        "documents_acquired_new_train": int(state["newly_acquired_train_docs"]),
        "documents_rejected_new": int(state["documents_rejected_short_or_clean"]),
        "documents_rejected_unverified_license": int(state["documents_rejected_unverified_license"]),
        "duplicates_skipped_new": int(state["duplicates_skipped"]),
        "license_audit": {
            **lic_rows,
            "host_rightsinfo_verified": {k: v for k, v in rights_cache.items() if v is not None},
            "disallowed_accepted": 0,
        },
        "subjects_in_new_train": len(subj_doc_rows),
        "subject_train_doc_counts_new": {str(s): int(c) for s, c in subj_doc_rows},
        "subject_train_token_counts_v3_15k_new": dict(state["subject_token_counts_v3_15k"]),
        "subject_train_token_counts_v2_30k_new": dict(state["subject_token_counts_v2_30k"]),
        "stream_jsonl_path": str(jsonl_path),
        "stream_jsonl_sha256": stream_sha,
        "reject_log_path": str(reject_log_path),
        "quarantine_log_path": str(quarantine_path),
        "last_run": run_summary,
    }
    manifest_path = out_dir / "manifest_1b_progress.json"
    _atomic_write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acquire verified unique open-license text tracked explicitly under V3-15K (120M) and V2-30K (100M)."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--v3-15k-tokenizer-path", type=Path, default=V3_15K_TOK_PATH)
    parser.add_argument("--v2-30k-tokenizer-path", type=Path, default=V2_30K_TOK_PATH)
    parser.add_argument("--include-legacy-v3-4k", action="store_true", help="Also record optional legacy V3-4K token counts.")
    parser.add_argument("--tokenizer-path", type=Path, default=None, help="Optional legacy V3-4K tokenizer path (only used with --include-legacy-v3-4k).")
    parser.add_argument("--max-new-docs", type=int, default=200)
    parser.add_argument("--titles-per-category", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--subjects", type=str, default="", help="Comma-separated subject filter")
    parser.add_argument("--no-round-robin", action="store_true")
    parser.add_argument("--no-preload-local-splits", action="store_true")
    args = parser.parse_args()
    subj_filter = {s.strip() for s in args.subjects.split(",") if s.strip()} or None
    res = acquire_batch(
        out_dir=args.out_dir,
        v3_15k_tok_path=args.v3_15k_tokenizer_path,
        v2_30k_tok_path=args.v2_30k_tokenizer_path,
        tok_path=args.tokenizer_path,
        include_legacy_v3_4k=args.include_legacy_v3_4k,
        max_new_docs=args.max_new_docs,
        titles_per_category=args.titles_per_category,
        workers=args.workers,
        subjects_filter=subj_filter,
        round_robin=not args.no_round_robin,
        preload_local_splits=not args.no_preload_local_splits,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
