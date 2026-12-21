#!/usr/bin/env python3
"""Brainstine Phase 19 — Resumable Multi-Source Corpus Expansion Toward 20M Train Tokens.

Two cleanly separated, strictly resumable modes:
  --mode acquire        Streams legally verified public/open content into
                        `data/corpus_phase19_v1/fetched/*.jsonl` across approved
                        sources (`wikipedia_en`, `wikibooks_en`, `simple_wikipedia_en`,
                        `pmc_oa_commercial_cc_by`) covering all 49 canonical subjects,
                        enforcing per-record license & provenance checks, wikitext/XML
                        cleaning, exact dedup against Phase 18 + already-fetched docs,
                        and exact `tokenizer_v3` token counts.
  --mode build-snapshot Deduplicates exact + MinHash/LSH near-duplicates while strictly
                        locking Phase 18 `val` and `test` docs so ZERO held-out data can
                        leak into `train`. Writes immutable `data/corpus_phase19_v1/shards/`,
                        verifies SHA-256s, runs leakage audit, and updates Phase 19
                        progress/composition/domain coverage reports.

Strict guarantees:
  - Zero fabricated tokens: only unique train-split `tokenizer_v3` tokens count.
  - Zero non-commercial (CC-BY-NC*) or no-derivatives (CC-BY-ND*) records accepted.
  - Zero mutation of Phase 10, 14, 16, or 18 immutable snapshots.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.corpus_engineering import (
    AUTHORITATIVE_CORPUS_TARGET_TOKENS,
    DEFAULT_WIKIMEDIA_USER_AGENT,
    SourceRegister,
    clean_educational_text,
    compute_corpus_composition_report,
    compute_corpus_progress_report,
    render_composition_report_markdown,
    render_progress_report_markdown,
)
from brainstine.data_pipeline import (
    DeduplicationConfig,
    _extract_shingles,
    _minhash_signature,
    _normalize_for_exact_hash,
    _sig_similarity,
    prepare_sharded_dataset_from_splits,
)
from brainstine.domain_registry import (
    ALL_CANONICAL_SUBJECTS,
    build_domain_coverage_report,
    render_domain_coverage_markdown,
)
from brainstine.engine import check_split_leakage
from brainstine.tokenizer import BrainstineTokenizer

PHASE18_SNAPSHOT = ROOT / "data" / "corpus_phase18_v1"
DEFAULT_OUT_DIR = ROOT / "data" / "corpus_phase19_v1"
DEFAULT_TOKENIZER_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
DEFAULT_REGISTER_PATH = ROOT / "data" / "registry" / "brainstine_source_register.json"
DEFAULT_KB_PATH = ROOT / "data" / "brainstine_knowledge.db"

TARGET_TOTAL_TRAIN_TOKENS = 20_000_000
PHASE18_TRAIN_TOKENS = 3_520_661

# Map ALL 49 canonical subjects to high-signal Wikipedia categories + search queries
# Prioritizes missing ('everyday_mathematics') & weak Phase 18 subjects first!
SUBJECT_DISCOVERY_PLAN: List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = [
    # Missing & weak Phase 18 subjects (first priority)
    ("everyday_mathematics", ("Category:Elementary arithmetic", "Category:Elementary mathematics", "Category:Fractions", "Category:Percentages", "Category:Units of measurement"), ("arithmetic", "percentage", "fraction", "unit conversion", "compound interest", "budgeting", "mensuration", "ratio proportion", "numeracy", "decimal")),
    ("robotics", ("Category:Robotics", "Category:Industrial robots", "Category:Control engineering"), ("robotics kinematics", "autonomous robot", "robotic manipulator", "servo motor control", "mobile robot navigation")),
    ("mechanical_engineering", ("Category:Mechanical engineering", "Category:Thermodynamics", "Category:Fluid mechanics"), ("mechanical engineering", "fluid mechanics", "heat engine", "strength of materials", "gear transmission", "thermodynamics")),
    ("sociology", ("Category:Sociology", "Category:Social structure", "Category:Social psychology"), ("sociology", "social stratification", "social institution", "cultural norm", "urbanization")),
    ("business", ("Category:Business", "Category:Management", "Category:Operations management"), ("business management", "supply chain management", "organizational behavior", "strategic management", "operations research")),
    ("entrepreneurship", ("Category:Entrepreneurship", "Category:Startups", "Category:Innovation"), ("entrepreneurship", "venture capital", "business model", "product development", "small business")),
    ("accounting", ("Category:Accounting", "Category:Financial statements", "Category:Bookkeeping"), ("financial accounting", "balance sheet", "income statement", "double-entry bookkeeping", "cost accounting")),
    ("finance", ("Category:Finance", "Category:Corporate finance", "Category:Investment"), ("corporate finance", "valuation discounted cash flow", "bond financial market", "risk management portfolio")),
    ("communication", ("Category:Communication", "Category:Interpersonal communication", "Category:Rhetoric"), ("human communication", "technical writing", "public speaking rhetoric", "nonverbal communication", "active listening")),
    ("grammar", ("Category:Grammar", "Category:English grammar", "Category:Parts of speech"), ("English grammar", "syntax sentence structure", "verb tense aspect", "punctuation rules", "clause phrase grammar")),
    ("digital_literacy", ("Category:Digital literacy", "Category:Information literacy", "Category:Internet security"), ("digital literacy", "information literacy", "cybersecurity awareness", "media literacy", "computer file management")),
    # Core STEM, Computing, Programming, Reasoning
    ("mathematics", ("Category:Mathematics", "Category:Calculus", "Category:Linear algebra", "Category:Number theory", "Category:Discrete mathematics"), ("calculus derivative integral", "linear algebra matrix eigenvalue", "number theory prime", "graph theory discrete mathematics", "differential equation")),
    ("statistics", ("Category:Statistics", "Category:Probability theory", "Category:Statistical inference"), ("probability distribution", "hypothesis testing", "bayesian inference", "linear regression", "central limit theorem")),
    ("computer_science", ("Category:Computer science", "Category:Algorithms", "Category:Data structures", "Category:Operating systems"), ("algorithm complexity big o", "data structure tree graph hash", "operating system scheduling memory", "compiler theory parsing", "distributed computing consensus")),
    ("programming", ("Category:Computer programming", "Category:Python (programming language)", "Category:Programming paradigms"), ("Python programming language", "object-oriented programming", "functional programming", "recursion dynamic programming", "debugging unit testing")),
    ("software_engineering", ("Category:Software engineering", "Category:Software design patterns", "Category:Software testing"), ("software engineering", "design patterns software", "continuous integration testing", "version control git", "API software architecture")),
    ("artificial_intelligence", ("Category:Artificial intelligence", "Category:Knowledge representation", "Category:Automated reasoning"), ("artificial intelligence planning", "search algorithm heuristic", "natural language understanding", "knowledge graph reasoning", "logic programming")),
    ("machine_learning", ("Category:Machine learning", "Category:Neural networks", "Category:Deep learning"), ("machine learning gradient descent", "transformer neural network attention", "backpropagation optimization", "decision tree random forest", "unsupervised clustering")),
    ("electrical_engineering", ("Category:Electrical engineering", "Category:Electronics", "Category:Signal processing"), ("electrical circuit Ohm law", "digital signal processing", "integrated circuit semiconductor", "electric power grid", "electromagnetism Maxwell")),
    ("civil_engineering", ("Category:Civil engineering", "Category:Structural engineering", "Category:Materials science"), ("structural engineering beam truss", "concrete reinforced construction", "water supply sanitation engineering", "geotechnical soil mechanics")),
    ("physics", ("Category:Physics", "Category:Classical mechanics", "Category:Electromagnetism", "Category:Quantum mechanics", "Category:Optics"), ("classical mechanics momentum energy", "electromagnetism Faraday", "quantum mechanics wavefunction", "optics wave interference", "relativity spacetime")),
    ("chemistry", ("Category:Chemistry", "Category:Organic chemistry", "Category:Inorganic chemistry", "Category:Chemical reactions"), ("chemical bonding covalent ionic", "acid base pH equilibrium", "organic chemistry functional group", "periodic table chemical element", "stoichiometry reaction kinetics")),
    ("biology", ("Category:Biology", "Category:Cell biology", "Category:Genetics", "Category:Molecular biology"), ("cellular respiration ATP", "DNA replication transcription translation", "natural selection evolution", "immune system antibody", "enzyme catalysis metabolism")),
    ("botany", ("Category:Botany", "Category:Plant physiology", "Category:Plant anatomy"), ("photosynthesis chloroplast plant", "vascular plant xylem phloem", "seed germination pollination", "plant taxonomy angiosperm")),
    ("zoology", ("Category:Zoology", "Category:Animal physiology", "Category:Vertebrates"), ("vertebrate anatomy physiology", "marine biology invertebrate", "animal behavior ethology", "entomology insect biology")),
    ("astronomy", ("Category:Astronomy", "Category:Astrophysics", "Category:Solar System"), ("stellar evolution nuclear fusion", "exoplanet orbital mechanics", "galaxy cosmology redshift", "telescope observational astronomy")),
    ("earth_science", ("Category:Earth sciences", "Category:Geology", "Category:Meteorology"), ("plate tectonics earthquake", "rock cycle igneous sedimentary metamorphic", "atmospheric circulation weather", "hydrologic water cycle oceanography")),
    ("environmental_science", ("Category:Environmental science", "Category:Ecology", "Category:Climate change"), ("ecosystem trophic level biodiversity", "biogeochemical carbon nitrogen cycle", "conservation biology habitat", "renewable energy sustainability")),
    # Humanities, Social Sciences & Practical
    ("world_history", ("Category:World history", "Category:Ancient history", "Category:Modern history"), ("Mesopotamia ancient civilization", "Industrial Revolution history", "printing press Renaissance", "scientific revolution history", "world history trade routes")),
    ("geography", ("Category:Geography", "Category:Physical geography", "Category:Cartography"), ("physical geography landform river", "climate zone biome", "cartography map projection", "human geography demography")),
    ("economics", ("Category:Economics", "Category:Macroeconomics", "Category:Microeconomics"), ("supply and demand market equilibrium", "monetary policy central bank inflation", "international trade comparative advantage", "game theory Nash equilibrium")),
    ("philosophy", ("Category:Philosophy", "Category:Logic", "Category:Epistemology"), ("formal logic syllogism validity", "epistemology empiricism rationalism", "ethics utilitarianism deontology", "scientific reasoning induction deduction")),
    ("psychology", ("Category:Psychology", "Category:Cognitive psychology", "Category:Developmental psychology"), ("working memory long-term memory", "cognitive bias heuristic", "classical operant conditioning", "problem solving cognitive science")),
    ("political_science", ("Category:Political science", "Category:Governance", "Category:International relations"), ("constitutional republic separation of powers", "public policy governance", "electoral system voting", "international law diplomacy")),
    ("law_civics", ("Category:Law", "Category:Constitutional law", "Category:Civil procedure"), ("rule of law legal system", "contract law tort property", "due process judicial review", "intellectual property public domain copyright")),
    ("agriculture", ("Category:Agriculture", "Category:Agronomy", "Category:Soil science"), ("agronomy soil fertility", "irrigation crop yield", "sustainable agriculture composting", "plant breeding food security")),
    ("education", ("Category:Education", "Category:Pedagogy", "Category:Educational psychology"), ("pedagogy active learning", "curriculum instructional design", "formative assessment feedback", "STEM education critical thinking")),
    ("research_methodology", ("Category:Research", "Category:Scientific method", "Category:Experimental design"), ("randomized controlled trial methodology", "peer review reproducibility science", "qualitative quantitative research methods", "statistical power experimental bias")),
    ("english_language", ("Category:English language", "Category:Vocabulary", "Category:Etymology"), ("English vocabulary etymology", "semantics pragmatics discourse", "idiom phrasal verb usage", "phonetics phonology English")),
    ("linguistics", ("Category:Linguistics", "Category:Morphology", "Category:Phonology"), ("linguistic morphology syntax", "computational linguistics corpus", "historical linguistics language family", "sociolinguistics dialect")),
    ("literature", ("Category:Literature", "Category:Literary theory", "Category:Poetry"), ("narrative structure literary genre", "metaphor allegory literary device", "classical epic poetry prose", "tragedy comedy dramatic structure")),
    ("writing", ("Category:Writing", "Category:Composition (language)", "Category:Academic publishing"), ("essay structure thesis argumentation", "technical documentation style", "editing proofreading revision", "summary paraphrase synthesis")),
    ("art", ("Category:Visual arts", "Category:Art history", "Category:Painting"), ("color theory perspective art", "sculpture printmaking drawing", "Renaissance impressionism art history", "museum conservation fine arts")),
    ("music_theory", ("Category:Music theory", "Category:Musical acoustics", "Category:Harmony"), ("musical scale interval chord", "counterpoint rhythm meter", "harmonic progression cadence", "musical acoustics resonance")),
    ("design", ("Category:Design", "Category:Graphic design", "Category:Industrial design"), ("typography layout visual hierarchy", "industrial ergonomics user interface", "color contrast accessibility design", "architecture spatial proportion")),
    ("general_knowledge", ("Category:Reference", "Category:Encyclopedias", "Category:Calendar"), ("timekeeping calendar metric units", "library classification encyclopedia", "scientific notation standard units", "public infrastructure water electricity")),
    ("everyday_science", ("Category:Nutrition", "Category:First aid", "Category:Food science"), ("human nutrition macronutrient vitamin", "food preservation fermentation chemistry", "household electricity safety circuit", "hygiene sanitation public health")),
    ("problem_solving", ("Category:Problem solving", "Category:Critical thinking", "Category:Decision theory"), ("root cause analysis heuristics", "critical thinking logical fallacy", "decision analysis optimization", "troubleshooting systematic diagnosis")),
    ("practical_technology", ("Category:Technology", "Category:Consumer electronics", "Category:Telecommunications"), ("internet protocol TCP IP routing", "flash memory solid state drive", "wireless radio optical fiber", "electric battery lithium-ion")),
]

# Approved Wikibooks textbook pages & prefixes (CC-BY-SA-4.0)
WIKIBOOKS_TOPICS: List[Tuple[str, str]] = [
    ("Algebra", "mathematics"),
    ("Calculus", "mathematics"),
    ("Linear Algebra", "mathematics"),
    ("Probability", "statistics"),
    ("Statistics", "statistics"),
    ("Trigonometry", "mathematics"),
    ("Arithmetic", "everyday_mathematics"),
    ("High School Physics", "physics"),
    ("FHSST Physics", "physics"),
    ("General Chemistry", "chemistry"),
    ("Organic Chemistry", "chemistry"),
    ("General Biology", "biology"),
    ("Python Programming", "programming"),
    ("Algorithms", "computer_science"),
    ("Data Structures", "computer_science"),
    ("C++ Programming", "programming"),
    ("Java Programming", "programming"),
    ("Robotics", "robotics"),
    ("Electronics", "electrical_engineering"),
    ("Macroeconomics", "economics"),
    ("Microeconomics", "economics"),
    ("Principles of Accounting", "accounting"),
    ("Introduction to Sociology", "sociology"),
    ("Rhetoric and Composition", "writing"),
    ("English Grammar", "grammar"),
    ("Formal Logic", "philosophy"),
    ("Digital Media", "digital_literacy"),
    ("Cognitive Psychology", "psychology"),
    ("Mechanical Engineering", "mechanical_engineering"),
    ("Civil Engineering", "civil_engineering"),
]

# Europe PMC Commercial CC-BY / CC0 scientific search topics
PMC_QUERIES: List[Tuple[str, str]] = [
    ('("algorithm" OR "computational complexity" OR "graph theory")', "computer_science"),
    ('("machine learning" OR "neural network" OR "transformer")', "machine_learning"),
    ('("robotics" OR "autonomous robot" OR "control system")', "robotics"),
    ('("mechanical engineering" OR "thermodynamics" OR "fluid dynamics")', "mechanical_engineering"),
    ('("quantum mechanics" OR "electromagnetism" OR "optics")', "physics"),
    ('("organic chemistry" OR "catalysis" OR "electrochemistry")', "chemistry"),
    ('("cellular respiration" OR "gene expression" OR "enzyme")', "biology"),
    ('("climate change" OR "carbon cycle" OR "biodiversity")', "environmental_science"),
    ('("linear algebra" OR "differential equation" OR "bayesian")', "mathematics"),
    ('("epidemiology" OR "human nutrition" OR "public health")', "everyday_science"),
    ('("psychology" OR "working memory" OR "cognitive")', "psychology"),
    ('("economics" OR "macroeconomic" OR "microeconomic")', "economics"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_balanced(text: str, open_tok: str, close_tok: str) -> str:
    out: List[str] = []
    i = 0
    n = len(text)
    olen = len(open_tok)
    clen = len(close_tok)
    depth = 0
    while i < n:
        if text.startswith(open_tok, i):
            depth += 1
            i += olen
        elif depth > 0 and text.startswith(close_tok, i):
            depth -= 1
            i += clen
        elif depth == 0:
            out.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def _strip_wiki_prefix_links(text: str) -> str:
    out: List[str] = []
    i = 0
    n = len(text)
    prefixes = ("[[file:", "[[image:", "[[category:", "[[media:", "[[special:")
    while i < n:
        low_slice = text[i : i + 14].lower()
        if any(low_slice.startswith(p) for p in prefixes):
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text.startswith("[[", i):
                    depth += 1
                    i += 2
                elif text.startswith("]]", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def clean_wikitext_to_prose(raw: str) -> str:
    """Convert raw MediaWiki wikitext into clean, boilerplate-free educational prose."""
    if not raw or raw.lstrip().upper().startswith("#REDIRECT"):
        return ""
    s = re.sub(
        r"\n={2,}\s*(?:see also|references|external links|further reading|notes|bibliography|sources|citations|footnotes|gallery|navigation)\s*={2,}.*$",
        "",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    s = re.sub(r"<!--.*?-->", "", s, flags=re.DOTALL)
    s = re.sub(r"<ref\b[^>]*/>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<ref\b[^>]*>.*?</ref>", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"</?math[^>]*>", " ", s, flags=re.IGNORECASE)
    s = _strip_balanced(s, "{|", "|}")
    s = _strip_balanced(s, "{{", "}}")
    s = _strip_wiki_prefix_links(s)
    # Handle pipe links [[Target|Display]] and plain links [[Target]]
    s = re.sub(r"\[\[[^|\[\]]+\|([^\[\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\[\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[https?://[^\s\]]+\]", "", s)
    s = s.replace("'''", "").replace("''", "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"^\*+\s*", "- ", s, flags=re.MULTILINE)
    s = re.sub(r"^#+\s*", "- ", s, flags=re.MULTILINE)
    lines: List[str] = []
    for ln in s.splitlines():
        st = ln.strip()
        if st.startswith("|") or st.startswith("!") or st.startswith("__"):
            continue
        lines.append(st)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _http_get_json(url: str, timeout: int = 20) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_WIKIMEDIA_USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(0.8 * (2**attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            if attempt < 2:
                time.sleep(0.6 * (2**attempt))
                continue
            raise
    return {}


def discover_wikimedia_titles(
    api_endpoint: str,
    categories: Sequence[str],
    search_queries: Sequence[str],
    max_per_category: int = 250,
    max_per_search: int = 50,
    include_subcats: bool = True,
) -> List[str]:
    """Discover article titles via MediaWiki categorymembers (+ depth-1 subcats) & search."""
    seen: Set[str] = set()
    ordered: List[str] = []

    def _add(title: str) -> None:
        t = str(title or "").strip()
        if not t or ":" in t.split("/")[0] and t.split(":")[0] in ("File", "Category", "Template", "Wikipedia", "Portal", "Help", "Special", "Talk", "User"):
            return
        low = t.lower()
        if low not in seen:
            seen.add(low)
            ordered.append(t)

    subcats: List[str] = []
    for cat in categories:
        try:
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "formatversion": "2",
                    "list": "categorymembers",
                    "cmtitle": cat,
                    "cmtype": "page|subcat" if include_subcats else "page",
                    "cmlimit": str(min(500, max_per_category)),
                }
            )
            data = _http_get_json(f"{api_endpoint}?{params}", timeout=15)
            for item in data.get("query", {}).get("categorymembers", []):
                ns = int(item.get("ns", 0))
                t = str(item.get("title") or "")
                if ns == 14 and len(subcats) < 12:
                    subcats.append(t)
                elif ns == 0:
                    _add(t)
        except Exception:
            continue

    for sc in subcats[:4]:
        try:
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "formatversion": "2",
                    "list": "categorymembers",
                    "cmtitle": sc,
                    "cmtype": "page",
                    "cmlimit": str(min(200, max_per_category)),
                }
            )
            data = _http_get_json(f"{api_endpoint}?{params}", timeout=15)
            for item in data.get("query", {}).get("categorymembers", []):
                if int(item.get("ns", 0)) == 0:
                    _add(item.get("title", ""))
        except Exception:
            continue

    for q in search_queries:
        try:
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "formatversion": "2",
                    "list": "search",
                    "srsearch": q,
                    "srnamespace": "0",
                    "srlimit": str(min(50, max_per_search)),
                }
            )
            data = _http_get_json(f"{api_endpoint}?{params}", timeout=15)
            for item in data.get("query", {}).get("search", []):
                _add(item.get("title", ""))
        except Exception:
            continue

    return ordered


def discover_wikibooks_pages(topics: Sequence[Tuple[str, str]], limit_per_prefix: int = 80) -> List[Tuple[str, str]]:
    """Discover Wikibooks textbook pages & chapters (CC-BY-SA-4.0)."""
    out: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    api = "https://en.wikibooks.org/w/api.php"
    for prefix, subj in topics:
        try:
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "formatversion": "2",
                    "list": "allpages",
                    "apprefix": prefix,
                    "apfilterredir": "nonredirects",
                    "aplimit": str(min(500, limit_per_prefix)),
                }
            )
            data = _http_get_json(f"{api}?{params}", timeout=15)
            for pg in data.get("query", {}).get("allpages", []):
                t = str(pg.get("title") or "").strip()
                if t and t.lower() not in seen:
                    seen.add(t.lower())
                    out.append((t, subj))
        except Exception:
            continue
    return out


def fetch_wikimedia_revisions_batch(
    api_endpoint: str,
    titles: Sequence[str],
    *,
    source_entry: Any,
    domain: str,
    tokenizer: BrainstineTokenizer,
    seen_hashes: Set[bytes],
    seen_doc_ids: Set[str],
    seen_titles: Set[str],
    min_chars: int = 400,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Fetch up to 50 pages per MediaWiki API call via prop=revisions, clean & tokenize."""
    if not titles:
        return [], 0, 0
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "redirects": "1",
            "prop": "revisions|info",
            "inprop": "url",
            "rvprop": "ids|timestamp|content",
            "rvslots": "main",
            "titles": "|".join(titles[:50]),
        }
    )
    data = _http_get_json(f"{api_endpoint}?{params}", timeout=25)
    pages = data.get("query", {}).get("pages", [])
    records: List[Dict[str, Any]] = []
    tokens_added = 0
    dups_skipped = 0
    ts_iso = datetime.now(timezone.utc).isoformat()

    for pg in pages:
        if pg.get("missing"):
            continue
        title = str(pg.get("title") or "").strip()
        if not title or title.lower() in seen_titles:
            continue
        revs = pg.get("revisions") or []
        if not revs or not isinstance(revs[0], dict):
            continue
        rev = revs[0]
        raw_wt = str((rev.get("slots") or {}).get("main", {}).get("content") or "")
        prose = clean_wikitext_to_prose(raw_wt)
        cleaned, _ = clean_educational_text(
            prose, strip_boilerplate=True, convert_wiki_headings=True, min_words=45
        )
        if not cleaned or len(cleaned) < min_chars:
            continue
        digest = _normalize_for_exact_hash(cleaned)
        if digest in seen_hashes:
            dups_skipped += 1
            seen_titles.add(title.lower())
            continue

        pageid = pg.get("pageid")
        revid = rev.get("revid")
        doc_id = (
            f"{source_entry.source_id}:{pageid}:{revid}"
            if (pageid and revid)
            else f"{source_entry.source_id}:{digest.hex()[:16]}"
        )
        if doc_id in seen_doc_ids:
            dups_skipped += 1
            seen_titles.add(title.lower())
            continue

        full_url = str(pg.get("fullurl") or source_entry.official_url).strip()
        rev_ts = str(rev.get("timestamp") or "")
        tok_count = len(tokenizer.encode(cleaned, add_bos=True, add_eos=True))
        rec = {
            "doc_id": doc_id,
            "source": source_entry.source_id,
            "source_name": source_entry.source_name,
            "source_url": full_url,
            "title": title,
            "author_publisher": f"{source_entry.source_name} contributors",
            "publication_date": rev_ts[:10] if len(rev_ts) >= 10 else ts_iso[:10],
            "license": source_entry.license_id,
            "license_evidence_url": source_entry.official_license_evidence_url,
            "attribution": (
                f"{source_entry.source_name} contributors, '{title}', {source_entry.license_id} ({full_url})"
            ),
            "share_alike_required": source_entry.share_alike_required,
            "commercial_use_status": source_entry.commercial_use_status,
            "download_date": ts_iso[:10],
            "fetched_at_utc": ts_iso,
            "language": "en",
            "domain": domain,
            "subject": domain,
            "provenance_status": source_entry.provenance_status,
            "content_sha256": digest.hex(),
            "token_count": tok_count,
            "quality_status": "verified_clean",
            "pageid": pageid,
            "revid": revid,
            "revision_timestamp": rev_ts,
            "api_endpoint": api_endpoint,
            "processing_history": [
                {"stage": "wikimedia_revisions_batch_p19", "timestamp_utc": ts_iso}
            ],
            "text": cleaned,
        }
        # Re-validate license strictly using SourceRegisterEntry contract
        source_entry.validate_record_license(rec)

        seen_hashes.add(digest)
        seen_doc_ids.add(doc_id)
        seen_titles.add(title.lower())
        records.append(rec)
        tokens_added += tok_count

    return records, tokens_added, dups_skipped


def _parse_pmc_license(root: ET.Element) -> Tuple[Optional[str], Optional[str]]:
    """Verify commercial-use-allowed PMC OA license (strictly CC-BY or CC0; reject NC/ND)."""
    lic_els = root.findall(".//license")
    if not lic_els:
        return None, None
    combined_txt = " ".join(ET.tostring(el, encoding="unicode", method="text").lower() for el in lic_els)
    hrefs = [
        el.attrib.get("{http://www.w3.org/1999/xlink}href", "") or el.attrib.get("xlink:href", "")
        for el in root.findall(".//license//ext-link")
    ]
    all_str = (combined_txt + " " + " ".join(hrefs).lower()).strip()

    # Reject non-commercial or no-derivatives immediately
    if any(bad in all_str for bad in ("by-nc", "/nc/", "non-commercial", "noncommercial", "by-nd", "/nd/", "no-deriv", "noderiv")):
        return None, None

    evidence_url = next((h for h in hrefs if h.startswith("http")), "")
    if "publicdomain/zero" in all_str or "cc0" in all_str:
        return "CC0-1.0", evidence_url or "https://creativecommons.org/publicdomain/zero/1.0/"
    if "licenses/by/4.0" in all_str or "cc by 4.0" in all_str or "cc-by 4.0" in all_str or "attribution 4.0" in all_str:
        return "CC-BY-4.0", evidence_url or "https://creativecommons.org/licenses/by/4.0/"
    if "licenses/by/3.0" in all_str or "cc by 3.0" in all_str or "attribution 3.0" in all_str:
        return "CC-BY-3.0", evidence_url or "https://creativecommons.org/licenses/by/3.0/"
    if "licenses/by/2." in all_str or "licenses/by/" in all_str or "creativecommons attribution" in all_str:
        return "CC-BY-4.0", evidence_url or "https://creativecommons.org/licenses/by/4.0/"
    return None, None


def _fetch_single_pmc_xml(pmcid: str, meta: Dict[str, Any], domain: str, source_entry: Any) -> Optional[Dict[str, Any]]:
    xurl = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    try:
        req = urllib.request.Request(xurl, headers={"User-Agent": DEFAULT_WIKIMEDIA_USER_AGENT})
        with urllib.request.urlopen(req, timeout=22) as resp:
            xbytes = resp.read()
        root = ET.fromstring(xbytes)
    except Exception:
        return None

    lic_id, lic_ev = _parse_pmc_license(root)
    if lic_id is None:
        return None

    # Extract abstract + clean body sections (exclude references/acknowledgments/funding/competing)
    parts: List[str] = []
    title = str(meta.get("title") or "").strip()
    if not title:
        t_el = root.find(".//article-meta/title-group/article-title")
        if t_el is not None:
            title = " ".join(ET.tostring(t_el, encoding="unicode", method="text").split())
    if title:
        parts.append(title)

    abs_el = root.find(".//article-meta/abstract")
    if abs_el is not None:
        abs_txt = " ".join(ET.tostring(abs_el, encoding="unicode", method="text").split())
        if len(abs_txt) >= 60:
            parts.append("## Abstract\n" + abs_txt)

    body_el = root.find(".//body")
    if body_el is None:
        return None

    for sec in body_el.findall("./sec"):
        sec_title_el = sec.find("./title")
        sec_title = " ".join(ET.tostring(sec_title_el, encoding="unicode", method="text").split()) if sec_title_el is not None else ""
        if any(skip in sec_title.lower() for skip in ("acknowledg", "funding", "conflict of interest", "competing interest", "ethics statement", "supplementary", "author contribution", "data availability")):
            continue
        paras: List[str] = []
        for p_el in sec.findall(".//p"):
            pt = " ".join(ET.tostring(p_el, encoding="unicode", method="text").split())
            if len(pt) >= 35:
                paras.append(pt)
        if paras:
            if sec_title:
                parts.append(f"## {sec_title}\n" + "\n\n".join(paras))
            else:
                parts.append("\n\n".join(paras))

    if len(parts) <= 1:
        body_txt = " ".join(ET.tostring(body_el, encoding="unicode", method="text").split())
        if len(body_txt) >= 400:
            parts.append(body_txt)

    raw_text = "\n\n".join(parts).strip()
    cleaned, _ = clean_educational_text(raw_text, strip_boilerplate=True, convert_wiki_headings=True, min_words=120)
    if not cleaned or len(cleaned) < 800:
        return None

    journal = str(meta.get("journalTitle") or "PMC Open Access").strip()
    authors = str(meta.get("authorString") or f"{journal} authors").strip()
    src_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    ts_iso = datetime.now(timezone.utc).isoformat()
    pub_year = str(meta.get("pubYear") or ts_iso[:4])
    rec = {
        "doc_id": f"{source_entry.source_id}:{pmcid}",
        "pmcid": pmcid,
        "doi": meta.get("doi"),
        "source": source_entry.source_id,
        "source_name": source_entry.source_name,
        "source_url": src_url,
        "title": title or pmcid,
        "author_publisher": f"{authors} ({journal})",
        "publication_date": pub_year,
        "license": lic_id,
        "license_evidence_url": lic_ev,
        "attribution": f"{authors}. '{title}'. {journal}, {pub_year}. {pmcid} ({lic_id}: {lic_ev}).",
        "share_alike_required": False,
        "commercial_use_status": source_entry.commercial_use_status,
        "download_date": ts_iso[:10],
        "fetched_at_utc": ts_iso,
        "language": "en",
        "domain": domain,
        "subject": domain,
        "provenance_status": source_entry.provenance_status,
        "processing_history": [
            {"stage": "pmc_oa_commercial_cc_by_xml_p19", "timestamp_utc": ts_iso}
        ],
        "text": cleaned,
    }
    try:
        source_entry.validate_record_license(rec)
    except Exception:
        return None
    return rec


def acquire_pmc_oa_batch(
    *,
    source_entry: Any,
    out_jsonl: Path,
    tokenizer: BrainstineTokenizer,
    seen_hashes: Set[bytes],
    seen_doc_ids: Set[str],
    max_articles: int = 80,
    max_seconds: float = 45.0,
) -> Tuple[int, int, int]:
    """Fetch commercial CC-BY/CC0 PMC Open Access articles via EuropePMC REST API."""
    t_start = time.perf_counter()
    added_docs = 0
    added_tokens = 0
    rejected = 0

    candidates: List[Tuple[str, Dict[str, Any], str]] = []
    for query_expr, domain in PMC_QUERIES:
        if (time.perf_counter() - t_start) > max_seconds * 0.35 or len(candidates) >= max_articles * 2:
            break
        q = urllib.parse.quote(f'OPEN_ACCESS:Y AND LICENSE:"cc by" NOT LICENSE:"nc" NOT LICENSE:"nd" AND {query_expr}')
        su = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&resultType=core&format=json&pageSize=25"
        try:
            data = _http_get_json(su, timeout=15)
            for res in data.get("resultList", {}).get("result", []):
                pmcid = str(res.get("pmcid") or "").strip()
                if not pmcid:
                    continue
                did = f"{source_entry.source_id}:{pmcid}"
                if did in seen_doc_ids:
                    continue
                candidates.append((pmcid, res, domain))
        except Exception:
            continue

    candidates = candidates[: max(0, max_articles)]
    if not candidates:
        return 0, 0, 0

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [
                ex.submit(_fetch_single_pmc_xml, pmcid, meta, dom, source_entry)
                for pmcid, meta, dom in candidates
            ]
            for fut in as_completed(futs):
                if (time.perf_counter() - t_start) > max_seconds:
                    break
                rec = fut.result()
                if rec is None:
                    rejected += 1
                    continue
                digest = _normalize_for_exact_hash(rec["text"])
                if digest in seen_hashes or rec["doc_id"] in seen_doc_ids:
                    continue
                tok_count = len(tokenizer.encode(rec["text"], add_bos=True, add_eos=True))
                rec["content_sha256"] = digest.hex()
                rec["token_count"] = tok_count
                rec["quality_status"] = "verified_clean"
                seen_hashes.add(digest)
                seen_doc_ids.add(rec["doc_id"])
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                added_docs += 1
                added_tokens += tok_count

    return added_docs, added_tokens, rejected


def _load_existing_state(out_dir: Path, tokenizer: BrainstineTokenizer) -> Tuple[Set[bytes], Set[str], Set[str], int, int]:
    """Scan Phase 18 splits + existing Phase 19 fetched JSONLs to prevent duplicates/re-fetching."""
    seen_hashes: Set[bytes] = set()
    seen_doc_ids: Set[str] = set()
    seen_titles: Set[str] = set()
    p18_tokens = 0
    p19_tokens = 0

    for sp in ("train", "val", "test"):
        sp_file = PHASE18_SNAPSHOT / "shards" / "splits" / f"{sp}_docs.jsonl"
        if sp_file.is_file():
            with sp_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    txt = str(rec.get("text") or "")
                    if txt:
                        seen_hashes.add(_normalize_for_exact_hash(txt))
                    if rec.get("doc_id"):
                        seen_doc_ids.add(str(rec["doc_id"]))
                    if rec.get("title"):
                        seen_titles.add(str(rec["title"]).strip().lower())
                    if sp == "train":
                        p18_tokens += int(rec.get("token_count") or 0)

    fetched_dir = out_dir / "fetched"
    if fetched_dir.is_dir():
        for jf in sorted(fetched_dir.glob("*.jsonl")):
            with jf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = str(rec.get("text") or "")
                    if txt:
                        seen_hashes.add(_normalize_for_exact_hash(txt))
                    if rec.get("doc_id"):
                        seen_doc_ids.add(str(rec["doc_id"]))
                    if rec.get("title"):
                        seen_titles.add(str(rec["title"]).strip().lower())
                    p19_tokens += int(rec.get("token_count") or 0)

    return seen_hashes, seen_doc_ids, seen_titles, p18_tokens, p19_tokens


def run_acquire(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    fetched_dir = out_dir / "fetched"
    fetched_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "acquisition_state.json"

    tokenizer = BrainstineTokenizer.load(args.tokenizer_path)
    register = SourceRegister.load(DEFAULT_REGISTER_PATH)
    wiki_entry = register.get("wikipedia_en")
    wikibooks_entry = register.get("wikibooks_en")
    simple_entry = register.get("simple_wikipedia_en")
    pmc_entry = register.get("pmc_oa_commercial_cc_by")

    seen_hashes, seen_doc_ids, seen_titles, _, p19_tokens_before = _load_existing_state(out_dir, tokenizer)
    state: Dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt_path.is_file()
        else {
            "completed_subjects": [],
            "completed_pmc": False,
            "completed_wikibooks": False,
            "completed_simple_wiki": False,
            "discovered_queues": {},
        }
    )

    total_p19_tokens = p19_tokens_before
    target_new_tokens = int(args.target_new_tokens)
    max_sec = float(args.max_seconds)
    session_added_docs = 0
    session_added_tokens = 0

    print(
        f"[acquire] Start: existing_p19_fetched_tokens={total_p19_tokens:,} | "
        f"target_new_tokens={target_new_tokens:,} | max_seconds={max_sec:.0f}s",
        flush=True,
    )

    # 1. Wikibooks open textbooks (if not completed yet and time permits)
    if not state.get("completed_wikibooks") and total_p19_tokens < target_new_tokens and (time.perf_counter() - t0) < max_sec * 0.85:
        wb_pages = state.get("wikibooks_queue") or discover_wikibooks_pages(WIKIBOOKS_TOPICS, limit_per_prefix=70)
        wb_jsonl = fetched_dir / "wikibooks_en_p19.jsonl"
        remaining_wb: List[List[str]] = []
        with wb_jsonl.open("a", encoding="utf-8") as fh:
            idx = 0
            while idx < len(wb_pages):
                if total_p19_tokens >= target_new_tokens or (time.perf_counter() - t0) >= max_sec * 0.35:
                    remaining_wb = [list(x) for x in wb_pages[idx:]]
                    break
                # Group up to 40 contiguous items by subject or fetch batch
                subj0 = wb_pages[idx][1]
                batch_titles: List[str] = []
                while idx < len(wb_pages) and len(batch_titles) < 40 and wb_pages[idx][1] == subj0:
                    t_str = wb_pages[idx][0]
                    if t_str.lower() not in seen_titles:
                        batch_titles.append(t_str)
                    idx += 1
                if not batch_titles:
                    continue
                recs, toks, _ = fetch_wikimedia_revisions_batch(
                    "https://en.wikibooks.org/w/api.php",
                    batch_titles,
                    source_entry=wikibooks_entry,
                    domain=subj0,
                    tokenizer=tokenizer,
                    seen_hashes=seen_hashes,
                    seen_doc_ids=seen_doc_ids,
                    seen_titles=seen_titles,
                )
                for r in recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                total_p19_tokens += toks
                session_added_tokens += toks
                session_added_docs += len(recs)
                time.sleep(args.request_delay)
        state["wikibooks_queue"] = remaining_wb
        if not remaining_wb:
            state["completed_wikibooks"] = True
        print(f"[wikibooks] session +{session_added_tokens:,} tok ({session_added_docs} docs)", flush=True)

    # 2. PMC Open Access Commercial CC-BY / CC0 scientific articles
    if not state.get("completed_pmc") and not args.skip_pmc and total_p19_tokens < target_new_tokens and (time.perf_counter() - t0) < max_sec * 0.85:
        pmc_docs, pmc_toks, pmc_rej = acquire_pmc_oa_batch(
            source_entry=pmc_entry,
            out_jsonl=fetched_dir / "pmc_oa_cc_by_p19.jsonl",
            tokenizer=tokenizer,
            seen_hashes=seen_hashes,
            seen_doc_ids=seen_doc_ids,
            max_articles=int(args.pmc_max_articles),
            max_seconds=min(45.0, max(10.0, max_sec - (time.perf_counter() - t0))),
        )
        total_p19_tokens += pmc_toks
        session_added_tokens += pmc_toks
        session_added_docs += pmc_docs
        state["completed_pmc"] = True
        print(f"[pmc_oa] +{pmc_toks:,} tok ({pmc_docs} commercial CC-BY/CC0 docs, rejected_non_ccby={pmc_rej})", flush=True)

    # 3. English Wikipedia across ALL 49 canonical subjects (category + subcat + search discovery)
    wiki_jsonl = fetched_dir / "wikipedia_en_p19.jsonl"
    completed_subjs: Set[str] = set(state.get("completed_subjects") or [])
    round_idx = 0
    with wiki_jsonl.open("a", encoding="utf-8") as fh:
        # Process incomplete subjects round-robin by batches so domain balance grows evenly!
        active_queues: Dict[str, List[str]] = dict(state.get("discovered_queues") or {})
        for subj, cats, queries in SUBJECT_DISCOVERY_PLAN:
            if (time.perf_counter() - t0) >= max_sec * 0.40 and active_queues:
                break
            if total_p19_tokens >= target_new_tokens:
                break
            if subj in completed_subjs:
                continue
            if subj not in active_queues:
                titles = discover_wikimedia_titles(
                    "https://en.wikipedia.org/w/api.php",
                    cats,
                    queries,
                    max_per_category=int(args.max_per_category),
                    max_per_search=int(args.max_per_search),
                )
                active_queues[subj] = [t for t in titles if t.lower() not in seen_titles]

        # Round-robin across discovered queues in 50-title batches
        progressed = True
        while progressed and total_p19_tokens < target_new_tokens and (time.perf_counter() - t0) < max_sec:
            progressed = False
            round_idx += 1
            for subj, _, _ in SUBJECT_DISCOVERY_PLAN:
                if total_p19_tokens >= target_new_tokens or (time.perf_counter() - t0) >= max_sec:
                    break
                if subj in completed_subjs:
                    continue
                q = active_queues.get(subj) or []
                batch: List[str] = []
                while q and len(batch) < 50:
                    cand = q.pop(0)
                    if cand.lower() not in seen_titles:
                        batch.append(cand)
                active_queues[subj] = q
                if not batch:
                    completed_subjs.add(subj)
                    continue
                progressed = True
                try:
                    recs, toks, _ = fetch_wikimedia_revisions_batch(
                        "https://en.wikipedia.org/w/api.php",
                        batch,
                        source_entry=wiki_entry,
                        domain=subj,
                        tokenizer=tokenizer,
                        seen_hashes=seen_hashes,
                        seen_doc_ids=seen_doc_ids,
                        seen_titles=seen_titles,
                    )
                    for r in recs:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fh.flush()
                    total_p19_tokens += toks
                    session_added_tokens += toks
                    session_added_docs += len(recs)
                except Exception as exc:
                    print(f"[warn] wiki batch {subj}: {exc}", flush=True)
                time.sleep(args.request_delay)

            if round_idx % 2 == 0:
                print(
                    f"[round {round_idx}] session=+{session_added_tokens:,} tok ({session_added_docs} docs) | "
                    f"total_p19_raw={total_p19_tokens:,}/{target_new_tokens:,} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    state["completed_subjects"] = sorted(completed_subjs)
    state["discovered_queues"] = {k: v for k, v in active_queues.items() if v} if "active_queues" in locals() else state.get("discovered_queues", {})
    state["total_p19_fetched_tokens"] = total_p19_tokens
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    ckpt_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    print(
        f"[acquire] Finished in {time.perf_counter()-t0:.1f}s | session=+{session_added_tokens:,} tok ({session_added_docs} docs) | "
        f"cumulative_p19_fetched={total_p19_tokens:,} tok",
        flush=True,
    )
    return 0


def run_build_snapshot(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    shards_dir = out_dir / "shards"
    splits_dir = shards_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    p14_manifest = ROOT / "data" / "corpus_phase14" / "shards" / "manifest.json"
    p16_manifest = ROOT / "data" / "corpus_phase16_v1" / "shards" / "manifest.json"
    p18_manifest = PHASE18_SNAPSHOT / "shards" / "manifest.json"
    p14_sha_before = _sha256_file(p14_manifest)
    p16_sha_before = _sha256_file(p16_manifest)
    p18_sha_before = _sha256_file(p18_manifest)

    tokenizer = BrainstineTokenizer.load(args.tokenizer_path)
    register = SourceRegister.load(DEFAULT_REGISTER_PATH)

    # 1. Load locked Phase 18 splits (ZERO val/test leakage guarantee!)
    exact_seen: Set[bytes] = set()
    val_test_hashes: Set[bytes] = set()
    import heapq
    import zlib
    _LSH_K = 48
    _LSH_BANDS = 8
    _LSH_ROWS = 6
    buckets: List[Dict[Tuple[int, ...], List[int]]] = [{} for _ in range(_LSH_BANDS)]
    signatures: List[Set[int]] = []
    seen_source_titles: Set[Tuple[str, str]] = set()
    val_test_source_titles: Set[Tuple[str, str]] = set()

    def _source_title_key(rec: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        src = str(rec.get("source") or rec.get("source_name") or "").strip().lower()
        ttl = " ".join(str(rec.get("title") or "").strip().lower().split())
        if src and ttl and src in ("wikipedia_en", "simple_wikipedia_en", "wikibooks_en"):
            return (src, ttl)
        return None

    def _register_lsh(text: str) -> bool:
        """Fast C-speed bottom-k MinHash near-duplicate & containment detector (Jaccard >= 0.85 or overlap >= 0.80)."""
        words = text.lower().split()
        if len(words) < 25:
            return False
        # Step through words for dense 5-word shingles; C-speed crc32 with distinct 64-bit mixing
        step = 1 if len(words) <= 600 else max(1, len(words) // 600)
        hashes: Set[int] = set()
        for i in range(0, len(words) - 4, step):
            sh_bytes = (" ".join(words[i : i + 5])).encode("utf-8", "ignore")
            h1 = zlib.crc32(sh_bytes)
            h2 = zlib.adler32(sh_bytes)
            hashes.add((h1 << 32) | h2)
        if len(hashes) < 12:
            return False
        sig_sorted = heapq.nsmallest(_LSH_K, hashes)
        sig_set = set(sig_sorted)
        cands: Set[int] = set()
        bkeys: List[Tuple[int, ...]] = []
        for b_idx in range(_LSH_BANDS):
            bk = tuple(sig_sorted[b_idx * _LSH_ROWS : (b_idx + 1) * _LSH_ROWS])
            bkeys.append(bk)
            cands.update(buckets[b_idx].get(bk, ()))
        for c_idx in cands:
            other = signatures[c_idx]
            inter = len(sig_set & other)
            union = len(sig_set | other)
            min_len = min(len(sig_set), len(other))
            if (union > 0 and (inter / union) >= 0.85) or (min_len >= 12 and (inter / min_len) >= 0.80):
                return True
        doc_idx = len(signatures)
        signatures.append(sig_set)
        for b_idx, bk in enumerate(bkeys):
            buckets[b_idx].setdefault(bk, []).append(doc_idx)
        return False

    locked_docs: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    # Index val and test FIRST so if anything overlaps with them, val/test remain authoritative and train drops it!
    for sp in ("val", "test", "train"):
        sp_path = PHASE18_SNAPSHOT / "shards" / "splits" / f"{sp}_docs.jsonl"
        with sp_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text") or "")
                if not txt.strip():
                    continue
                h = _normalize_for_exact_hash(txt)
                st_key = _source_title_key(rec)
                if sp in ("val", "test"):
                    val_test_hashes.add(h)
                    if st_key is not None:
                        val_test_source_titles.add(st_key)
                elif h in val_test_hashes or (st_key is not None and st_key in val_test_source_titles):
                    continue
                if h in exact_seen:
                    continue
                exact_seen.add(h)
                if st_key is not None:
                    seen_source_titles.add(st_key)
                _register_lsh(txt)
                if not rec.get("token_count"):
                    rec["token_count"] = len(tokenizer.encode(txt, add_bos=True, add_eos=True))
                locked_docs[sp].append(rec)

    print(
        f"[lock_p18] train={len(locked_docs['train'])} val={len(locked_docs['val'])} test={len(locked_docs['test'])}",
        flush=True,
    )

    # 2. Stream Phase 19 fetched JSONLs, filter licenses, exact + near dedup, split deterministically
    new_candidates: List[Dict[str, Any]] = []
    exact_dups = 0
    near_dups = 0
    rejected_license = 0
    fetched_dir = out_dir / "fetched"
    for jf in sorted(fetched_dir.glob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                src_id = str(rec.get("source") or "")
                try:
                    entry = register.get(src_id)
                    entry.validate_record_license(rec)
                except Exception:
                    rejected_license += 1
                    continue
                txt = str(rec.get("text") or "")
                if not txt.strip():
                    continue
                h = _normalize_for_exact_hash(txt)
                st_key = _source_title_key(rec)
                if h in exact_seen or h in val_test_hashes or (st_key is not None and st_key in val_test_source_titles):
                    exact_dups += 1
                    continue
                if _register_lsh(txt):
                    near_dups += 1
                    continue
                exact_seen.add(h)
                if st_key is not None:
                    seen_source_titles.add(st_key)
                if not rec.get("token_count"):
                    rec["token_count"] = len(tokenizer.encode(txt, add_bos=True, add_eos=True))
                new_candidates.append(rec)

    # Deterministic document-level split for genuinely new docs (5% val, 3% test, 92% train)
    rng = random.Random(42)
    indices = list(range(len(new_candidates)))
    rng.shuffle(indices)
    n_new = len(indices)
    val_n = min(max(10, int(round(n_new * 0.04))), max(1, n_new // 10)) if n_new >= 20 else 0
    test_n = min(max(10, int(round(n_new * 0.03))), max(1, n_new // 12)) if n_new >= 30 else 0
    val_idx_set = set(indices[:val_n])
    test_idx_set = set(indices[val_n : val_n + test_n])

    for idx, rec in enumerate(new_candidates):
        if idx in val_idx_set:
            locked_docs["val"].append(rec)
        elif idx in test_idx_set:
            locked_docs["test"].append(rec)
        else:
            locked_docs["train"].append(rec)

    print(
        f"[dedup_p19] new_accepted={n_new} (train={n_new - val_n - test_n}, val={val_n}, test={test_n}) | "
        f"exact_dups={exact_dups} near_dups={near_dups} rejected_license={rejected_license}",
        flush=True,
    )

    # Write final locked splits JSONLs
    sources_seen: Set[str] = set()
    licenses_seen: Set[str] = set()
    for sp in ("train", "val", "test"):
        sp_out = splits_dir / f"{sp}_docs.jsonl"
        with sp_out.open("w", encoding="utf-8") as fh:
            for rec in locked_docs[sp]:
                if rec.get("source"):
                    sources_seen.add(str(rec["source"]))
                if rec.get("license"):
                    licenses_seen.add(str(rec["license"]))
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Clean old shards cleanly if rebuilding shards
    for old_bin in shards_dir.glob("*.bin"):
        old_bin.unlink(missing_ok=True)
    for old_m in ("manifest.json", "manifest_train.json", "manifest_val.json", "manifest_test.json"):
        (shards_dir / old_m).unlink(missing_ok=True)

    dataset_meta = {
        "sources": sorted(sources_seen),
        "licenses": sorted(licenses_seen),
        "split_seed": 42,
        "phase18_splits_preserved": True,
        "snapshot_version": "corpus_phase19_v1",
    }
    prepare_sharded_dataset_from_splits(
        train_texts=(r["text"] for r in locked_docs["train"]),
        val_texts=(r["text"] for r in locked_docs["val"]),
        test_texts=(r["text"] for r in locked_docs["test"]),
        tokenizer=tokenizer,
        output_dir=shards_dir,
        tokens_per_shard=int(args.tokens_per_shard),
        add_bos=True,
        add_eos=True,
        dataset_metadata=dataset_meta,
        max_buffer_tokens=int(args.max_buffer_tokens),
        resume=False,
        overwrite=True,
        deduplicate=False,
    )

    # Verify leakage across splits
    leak_rep = check_split_leakage(shards_dir, fail_on_doc_overlap=True)
    comp_report = compute_corpus_composition_report(
        dataset_dir=shards_dir,
        tokenizer=tokenizer,
        source_register=register,
    )
    prog_report = compute_corpus_progress_report(
        dataset_dir=shards_dir,
        source_register=register,
        acquisition_checkpoint_path=out_dir / "acquisition_state.json",
        verify_shards=True,
    )
    domain_report = build_domain_coverage_report(
        training_snapshot_dir=out_dir,
        retrieval_db_path=DEFAULT_KB_PATH if DEFAULT_KB_PATH.is_file() else None,
    )

    # Verify historical snapshots stayed untouched
    assert _sha256_file(p14_manifest) == p14_sha_before, "Phase 14 manifest mutated!"
    assert _sha256_file(p16_manifest) == p16_sha_before, "Phase 16 manifest mutated!"
    assert _sha256_file(p18_manifest) == p18_sha_before, "Phase 18 manifest mutated!"

    manifest_path = shards_dir / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(manifest_path)

    final_train = int(manifest_data["total_train_tokens"])
    summary = {
        "snapshot_id": out_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_long_term_target_tokens": AUTHORITATIVE_CORPUS_TARGET_TOKENS,
        "phase19_milestone_target_tokens": TARGET_TOTAL_TRAIN_TOKENS,
        "phase18_baseline_train_tokens": PHASE18_TRAIN_TOKENS,
        "net_new_verified_unique_train_tokens": final_train - PHASE18_TRAIN_TOKENS,
        "final_train_tokens": final_train,
        "final_val_tokens": int(manifest_data["total_val_tokens"]),
        "final_test_tokens": int(manifest_data["total_test_tokens"]),
        "train_documents": len(locked_docs["train"]),
        "val_documents": len(locked_docs["val"]),
        "test_documents": len(locked_docs["test"]),
        "exact_duplicates_dropped": exact_dups,
        "near_duplicates_dropped": near_dups,
        "license_rejected": rejected_license,
        "leakage_report": leak_rep,
        "manifest_sha256": manifest_sha,
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "domain_coverage_ratio": domain_report["neural_coverage_ratio"],
        "domain_covered_subjects": domain_report["neural_covered_subject_count"],
        "domain_total_subjects": domain_report["taxonomy_subject_count"],
        "missing_subjects": domain_report["missing_subjects"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (out_dir / "phase19_acquisition_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_composition_report.json").write_text(json.dumps(comp_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_composition_report.md").write_text(render_composition_report_markdown(comp_report), encoding="utf-8")
    (out_dir / "corpus_progress_report.json").write_text(json.dumps(prog_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "corpus_progress_report.md").write_text(render_progress_report_markdown(prog_report), encoding="utf-8")
    (out_dir / "domain_coverage_report.json").write_text(json.dumps(domain_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "domain_coverage_report.md").write_text(render_domain_coverage_markdown(domain_report), encoding="utf-8")

    print("=== PHASE 19 SNAPSHOT COMPLETE ===", flush=True)
    print(f"  verified_train_tokens : {final_train:,} (+{final_train - PHASE18_TRAIN_TOKENS:,} vs Phase 18)", flush=True)
    print(f"  val_tokens            : {summary['final_val_tokens']:,}", flush=True)
    print(f"  test_tokens           : {summary['final_test_tokens']:,}", flush=True)
    print(f"  domain_coverage       : {summary['domain_covered_subjects']}/{summary['domain_total_subjects']} ({summary['domain_coverage_ratio']*100:.1f}%)", flush=True)
    print(f"  missing_subjects      : {summary['missing_subjects']}", flush=True)
    print(f"  leakage_detected      : {leak_rep['leakage_detected']} (doc_overlap={leak_rep['doc_overlap_count']})", flush=True)
    print(f"  manifest_sha256       : {manifest_sha}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Brainstine Phase 19 Corpus Expansion Builder")
    p.add_argument("--mode", choices=("acquire", "build-snapshot"), required=True)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    p.add_argument("--target-new-tokens", type=int, default=18_500_000)
    p.add_argument("--max-seconds", type=float, default=180.0)
    p.add_argument("--max-per-category", type=int, default=200)
    p.add_argument("--max-per-search", type=int, default=50)
    p.add_argument("--pmc-max-articles", type=int, default=60)
    p.add_argument("--skip-pmc", action="store_true")
    p.add_argument("--request-delay", type=float, default=0.05)
    p.add_argument("--tokens-per-shard", type=int, default=524288)
    p.add_argument("--max-buffer-tokens", type=int, default=131072)
    args = p.parse_args()
    resolved = str(args.out_dir.resolve()).replace("\\", "/")
    for protected in ("corpus_phase10", "corpus_phase11", "corpus_phase12", "corpus_phase13", "corpus_phase14", "corpus_phase16_v1", "corpus_phase18_v1"):
        if f"/{protected}" in resolved or resolved.endswith(protected):
            raise ValueError(f"Refusing to write inside protected snapshot: {args.out_dir}")
    if args.mode == "acquire":
        return run_acquire(args)
    return run_build_snapshot(args)


if __name__ == "__main__":
    raise SystemExit(main())
