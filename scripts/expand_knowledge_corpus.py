"""Reusable open-license knowledge expansion workflow for Brainstine Model Lab.

Fetches genuine, properly licensed encyclopedic reference articles from the
official English Wikipedia MediaWiki API (CC BY-SA 4.0 — zero API keys, zero
paid APIs, zero external LLMs), cleans and validates them, records full
verifiable provenance (`pageid`, `revid`, `revision_timestamp`, `source_url`,
`license`, `attribution`), writes a reproducible JSONL snapshot to
`data/knowledge_open/wikipedia_cc_by_sa_4.jsonl`, and incrementally ingests
them into `data/brainstine_knowledge.db` alongside the existing CC0-1.0 corpus.

At runtime Brainstine remains 100% offline/local against SQLite.

Usage:
    python3 scripts/expand_knowledge_corpus.py
    python3 scripts/expand_knowledge_corpus.py --ingest-only
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.knowledge import (  # noqa: E402
    KnowledgeDatabase,
    incremental_ingest_file,
    resolve_knowledge_db_path,
)

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "BrainstineModelLab/0.6 (+https://github.com/brainstine-model-lab; educational-knowledge-sync@example.org) python-urllib/3.11"
DEFAULT_OUTPUT = ROOT / "data" / "knowledge_open" / "wikipedia_cc_by_sa_4.jsonl"
DEFAULT_LICENSE = "CC-BY-SA-4.0"
DEFAULT_ATTRIBUTION = (
    "Wikipedia contributors, licensed under CC BY-SA 4.0 "
    "(https://creativecommons.org/licenses/by-sa/4.0/)"
)

# Curated catalog covering all 22 requested collections.
# Each entry: (wikipedia_title, category_id, subject, collection_label)
ARTICLE_CATALOG: List[Tuple[str, str, str, str]] = [
    # 1. General knowledge
    ("Encyclopedia", "general_knowledge", "general", "General knowledge"),
    ("Knowledge", "general_knowledge", "general", "General knowledge"),
    ("Library", "general_knowledge", "general", "General knowledge"),
    ("Education", "general_knowledge", "general", "General knowledge"),
    ("Communication", "general_knowledge", "general", "General knowledge"),
    ("Measurement", "general_knowledge", "general", "General knowledge"),
    ("Calendar", "general_knowledge", "general", "General knowledge"),
    ("Time", "general_knowledge", "general", "General knowledge"),
    # 2. Science and scientific discoveries
    ("Science", "science_discoveries", "science", "Science and scientific discoveries"),
    ("Scientific method", "science_discoveries", "science", "Science and scientific discoveries"),
    ("Scientific Revolution", "science_discoveries", "science", "Science and scientific discoveries"),
    ("Astronomy", "science_discoveries", "astronomy", "Science and scientific discoveries"),
    ("Geology", "science_discoveries", "earth_science", "Science and scientific discoveries"),
    ("Earth science", "science_discoveries", "earth_science", "Science and scientific discoveries"),
    ("Ecology", "science_discoveries", "science", "Science and scientific discoveries"),
    ("Space exploration", "science_discoveries", "astronomy", "Science and scientific discoveries"),
    ("James Webb Space Telescope", "science_discoveries", "astronomy", "Science and scientific discoveries"),
    ("Paleontology", "science_discoveries", "science", "Science and scientific discoveries"),
    # 3. Biology and medicine-related education
    ("Biology", "biology_medicine", "biology", "Biology and medicine"),
    ("Fertilisation", "biology_medicine", "biology", "Biology and medicine"),
    ("Photosynthesis", "biology_medicine", "biology", "Biology and medicine"),
    ("Cell (biology)", "biology_medicine", "biology", "Biology and medicine"),
    ("DNA", "biology_medicine", "biology", "Biology and medicine"),
    ("Gene", "biology_medicine", "biology", "Biology and medicine"),
    ("Evolution", "biology_medicine", "biology", "Biology and medicine"),
    ("Mitosis", "biology_medicine", "biology", "Biology and medicine"),
    ("Meiosis", "biology_medicine", "biology", "Biology and medicine"),
    ("Enzyme", "biology_medicine", "biology", "Biology and medicine"),
    ("Protein", "biology_medicine", "biology", "Biology and medicine"),
    ("Cellular respiration", "biology_medicine", "biology", "Biology and medicine"),
    ("Immune system", "biology_medicine", "medicine", "Biology and medicine"),
    ("Vaccine", "biology_medicine", "medicine", "Biology and medicine"),
    ("Medicine", "biology_medicine", "medicine", "Biology and medicine"),
    ("Virus", "biology_medicine", "biology", "Biology and medicine"),
    ("Bacteria", "biology_medicine", "biology", "Biology and medicine"),
    ("Neuron", "biology_medicine", "biology", "Biology and medicine"),
    # 4. Chemistry
    ("Chemistry", "physics_chemistry", "chemistry", "Chemistry"),
    ("Atom", "physics_chemistry", "chemistry", "Chemistry"),
    ("Molecule", "physics_chemistry", "chemistry", "Chemistry"),
    ("Chemical element", "physics_chemistry", "chemistry", "Chemistry"),
    ("Chemical bond", "physics_chemistry", "chemistry", "Chemistry"),
    ("Chemical reaction", "physics_chemistry", "chemistry", "Chemistry"),
    ("Acid", "physics_chemistry", "chemistry", "Chemistry"),
    ("Base (chemistry)", "physics_chemistry", "chemistry", "Chemistry"),
    ("PH", "physics_chemistry", "chemistry", "Chemistry"),
    ("Periodic table", "physics_chemistry", "chemistry", "Chemistry"),
    ("Organic chemistry", "physics_chemistry", "chemistry", "Chemistry"),
    ("Catalysis", "physics_chemistry", "chemistry", "Chemistry"),
    # 5. Physics
    ("Physics", "physics_chemistry", "physics", "Physics"),
    ("Newton's laws of motion", "physics_chemistry", "physics", "Physics"),
    ("Gravity", "physics_chemistry", "physics", "Physics"),
    ("Energy", "physics_chemistry", "physics", "Physics"),
    ("Thermodynamics", "physics_chemistry", "physics", "Physics"),
    ("Second law of thermodynamics", "physics_chemistry", "physics", "Physics"),
    ("Electromagnetism", "physics_chemistry", "physics", "Physics"),
    ("Quantum mechanics", "physics_chemistry", "physics", "Physics"),
    ("Wave", "physics_chemistry", "physics", "Physics"),
    ("Optics", "physics_chemistry", "physics", "Physics"),
    ("Electricity", "physics_chemistry", "physics", "Physics"),
    ("Doppler effect", "physics_chemistry", "physics", "Physics"),
    ("Ohm's law", "physics_chemistry", "physics", "Physics"),
    # 6. Mathematics
    ("Mathematics", "mathematics", "mathematics", "Mathematics"),
    ("Arithmetic", "mathematics", "mathematics", "Mathematics"),
    ("Algebra", "mathematics", "mathematics", "Mathematics"),
    ("Geometry", "mathematics", "mathematics", "Mathematics"),
    ("Calculus", "mathematics", "mathematics", "Mathematics"),
    ("Probability", "mathematics", "mathematics", "Mathematics"),
    ("Statistics", "mathematics", "mathematics", "Mathematics"),
    ("Linear algebra", "mathematics", "mathematics", "Mathematics"),
    ("Number theory", "mathematics", "mathematics", "Mathematics"),
    ("Discrete mathematics", "mathematics", "mathematics", "Mathematics"),
    ("Pythagorean theorem", "mathematics", "mathematics", "Mathematics"),
    ("Prime number", "mathematics", "mathematics", "Mathematics"),
    ("Trigonometry", "mathematics", "mathematics", "Mathematics"),
    ("Graph theory", "mathematics", "mathematics", "Mathematics"),
    # 7. History
    ("History", "history_geography", "history", "History"),
    ("Ancient Egypt", "history_geography", "history", "History"),
    ("Ancient Greece", "history_geography", "history", "History"),
    ("Roman Empire", "history_geography", "history", "History"),
    ("Middle Ages", "history_geography", "history", "History"),
    ("Renaissance", "history_geography", "history", "History"),
    ("Industrial Revolution", "history_geography", "history", "History"),
    ("Printing press", "history_geography", "history", "History"),
    ("Age of Enlightenment", "history_geography", "history", "History"),
    ("Peace of Westphalia", "history_geography", "history", "History"),
    ("Magna Carta", "history_geography", "history", "History"),
    # 8. Geography
    ("Geography", "history_geography", "geography", "Geography"),
    ("Continent", "history_geography", "geography", "Geography"),
    ("Ocean", "history_geography", "geography", "Geography"),
    ("Climate", "history_geography", "geography", "Geography"),
    ("Plate tectonics", "history_geography", "geography", "Geography"),
    ("Atmosphere of Earth", "history_geography", "geography", "Geography"),
    ("River", "history_geography", "geography", "Geography"),
    ("Mountain", "history_geography", "geography", "Geography"),
    ("Desert", "history_geography", "geography", "Geography"),
    ("Water cycle", "history_geography", "geography", "Geography"),
    # 9. Law and civics
    ("Law", "literature_philosophy", "law", "Law and civics"),
    ("Rule of law", "literature_philosophy", "law", "Law and civics"),
    ("Constitution", "literature_philosophy", "law", "Law and civics"),
    ("Court", "literature_philosophy", "law", "Law and civics"),
    ("Statute", "literature_philosophy", "law", "Law and civics"),
    ("Common law", "literature_philosophy", "law", "Law and civics"),
    ("Civil law (legal system)", "literature_philosophy", "law", "Law and civics"),
    ("Contract", "literature_philosophy", "law", "Law and civics"),
    ("Tort", "literature_philosophy", "law", "Law and civics"),
    ("Criminal law", "literature_philosophy", "law", "Law and civics"),
    ("Due process", "literature_philosophy", "law", "Law and civics"),
    ("Legislation", "literature_philosophy", "law", "Law and civics"),
    ("Human rights", "literature_philosophy", "law", "Law and civics"),
    ("Democracy", "literature_philosophy", "law", "Law and civics"),
    ("Separation of powers", "literature_philosophy", "law", "Law and civics"),
    # 10. Computer science
    ("Computer", "technology_cs", "computer_science", "Computer science"),
    ("Computer science", "technology_cs", "computer_science", "Computer science"),
    ("Artificial intelligence", "technology_cs", "computer_science", "Computer science"),
    ("Machine learning", "technology_cs", "computer_science", "Computer science"),
    ("Neural network (machine learning)", "technology_cs", "computer_science", "Computer science"),
    ("Transformer (deep learning architecture)", "technology_cs", "computer_science", "Computer science"),
    ("Algorithm", "technology_cs", "computer_science", "Computer science"),
    ("Data structure", "technology_cs", "computer_science", "Computer science"),
    ("Database", "technology_cs", "computer_science", "Computer science"),
    ("Operating system", "technology_cs", "computer_science", "Computer science"),
    ("Computer network", "technology_cs", "computer_science", "Computer science"),
    ("Internet", "technology_cs", "computer_science", "Computer science"),
    ("Encryption", "technology_cs", "computer_science", "Computer science"),
    ("Compiler", "technology_cs", "computer_science", "Computer science"),
    ("Binary number", "technology_cs", "computer_science", "Computer science"),
    ("Hash table", "technology_cs", "computer_science", "Computer science"),
    ("HTTP", "technology_cs", "computer_science", "Computer science"),
    ("Computer security", "technology_cs", "computer_science", "Computer science"),
    # 11. Programming
    ("Computer programming", "programming_engineering", "programming", "Programming"),
    ("Python (programming language)", "programming_engineering", "programming", "Programming"),
    ("JavaScript", "programming_engineering", "programming", "Programming"),
    ("TypeScript", "programming_engineering", "programming", "Programming"),
    ("Rust (programming language)", "programming_engineering", "programming", "Programming"),
    ("SQL", "programming_engineering", "programming", "Programming"),
    ("SQLite", "programming_engineering", "programming", "Programming"),
    ("Software engineering", "programming_engineering", "programming", "Programming"),
    ("API", "programming_engineering", "programming", "Programming"),
    ("Git", "programming_engineering", "programming", "Programming"),
    ("Software testing", "programming_engineering", "programming", "Programming"),
    ("Recursion (computer science)", "programming_engineering", "programming", "Programming"),
    ("Object-oriented programming", "programming_engineering", "programming", "Programming"),
    ("Debugging", "programming_engineering", "programming", "Programming"),
    # 12. Business and economics
    ("Economics", "business_economics", "economics", "Business and economics"),
    ("Business", "business_economics", "economics", "Business and economics"),
    ("Supply and demand", "business_economics", "economics", "Business and economics"),
    ("Inflation", "business_economics", "economics", "Business and economics"),
    ("Gross domestic product", "business_economics", "economics", "Business and economics"),
    ("Macroeconomics", "business_economics", "economics", "Business and economics"),
    ("Microeconomics", "business_economics", "economics", "Business and economics"),
    ("Fiscal policy", "business_economics", "economics", "Business and economics"),
    ("Monetary policy", "business_economics", "economics", "Business and economics"),
    ("Accounting", "business_economics", "economics", "Business and economics"),
    ("Entrepreneurship", "business_economics", "economics", "Business and economics"),
    # 13. Languages
    ("Language", "languages_linguistics", "language", "Languages"),
    ("Linguistics", "languages_linguistics", "linguistics", "Languages"),
    ("Grammar", "languages_linguistics", "language", "Languages"),
    ("Syntax", "languages_linguistics", "linguistics", "Languages"),
    ("Semantics", "languages_linguistics", "linguistics", "Languages"),
    ("Phonology", "languages_linguistics", "linguistics", "Languages"),
    ("Etymology", "languages_linguistics", "linguistics", "Languages"),
    ("Noun", "languages_linguistics", "language", "Languages"),
    ("Verb", "languages_linguistics", "language", "Languages"),
    ("Writing system", "languages_linguistics", "language", "Languages"),
    ("Translation", "languages_linguistics", "language", "Languages"),
    # 14. Literature
    ("Literature", "books_literature", "literature", "Literature"),
    ("Novel", "books_literature", "literature", "Literature"),
    ("Poetry", "literature_philosophy", "literature", "Literature"),
    ("Drama", "books_literature", "literature", "Literature"),
    ("Fiction", "books_literature", "literature", "Literature"),
    ("Non-fiction", "books_literature", "literature", "Literature"),
    ("Allegory", "books_literature", "literature", "Literature"),
    ("Metaphor", "languages_linguistics", "language", "Literature"),
    ("Narrative", "books_literature", "literature", "Literature"),
    ("Short story", "books_literature", "literature", "Literature"),
    # 15. Philosophy
    ("Philosophy", "literature_philosophy", "philosophy", "Philosophy"),
    ("Ethics", "literature_philosophy", "philosophy", "Philosophy"),
    ("Logic", "literature_philosophy", "philosophy", "Philosophy"),
    ("Epistemology", "literature_philosophy", "philosophy", "Philosophy"),
    ("Metaphysics", "literature_philosophy", "philosophy", "Philosophy"),
    ("Stoicism", "literature_philosophy", "philosophy", "Philosophy"),
    ("Critical thinking", "literature_philosophy", "philosophy", "Philosophy"),
    ("Fallacy", "literature_philosophy", "philosophy", "Philosophy"),
    ("Aristotle", "literature_philosophy", "philosophy", "Philosophy"),
    ("Plato", "literature_philosophy", "philosophy", "Philosophy"),
    ("Immanuel Kant", "literature_philosophy", "philosophy", "Philosophy"),
    # 16. Entertainment and popular culture
    ("Entertainment", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Popular culture", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Video game", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Board game", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Sport", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Animation", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Comic book", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Podcast", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Streaming media", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Academy Awards", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Emmy Award", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    ("Grammy Awards", "entertainment_pop_culture", "entertainment", "Entertainment and popular culture"),
    # 17. Films and television
    ("Film", "films_television", "films_television", "Films and television"),
    ("Television", "films_television", "television", "Films and television"),
    ("Television show", "films_television", "television", "Films and television"),
    ("Cinematography", "films_television", "films_television", "Films and television"),
    ("Screenplay", "films_television", "films_television", "Films and television"),
    ("Film director", "films_television", "films_television", "Films and television"),
    ("Documentary film", "films_television", "films_television", "Films and television"),
    ("Sitcom", "films_television", "television", "Films and television"),
    ("Drama (film and television)", "films_television", "films_television", "Films and television"),
    # 18. Seasons and individual episodes
    ("Television episode", "films_television", "television", "Seasons and individual episodes"),
    ("Season (television)", "films_television", "television", "Seasons and individual episodes"),
    ("Television pilot", "films_television", "television", "Seasons and individual episodes"),
    ("Series finale", "films_television", "television", "Seasons and individual episodes"),
    ("Showrunner", "films_television", "television", "Seasons and individual episodes"),
    ("Anthology series", "films_television", "television", "Seasons and individual episodes"),
    ("Breaking Bad", "films_television", "television", "Seasons and individual episodes"),
    ("Ozymandias (Breaking Bad)", "films_television", "television", "Seasons and individual episodes"),
    ("Doctor Who", "films_television", "television", "Seasons and individual episodes"),
    # 19. Books and authors
    ("Book", "books_literature", "books", "Books and authors"),
    ("Author", "books_literature", "books", "Books and authors"),
    ("Publishing", "books_literature", "books", "Books and authors"),
    ("William Shakespeare", "books_literature", "books", "Books and authors"),
    ("Jane Austen", "books_literature", "books", "Books and authors"),
    ("Mary Shelley", "books_literature", "books", "Books and authors"),
    ("George Orwell", "books_literature", "books", "Books and authors"),
    ("Charles Dickens", "books_literature", "books", "Books and authors"),
    ("Frankenstein", "books_literature", "books", "Books and authors"),
    ("Nineteen Eighty-Four", "books_literature", "books", "Books and authors"),
    ("Pride and Prejudice", "books_literature", "books", "Books and authors"),
    # 20. Art and music
    ("Art", "art_music_culture", "art", "Art and music"),
    ("Music", "art_music_culture", "music", "Art and music"),
    ("Painting", "art_music_culture", "art", "Art and music"),
    ("Sculpture", "art_music_culture", "art", "Art and music"),
    ("Architecture", "art_music_culture", "art", "Art and music"),
    ("Music theory", "art_music_culture", "music", "Art and music"),
    ("Harmony", "art_music_culture", "music", "Art and music"),
    ("Melody", "art_music_culture", "music", "Art and music"),
    ("Rhythm", "art_music_culture", "music", "Art and music"),
    ("Classical music", "art_music_culture", "music", "Art and music"),
    ("Jazz", "art_music_culture", "music", "Art and music"),
    ("Impressionism", "art_music_culture", "art", "Art and music"),
    ("Baroque", "art_music_culture", "art", "Art and music"),
    ("Museum", "art_music_culture", "art", "Art and music"),
    # 21. Everyday practical knowledge
    ("Cooking", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Nutrition", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("First aid", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Personal finance", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Hygiene", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Sleep", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Exercise", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Time management", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Gardening", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    ("Water purification", "everyday_practical", "everyday_practical", "Everyday practical knowledge"),
    # 22. Visual and video-related knowledge
    ("Photography", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Exposure (photography)", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Aperture", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Shutter speed", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Color theory", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Composition (visual arts)", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Image resolution", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Aspect ratio (image)", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Raster graphics", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Vector graphics", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
    ("Video", "video_motion_knowledge", "video", "Visual and video-related knowledge"),
    ("Frame rate", "video_motion_knowledge", "video", "Visual and video-related knowledge"),
    ("Video codec", "video_motion_knowledge", "video", "Visual and video-related knowledge"),
    ("Video editing", "video_motion_knowledge", "video", "Visual and video-related knowledge"),
    ("Storyboard", "video_motion_knowledge", "video", "Visual and video-related knowledge"),
    ("Key frame", "video_motion_knowledge", "video", "Visual and video-related knowledge"),
    ("Motion graphics", "video_motion_knowledge", "video", "Visual and video-related knowledge"),
    ("Diffusion model", "visual_image_knowledge", "visual", "Visual and video-related knowledge"),
]


def _clean_extract(text: str, max_chars: int = 3800) -> str:
    """Clean plain-text Wikipedia extract while keeping complete factual paragraphs."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Cut trailing non-content sections if present
    cleaned = re.split(r"\n==+\s*(?:See also|References|External links|Further reading|Notes)\s*==+", cleaned, maxsplit=1)[0]
    cleaned = re.sub(r"\n={2,6}\s*([^=\n]+?)\s*={2,6}\n", r"\n\n## \1\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    # Cut gracefully at paragraph or sentence boundary
    window = cleaned[:max_chars]
    para_end = window.rfind("\n\n")
    if para_end >= int(max_chars * 0.55):
        return window[:para_end].strip()
    sent_end = max(window.rfind(". "), window.rfind(".\n"))
    if sent_end >= int(max_chars * 0.55):
        return window[: sent_end + 1].strip()
    return window.strip()


def _normalize_display_title(raw_title: str) -> str:
    """Strip Wikipedia disambiguation suffix and prefer US spelling for canonical biology title."""
    if raw_title == "Fertilisation":
        return "Fertilization"
    return re.sub(r"\s+\([^)]+\)$", "", raw_title).strip()


def _fetch_batch(titles: List[str]) -> Dict[str, dict]:
    """Fetch intro extracts + revision metadata in one MediaWiki API batch (max 20 titles)."""
    params = {
        "action": "query",
        "format": "json",
        "redirects": "1",
        "prop": "extracts|revisions|info",
        "exintro": "1",
        "explaintext": "1",
        "exsectionformat": "wiki",
        "rvprop": "ids|timestamp",
        "inprop": "url",
        "titles": "|".join(titles),
    }
    url = f"{WIKIPEDIA_API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    payload = None
    last_err: Optional[Exception] = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (2.0 * (attempt + 1))
                wait_s = min(max(wait_s, 1.5), 15.0)
                print(f"  [retry {attempt + 1}/5] HTTP {exc.code} for batch starting {titles[0]!r}; sleeping {wait_s:.1f}s", file=sys.stderr, flush=True)
                time.sleep(wait_s)
                continue
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    if payload is None:
        raise RuntimeError(f"Failed to fetch Wikipedia batch starting {titles[0]!r}: {last_err}")

    query_block = payload.get("query", {})
    normalized_map = {n["from"]: n["to"] for n in query_block.get("normalized", [])}
    redirect_map = {r["from"]: r["to"] for r in query_block.get("redirects", [])}
    pages = query_block.get("pages", {})
    by_title: Dict[str, dict] = {}
    for _, page in pages.items():
        if "missing" in page:
            continue
        by_title[page["title"]] = page

    resolved: Dict[str, dict] = {}
    for orig in titles:
        cur = normalized_map.get(orig, orig)
        seen = set()
        while cur in redirect_map and cur not in seen:
            seen.add(cur)
            cur = redirect_map[cur]
        if cur in by_title:
            resolved[orig] = by_title[cur]
    return resolved


def fetch_wikipedia_corpus(output_path: Path, max_chars: int = 3800, batch_size: int = 10) -> Dict[str, object]:
    """Download all catalog articles from Wikipedia API and write verified JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []
    missing: List[str] = []
    skipped_short: List[str] = []

    total_batches = (len(ARTICLE_CATALOG) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(ARTICLE_CATALOG), batch_size), start=1):
        batch = ARTICLE_CATALOG[start : start + batch_size]
        titles = [item[0] for item in batch]
        fetched = _fetch_batch(titles)
        print(f"  Batch {b_idx}/{total_batches}: fetched {len(fetched)}/{len(titles)} articles", flush=True)
        for req_title, cat_id, subject, collection in batch:
            page = fetched.get(req_title)
            if not page:
                missing.append(req_title)
                continue
            extract_raw = str(page.get("extract") or "").strip()
            extract = _clean_extract(extract_raw, max_chars=max_chars)
            if len(extract) < 120:
                skipped_short.append(req_title)
                continue
            revs = page.get("revisions") or []
            rev_id = revs[0].get("revid") if revs else None
            rev_ts = str(revs[0].get("timestamp") or "") if revs else ""
            pub_date = rev_ts[:10] if len(rev_ts) >= 10 else ""
            page_title = str(page.get("title") or req_title)
            display_title = _normalize_display_title(req_title if req_title in ("Fertilisation",) else page_title)
            # Ensure American spelling alias is clearly searchable for Fertilisation -> Fertilization
            if req_title == "Fertilisation" and "fertilization" not in extract.lower()[:120]:
                extract = f"Fertilization (also spelled fertilisation): {extract}"
            source_url = str(page.get("fullurl") or f"https://en.wikipedia.org/?curid={page.get('pageid')}")
            records.append(
                {
                    "title": display_title,
                    "subject": subject,
                    "category_id": cat_id,
                    "topic": collection,
                    "text": extract,
                    "license": DEFAULT_LICENSE,
                    "attribution": DEFAULT_ATTRIBUTION,
                    "author_publisher": "Wikipedia contributors",
                    "publication_date": pub_date,
                    "source_url": source_url,
                    "wikipedia_title": page_title,
                    "pageid": page.get("pageid"),
                    "revid": rev_id,
                    "revision_timestamp": rev_ts,
                    "collection": collection,
                    "api_endpoint": WIKIPEDIA_API,
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
        time.sleep(0.55)  # polite rate limit

    output_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    return {
        "output_path": str(output_path),
        "requested_count": len(ARTICLE_CATALOG),
        "fetched_count": len(records),
        "missing": missing,
        "skipped_short": skipped_short,
        "total_words": sum(len(re.findall(r"[A-Za-z0-9]+", str(r["text"]))) for r in records),
    }


def rebuild_all_topic_relations(db: KnowledgeDatabase) -> int:
    """Re-index entities and noise-filtered topic_relations across all stored documents."""
    docs = db._conn.execute("SELECT doc_id, title, subject, raw_text FROM documents").fetchall()
    with db._conn:
        db._conn.execute("DELETE FROM document_entities")
        db._conn.execute("DELETE FROM entities")
        db._conn.execute("DELETE FROM topic_relations")
        for row in docs:
            db._index_entities_and_relations(
                db._conn.cursor(),
                str(row["doc_id"]),
                str(row["title"]),
                str(row["subject"]),
                str(row["raw_text"]),
            )
    return int(db._conn.execute("SELECT COUNT(*) FROM topic_relations").fetchone()[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Expand Brainstine SQLite Knowledge Base from Wikipedia CC-BY-SA-4.0.")
    parser.add_argument("--db", default=None, help="Path to SQLite DB (defaults to BRAINSTINE_KNOWLEDGE_DB or data/brainstine_knowledge.db).")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSONL snapshot path.")
    parser.add_argument("--ingest-only", action="store_true", help="Skip downloading and ingest existing JSONL snapshot.")
    parser.add_argument("--max-chars", type=int, default=3800)
    args = parser.parse_args()

    out_path = Path(args.output)
    fetch_report = None
    if not args.ingest_only:
        fetch_report = fetch_wikipedia_corpus(out_path, max_chars=args.max_chars)
        print("FETCH REPORT:", json.dumps(fetch_report, indent=2))

    if not out_path.is_file():
        print(f"ERROR: snapshot file not found: {out_path}", file=sys.stderr)
        return 1

    db_path = resolve_knowledge_db_path(args.db)
    with KnowledgeDatabase(db_path) as db:
        ingest_report = incremental_ingest_file(
            db,
            out_path,
            source_name="wikipedia_en",
            license=DEFAULT_LICENSE,
            attribution=DEFAULT_ATTRIBUTION,
            target_chunk_chars=850,
            overlap_chunk_chars=120,
            near_duplicate_threshold=0.88,
        )
        rel_count = rebuild_all_topic_relations(db)
        cov = db.get_knowledge_coverage_report()
        integrity = db.check_integrity()
        print("INGEST REPORT:", json.dumps({
            "status": ingest_report.get("status"),
            "documents_added": ingest_report.get("documents_added"),
            "skipped_exact": ingest_report.get("skipped_exact_duplicates"),
            "skipped_near": ingest_report.get("skipped_near_duplicates"),
            "errors": ingest_report.get("errors"),
            "rebuilt_relation_count": rel_count,
            "db_stats": db.get_stats(),
            "coverage_ratio": cov["coverage_ratio"],
            "populated_categories": cov["populated_categories"],
            "empty_categories": cov["empty_categories"],
            "integrity_ok": integrity["ok"],
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
