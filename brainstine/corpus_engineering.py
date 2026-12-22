"""Phase 10 corpus engineering: source approval register, adapters, cleaning, and reporting.

Provides:
- Machine-readable source and licensing approval register enforcing
  ``APPROVED`` / ``REJECTED`` / ``NEEDS_MANUAL_REVIEW`` decisions without
  ever silently converting attribution/ShareAlike licenses to CC0 or trusting
  bare URLs as license proof.
- Resource pre-flight planning (download size, extracted size, RAM/disk budget,
  free-disk checks, and max download byte caps).
- Reusable streaming source adapters:
  - ``LocalJSONLAdapter`` (with incremental duplicate ledger & per-record license checks)
  - ``WikimediaAPIAdapter`` (official MediaWiki API for Wikipedia, Simple English Wikipedia,
    and Wikibooks — CC BY-SA 4.0 text extracts with pageid/revid/URL provenance)
  - ``ProjectGutenbergAdapter`` (strips trademarked PG headers/footers while retaining
    U.S. public-domain caveats)
- Structure-preserving cleaning improvements (boilerplate stripping, broken-stub
  filtering, math/code/heading/list/table preservation, script/language tagging).
- Reproducible corpus composition and milestone reporting using exact
  ``BrainstineTokenizer`` v3 counts (never file-size heuristics).

Zero external LLMs, zero paid APIs, zero pretrained weights.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request

from .data_pipeline import (
    ALLOWED_LICENSES,
    ATTRIBUTION_REQUIRED_LICENSES,
    CleaningConfig,
    CleaningStats,
    DataImportError,
    DatasetRegistry,
    DatasetSource,
    DeduplicationConfig,
    DeduplicationStats,
    LicensingError,
    PROVENANCE_STATUS_VALUES,
    _detect_script_language,
    _normalize_for_exact_hash,
    build_shards_from_doc_jsonl,
    clean_text,
    deduplicate_corpus_stream,
    download_file_resumable,
    iter_jsonl_records,
    validate_license,
)
from .dataset import (
    compute_file_sha256,
    get_available_disk_bytes,
    read_shard_metadata,
    validate_dataset_dir,
)
from .dedup_store import SQLiteHashLedger
from .tokenizer import BrainstineTokenizer

APPROVAL_DECISIONS: Tuple[str, ...] = (
    "APPROVED",
    "REJECTED",
    "NEEDS_MANUAL_REVIEW",
)

# Authoritative pretraining corpus target (10 billion verified training tokens)
# and official milestone progression schedule.
AUTHORITATIVE_CORPUS_TARGET_TOKENS: int = 10_000_000_000

OFFICIAL_CORPUS_MILESTONES: Tuple[int, ...] = (
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    5_000_000_000,
    10_000_000_000,
)

COMMERCIAL_USE_VALUES: Tuple[str, ...] = (
    "permitted",
    "permitted_with_conditions",
    "restricted_non_commercial",
    "unclear_underlying_rights",
    "prohibited",
)

SHARE_ALIKE_LICENSES: Set[str] = {
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
}

DEFAULT_WIKIMEDIA_USER_AGENT = (
    "BrainstineModelLab/0.7 (+https://github.com/brainstine-model-lab; "
    "educational-corpus-pipeline)"
)

# Common MediaWiki / reference boilerplate sections safe to drop cleanly.
_BOILERPLATE_SECTION_RE = re.compile(
    r"\n={2,}\s*(?:see also|references|external links|further reading|notes|bibliography|"
    r"sources|citations|footnotes|gallery|related pages)\s*={2,}.*$",
    re.IGNORECASE | re.DOTALL,
)
_NAV_TEMPLATE_LINE_RE = re.compile(
    r"^\s*(?:main article:|further information:|see also:|redirected from:|"
    r"this article is about|for other uses, see|coordinates:).{0,240}$",
    re.IGNORECASE,
)
_WIKI_HEADER_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)
_PG_START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*",
    re.IGNORECASE,
)
_PG_END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)|[\"\'\)\]]$")
_WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class SourceApprovalError(LicensingError):
    """Raised when attempting to ingest from a rejected, unapproved, or conflicting source/record."""


class ResourceLimitError(RuntimeError):
    """Raised when a planned download or disk operation exceeds configured safety limits."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _write_text_atomic(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)
    return path


def _is_external_http_url(url: str) -> bool:
    cleaned = (url or "").strip().lower()
    return cleaned.startswith(("https://", "http://")) and not any(
        local in cleaned for local in ("//localhost", "//127.0.0.1", "//example.com")
    )


@dataclass
class SourceRegisterEntry:
    """Machine-readable Phase 10 source and licensing audit record."""

    source_id: str
    source_name: str
    official_url: str
    dataset_version: str
    license_id: str
    official_license_evidence_url: str
    verification_date: str
    attribution_requirements: str
    share_alike_requirements: str
    commercial_use_status: str
    redistribution_conditions: str
    provenance_status: str
    approval_decision: str
    decision_reason: str
    domains: List[str] = field(default_factory=list)
    applies_to: str = "dataset_and_records"  # or "metadata_only", "per_record_variable"
    non_commercial_restriction: bool = False
    estimated_download_bytes: Optional[int] = None
    estimated_extracted_bytes: Optional[int] = None
    estimated_usable_text_notes: str = ""
    sampling_strategy: str = ""
    evidence_notes: str = ""
    local_snapshot_path: Optional[str] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for field_name in (
            "source_id",
            "source_name",
            "official_url",
            "dataset_version",
            "license_id",
            "verification_date",
            "attribution_requirements",
            "share_alike_requirements",
            "redistribution_conditions",
            "decision_reason",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise SourceApprovalError(
                    f"SourceRegisterEntry {self.source_id!r} missing required field {field_name!r}."
                )

        if self.approval_decision not in APPROVAL_DECISIONS:
            raise SourceApprovalError(
                f"Invalid approval_decision {self.approval_decision!r} for {self.source_id!r}; "
                f"expected one of {APPROVAL_DECISIONS}."
            )
        if self.commercial_use_status not in COMMERCIAL_USE_VALUES:
            raise SourceApprovalError(
                f"Invalid commercial_use_status {self.commercial_use_status!r} for {self.source_id!r}; "
                f"expected one of {COMMERCIAL_USE_VALUES}."
            )
        if self.provenance_status not in PROVENANCE_STATUS_VALUES:
            raise SourceApprovalError(
                f"Invalid provenance_status {self.provenance_status!r} for {self.source_id!r}; "
                f"expected one of {PROVENANCE_STATUS_VALUES}."
            )
        if self.provenance_status == "verified_external":
            if not _is_external_http_url(self.official_url):
                raise SourceApprovalError(
                    f"Source {self.source_id!r} claims provenance_status='verified_external' "
                    f"without an external http(s) official_url: {self.official_url!r}."
                )
            if not _is_external_http_url(self.official_license_evidence_url):
                raise SourceApprovalError(
                    f"Source {self.source_id!r} claims provenance_status='verified_external' "
                    f"without an external http(s) official_license_evidence_url: "
                    f"{self.official_license_evidence_url!r}."
                )

        if self.approval_decision == "APPROVED":
            if self.non_commercial_restriction:
                raise SourceApprovalError(
                    f"Source {self.source_id!r} has non_commercial_restriction=True and cannot be APPROVED."
                )
            if self.commercial_use_status in ("restricted_non_commercial", "prohibited", "unclear_underlying_rights"):
                raise SourceApprovalError(
                    f"Source {self.source_id!r} commercial_use_status={self.commercial_use_status!r} "
                    "cannot be APPROVED."
                )
            if self.license_id not in ALLOWED_LICENSES:
                raise SourceApprovalError(
                    f"Source {self.source_id!r} license_id={self.license_id!r} is not in ALLOWED_LICENSES."
                )
            validate_license(
                self.license_id,
                source_name=self.source_id,
                attribution=self.attribution_requirements,
                source_url=self.official_url,
                require_attribution=True,
            )

    @property
    def share_alike_required(self) -> bool:
        return self.license_id in SHARE_ALIKE_LICENSES

    def to_dataset_source(self, download_date: Optional[str] = None) -> DatasetSource:
        """Convert an APPROVED register entry into a ``DatasetSource`` for Phase 3–5 tooling."""
        if self.approval_decision != "APPROVED":
            raise SourceApprovalError(
                f"Cannot build DatasetSource for {self.source_id!r}: approval_decision="
                f"{self.approval_decision!r} (reason: {self.decision_reason})."
            )
        src_type = (
            "public_domain"
            if self.license_id in ("CC0-1.0", "Public-Domain")
            else "licensed_reference"
        )
        restrictions = self.redistribution_conditions
        if self.share_alike_required:
            restrictions = f"ShareAlike ({self.license_id}); {restrictions}"
        return DatasetSource(
            name=self.source_id,
            source_url=self.official_url,
            license=self.license_id,
            attribution=self.attribution_requirements,
            language="en",
            download_date=download_date or self.verification_date,
            version=self.dataset_version,
            usage_restrictions=restrictions,
            source_type=src_type,
            local_path=self.local_snapshot_path,
            provenance_status=self.provenance_status,
        )

    def validate_record_license(self, record: Dict[str, Any]) -> str:
        """Ensure an individual record's license does not conflict with this approved source."""
        if self.approval_decision != "APPROVED":
            raise SourceApprovalError(
                f"Source {self.source_id!r} is {self.approval_decision!r} and cannot ingest records."
            )
        rec_license = str(record.get("license") or "").strip()
        if not rec_license:
            raise SourceApprovalError(
                f"Record in source {self.source_id!r} is missing required per-record 'license'."
            )
        lower_lic = rec_license.lower()
        if "nc" in lower_lic or "non-commercial" in lower_lic or "noncommercial" in lower_lic:
            raise SourceApprovalError(
                f"Record in source {self.source_id!r} carries restricted non-commercial license "
                f"{rec_license!r}; rejected even under approved source."
            )
        if "-nd" in lower_lic or "noderivs" in lower_lic or "no-derivatives" in lower_lic:
            raise SourceApprovalError(
                f"Record in source {self.source_id!r} carries no-derivatives license "
                f"{rec_license!r}; rejected even under approved source."
            )
        rec_attr = str(record.get("attribution") or "").strip()
        rec_url = str(record.get("source_url") or self.official_url).strip()
        validated = validate_license(
            rec_license,
            source_name=self.source_id,
            attribution=rec_attr or None,
            source_url=rec_url,
            require_attribution=rec_license in ATTRIBUTION_REQUIRED_LICENSES,
        )
        # Never allow a record claiming a conflicting license unless source explicitly permits per-record variation.
        if self.applies_to != "per_record_variable" and validated != self.license_id:
            raise SourceApprovalError(
                f"Record license conflict in {self.source_id!r}: record declares {validated!r} "
                f"but source register declares {self.license_id!r}."
            )
        return validated

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SourceRegisterEntry":
        return cls(**data)


class SourceRegister:
    """Persistent machine-readable registry of evaluated candidate and approved corpus sources."""

    def __init__(self, entries: Optional[Dict[str, SourceRegisterEntry]] = None) -> None:
        self.entries: Dict[str, SourceRegisterEntry] = dict(entries or {})

    def add(self, entry: SourceRegisterEntry, overwrite: bool = False) -> None:
        entry.validate()
        if entry.source_id in self.entries and not overwrite:
            raise SourceApprovalError(
                f"Source {entry.source_id!r} already exists in register (pass overwrite=True)."
            )
        self.entries[entry.source_id] = entry

    def get(self, source_id: str) -> SourceRegisterEntry:
        if source_id not in self.entries:
            raise KeyError(f"Source {source_id!r} is not present in the source register.")
        return self.entries[source_id]

    def list_entries(self, decision: Optional[str] = None) -> List[SourceRegisterEntry]:
        items = [self.entries[k] for k in sorted(self.entries.keys())]
        if decision is not None:
            return [e for e in items if e.approval_decision == decision]
        return items

    def to_dataset_registry(self, download_date: Optional[str] = None) -> DatasetRegistry:
        """Build a Phase 3 DatasetRegistry containing only APPROVED sources."""
        reg = DatasetRegistry()
        for entry in self.list_entries(decision="APPROVED"):
            reg.register(entry.to_dataset_source(download_date=download_date))
        return reg

    def save(self, path: Union[str, Path]) -> Path:
        payload = {
            "register_version": 1,
            "generated_at_utc": _utc_now_iso(),
            "allowed_licenses": list(ALLOWED_LICENSES),
            "summary": {
                "total_sources": len(self.entries),
                "approved": len(self.list_entries("APPROVED")),
                "rejected": len(self.list_entries("REJECTED")),
                "needs_manual_review": len(self.list_entries("NEEDS_MANUAL_REVIEW")),
            },
            "sources": {k: self.entries[k].to_dict() for k in sorted(self.entries.keys())},
        }
        return _write_json_atomic(Path(path), payload)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SourceRegister":
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Source register not found: {target}")
        data = json.loads(target.read_text(encoding="utf-8"))
        entries = {
            sid: SourceRegisterEntry.from_dict(raw)
            for sid, raw in (data.get("sources") or {}).items()
        }
        return cls(entries=entries)


@dataclass
class DownloadPlan:
    """Resource pre-flight plan produced prior to downloading external data."""

    source_id: str
    license_id: str
    approval_decision: str
    expected_download_bytes: int
    expected_extracted_bytes: int
    estimated_usable_text_bytes: int
    estimated_ram_mib: float
    required_disk_bytes: int
    available_disk_bytes: int
    max_download_bytes: int
    sampling_strategy: str
    within_limits: bool
    blockers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_download_plan(
    entry: SourceRegisterEntry,
    target_dir: Union[str, Path],
    expected_download_bytes: int,
    expected_extracted_bytes: int,
    estimated_usable_text_bytes: int,
    estimated_ram_mib: float = 64.0,
    max_download_bytes: int = 50 * 1024 * 1024,
    safety_disk_multiplier: float = 2.0,
    sampling_strategy: str = "Bounded educational topic sample via official API",
) -> DownloadPlan:
    """Assess resource requirements and licensing before initiating any download."""
    target = Path(target_dir)
    check_path = target if target.exists() else target.parent
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent
    available = int(shutil.disk_usage(check_path).free)
    required = int((expected_download_bytes + expected_extracted_bytes) * safety_disk_multiplier)
    blockers: List[str] = []

    if entry.approval_decision != "APPROVED":
        blockers.append(
            f"Source {entry.source_id!r} is {entry.approval_decision!r}, not APPROVED."
        )
    if expected_download_bytes > max_download_bytes:
        blockers.append(
            f"Expected download ({expected_download_bytes:,} bytes) exceeds limit "
            f"({max_download_bytes:,} bytes)."
        )
    if required > available:
        blockers.append(
            f"Insufficient free disk space: require {required:,} bytes, "
            f"available {available:,} bytes."
        )

    return DownloadPlan(
        source_id=entry.source_id,
        license_id=entry.license_id,
        approval_decision=entry.approval_decision,
        expected_download_bytes=int(expected_download_bytes),
        expected_extracted_bytes=int(expected_extracted_bytes),
        estimated_usable_text_bytes=int(estimated_usable_text_bytes),
        estimated_ram_mib=float(estimated_ram_mib),
        required_disk_bytes=required,
        available_disk_bytes=available,
        max_download_bytes=int(max_download_bytes),
        sampling_strategy=sampling_strategy,
        within_limits=len(blockers) == 0,
        blockers=blockers,
    )


_FENCE_LINE_RE = re.compile(r"^\s*(?:```|~~~)")
_CODE_INDENTED_LINE_RE = re.compile(
    r"^(?:\t+| {2,})(?:def |class |import |from |for |while |if |elif |else:|try:|except|finally:|with |return |yield |raise |async |assert |pass$|break$|continue$|@|//|/\*|\* )"
)
_STRUCTURAL_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s+|\|)"
)
_MATH_LINE_RE = re.compile(r"(?:\$\$|\\begin\{|\\frac\{|\\sum|\\int)")


def normalize_prose_whitespace(
    text: str,
    source: str = "",
) -> Tuple[str, Dict[str, Any]]:
    """Normalize excess leading indentation and internal multi-space runs in prose.

    Specifically strips Project Gutenberg horizontal centering / book-layout
    indentation and wide multi-space runs that inflate space-token frequencies,
    while preserving:
    - blank-line paragraph boundaries (``\\n\\n``)
    - fenced code blocks (```` ``` ```` / ``~~~``)
    - indented code lines (following ``:`` / ``{`` or starting with code keywords)
    - Markdown headings, lists, tables, and blockquotes
    - LaTeX/math equations
    """
    if not text:
        return "", {"lines_stripped_leading": 0, "lines_collapsed_multispace": 0, "preserved_code_lines": 0}

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    in_fence = False
    out_lines: List[str] = []
    lines_stripped_leading = 0
    lines_collapsed_multispace = 0
    preserved_code_lines = 0
    is_gutenberg = "gutenberg" in (source or "").lower()

    prev_nonempty = ""
    for raw_line in normalized.split("\n"):
        line = raw_line.rstrip(" \t")
        if _FENCE_LINE_RE.match(line):
            in_fence = not in_fence
            out_lines.append(line)
            preserved_code_lines += 1
            prev_nonempty = line
            continue

        if not line:
            out_lines.append("")
            continue

        stripped = line.lstrip(" \t")
        leading_len = len(line) - len(stripped)

        is_code_line = (
            in_fence
            or (not is_gutenberg and bool(_CODE_INDENTED_LINE_RE.match(line)))
            or (
                not is_gutenberg
                and leading_len >= 2
                and (
                    prev_nonempty.rstrip().endswith((":", "{"))
                    or stripped.endswith((";", "{", "}"))
                    or "\t" in line[:leading_len]
                )
            )
        )
        if is_code_line:
            out_lines.append(line)
            preserved_code_lines += 1
            prev_nonempty = line
            continue

        is_structural = bool(_STRUCTURAL_LINE_RE.match(stripped)) or bool(_MATH_LINE_RE.search(stripped))
        if leading_len > 0:
            # Keep compact 2-space nested list indentation for Markdown bullets when not Gutenberg.
            if is_structural and not is_gutenberg and stripped.startswith(("- ", "* ", "+ ")) and leading_len <= 4:
                indent_prefix = line[:leading_len]
            else:
                indent_prefix = ""
                lines_stripped_leading += 1
        else:
            indent_prefix = ""

        if _MATH_LINE_RE.search(stripped) or stripped.startswith("|"):
            body = stripped
        else:
            collapsed = re.sub(r" {2,}", " ", stripped)
            if collapsed != stripped:
                lines_collapsed_multispace += 1
            body = collapsed

        final_line = indent_prefix + body
        out_lines.append(final_line)
        prev_nonempty = final_line

    joined = "\n".join(out_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined, {
        "lines_stripped_leading": lines_stripped_leading,
        "lines_collapsed_multispace": lines_collapsed_multispace,
        "preserved_code_lines": preserved_code_lines,
    }


def strip_project_gutenberg_wrapper(text: str) -> str:
    """Remove Project Gutenberg header/footer trademark wrappers leaving only the PD text."""
    out = text
    start_m = _PG_START_RE.search(out)
    if start_m:
        out = out[start_m.end() :]
    end_m = _PG_END_RE.search(out)
    if end_m:
        out = out[: end_m.start()]
    return out.strip()


def clean_educational_text(
    text: str,
    config: Optional[CleaningConfig] = None,
    stats: Optional[CleaningStats] = None,
    strip_boilerplate: bool = True,
    convert_wiki_headings: bool = True,
    normalize_prose: bool = False,
    source: str = "",
    min_words: int = 8,
    min_sentence_end_ratio: float = 0.0,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Clean educational/reference prose while preserving math, code, lists, tables, and headings.

    Returns ``(cleaned_text_or_none, transform_notes)`` so every transformation
    is auditable and reproducible.
    """
    notes: Dict[str, Any] = {
        "boilerplate_stripped": False,
        "nav_lines_removed": 0,
        "wiki_headings_normalized": 0,
        "prose_whitespace_normalized": False,
        "dropped_reason": None,
    }
    if not isinstance(text, str) or not text.strip():
        if stats is not None:
            stats.total_seen += 1
            stats.dropped_empty += 1
        notes["dropped_reason"] = "empty"
        return None, notes

    working = text.replace("\r\n", "\n").replace("\r", "\n")

    if strip_boilerplate:
        before_bp = working
        working = _BOILERPLATE_SECTION_RE.sub("", working)
        if working != before_bp:
            notes["boilerplate_stripped"] = True
        kept_lines: List[str] = []
        for line in working.split("\n"):
            if _NAV_TEMPLATE_LINE_RE.match(line):
                notes["nav_lines_removed"] += 1
                continue
            kept_lines.append(line)
        working = "\n".join(kept_lines)

    if convert_wiki_headings:
        def _heading_repl(match: re.Match[str]) -> str:
            level = len(match.group(1))
            heading = match.group(2).strip()
            notes["wiki_headings_normalized"] += 1
            return f"{'#' * level} {heading}"

        working = _WIKI_HEADER_RE.sub(_heading_repl, working)

    if normalize_prose:
        working, ws_notes = normalize_prose_whitespace(working, source=source)
        notes["prose_whitespace_normalized"] = True
        notes["whitespace_stats"] = ws_notes

    cfg = config or CleaningConfig(
        unicode_norm="NFC",
        strip_html=True,
        collapse_whitespace=True,
        preserve_indentation=True,
        max_consecutive_newlines=2,
        dedup_paragraphs=True,
        min_chars=20,
        max_replacement_char_ratio=0.02,
        max_repeated_line_ratio=0.70,
    )
    cleaned = clean_text(working, config=cfg, stats=stats)
    if cleaned is None:
        notes["dropped_reason"] = "base_cleaning_filter"
        return None, notes

    words = _WORD_TOKEN_RE.findall(cleaned)
    if len(words) < min_words:
        if stats is not None:
            stats.kept = max(0, stats.kept - 1)
            stats.dropped_too_short += 1
        notes["dropped_reason"] = "too_few_words"
        return None, notes

    if min_sentence_end_ratio > 0.0:
        prose_lines = [
            ln.strip()
            for ln in cleaned.split("\n")
            if ln.strip()
            and not ln.strip().startswith(("#", "-", "*", "|", "def ", "class ", "for ", "if ", "return "))
            and not re.match(r"^\d+[.)]\s", ln.strip())
        ]
        if prose_lines:
            ended = sum(1 for ln in prose_lines if _SENTENCE_END_RE.search(ln))
            if (ended / float(len(prose_lines))) < min_sentence_end_ratio:
                if stats is not None:
                    stats.kept = max(0, stats.kept - 1)
                    stats.dropped_repetitive += 1
                notes["dropped_reason"] = "broken_sentences"
                return None, notes

    return cleaned, notes


def clean_corpus_stream_enhanced(
    input_jsonl: Union[str, Path],
    output_jsonl: Union[str, Path],
    config: Optional[CleaningConfig] = None,
    min_words: int = 8,
    strip_boilerplate: bool = True,
    convert_wiki_headings: bool = True,
) -> Tuple[CleaningStats, Dict[str, Any]]:
    """Stream-clean JSONL records with enhanced educational preservation and language tagging."""
    stats = CleaningStats()
    dropped_reasons: Counter[str] = Counter()
    boilerplate_stripped_count = 0
    nav_lines_removed_total = 0
    headings_normalized_total = 0
    lang_counts: Counter[str] = Counter()
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    ts = _utc_now_iso()

    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in iter_jsonl_records(input_jsonl):
            cleaned, notes = clean_educational_text(
                record.get("text", ""),
                config=config,
                stats=stats,
                strip_boilerplate=strip_boilerplate,
                convert_wiki_headings=convert_wiki_headings,
                min_words=min_words,
            )
            if cleaned is None:
                dropped_reasons[str(notes.get("dropped_reason") or "unknown")] += 1
                continue
            if notes["boilerplate_stripped"]:
                boilerplate_stripped_count += 1
            nav_lines_removed_total += int(notes["nav_lines_removed"])
            headings_normalized_total += int(notes["wiki_headings_normalized"])

            lang = str(record.get("language") or "").strip() or _detect_script_language(cleaned)
            lang_counts[lang] += 1
            history = list(record.get("processing_history") or [])
            history.append(
                {
                    "stage": "clean_educational",
                    "timestamp_utc": ts,
                    "boilerplate_stripped": bool(notes["boilerplate_stripped"]),
                    "nav_lines_removed": int(notes["nav_lines_removed"]),
                    "wiki_headings_normalized": int(notes["wiki_headings_normalized"]),
                }
            )
            out_rec = {**record, "text": cleaned, "language": lang, "processing_history": history}
            handle.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    tmp_path.replace(out_path)
    summary = {
        "dropped_reasons": dict(sorted(dropped_reasons.items())),
        "boilerplate_stripped_docs": boilerplate_stripped_count,
        "nav_lines_removed_total": nav_lines_removed_total,
        "headings_normalized_total": headings_normalized_total,
        "language_distribution": dict(sorted(lang_counts.items())),
    }
    return stats, summary


@dataclass
class AdapterIngestReport:
    """Audit report emitted by any Phase 10 source ingestion adapter."""

    source_id: str
    adapter: str
    records_read: int = 0
    records_accepted: int = 0
    records_rejected_license: int = 0
    records_rejected_provenance: int = 0
    records_rejected_malformed: int = 0
    records_skipped_duplicate: int = 0
    bytes_written: int = 0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_seen_hashes(ledger_path: Union[str, Path]) -> Set[bytes]:
    """Load previously ingested normalized SHA-256 doc digests from a JSONL or hex ledger."""
    path = Path(ledger_path)
    seen: Set[bytes] = set()
    if not path.is_file():
        return seen
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            if len(s) == 64:
                try:
                    seen.add(bytes.fromhex(s))
                    continue
                except ValueError:
                    pass
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                    seen.add(_normalize_for_exact_hash(obj["text"]))
            except json.JSONDecodeError:
                continue
    return seen


def save_seen_hashes(ledger_path: Union[str, Path], seen: Set[bytes]) -> Path:
    """Atomically persist sorted normalized SHA-256 hex digests for duplicate-free re-runs."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for digest in sorted(seen):
            handle.write(digest.hex() + "\n")
    tmp.replace(path)
    return path


class BaseSourceAdapter:
    """Common license, provenance, and duplicate-prevention contract for ingestion adapters."""

    adapter_name = "base"

    def __init__(self, entry: SourceRegisterEntry) -> None:
        if entry.approval_decision != "APPROVED":
            raise SourceApprovalError(
                f"Adapter refused for source {entry.source_id!r}: approval_decision="
                f"{entry.approval_decision!r} ({entry.decision_reason})."
            )
        self.entry = entry

    def ingest_records(
        self,
        records: Iterable[Dict[str, Any]],
        output_jsonl: Union[str, Path],
        seen_hashes: Optional[Set[bytes]] = None,
        strict_license: bool = True,
        default_domain: str = "general_knowledge",
    ) -> AdapterIngestReport:
        """Stream-validate, deduplicate, preserve provenance, and write JSONL records."""
        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.tmp")
        report = AdapterIngestReport(source_id=self.entry.source_id, adapter=self.adapter_name)
        seen = seen_hashes if seen_hashes is not None else set()
        ts = _utc_now_iso()

        with tmp_path.open("w", encoding="utf-8") as handle:
            for raw in records:
                report.records_read += 1
                if not isinstance(raw, dict):
                    report.records_rejected_malformed += 1
                    report.errors.append(f"Record {report.records_read}: expected JSON object.")
                    continue
                text = raw.get("text")
                if not isinstance(text, str) or not text.strip():
                    report.records_rejected_malformed += 1
                    report.errors.append(f"Record {report.records_read}: missing or empty 'text'.")
                    continue

                rec_url = str(raw.get("source_url") or self.entry.official_url).strip()
                rec_attr = str(raw.get("attribution") or self.entry.attribution_requirements).strip()
                if not rec_url or rec_url.lower() in ("unknown", "none", "n/a", "tbd", "-"):
                    report.records_rejected_provenance += 1
                    msg = f"Record {report.records_read}: missing/placeholder source_url."
                    report.errors.append(msg)
                    if strict_license:
                        raise SourceApprovalError(msg)
                    continue
                if not rec_attr or rec_attr.lower() in ("unknown", "none", "n/a", "tbd", "-"):
                    report.records_rejected_provenance += 1
                    msg = f"Record {report.records_read}: missing/placeholder attribution."
                    report.errors.append(msg)
                    if strict_license:
                        raise SourceApprovalError(msg)
                    continue

                candidate = {
                    **raw,
                    "license": raw.get("license") or self.entry.license_id,
                    "attribution": rec_attr,
                    "source_url": rec_url,
                }
                try:
                    rec_license = self.entry.validate_record_license(candidate)
                except (LicensingError, SourceApprovalError) as exc:
                    report.records_rejected_license += 1
                    report.errors.append(f"Record {report.records_read}: {exc}")
                    if strict_license:
                        raise
                    continue

                digest = _normalize_for_exact_hash(text)
                if digest in seen:
                    report.records_skipped_duplicate += 1
                    continue
                seen.add(digest)

                report.records_accepted += 1
                doc_id = str(
                    raw.get("doc_id")
                    or (
                        f"{self.entry.source_id}:{raw['pageid']}:{raw['revid']}"
                        if raw.get("pageid") and raw.get("revid")
                        else f"{self.entry.source_id}:{digest.hex()[:16]}"
                    )
                )
                domain = str(
                    raw.get("domain")
                    or raw.get("subject")
                    or raw.get("category_id")
                    or default_domain
                ).strip()
                out_record: Dict[str, Any] = {
                    "doc_id": doc_id,
                    "source": self.entry.source_id,
                    "source_name": self.entry.source_name,
                    "source_url": rec_url,
                    "license": rec_license,
                    "license_evidence_url": self.entry.official_license_evidence_url,
                    "attribution": rec_attr,
                    "share_alike_required": rec_license in SHARE_ALIKE_LICENSES,
                    "commercial_use_status": self.entry.commercial_use_status,
                    "download_date": str(raw.get("download_date") or raw.get("fetched_at_utc") or ts[:10]),
                    "language": str(raw.get("language") or "en"),
                    "domain": domain,
                    "provenance_status": self.entry.provenance_status,
                    "content_sha256": digest.hex(),
                    "processing_history": [
                        *(list(raw.get("processing_history") or []) if isinstance(raw.get("processing_history"), list) else []),
                        {
                            "stage": f"adapter:{self.adapter_name}",
                            "source_id": self.entry.source_id,
                            "timestamp_utc": ts,
                        },
                    ],
                    "text": text,
                }
                for opt_key in (
                    "title",
                    "subject",
                    "category_id",
                    "topic",
                    "collection",
                    "author_publisher",
                    "publication_date",
                    "pageid",
                    "revid",
                    "revision_timestamp",
                    "api_endpoint",
                    "fetched_at_utc",
                    "international_copyright_note",
                ):
                    if opt_key in raw and raw[opt_key] is not None and raw[opt_key] != "":
                        out_record[opt_key] = raw[opt_key]
                line = json.dumps(out_record, ensure_ascii=False) + "\n"
                handle.write(line)
                report.bytes_written += len(line.encode("utf-8"))

        tmp_path.replace(out_path)
        return report


class LocalJSONLAdapter(BaseSourceAdapter):
    """Stream-ingest an existing local JSONL snapshot through strict source approval & dedup."""

    adapter_name = "local_jsonl"

    def ingest_file(
        self,
        input_jsonl: Union[str, Path],
        output_jsonl: Union[str, Path],
        seen_hashes: Optional[Set[bytes]] = None,
        strict_license: bool = False,
        default_domain: str = "general_knowledge",
    ) -> AdapterIngestReport:
        src = Path(input_jsonl)
        if not src.is_file():
            raise DataImportError(f"Input JSONL not found: {src}")

        def _gen() -> Iterator[Dict[str, Any]]:
            with src.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                        if isinstance(obj, dict):
                            yield obj
                        else:
                            yield {"__malformed__": True}
                    except json.JSONDecodeError:
                        yield {"__malformed__": True}

        return self.ingest_records(
            _gen(),
            output_jsonl=output_jsonl,
            seen_hashes=seen_hashes,
            strict_license=strict_license,
            default_domain=default_domain,
        )


class ProjectGutenbergAdapter(BaseSourceAdapter):
    """Ingest U.S. Public-Domain texts after stripping Project Gutenberg trademark wrappers."""

    adapter_name = "project_gutenberg_pd"

    def ingest_text_file(
        self,
        text_path: Union[str, Path],
        output_jsonl: Union[str, Path],
        title: str,
        author: str,
        source_url: str,
        domain: str = "literature_reference",
        seen_hashes: Optional[Set[bytes]] = None,
        max_file_bytes: int = 10 * 1024 * 1024,
    ) -> AdapterIngestReport:
        path = Path(text_path)
        if not path.is_file():
            raise DataImportError(f"Project Gutenberg text file not found: {path}")
        if path.stat().st_size > max_file_bytes:
            raise ResourceLimitError(
                f"File {path} ({path.stat().st_size:,} bytes) exceeds max_file_bytes ({max_file_bytes:,})."
            )
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        body = strip_project_gutenberg_wrapper(raw_text)
        record = {
            "title": title,
            "author_publisher": author,
            "source_url": source_url,
            "license": "Public-Domain",
            "attribution": f"{author} — Public Domain in the United States (PG wrapper/trademarks stripped).",
            "domain": domain,
            "international_copyright_note": (
                "Public domain status verified for U.S. copyright law; verify non-U.S. jurisdiction separately."
            ),
            "text": body,
        }
        return self.ingest_records(
            [record],
            output_jsonl=output_jsonl,
            seen_hashes=seen_hashes,
            strict_license=True,
            default_domain=domain,
        )


class WikimediaAPIAdapter(BaseSourceAdapter):
    """Bounded, resumable MediaWiki API adapter for Wikipedia, Simple Wikipedia, and Wikibooks."""

    adapter_name = "wikimedia_mediawiki_api"

    def __init__(
        self,
        entry: SourceRegisterEntry,
        api_endpoint: str,
        user_agent: str = DEFAULT_WIKIMEDIA_USER_AGENT,
        max_total_bytes: int = 25 * 1024 * 1024,
        request_delay_sec: float = 0.25,
        timeout_sec: int = 20,
        max_retries: int = 3,
        backoff_base_sec: float = 0.5,
    ) -> None:
        super().__init__(entry)
        if not api_endpoint.startswith("https://"):
            raise ValueError(f"api_endpoint must use https://, got {api_endpoint!r}.")
        self.api_endpoint = api_endpoint
        self.user_agent = user_agent
        self.max_total_bytes = int(max_total_bytes)
        self.request_delay_sec = float(request_delay_sec)
        self.timeout_sec = int(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = max(0.0, float(backoff_base_sec))

    def _fetch_batch(
        self,
        titles: Sequence[str],
        intro_only: bool = False,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        backoff_base_sec: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        params: Dict[str, str] = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "redirects": "1",
            "prop": "extracts|info|revisions",
            "explaintext": "1",
            "exsectionformat": "wiki",
            "exlimit": "max",
            "inprop": "url",
            "rvprop": "ids|timestamp",
            "titles": "|".join(titles),
        }
        if intro_only:
            params["exintro"] = "1"
        url = f"{self.api_endpoint}?{urllib.parse.urlencode(params)}"
        eff_timeout = self.timeout_sec if timeout is None else int(timeout)
        eff_retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        eff_backoff = self.backoff_base_sec if backoff_base_sec is None else max(0.0, float(backoff_base_sec))

        last_exc: Optional[Exception] = None
        for attempt in range(eff_retries + 1):
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    raw_bytes = resp.read()
                data = json.loads(raw_bytes.decode("utf-8"))
                pages = data.get("query", {}).get("pages", [])
                return pages, len(raw_bytes)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                # Retry only transient HTTP statuses (429 Too Many Requests, 5xx Server Errors).
                if exc.code not in (429, 500, 502, 503, 504) or attempt >= eff_retries:
                    raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                last_exc = exc
                if attempt >= eff_retries:
                    raise
            delay = eff_backoff * (2 ** attempt)
            if delay > 0:
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def _validate_and_format_record(
        self,
        raw: Dict[str, Any],
        ts_iso: str,
        strict_license: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[bytes], str]:
        """Validate a single fetched record and return ``(formatted_or_none, hash_or_none, status)``."""
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, None, "malformed"
        rec_url = str(raw.get("source_url") or self.entry.official_url).strip()
        rec_attr = str(raw.get("attribution") or self.entry.attribution_requirements).strip()
        if not rec_url or rec_url.lower() in ("unknown", "none", "n/a", "tbd", "-"):
            if strict_license:
                raise SourceApprovalError("Missing/placeholder source_url.")
            return None, None, "provenance"
        if not rec_attr or rec_attr.lower() in ("unknown", "none", "n/a", "tbd", "-"):
            if strict_license:
                raise SourceApprovalError("Missing/placeholder attribution.")
            return None, None, "provenance"

        candidate = {
            **raw,
            "license": raw.get("license") or self.entry.license_id,
            "attribution": rec_attr,
            "source_url": rec_url,
        }
        try:
            rec_license = self.entry.validate_record_license(candidate)
        except (LicensingError, SourceApprovalError):
            if strict_license:
                raise
            return None, None, "license"

        digest = _normalize_for_exact_hash(text)
        doc_id = str(
            raw.get("doc_id")
            or (
                f"{self.entry.source_id}:{raw['pageid']}:{raw['revid']}"
                if raw.get("pageid") and raw.get("revid")
                else f"{self.entry.source_id}:{digest.hex()[:16]}"
            )
        )
        domain = str(raw.get("domain") or raw.get("subject") or "general_knowledge").strip()
        out_record: Dict[str, Any] = {
            "doc_id": doc_id,
            "source": self.entry.source_id,
            "source_name": self.entry.source_name,
            "source_url": rec_url,
            "license": rec_license,
            "license_evidence_url": self.entry.official_license_evidence_url,
            "attribution": rec_attr,
            "share_alike_required": rec_license in SHARE_ALIKE_LICENSES,
            "commercial_use_status": self.entry.commercial_use_status,
            "download_date": str(raw.get("download_date") or raw.get("fetched_at_utc") or ts_iso[:10]),
            "language": str(raw.get("language") or "en"),
            "domain": domain,
            "provenance_status": self.entry.provenance_status,
            "content_sha256": digest.hex(),
            "processing_history": [
                {
                    "stage": f"adapter:{self.adapter_name}",
                    "source_id": self.entry.source_id,
                    "timestamp_utc": ts_iso,
                }
            ],
            "text": text,
        }
        for opt_key in (
            "title",
            "subject",
            "category_id",
            "topic",
            "collection",
            "author_publisher",
            "publication_date",
            "pageid",
            "revid",
            "revision_timestamp",
            "api_endpoint",
            "fetched_at_utc",
            "international_copyright_note",
        ):
            if opt_key in raw and raw[opt_key] is not None and raw[opt_key] != "":
                out_record[opt_key] = raw[opt_key]
        return out_record, digest, "ok"

    def fetch_catalog(
        self,
        catalog: Sequence[Tuple[str, str]],
        output_jsonl: Union[str, Path],
        batch_size: int = 5,
        intro_only: bool = False,
        seen_hashes: Optional[Set[bytes]] = None,
        resume_existing_jsonl: bool = True,
        min_chars: int = 200,
        checkpoint_path: Optional[Union[str, Path]] = None,
        dedup_ledger: Optional[SQLiteHashLedger] = None,
        timeout_sec: Optional[int] = None,
        max_retries: Optional[int] = None,
        backoff_base_sec: Optional[float] = None,
    ) -> Tuple[AdapterIngestReport, int]:
        """Fetch ``(page_title, domain)`` entries politely with streaming append, retries, and checkpointing.

        Never holds the full existing corpus in RAM: existing titles/hashes are
        scanned line-by-line on resume and newly accepted records are appended
        incrementally after each batch. Returns ``(report, total_downloaded_bytes)``.
        """
        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_file = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else out_path.with_name(f".{out_path.name}.checkpoint.json")
        )
        seen = seen_hashes if seen_hashes is not None else set()
        existing_titles: Set[str] = set()
        failed_titles: Set[str] = set()
        checkpoint_state: Dict[str, Any] = {
            "source_id": self.entry.source_id,
            "api_endpoint": self.api_endpoint,
            "output_jsonl": str(out_path),
            "last_cursor_index": 0,
            "catalog_size": len(catalog),
            "completed_titles": [],
            "failed_titles": [],
            "bytes_downloaded_total": 0,
            "records_read_total": 0,
            "records_accepted_total": 0,
            "records_rejected_total": 0,
            "records_duplicate_total": 0,
            "errors": [],
            "updated_at_utc": _utc_now_iso(),
        }

        if resume_existing_jsonl and ckpt_file.is_file():
            try:
                loaded_ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(loaded_ckpt, dict):
                    checkpoint_state.update(loaded_ckpt)
                    for t in loaded_ckpt.get("completed_titles") or []:
                        existing_titles.add(str(t).strip().lower())
                    for t in loaded_ckpt.get("failed_titles") or []:
                        failed_titles.add(str(t).strip().lower())
            except (json.JSONDecodeError, OSError):
                pass

        # Stream-scan existing JSONL without retaining full record dicts in RAM.
        if resume_existing_jsonl and out_path.is_file():
            for rec in iter_jsonl_records(out_path):
                if rec.get("title"):
                    existing_titles.add(str(rec["title"]).strip().lower())
                if dedup_ledger is None and rec.get("text"):
                    seen.add(_normalize_for_exact_hash(rec["text"]))

        pending = [(t, d) for t, d in catalog if t.strip().lower() not in existing_titles]
        report = AdapterIngestReport(source_id=self.entry.source_id, adapter=self.adapter_name)
        total_downloaded = 0
        completed_titles_set: Set[str] = set(existing_titles)

        def _persist_checkpoint(cursor_idx: int) -> None:
            checkpoint_state["last_cursor_index"] = int(cursor_idx)
            checkpoint_state["catalog_size"] = len(catalog)
            checkpoint_state["completed_titles"] = sorted(completed_titles_set)
            checkpoint_state["failed_titles"] = sorted(failed_titles)
            checkpoint_state["bytes_downloaded_total"] = int(
                checkpoint_state.get("bytes_downloaded_total", 0)
            )
            checkpoint_state["updated_at_utc"] = _utc_now_iso()
            _write_json_atomic(ckpt_file, checkpoint_state)

        effective_batch = 1 if not intro_only else max(1, min(batch_size, 20))
        open_mode = "a" if (resume_existing_jsonl and out_path.is_file()) else "w"
        target_write_path = out_path if open_mode == "a" else out_path.with_name(f".{out_path.name}.tmp")

        try:
            with target_write_path.open(open_mode, encoding="utf-8") as out_handle:
                for start in range(0, len(pending), effective_batch):
                    chunk = pending[start : start + effective_batch]
                    chunk_titles = [t for t, _ in chunk]
                    title_to_domain = {t.lower(): d for t, d in chunk}
                    if total_downloaded >= self.max_total_bytes:
                        msg = (
                            f"Stopped at max_total_bytes={self.max_total_bytes:,} "
                            f"after downloading {total_downloaded:,} bytes."
                        )
                        report.errors.append(msg)
                        checkpoint_state["errors"] = list(checkpoint_state.get("errors") or []) + [msg]
                        _persist_checkpoint(start)
                        break
                    try:
                        pages, n_bytes = self._fetch_batch(
                            chunk_titles,
                            intro_only=intro_only,
                            timeout=timeout_sec,
                            max_retries=max_retries,
                            backoff_base_sec=backoff_base_sec,
                        )
                        total_downloaded += n_bytes
                        checkpoint_state["bytes_downloaded_total"] = int(
                            checkpoint_state.get("bytes_downloaded_total", 0)
                        ) + int(n_bytes)
                    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                        msg = f"Source {self.entry.source_id} batch {chunk_titles} failed: {exc}"
                        report.errors.append(msg)
                        checkpoint_state["errors"] = (list(checkpoint_state.get("errors") or []) + [msg])[-50:]
                        for t in chunk_titles:
                            failed_titles.add(t.strip().lower())
                        _persist_checkpoint(start + len(chunk))
                        continue

                    ts_iso = _utc_now_iso()
                    ledger_batch: List[Tuple[bytes, str, Optional[Dict[str, Any]]]] = []
                    lines_to_write: List[str] = []
                    bytes_batch = 0

                    for page in pages:
                        if page.get("missing"):
                            missing_t = str(page.get("title") or "").strip().lower()
                            if missing_t:
                                completed_titles_set.add(missing_t)
                            continue
                        title = str(page.get("title") or "").strip()
                        extract = str(page.get("extract") or "").strip()
                        if not title or len(extract) < min_chars:
                            if title:
                                completed_titles_set.add(title.lower())
                            continue
                        report.records_read += 1
                        checkpoint_state["records_read_total"] = int(
                            checkpoint_state.get("records_read_total", 0)
                        ) + 1
                        revs = page.get("revisions") or [{}]
                        rev = revs[0] if isinstance(revs[0], dict) else {}
                        rev_id = rev.get("revid")
                        rev_ts = str(rev.get("timestamp") or "")
                        full_url = str(page.get("fullurl") or self.entry.official_url).strip()
                        domain = title_to_domain.get(title.lower()) or next(
                            iter(title_to_domain.values()), "general_knowledge"
                        )
                        raw_rec = {
                            "title": title,
                            "domain": domain,
                            "subject": domain,
                            "pageid": page.get("pageid"),
                            "revid": rev_id,
                            "revision_timestamp": rev_ts,
                            "publication_date": rev_ts[:10] if len(rev_ts) >= 10 else ts_iso[:10],
                            "author_publisher": f"{self.entry.source_name} contributors",
                            "source_url": full_url,
                            "api_endpoint": self.api_endpoint,
                            "fetched_at_utc": ts_iso,
                            "license": self.entry.license_id,
                            "attribution": self.entry.attribution_requirements,
                            "text": extract,
                        }
                        formatted, digest, status = self._validate_and_format_record(
                            raw_rec, ts_iso=ts_iso, strict_license=False
                        )
                        if status != "ok" or formatted is None or digest is None:
                            if status == "license":
                                report.records_rejected_license += 1
                            elif status == "provenance":
                                report.records_rejected_provenance += 1
                            else:
                                report.records_rejected_malformed += 1
                            checkpoint_state["records_rejected_total"] = int(
                                checkpoint_state.get("records_rejected_total", 0)
                            ) + 1
                            report.errors.append(f"Rejected {title!r}: {status}")
                            continue

                        is_dup = (
                            dedup_ledger.contains(digest)
                            if dedup_ledger is not None
                            else (digest in seen)
                        )
                        if is_dup:
                            report.records_skipped_duplicate += 1
                            checkpoint_state["records_duplicate_total"] = int(
                                checkpoint_state.get("records_duplicate_total", 0)
                            ) + 1
                            completed_titles_set.add(title.lower())
                            failed_titles.discard(title.lower())
                            continue

                        if dedup_ledger is not None:
                            ledger_batch.append(
                                (
                                    digest,
                                    "train",
                                    {
                                        "doc_id": formatted["doc_id"],
                                        "source": formatted["source"],
                                        "source_url": formatted["source_url"],
                                        "license": formatted["license"],
                                        "acquisition_date": formatted["download_date"],
                                        "language": formatted["language"],
                                        "processing_status": "fetched",
                                    },
                                )
                            )
                        else:
                            seen.add(digest)

                        line = json.dumps(formatted, ensure_ascii=False) + "\n"
                        lines_to_write.append(line)
                        bytes_batch += len(line.encode("utf-8"))
                        completed_titles_set.add(title.lower())
                        failed_titles.discard(title.lower())
                        report.records_accepted += 1
                        checkpoint_state["records_accepted_total"] = int(
                            checkpoint_state.get("records_accepted_total", 0)
                        ) + 1

                    # Only mark titles that were actually returned and resolved (or marked missing);
                    # never silently drop titles omitted due to API truncation or warnings.
                    returned_titles_lower = {
                        str(p.get("title") or "").strip().lower()
                        for p in pages
                        if isinstance(p, dict) and p.get("title")
                    }
                    for t in chunk_titles:
                        tl = t.strip().lower()
                        if tl in returned_titles_lower or tl in completed_titles_set:
                            failed_titles.discard(tl)
                            completed_titles_set.add(tl)
                        elif len(pages) == len(chunk_titles) and not any(p.get("missing") is None and not p.get("extract") for p in pages):
                            # Redirect resolved to a different canonical title returned in `pages`.
                            failed_titles.discard(tl)
                            completed_titles_set.add(tl)
                        else:
                            failed_titles.add(tl)

                    if lines_to_write:
                        out_handle.writelines(lines_to_write)
                        out_handle.flush()
                        report.bytes_written += bytes_batch
                    if dedup_ledger is not None and ledger_batch:
                        dedup_ledger.add_batch(ledger_batch, reject_cross_split=False)

                    _persist_checkpoint(start + len(chunk))
                    if self.request_delay_sec > 0 and start + effective_batch < len(pending):
                        time.sleep(self.request_delay_sec)
        finally:
            if open_mode == "w" and target_write_path.is_file():
                target_write_path.replace(out_path)

        # Ensure checkpoint file exists even when pending was empty.
        _persist_checkpoint(len(pending))
        return report, total_downloaded


def compute_corpus_composition_report(
    dataset_dir: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    source_register: Optional[SourceRegister] = None,
    rejected_records_by_source: Optional[Dict[str, int]] = None,
    duplicate_counts_by_source: Optional[Dict[str, int]] = None,
    milestone_targets: Sequence[int] = OFFICIAL_CORPUS_MILESTONES,
) -> Dict[str, Any]:
    """Compute exact tokenizer-v3 composition report over built train/val splits and manifest."""
    ds_dir = Path(dataset_dir)
    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    train_docs_path = ds_dir / "splits" / "train_docs.jsonl"
    val_docs_path = ds_dir / "splits" / "val_docs.jsonl"

    by_source: Dict[str, Dict[str, Any]] = {}
    by_domain: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    by_language: Counter[str] = Counter()
    doc_lengths_chars: List[int] = []

    def _scan_split(path: Path, split_name: str) -> Tuple[int, int]:
        docs = 0
        exact_tokens = 0
        for rec in iter_jsonl_records(path):
            text = str(rec.get("text") or "")
            toks = len(tokenizer.encode(text, add_bos=True, add_eos=True))
            src = str(rec.get("source") or "unspecified")
            lic = str(rec.get("license") or "unspecified")
            dom = str(rec.get("domain") or rec.get("subject") or "unspecified")
            lang = str(rec.get("language") or _detect_script_language(text))
            prov = str(rec.get("provenance_status") or "unspecified")

            entry = by_source.setdefault(
                src,
                {
                    "source_id": src,
                    "license": lic,
                    "provenance_status": prov,
                    "usable_records": 0,
                    "train_records": 0,
                    "val_records": 0,
                    "train_tokens": 0,
                    "val_tokens": 0,
                    "domains": Counter(),
                    "rejected_records": int((rejected_records_by_source or {}).get(src, 0)),
                    "duplicate_count": int((duplicate_counts_by_source or {}).get(src, 0)),
                },
            )
            entry["usable_records"] += 1
            entry[f"{split_name}_records"] += 1
            entry[f"{split_name}_tokens"] += toks
            entry["domains"][dom] += toks

            by_domain[dom] += toks
            by_license[lic] += toks
            by_language[lang] += toks
            doc_lengths_chars.append(len(text))
            docs += 1
            exact_tokens += toks
        return docs, exact_tokens

    train_docs, train_tokens_exact = _scan_split(train_docs_path, "train")
    val_docs, val_tokens_exact = _scan_split(val_docs_path, "val")

    serialized_sources: Dict[str, Any] = {}
    for src, info in sorted(by_source.items()):
        serialized_sources[src] = {
            **info,
            "domains": dict(sorted(info["domains"].items())),
        }

    doc_lengths_chars.sort()
    n_docs = len(doc_lengths_chars)
    milestones = {
        f"milestone_{t:,}_tokens": {
            "target_train_tokens": t,
            "actual_train_tokens": train_tokens_exact,
            "reached": train_tokens_exact >= t,
            "shortfall": max(0, t - train_tokens_exact),
        }
        for t in milestone_targets
    }

    return {
        "generated_at_utc": _utc_now_iso(),
        "dataset_dir": str(ds_dir),
        "authoritative_target_tokens": AUTHORITATIVE_CORPUS_TARGET_TOKENS,
        "tokenizer_format_version": int(tokenizer.format_version),
        "tokenizer_vocab_size": int(tokenizer.vocab_size),
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "manifest_train_tokens": int(manifest.get("total_train_tokens", 0)),
        "manifest_val_tokens": int(manifest.get("total_val_tokens", 0)),
        "train_documents": train_docs,
        "val_documents": val_docs,
        "train_tokens_exact": train_tokens_exact,
        "val_tokens_exact": val_tokens_exact,
        "total_tokens_exact": train_tokens_exact + val_tokens_exact,
        "manifest_counts_match_exact": (
            int(manifest.get("total_train_tokens", -1)) == train_tokens_exact
            and int(manifest.get("total_val_tokens", -1)) == val_tokens_exact
        ),
        "document_length_chars": {
            "min": doc_lengths_chars[0] if n_docs else 0,
            "median": doc_lengths_chars[n_docs // 2] if n_docs else 0,
            "p90": doc_lengths_chars[int(n_docs * 0.9)] if n_docs else 0,
            "max": doc_lengths_chars[-1] if n_docs else 0,
        },
        "by_source": serialized_sources,
        "by_domain_tokens": dict(sorted(by_domain.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_license_tokens": dict(sorted(by_license.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_language_tokens": dict(sorted(by_language.items(), key=lambda kv: (-kv[1], kv[0]))),
        "milestones": milestones,
        "source_register_summary": (
            {
                "approved": [e.source_id for e in source_register.list_entries("APPROVED")],
                "rejected": [e.source_id for e in source_register.list_entries("REJECTED")],
                "needs_manual_review": [e.source_id for e in source_register.list_entries("NEEDS_MANUAL_REVIEW")],
            }
            if source_register is not None
            else None
        ),
    }


def render_composition_report_markdown(report: Dict[str, Any]) -> str:
    """Render a clean human-readable Markdown corpus composition report."""
    lines = [
        "# Brainstine Corpus Composition Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset Directory:** `{report['dataset_dir']}`",
        f"- **Tokenizer:** `format_version={report['tokenizer_format_version']}`, `vocab_size={report['tokenizer_vocab_size']}`, `vocab_sha256={report['tokenizer_vocab_sha256']}`",
        f"- **Approved Train Set:** `{report['train_documents']}` docs / **`{report['train_tokens_exact']:,}`** exact tokens",
        f"- **Approved Val Set:** `{report['val_documents']}` docs / **`{report['val_tokens_exact']:,}`** exact tokens",
        f"- **Total Approved Train+Val Corpus:** **`{report['total_tokens_exact']:,}`** exact tokens (manifest match: `{report['manifest_counts_match_exact']}`)",
        f"- **Document Length (chars):** min `{report['document_length_chars']['min']}`, median `{report['document_length_chars']['median']}`, p90 `{report['document_length_chars']['p90']}`, max `{report['document_length_chars']['max']}`",
        "",
        "## Staged Token Milestones",
        "",
        "| Milestone | Target Train Tokens | Actual Train Tokens | Status | Shortfall |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for name, info in report["milestones"].items():
        status = "REACHED" if info["reached"] else "NOT REACHED"
        lines.append(
            f"| `{name}` | {info['target_train_tokens']:,} | {info['actual_train_tokens']:,} | {status} | {info['shortfall']:,} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Source",
            "",
            "| Source | License | Provenance | Usable Docs | Train Tokens | Val Tokens | Rejected | Duplicates |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for src, info in report["by_source"].items():
        lines.append(
            f"| `{src}` | `{info['license']}` | `{info['provenance_status']}` | "
            f"{info['usable_records']} | {info['train_tokens']:,} | {info['val_tokens']:,} | "
            f"{info['rejected_records']} | {info['duplicate_count']} |"
        )

    lines.extend(["", "## Breakdown by License (Total Tokens)", ""])
    for lic, toks in report["by_license_tokens"].items():
        lines.append(f"- `{lic}`: **{toks:,}** tokens")

    lines.extend(["", "## Breakdown by Domain (Total Tokens)", ""])
    for dom, toks in report["by_domain_tokens"].items():
        lines.append(f"- `{dom}`: **{toks:,}** tokens")

    return "\n".join(lines) + "\n"


def _format_storage_size(num_bytes: int) -> Dict[str, Union[int, float]]:
    b = max(0, int(num_bytes))
    return {
        "bytes": b,
        "gb": round(b / 1_000_000_000, 4),
        "gib": round(b / (1024 ** 3), 4),
    }


def estimate_corpus_storage_detailed(
    target_tokens: int = AUTHORITATIVE_CORPUS_TARGET_TOKENS,
    *,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    tokens_per_shard: int = 1_000_000,
    bytes_per_token: int = 2,
    avg_tokens_per_doc: int = 450,
    raw_text_bytes_per_token: float = 2.5404,
    jsonl_bytes_per_token: float = 6.0394,
    gzip_compression_ratio: float = 4.91,
    sqlite_bytes_per_doc: int = 160,
    checkpoint_bytes: int = 74_569_315,
    retained_checkpoints: int = 10,
    manifest_bytes_per_shard: int = 520,
    logs_bytes_base: int = 5_000_000,
    temp_working_fraction: float = 0.05,
    recovery_headroom_fraction: float = 0.15,
    available_disk_bytes: Optional[int] = None,
    disk_check_path: Optional[Union[str, Path]] = None,
    empirical_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a 12-component storage engineering breakdown distinguishing GB vs GiB.

    Empirical defaults derive from the verified Phase 14 corpus (336,807 tokens /
    747 documents) and ``colab_starter`` checkpoint size (74,569,315 bytes).
    Pass ``empirical_stats`` to override any rate with freshly measured ratios.
    """
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be positive, got {target_tokens}.")
    if val_fraction < 0.0 or test_fraction < 0.0 or (val_fraction + test_fraction) >= 1.0:
        raise ValueError("val_fraction and test_fraction must be >= 0 and sum to < 1.")

    if empirical_stats:
        raw_text_bytes_per_token = float(
            empirical_stats.get("raw_text_bytes_per_token", raw_text_bytes_per_token)
        )
        jsonl_bytes_per_token = float(
            empirical_stats.get("jsonl_bytes_per_token", jsonl_bytes_per_token)
        )
        gzip_compression_ratio = float(
            empirical_stats.get("gzip_compression_ratio", gzip_compression_ratio)
        )
        avg_tokens_per_doc = max(
            1, int(empirical_stats.get("avg_tokens_per_doc", avg_tokens_per_doc))
        )
        sqlite_bytes_per_doc = max(
            32, int(empirical_stats.get("sqlite_bytes_per_doc", sqlite_bytes_per_doc))
        )

    train_tokens = int(target_tokens)
    train_fraction = 1.0 - val_fraction - test_fraction
    total_corpus_tokens = int(round(train_tokens / train_fraction))
    val_tokens = int(round(total_corpus_tokens * val_fraction))
    test_tokens = int(round(total_corpus_tokens * test_fraction))

    import math

    train_shards = max(1, math.ceil(train_tokens / max(1, tokens_per_shard)))
    val_shards = max(1, math.ceil(val_tokens / max(1, tokens_per_shard))) if val_tokens > 0 else 0
    test_shards = max(1, math.ceil(test_tokens / max(1, tokens_per_shard))) if test_tokens > 0 else 0
    total_shards = train_shards + val_shards + test_shards
    estimated_docs = max(1, math.ceil(total_corpus_tokens / max(1, avg_tokens_per_doc)))

    # Exact BSTNSHD1 header overhead: 28 bytes per shard.
    shard_header_bytes = 28
    binary_train_bytes = train_tokens * bytes_per_token + train_shards * shard_header_bytes
    binary_val_bytes = val_tokens * bytes_per_token + val_shards * shard_header_bytes
    binary_test_bytes = test_tokens * bytes_per_token + test_shards * shard_header_bytes
    shards_total_bytes = binary_train_bytes + binary_val_bytes + binary_test_bytes

    raw_source_text_bytes = int(round(total_corpus_tokens * raw_text_bytes_per_token))
    structured_jsonl_bytes = int(round(total_corpus_tokens * jsonl_bytes_per_token))
    compressed_archives_bytes = int(round(structured_jsonl_bytes / max(1.0, gzip_compression_ratio)))
    dedup_sqlite_bytes = int(estimated_docs * sqlite_bytes_per_doc)
    manifests_bytes = int(total_shards * manifest_bytes_per_shard + 4096)
    logs_bytes = int(logs_bytes_base + total_shards * 64)
    checkpoints_bytes = int(checkpoint_bytes * max(0, retained_checkpoints))
    temp_working_bytes = int(round(shards_total_bytes * temp_working_fraction))

    streaming_subtotal = (
        shards_total_bytes
        + dedup_sqlite_bytes
        + manifests_bytes
        + logs_bytes
        + checkpoints_bytes
        + temp_working_bytes
    )
    recovery_headroom_bytes = int(round(streaming_subtotal * recovery_headroom_fraction))
    streaming_total_bytes = streaming_subtotal + recovery_headroom_bytes

    full_retention_bytes = (
        streaming_total_bytes
        + raw_source_text_bytes
        + structured_jsonl_bytes
        + compressed_archives_bytes
    )

    if available_disk_bytes is None and disk_check_path is not None:
        available_disk_bytes = get_available_disk_bytes(disk_check_path)

    drive_free_bytes = 15_000_000_000  # Google Drive free tier is 15 decimal GB shared quota.

    components = {
        "raw_source_text": _format_storage_size(raw_source_text_bytes),
        "structured_jsonl_records": _format_storage_size(structured_jsonl_bytes),
        "compressed_archives_jsonl_gz": _format_storage_size(compressed_archives_bytes),
        "binary_train_shards": _format_storage_size(binary_train_bytes),
        "binary_val_shards": _format_storage_size(binary_val_bytes),
        "binary_test_shards": _format_storage_size(binary_test_bytes),
        "dedup_sqlite_index": _format_storage_size(dedup_sqlite_bytes),
        "manifests_and_metadata": _format_storage_size(manifests_bytes),
        "logs_and_reports": _format_storage_size(logs_bytes),
        "checkpoints": _format_storage_size(checkpoints_bytes),
        "temp_and_working_files": _format_storage_size(temp_working_bytes),
        "safety_and_recovery_headroom": _format_storage_size(recovery_headroom_bytes),
    }

    return {
        "target_train_tokens": train_tokens,
        "estimated_val_tokens": val_tokens,
        "estimated_test_tokens": test_tokens,
        "estimated_total_corpus_tokens": total_corpus_tokens,
        "estimated_total_documents": estimated_docs,
        "shard_counts": {
            "train": train_shards,
            "val": val_shards,
            "test": test_shards,
            "total": total_shards,
        },
        "components": components,
        "totals": {
            "shards_only": _format_storage_size(shards_total_bytes),
            "streaming_minimal_project": _format_storage_size(streaming_total_bytes),
            "full_retention_project": _format_storage_size(full_retention_bytes),
        },
        "assumptions_and_basis": {
            "raw_text_bytes_per_token": {
                "value": raw_text_bytes_per_token,
                "basis": "empirical_phase14_measurement" if not empirical_stats else "custom_or_empirical_override",
            },
            "jsonl_bytes_per_token": {
                "value": jsonl_bytes_per_token,
                "basis": "empirical_phase14_measurement" if not empirical_stats else "custom_or_empirical_override",
            },
            "gzip_compression_ratio": {
                "value": gzip_compression_ratio,
                "basis": "empirical_phase14_measurement" if not empirical_stats else "custom_or_empirical_override",
            },
            "binary_bytes_per_token": {
                "value": bytes_per_token,
                "basis": "exact_uint16_bstnshd1_format",
            },
            "avg_tokens_per_doc": {
                "value": avg_tokens_per_doc,
                "basis": "assumption_phase14_scale_avg",
            },
            "sqlite_bytes_per_doc": {
                "value": sqlite_bytes_per_doc,
                "basis": "assumption_without_rowid_btree_plus_metadata",
            },
            "checkpoint_bytes": {
                "value": checkpoint_bytes,
                "basis": "measured_colab_starter_pt_size",
            },
            "retained_checkpoints": {
                "value": retained_checkpoints,
                "basis": "operational_assumption",
            },
        },
        "preflight": {
            "available_disk_bytes": available_disk_bytes,
            "available_disk_gb": round(available_disk_bytes / 1_000_000_000, 4) if available_disk_bytes is not None else None,
            "available_disk_gib": round(available_disk_bytes / (1024 ** 3), 4) if available_disk_bytes is not None else None,
            "streaming_fits_available_disk": (
                available_disk_bytes >= streaming_total_bytes if available_disk_bytes is not None else None
            ),
            "full_retention_fits_available_disk": (
                available_disk_bytes >= full_retention_bytes if available_disk_bytes is not None else None
            ),
            "google_drive_free_15gb_fits_shards_only": shards_total_bytes <= drive_free_bytes,
            "google_drive_free_15gb_fits_streaming": streaming_total_bytes <= drive_free_bytes,
        },
    }


def estimate_all_milestones_storage(**kwargs: Any) -> Dict[str, Any]:
    """Compute the 12-component storage breakdown across all six official milestones."""
    results: Dict[str, Dict[str, Any]] = {}
    for m in OFFICIAL_CORPUS_MILESTONES:
        results[f"milestone_{m:,}_tokens"] = estimate_corpus_storage_detailed(
            target_tokens=m,
            **kwargs,
        )
    return {
        "authoritative_target_tokens": AUTHORITATIVE_CORPUS_TARGET_TOKENS,
        "official_milestones": list(OFFICIAL_CORPUS_MILESTONES),
        "milestones": results,
    }


def compute_corpus_quality_report(
    dataset_dir: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    source_register: Optional[SourceRegister] = None,
    rejected_records_by_source: Optional[Dict[str, int]] = None,
    duplicate_counts_by_source: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Stream-compute corpus quality, split-isolation, and composition diagnostics with warnings."""
    ds_dir = Path(dataset_dir)
    manifest_path = ds_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    splits_dir = ds_dir / "splits"

    by_source: Dict[str, Dict[str, Any]] = {}
    by_domain: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    by_language: Counter[str] = Counter()
    split_docs: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_tokens: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    doc_lengths_chars: List[int] = []
    short_docs = 0
    missing_license_docs = 0
    missing_attribution_docs = 0
    unapproved_sources_seen: Set[str] = set()
    approved_ids: Optional[Set[str]] = (
        {e.source_id for e in source_register.list_entries("APPROVED")}
        if source_register is not None
        else None
    )

    for split_name in ("train", "val", "test"):
        split_file = splits_dir / f"{split_name}_docs.jsonl"
        if not split_file.is_file():
            continue
        for rec in iter_jsonl_records(split_file):
            text = str(rec.get("text") or "")
            toks = len(tokenizer.encode(text, add_bos=True, add_eos=True))
            src = str(rec.get("source") or "unspecified")
            lic = str(rec.get("license") or "").strip()
            attr = str(rec.get("attribution") or "").strip()
            dom = str(rec.get("domain") or rec.get("subject") or "unspecified")
            cat = str(rec.get("category_id") or dom)
            lang = str(rec.get("language") or _detect_script_language(text))
            prov = str(rec.get("provenance_status") or "unspecified")

            if not lic:
                missing_license_docs += 1
                lic = "missing"
            if not attr:
                missing_attribution_docs += 1
            if approved_ids is not None and src not in approved_ids:
                unapproved_sources_seen.add(src)
            if len(text) < 200:
                short_docs += 1

            entry = by_source.setdefault(
                src,
                {
                    "source_id": src,
                    "license": lic,
                    "provenance_status": prov,
                    "usable_records": 0,
                    "train_records": 0,
                    "val_records": 0,
                    "test_records": 0,
                    "train_tokens": 0,
                    "val_tokens": 0,
                    "test_tokens": 0,
                    "rejected_records": int((rejected_records_by_source or {}).get(src, 0)),
                    "duplicate_count": int((duplicate_counts_by_source or {}).get(src, 0)),
                },
            )
            entry["usable_records"] += 1
            entry[f"{split_name}_records"] += 1
            entry[f"{split_name}_tokens"] += toks
            split_docs[split_name] += 1
            split_tokens[split_name] += toks
            by_domain[dom] += toks
            by_category[cat] += toks
            by_license[lic] += toks
            by_language[lang] += toks
            doc_lengths_chars.append(len(text))

    total_docs = sum(split_docs.values())
    total_tokens = sum(split_tokens.values())
    doc_lengths_chars.sort()

    def _pct(part: int, whole: int) -> float:
        return round((part / whole) * 100.0, 2) if whole > 0 else 0.0

    warnings: List[str] = []
    if split_docs["train"] == 0:
        warnings.append("No training documents found.")
    if split_docs["val"] == 0:
        warnings.append("Validation split is empty.")
    if split_docs["test"] == 0:
        warnings.append("Test split is absent; corpus uses train/val only.")
    if missing_license_docs > 0:
        warnings.append(f"{missing_license_docs} documents are missing explicit license metadata.")
    if missing_attribution_docs > 0:
        warnings.append(f"{missing_attribution_docs} documents are missing explicit attribution metadata.")
    if unapproved_sources_seen:
        warnings.append(
            f"Unapproved sources detected relative to SourceRegister: {sorted(unapproved_sources_seen)}."
        )
    if total_docs > 0 and (short_docs / total_docs) > 0.10:
        warnings.append(
            f"High proportion of short documents (<200 chars): {short_docs}/{total_docs} ({_pct(short_docs, total_docs)}%)."
        )
    if total_tokens > 0 and by_source:
        top_src, top_src_info = max(
            by_source.items(),
            key=lambda kv: kv[1]["train_tokens"] + kv[1]["val_tokens"] + kv[1]["test_tokens"],
        )
        top_src_toks = top_src_info["train_tokens"] + top_src_info["val_tokens"] + top_src_info["test_tokens"]
        if (top_src_toks / total_tokens) > 0.80:
            warnings.append(
                f"Single-source concentration: {top_src!r} supplies {_pct(top_src_toks, total_tokens)}% of tokens."
            )
    if total_tokens > 0 and by_language:
        top_lang, top_lang_toks = max(by_language.items(), key=lambda kv: kv[1])
        if (top_lang_toks / total_tokens) > 0.95:
            warnings.append(
                f"Language concentration: {top_lang!r} accounts for {_pct(top_lang_toks, total_tokens)}% of tokens."
            )
    if manifest:
        if int(manifest.get("total_train_tokens", -1)) != split_tokens["train"]:
            warnings.append("Manifest total_train_tokens does not match exact train_docs.jsonl token count.")
        if int(manifest.get("total_val_tokens", -1)) != split_tokens["val"]:
            warnings.append("Manifest total_val_tokens does not match exact val_docs.jsonl token count.")
        if "test" in (manifest.get("splits") or {}) and int(manifest.get("total_test_tokens", -1)) != split_tokens["test"]:
            warnings.append("Manifest total_test_tokens does not match exact test_docs.jsonl token count.")

    n_docs = len(doc_lengths_chars)
    return {
        "generated_at_utc": _utc_now_iso(),
        "dataset_dir": str(ds_dir),
        "total_documents": total_docs,
        "total_tokens_exact": total_tokens,
        "split_proportions": {
            sp: {
                "documents": split_docs[sp],
                "tokens": split_tokens[sp],
                "document_percent": _pct(split_docs[sp], total_docs),
                "token_percent": _pct(split_tokens[sp], total_tokens),
            }
            for sp in ("train", "val", "test")
        },
        "language_distribution_tokens": dict(sorted(by_language.items(), key=lambda kv: (-kv[1], kv[0]))),
        "source_distribution": dict(sorted(by_source.items())),
        "license_distribution_tokens": dict(sorted(by_license.items(), key=lambda kv: (-kv[1], kv[0]))),
        "category_distribution_tokens": dict(sorted(by_category.items(), key=lambda kv: (-kv[1], kv[0]))),
        "domain_distribution_tokens": dict(sorted(by_domain.items(), key=lambda kv: (-kv[1], kv[0]))),
        "document_length_chars": {
            "min": doc_lengths_chars[0] if n_docs else 0,
            "p10": doc_lengths_chars[int(n_docs * 0.1)] if n_docs else 0,
            "median": doc_lengths_chars[n_docs // 2] if n_docs else 0,
            "mean": round(sum(doc_lengths_chars) / n_docs, 2) if n_docs else 0.0,
            "p90": doc_lengths_chars[int(n_docs * 0.9)] if n_docs else 0,
            "p99": doc_lengths_chars[min(n_docs - 1, int(n_docs * 0.99))] if n_docs else 0,
            "max": doc_lengths_chars[-1] if n_docs else 0,
        },
        "short_document_count": short_docs,
        "missing_license_documents": missing_license_docs,
        "missing_attribution_documents": missing_attribution_docs,
        "duplicate_counts_by_source": dict(sorted((duplicate_counts_by_source or {}).items())),
        "rejection_counts_by_source": dict(sorted((rejected_records_by_source or {}).items())),
        "warnings": warnings,
    }


def _directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                continue
    return total


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def compute_corpus_progress_report(
    dataset_dir: Union[str, Path],
    source_register: Optional[SourceRegister] = None,
    acquisition_checkpoint_path: Optional[Union[str, Path]] = None,
    verify_shards: bool = True,
    check_disk_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compute a strictly verified corpus progress report against the 10B target.

    Counts ONLY tokens verified in intact binary shards listed in the manifest
    (or verified directly on disk). Corrupted, missing, or checksum-mismatched
    shards are excluded from verified token counts and reported explicitly.
    Validation and test tokens are NEVER added to ``verified_train_tokens``.
    """
    ds_dir = Path(dataset_dir)
    manifest_path = ds_dir / "manifest.json"
    manifest_valid = False
    manifest_error: Optional[str] = None
    manifest: Dict[str, Any] = {}

    verified_train_tokens = 0
    verified_val_tokens = 0
    verified_test_tokens = 0
    verified_shards_by_split: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    corrupted_or_unverified: List[Dict[str, str]] = []

    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            manifest_error = f"Failed to parse manifest.json: {exc}"
    else:
        manifest_error = "manifest.json not found."

    if manifest and isinstance(manifest.get("splits"), dict):
        if verify_shards:
            try:
                validate_dataset_dir(ds_dir, verify_checksums=True)
                manifest_valid = True
            except Exception as exc:
                manifest_error = str(exc)

        for split_name in ("train", "val", "test"):
            entries = manifest.get("splits", {}).get(split_name) or []
            for entry in entries:
                fname = str(entry.get("filename") or "")
                shard_path = ds_dir / fname
                expected_sha = str(entry.get("sha256") or "")
                expected_tokens = int(entry.get("num_tokens", -1))
                if not fname or not shard_path.is_file():
                    corrupted_or_unverified.append(
                        {"split": split_name, "filename": fname, "reason": "missing_file"}
                    )
                    continue
                if verify_shards:
                    try:
                        meta = read_shard_metadata(shard_path)
                        actual_sha = compute_file_sha256(shard_path)
                        if expected_sha and actual_sha != expected_sha:
                            corrupted_or_unverified.append(
                                {"split": split_name, "filename": fname, "reason": "sha256_mismatch"}
                            )
                            continue
                        if expected_tokens >= 0 and meta.num_tokens != expected_tokens:
                            corrupted_or_unverified.append(
                                {"split": split_name, "filename": fname, "reason": "token_count_mismatch"}
                            )
                            continue
                        tok_count = int(meta.num_tokens)
                    except Exception as exc:
                        corrupted_or_unverified.append(
                            {"split": split_name, "filename": fname, "reason": f"invalid_shard: {exc}"}
                        )
                        continue
                else:
                    tok_count = max(0, expected_tokens)

                verified_shards_by_split[split_name] += 1
                if split_name == "train":
                    verified_train_tokens += tok_count
                elif split_name == "val":
                    verified_val_tokens += tok_count
                else:
                    verified_test_tokens += tok_count

        if not corrupted_or_unverified and verify_shards:
            manifest_valid = True

    # Document counts: prefer committed SQLite dedup ledger, falling back to split JSONLs.
    unique_docs = {"train": 0, "val": 0, "test": 0}
    ledger_integrity_ok: Optional[bool] = None
    ledger_path = ds_dir / ".dedup_ledger.sqlite"
    if ledger_path.is_file():
        try:
            with SQLiteHashLedger(ledger_path) as ledger:
                info = ledger.verify_integrity()
                ledger_integrity_ok = bool(info["integrity_ok"])
                unique_docs = dict(info["split_counts"])
        except Exception:
            ledger_integrity_ok = False
    else:
        for sp in ("train", "val", "test"):
            unique_docs[sp] = _count_jsonl_lines(ds_dir / "splits" / f"{sp}_docs.jsonl")

    # Acquisition checkpoint metrics (raw / accepted / rejected / duplicate).
    ckpt_data: Optional[Dict[str, Any]] = None
    if acquisition_checkpoint_path is not None:
        cp = Path(acquisition_checkpoint_path)
        if cp.is_file():
            try:
                loaded = json.loads(cp.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    ckpt_data = loaded
            except (json.JSONDecodeError, OSError):
                ckpt_data = None

    accepted_docs = int(ckpt_data.get("records_accepted_total", sum(unique_docs.values()))) if ckpt_data else sum(unique_docs.values())
    raw_read_val = ckpt_data.get("records_read_total") if ckpt_data else None
    raw_acquired_docs = int(raw_read_val) if (raw_read_val is not None and int(raw_read_val) > 0) else accepted_docs
    rejected_docs = int(ckpt_data.get("records_rejected_total", 0)) if ckpt_data else 0
    duplicate_docs = int(ckpt_data.get("records_duplicate_total", 0)) if ckpt_data else 0
    last_ckpt_ts = ckpt_data.get("updated_at_utc") if ckpt_data else None

    current_milestone = 0
    next_milestone = OFFICIAL_CORPUS_MILESTONES[0]
    milestones_status: Dict[str, Dict[str, Any]] = {}
    for m in OFFICIAL_CORPUS_MILESTONES:
        reached = verified_train_tokens >= m
        if reached:
            current_milestone = m
        elif next_milestone <= current_milestone:
            next_milestone = m
        milestones_status[f"milestone_{m:,}_tokens"] = {
            "target_train_tokens": m,
            "verified_train_tokens": verified_train_tokens,
            "reached": reached,
            "shortfall": max(0, m - verified_train_tokens),
            "percent_complete": round(min(100.0, (verified_train_tokens / m) * 100.0), 6),
        }
    if current_milestone == AUTHORITATIVE_CORPUS_TARGET_TOKENS:
        next_milestone = AUTHORITATIVE_CORPUS_TARGET_TOKENS

    storage_consumed = _directory_size_bytes(ds_dir)
    disk_target = Path(check_disk_path) if check_disk_path is not None else ds_dir
    available_storage = get_available_disk_bytes(disk_target)

    source_status = (
        {
            "approved": [e.source_id for e in source_register.list_entries("APPROVED")],
            "rejected": [e.source_id for e in source_register.list_entries("REJECTED")],
            "needs_manual_review": [e.source_id for e in source_register.list_entries("NEEDS_MANUAL_REVIEW")],
        }
        if source_register is not None
        else None
    )

    return {
        "generated_at_utc": _utc_now_iso(),
        "dataset_dir": str(ds_dir),
        "authoritative_target_tokens": AUTHORITATIVE_CORPUS_TARGET_TOKENS,
        "verified_train_tokens": verified_train_tokens,
        "verified_val_tokens": verified_val_tokens,
        "verified_test_tokens": verified_test_tokens,
        "total_verified_tokens": verified_train_tokens + verified_val_tokens + verified_test_tokens,
        "percent_of_target": round((verified_train_tokens / AUTHORITATIVE_CORPUS_TARGET_TOKENS) * 100.0, 6),
        "current_milestone": current_milestone,
        "next_milestone": next_milestone,
        "remaining_train_tokens": max(0, AUTHORITATIVE_CORPUS_TARGET_TOKENS - verified_train_tokens),
        "milestones": milestones_status,
        "raw_acquired_documents": raw_acquired_docs,
        "accepted_documents": accepted_docs,
        "rejected_documents": rejected_docs,
        "duplicate_documents": duplicate_docs,
        "unique_train_documents": int(unique_docs.get("train", 0)),
        "unique_val_documents": int(unique_docs.get("val", 0)),
        "unique_test_documents": int(unique_docs.get("test", 0)),
        "verified_shards": {
            **verified_shards_by_split,
            "total": sum(verified_shards_by_split.values()),
        },
        "corrupted_or_unverified_shards": corrupted_or_unverified,
        "manifest_valid": manifest_valid,
        "manifest_error": manifest_error,
        "dedup_ledger_integrity_ok": ledger_integrity_ok,
        "storage_consumed_bytes": storage_consumed,
        "available_storage_bytes": available_storage,
        "last_acquisition_checkpoint": last_ckpt_ts,
        "source_status": source_status,
    }


def render_progress_report_markdown(report: Dict[str, Any]) -> str:
    """Render a concise, strictly verified Markdown corpus progress report."""
    lines = [
        "# Brainstine Model Lab — Verified Corpus Progress Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset Directory:** `{report['dataset_dir']}`",
        f"- **Authoritative Target:** **`{report['authoritative_target_tokens']:,}`** verified unique training tokens",
        f"- **Verified Training Tokens:** **`{report['verified_train_tokens']:,}`** ({report['percent_of_target']:.6f}% of 10B target)",
        f"- **Verified Validation Tokens (excluded from target):** `{report['verified_val_tokens']:,}`",
        f"- **Verified Test Tokens (excluded from target):** `{report['verified_test_tokens']:,}`",
        f"- **Total Verified Tokens (train + val + test):** `{report['total_verified_tokens']:,}`",
        f"- **Remaining Training Tokens to 10B:** `{report['remaining_train_tokens']:,}`",
        f"- **Current Milestone:** `{report['current_milestone']:,}` | **Next Milestone:** `{report['next_milestone']:,}`",
        f"- **Manifest Valid:** `{report['manifest_valid']}` | **Corrupted/Unverified Shards:** `{len(report['corrupted_or_unverified_shards'])}`",
        f"- **Verified Shards:** train `{report['verified_shards']['train']}`, val `{report['verified_shards']['val']}`, test `{report['verified_shards']['test']}` (total `{report['verified_shards']['total']}`)",
        f"- **Documents:** raw `{report['raw_acquired_documents']}`, accepted `{report['accepted_documents']}`, rejected `{report['rejected_documents']}`, duplicates `{report['duplicate_documents']}`, unique train `{report['unique_train_documents']}`, unique val `{report['unique_val_documents']}`, unique test `{report['unique_test_documents']}`",
        f"- **Storage Consumed:** `{report['storage_consumed_bytes']:,}` bytes ({report['storage_consumed_bytes'] / (1024**2):.2f} MiB)",
        f"- **Available Disk Space:** `{report['available_storage_bytes']:,}` bytes ({report['available_storage_bytes'] / (1024**3):.2f} GiB)",
        f"- **Last Acquisition Checkpoint:** `{report['last_acquisition_checkpoint']}`",
        "",
        "## Official Milestones",
        "",
        "| Milestone | Target Train Tokens | Verified Train Tokens | Progress | Status | Shortfall |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for name, info in report["milestones"].items():
        status = "REACHED" if info["reached"] else "NOT REACHED"
        lines.append(
            f"| `{name}` | {info['target_train_tokens']:,} | {info['verified_train_tokens']:,} | "
            f"{info['percent_complete']:.4f}% | {status} | {info['shortfall']:,} |"
        )
    if report["corrupted_or_unverified_shards"]:
        lines.extend(["", "## Corrupted or Unverified Shards (Excluded)", ""])
        for item in report["corrupted_or_unverified_shards"]:
            lines.append(f"- `{item['split']}/{item['filename']}`: {item['reason']}")
    return "\n".join(lines) + "\n"

