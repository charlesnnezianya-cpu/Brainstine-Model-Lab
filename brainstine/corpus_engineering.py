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
from .dataset import compute_file_sha256
from .tokenizer import BrainstineTokenizer

APPROVAL_DECISIONS: Tuple[str, ...] = (
    "APPROVED",
    "REJECTED",
    "NEEDS_MANUAL_REVIEW",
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
    ) -> None:
        super().__init__(entry)
        if not api_endpoint.startswith("https://"):
            raise ValueError(f"api_endpoint must use https://, got {api_endpoint!r}.")
        self.api_endpoint = api_endpoint
        self.user_agent = user_agent
        self.max_total_bytes = int(max_total_bytes)
        self.request_delay_sec = float(request_delay_sec)

    def _fetch_batch(
        self,
        titles: Sequence[str],
        intro_only: bool = False,
        timeout: int = 20,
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
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
        data = json.loads(raw_bytes.decode("utf-8"))
        pages = data.get("query", {}).get("pages", [])
        return pages, len(raw_bytes)

    def fetch_catalog(
        self,
        catalog: Sequence[Tuple[str, str]],
        output_jsonl: Union[str, Path],
        batch_size: int = 5,
        intro_only: bool = False,
        seen_hashes: Optional[Set[bytes]] = None,
        resume_existing_jsonl: bool = True,
        min_chars: int = 200,
    ) -> Tuple[AdapterIngestReport, int]:
        """Fetch ``(page_title, domain)`` entries politely with byte-cap and resume support.

        Returns ``(report, total_downloaded_bytes)``.
        """
        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        seen = seen_hashes if seen_hashes is not None else set()
        existing_records: List[Dict[str, Any]] = []
        existing_titles: Set[str] = set()

        if resume_existing_jsonl and out_path.is_file():
            for rec in iter_jsonl_records(out_path):
                existing_records.append(rec)
                if rec.get("title"):
                    existing_titles.add(str(rec["title"]).strip().lower())
                if rec.get("text"):
                    seen.add(_normalize_for_exact_hash(rec["text"]))

        pending = [(t, d) for t, d in catalog if t.strip().lower() not in existing_titles]
        fetched_records: List[Dict[str, Any]] = list(existing_records)
        total_downloaded = 0
        fetch_errors: List[str] = []

        effective_batch = 1 if not intro_only else max(1, min(batch_size, 20))
        for start in range(0, len(pending), effective_batch):
            chunk = pending[start : start + effective_batch]
            title_to_domain = {t.lower(): d for t, d in chunk}
            if total_downloaded >= self.max_total_bytes:
                fetch_errors.append(
                    f"Stopped at max_total_bytes={self.max_total_bytes:,} after downloading {total_downloaded:,} bytes."
                )
                break
            try:
                pages, n_bytes = self._fetch_batch(
                    [t for t, _ in chunk],
                    intro_only=intro_only,
                )
                total_downloaded += n_bytes
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                fetch_errors.append(f"Batch {[t for t, _ in chunk]} failed: {exc}")
                continue

            ts_iso = _utc_now_iso()
            for page in pages:
                if page.get("missing"):
                    continue
                title = str(page.get("title") or "").strip()
                extract = str(page.get("extract") or "").strip()
                if not title or len(extract) < min_chars:
                    continue
                revs = page.get("revisions") or [{}]
                rev = revs[0] if isinstance(revs[0], dict) else {}
                rev_id = rev.get("revid")
                rev_ts = str(rev.get("timestamp") or "")
                full_url = str(page.get("fullurl") or self.entry.official_url).strip()
                domain = title_to_domain.get(title.lower()) or next(iter(title_to_domain.values()), "general_knowledge")
                fetched_records.append(
                    {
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
                )
            if self.request_delay_sec > 0 and start + effective_batch < len(pending):
                time.sleep(self.request_delay_sec)

        # Deduplicate across existing + newly fetched cleanly inside ingest_records
        dedup_seen: Set[bytes] = set()
        # Preserve caller seen_hashes for anything NOT already loaded from existing_records
        existing_hashes = {_normalize_for_exact_hash(r["text"]) for r in existing_records if r.get("text")}
        dedup_seen.update(seen - existing_hashes)

        report = self.ingest_records(
            fetched_records,
            output_jsonl=out_path,
            seen_hashes=dedup_seen,
            strict_license=False,
        )
        seen.update(dedup_seen)
        report.errors.extend(fetch_errors)
        return report, total_downloaded


def compute_corpus_composition_report(
    dataset_dir: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    source_register: Optional[SourceRegister] = None,
    rejected_records_by_source: Optional[Dict[str, int]] = None,
    duplicate_counts_by_source: Optional[Dict[str, int]] = None,
    milestone_targets: Sequence[int] = (100_000, 1_000_000, 5_000_000, 20_000_000),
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
        "# Brainstine Phase 10 Corpus Composition Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset Directory:** `{report['dataset_dir']}`",
        f"- **Tokenizer:** `format_version={report['tokenizer_format_version']}`, `vocab_size={report['tokenizer_vocab_size']}`, `vocab_sha256={report['tokenizer_vocab_sha256']}`",
        f"- **Approved Train Set:** `{report['train_documents']}` docs / **`{report['train_tokens_exact']:,}`** exact tokens",
        f"- **Approved Val Set:** `{report['val_documents']}` docs / **`{report['val_tokens_exact']:,}`** exact tokens",
        f"- **Total Approved Corpus:** **`{report['total_tokens_exact']:,}`** exact tokens (manifest match: `{report['manifest_counts_match_exact']}`)",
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
