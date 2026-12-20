"""Complete Phase 3 streaming dataset preparation pipeline for Brainstine.

Provides:
- Dataset source registry with strict license allowlisting.
- Streaming importers for TXT, JSON, JSONL, and CSV plus resumable downloads.
- Math-, science-, and code-preserving text cleaning.
- Memory-efficient exact SHA-256 and MinHash/LSH near-duplicate detection.
- Dataset quality evaluation with JSON and Markdown reports.
- Reproducible, zero-leakage document-level train/validation splitting.

Pure Python standard library + existing Brainstine tokenizer/dataset modules.
No external LLMs, no paid APIs, and no full-corpus RAM loading required.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import random
import re
import struct
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
import urllib.error
import urllib.request

from .dataset import (
    DEFAULT_DISK_SAFETY_MARGIN,
    compute_file_sha256,
    prepare_sharded_dataset_from_splits,
)
from .dedup_store import SQLiteHashLedger, SplitLeakageError
from .tokenizer import BrainstineTokenizer

ALLOWED_LICENSES: Tuple[str, ...] = (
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

ATTRIBUTION_REQUIRED_LICENSES: Tuple[str, ...] = (
    "ODC-By-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-3.0",
)

ALLOWED_SOURCE_TYPES: Tuple[str, ...] = (
    "public_domain",
    "permissive_educational",
    "open_scientific",
    "licensed_reference",
    "user_provided",
)

PROVENANCE_STATUS_VALUES: Tuple[str, ...] = (
    "verified_external",
    "project_self_asserted",
)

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

_GENERIC_PLACEHOLDERS = {
    "",
    "unknown",
    "unclear",
    "none",
    "n/a",
    "na",
    "unspecified",
    "tbd",
    "-",
}

# Strict HTML tag whitelist so math/code expressions like `a < b` or `x < 5 and y > 2` stay intact.
_HTML_BLOCK_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL
)
_HTML_TAG_RE = re.compile(
    r"</?(?:a|abbr|article|aside|b|blockquote|body|br|button|caption|center|cite|code|"
    r"dd|del|details|div|dl|dt|em|figcaption|figure|font|footer|form|h[1-6]|head|header|"
    r"hr|html|i|iframe|img|input|ins|label|li|link|main|mark|meta|nav|noscript|ol|p|"
    r"pre|q|s|section|select|small|span|strong|sub|summary|sup|table|tbody|td|tfoot|"
    r"th|thead|title|tr|u|ul)\b(?:\s+[^<>]*)?/?>",
    re.IGNORECASE,
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


class LicensingError(ValueError):
    """Raised when a dataset source has missing, unclear, or disallowed licensing."""


class DataImportError(ValueError):
    """Raised when a dataset file is unreadable, unsupported, or corrupt."""


def classify_provenance_status(source_url: str, provenance_status: Optional[str] = None) -> str:
    """Classify provenance as verified external URL vs project-asserted/local origin."""
    cleaned_url = (source_url or "").strip().lower()
    is_external_http = cleaned_url.startswith(("https://", "http://")) and not any(
        local in cleaned_url for local in ("//localhost", "//127.0.0.1", "//example.com")
    )
    if provenance_status is not None:
        status = provenance_status.strip()
        if status not in PROVENANCE_STATUS_VALUES:
            raise LicensingError(
                f"Unsupported provenance_status {status!r}; allowed: {PROVENANCE_STATUS_VALUES}."
            )
        if status == "verified_external" and not is_external_http:
            raise LicensingError(
                f"provenance_status='verified_external' requires an external http(s):// source_url, got {source_url!r}."
            )
        return status
    return "verified_external" if is_external_http else "project_self_asserted"


@dataclass
class DatasetSource:
    """Provenance and licensing metadata for a registered dataset source."""

    name: str
    source_url: str
    license: str
    attribution: str
    language: str
    download_date: str
    version: str
    usage_restrictions: str = "None beyond license terms."
    source_type: str = "user_provided"
    local_path: Optional[str] = None
    sha256: Optional[str] = None
    provenance_status: Optional[str] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise LicensingError("Dataset source name must be non-empty.")
        if not self.source_url or not self.source_url.strip():
            raise LicensingError(f"Source {self.name!r} must include a source_url (or file:// URI).")
        if self.source_url.strip().lower() in _GENERIC_PLACEHOLDERS:
            raise LicensingError(f"Source {self.name!r} has an invalid/placeholder source_url: {self.source_url!r}.")
        if not self.attribution or self.attribution.strip().lower() in _GENERIC_PLACEHOLDERS:
            raise LicensingError(f"Source {self.name!r} must specify non-generic attribution.")
        if not self.language or not self.language.strip():
            raise LicensingError(f"Source {self.name!r} must specify language.")
        if not self.download_date or not self.download_date.strip():
            raise LicensingError(f"Source {self.name!r} must specify download_date / retrieval date.")
        if not self.version or not self.version.strip():
            raise LicensingError(f"Source {self.name!r} must specify version.")
        if self.source_type not in ALLOWED_SOURCE_TYPES:
            raise LicensingError(
                f"Unsupported source_type {self.source_type!r}; allowed: {ALLOWED_SOURCE_TYPES}."
            )
        self.license = validate_license(
            self.license,
            source_name=self.name,
            attribution=self.attribution,
            source_url=self.source_url,
            require_attribution=True,
        )
        self.provenance_status = classify_provenance_status(
            self.source_url, provenance_status=self.provenance_status
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetSource":
        return cls(**data)


def validate_license(
    license_id: str,
    source_name: str = "",
    attribution: Optional[str] = None,
    source_url: Optional[str] = None,
    require_attribution: bool = False,
) -> str:
    """Reject missing, unclear, copyrighted, or non-allowlisted licenses and enforce attribution when required."""
    label = f" for source {source_name!r}" if source_name else ""
    if not isinstance(license_id, str) or not license_id.strip():
        raise LicensingError(f"Missing license{label}; unclear licensing is rejected.")
    cleaned = license_id.strip()
    lower = cleaned.lower()
    for bad in _DISALLOWED_LICENSE_KEYWORDS:
        if bad in lower:
            raise LicensingError(
                f"Rejected license {cleaned!r}{label}: restricted or unclear licensing."
            )
    if cleaned not in ALLOWED_LICENSES:
        raise LicensingError(
            f"License {cleaned!r}{label} is not in ALLOWED_LICENSES {ALLOWED_LICENSES}."
        )
    if cleaned in ATTRIBUTION_REQUIRED_LICENSES:
        if require_attribution or attribution is not None:
            attr_clean = (attribution or "").strip()
            if not attr_clean or attr_clean.lower() in _GENERIC_PLACEHOLDERS:
                raise LicensingError(
                    f"License {cleaned!r}{label} requires explicit attribution metadata."
                )
        if require_attribution or source_url is not None:
            url_clean = (source_url or "").strip()
            if not url_clean or url_clean.lower() in _GENERIC_PLACEHOLDERS:
                raise LicensingError(
                    f"License {cleaned!r}{label} requires an explicit source_url."
                )
    return cleaned


class DatasetRegistry:
    """JSON-backed registry enforcing licensing and attribution tracking."""

    def __init__(self, sources: Optional[Dict[str, DatasetSource]] = None) -> None:
        self.sources: Dict[str, DatasetSource] = dict(sources or {})

    def register(self, source: DatasetSource, overwrite: bool = False) -> None:
        source.validate()
        if source.name in self.sources and not overwrite:
            raise LicensingError(
                f"Dataset source {source.name!r} is already registered (pass overwrite=True to update)."
            )
        self.sources[source.name] = source

    def get(self, name: str) -> DatasetSource:
        if name not in self.sources:
            raise KeyError(f"Dataset source {name!r} is not registered.")
        return self.sources[name]

    def list_sources(self) -> List[DatasetSource]:
        return [self.sources[k] for k in sorted(self.sources.keys())]

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "registry_version": 1,
            "allowed_licenses": list(ALLOWED_LICENSES),
            "sources": {name: src.to_dict() for name, src in sorted(self.sources.items())},
        }
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DatasetRegistry":
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Registry file not found: {target}")
        data = json.loads(target.read_text(encoding="utf-8"))
        sources = {
            name: DatasetSource.from_dict(entry)
            for name, entry in data.get("sources", {}).items()
        }
        return cls(sources=sources)


@dataclass
class ImportStats:
    """Counters emitted by streaming dataset import."""

    source_name: str
    input_path: str
    format: str
    records_read: int = 0
    records_written: int = 0
    malformed_records: int = 0
    empty_records: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def download_file_resumable(
    url: str,
    dest_path: Union[str, Path],
    expected_sha256: Optional[str] = None,
    chunk_size: int = 64 * 1024,
    timeout: int = 30,
) -> Path:
    """Download a permitted URL with HTTP Range resume support and optional SHA-256 verification."""
    if not url.startswith(("http://", "https://")):
        raise DataImportError(f"Only http:// and https:// URLs are supported, got {url!r}.")

    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(target.suffix + ".part")

    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
    headers: Dict[str, str] = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", resp.getcode())
            if status == 206 and existing_bytes > 0:
                mode = "ab"
            elif status == 200:
                mode = "wb"
            else:
                raise DataImportError(f"Unexpected HTTP status {status} downloading {url}.")

            with part_path.open(mode) as handle:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    handle.write(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and part_path.is_file():
            # Already fully downloaded on disk.
            pass
        else:
            raise DataImportError(f"HTTP error {exc.code} downloading {url}: {exc.reason}") from exc

    if expected_sha256 is not None:
        actual = compute_file_sha256(part_path)
        if actual.lower() != expected_sha256.lower():
            raise DataImportError(
                f"SHA-256 mismatch for downloaded {url}: expected {expected_sha256}, got {actual}."
            )

    part_path.replace(target)
    return target


def _infer_format(path: Path, explicit_format: Optional[str] = None) -> str:
    if explicit_format is not None:
        fmt = explicit_format.lower().lstrip(".")
    else:
        fmt = path.suffix.lower().lstrip(".")
    if fmt not in ("txt", "text", "md", "json", "jsonl", "ndjson", "csv"):
        raise DataImportError(
            f"Unsupported dataset format {fmt!r} for {path}. Supported: txt, json, jsonl, csv."
        )
    if fmt in ("text", "md"):
        return "txt"
    if fmt == "ndjson":
        return "jsonl"
    return fmt


def _iter_json_array_stream(path: Path, text_field: str) -> Iterator[Tuple[Optional[str], bool]]:
    """Incrementally decode a top-level JSON array without reading the whole file into RAM."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        buf = ""
        in_array = False
        eof = False

        while True:
            if not eof and len(buf) < 65536:
                chunk = handle.read(65536)
                if not chunk:
                    eof = True
                else:
                    buf += chunk

            buf = buf.lstrip()
            if not in_array:
                if not buf:
                    if eof:
                        raise DataImportError(f"Empty JSON file: {path}")
                    continue
                if buf[0] != "[":
                    raise DataImportError(f"JSON file {path} must contain a top-level array.")
                in_array = True
                buf = buf[1:].lstrip()

            if not buf:
                if eof:
                    break
                continue
            if buf[0] == "]":
                break
            if buf[0] == ",":
                buf = buf[1:]
                continue

            try:
                obj, idx = decoder.raw_decode(buf)
                buf = buf[idx:]
            except json.JSONDecodeError:
                if eof:
                    yield None, True
                    break
                more = handle.read(65536)
                if not more:
                    eof = True
                else:
                    buf += more
                continue

            if isinstance(obj, str):
                yield obj, False
            elif isinstance(obj, dict) and isinstance(obj.get(text_field), str):
                yield obj[text_field], False
            else:
                yield None, True


def import_dataset_file(
    input_path: Union[str, Path],
    output_jsonl: Union[str, Path],
    source: DatasetSource,
    file_format: Optional[str] = None,
    text_field: str = "text",
    txt_mode: str = "paragraphs",
) -> ImportStats:
    """Stream-import TXT, JSON, JSONL, or CSV into normalized JSONL staging format."""
    source.validate()
    src_path = Path(input_path)
    if not src_path.is_file():
        raise DataImportError(f"Input dataset file not found: {src_path}")

    fmt = _infer_format(src_path, file_format)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    stats = ImportStats(source_name=source.name, input_path=str(src_path), format=fmt)

    def emit(handle: Any, raw_text: Optional[str], malformed: bool, per_rec_meta: Optional[Dict[str, Any]] = None) -> None:
        stats.records_read += 1
        if malformed or raw_text is None:
            stats.malformed_records += 1
            return
        if not raw_text.strip():
            stats.empty_records += 1
            return
        stats.records_written += 1
        meta = per_rec_meta or {}
        rec_license = str(meta.get("license") or source.license).strip()
        rec_attr = str(meta.get("attribution") or source.attribution).strip()
        rec_url = str(meta.get("source_url") or source.source_url).strip()
        # Enforce strict per-record license & attribution without relabeling (e.g., never rewrite CC-BY/ODC-By as CC0).
        validate_license(
            rec_license,
            source_name=str(meta.get("source") or source.name),
            attribution=rec_attr,
            source_url=rec_url,
            require_attribution=True,
        )
        record: Dict[str, Any] = {
            "doc_id": str(meta.get("doc_id") or f"{source.name}:{stats.records_written:08d}"),
            "source": str(meta.get("source") or meta.get("source_name") or source.name),
            "source_url": rec_url,
            "license": rec_license,
            "attribution": rec_attr,
            "download_date": str(meta.get("download_date") or source.download_date),
            "language": str(meta.get("language") or source.language),
            "provenance_status": classify_provenance_status(
                rec_url, provenance_status=meta.get("provenance_status") or source.provenance_status
            ),
            "processing_history": [
                *(list(meta.get("processing_history") or []) if isinstance(meta.get("processing_history"), list) else []),
                {
                    "stage": "import",
                    "format": fmt,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                },
            ],
            "text": raw_text,
        }
        for opt_key in (
            "title",
            "subject",
            "domain",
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
            "license_evidence_url",
            "share_alike_required",
            "commercial_use",
        ):
            if opt_key in meta and meta[opt_key] is not None and meta[opt_key] != "":
                record[opt_key] = meta[opt_key]
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    with tmp_path.open("w", encoding="utf-8") as out_handle:
        if fmt == "txt":
            with src_path.open("r", encoding="utf-8", errors="replace") as in_handle:
                if txt_mode == "lines":
                    for line in in_handle:
                        emit(out_handle, line.rstrip("\r\n"), False)
                elif txt_mode == "document":
                    emit(out_handle, in_handle.read(), False)
                else:
                    # Default: split into documents separated by blank lines (streaming).
                    current: List[str] = []
                    for line in in_handle:
                        if not line.strip():
                            if current:
                                emit(out_handle, "".join(current).strip(), False)
                                current = []
                        else:
                            current.append(line)
                    if current:
                        emit(out_handle, "".join(current).strip(), False)
        elif fmt == "jsonl":
            with src_path.open("r", encoding="utf-8", errors="replace") as in_handle:
                for line in in_handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                    except json.JSONDecodeError:
                        emit(out_handle, None, True)
                        continue
                    if isinstance(obj, str):
                        emit(out_handle, obj, False)
                    elif isinstance(obj, dict) and isinstance(obj.get(text_field), str):
                        emit(out_handle, obj[text_field], False, per_rec_meta=obj)
                    else:
                        emit(out_handle, None, True)
        elif fmt == "json":
            for raw_text, malformed in _iter_json_array_stream(src_path, text_field=text_field):
                emit(out_handle, raw_text, malformed)
        elif fmt == "csv":
            with src_path.open("r", encoding="utf-8", errors="replace", newline="") as in_handle:
                reader = csv.DictReader(in_handle)
                if reader.fieldnames is None or text_field not in reader.fieldnames:
                    raise DataImportError(
                        f"CSV file {src_path} does not contain text column {text_field!r}; "
                        f"found {reader.fieldnames}."
                    )
                for row in reader:
                    raw = row.get(text_field)
                    emit(out_handle, raw, raw is None)

    tmp_path.replace(out_path)
    return stats


def iter_jsonl_records(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Stream JSON objects from a JSONL file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DataImportError(f"JSONL file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DataImportError(
                    f"Malformed JSON in {file_path} at line {line_no}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise DataImportError(
                    f"Expected JSON object in {file_path} at line {line_no}, got {type(obj).__name__}."
                )
            yield obj


@dataclass
class CleaningConfig:
    """Configurable text cleaning rules preserving math, code, and scientific notation."""

    unicode_norm: str = "NFC"  # NFC preserves superscripts like x² and math glyphs.
    strip_html: bool = True
    collapse_whitespace: bool = True
    preserve_indentation: bool = True
    max_consecutive_newlines: int = 2
    dedup_paragraphs: bool = True
    min_chars: int = 10
    max_replacement_char_ratio: float = 0.05
    max_repeated_line_ratio: float = 0.7


@dataclass
class CleaningStats:
    """Audit counts for every cleaning action."""

    total_seen: int = 0
    kept: int = 0
    dropped_empty: int = 0
    dropped_too_short: int = 0
    dropped_corrupted_unicode: int = 0
    dropped_repetitive: int = 0
    duplicate_paragraphs_removed: int = 0
    html_artifacts_stripped: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clean_text(
    text: str,
    config: Optional[CleaningConfig] = None,
    stats: Optional[CleaningStats] = None,
) -> Optional[str]:
    """Clean a single document while preserving equations, code symbols, and notation."""
    cfg = config or CleaningConfig()
    if stats is not None:
        stats.total_seen += 1

    if not isinstance(text, str) or not text:
        if stats is not None:
            stats.dropped_empty += 1
        return None

    # Check Unicode replacement-character corruption ratio before stripping.
    replacement_count = text.count("\ufffd")
    if len(text) > 0 and (replacement_count / float(len(text))) > cfg.max_replacement_char_ratio:
        if stats is not None:
            stats.dropped_corrupted_unicode += 1
        return None

    cleaned = text.replace("\ufffd", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)

    if cfg.strip_html:
        before_html = cleaned
        cleaned = _HTML_BLOCK_SCRIPT_STYLE_RE.sub(" ", cleaned)
        cleaned = _HTML_TAG_RE.sub(" ", cleaned)
        if cleaned != before_html and stats is not None:
            stats.html_artifacts_stripped += 1
        if "&" in cleaned:
            unescaped = html.unescape(cleaned)
            if unescaped != cleaned:
                cleaned = unescaped
                if stats is not None:
                    stats.html_artifacts_stripped += 1

    if cfg.unicode_norm:
        import unicodedata

        cleaned = unicodedata.normalize(cfg.unicode_norm, cleaned)

    if cfg.collapse_whitespace:
        normalized_lines: List[str] = []
        for line in cleaned.split("\n"):
            if cfg.preserve_indentation:
                stripped_leading = line.lstrip(" \t")
                indent = line[: len(line) - len(stripped_leading)]
                body = _MULTI_SPACE_RE.sub(" ", stripped_leading).rstrip(" \t")
                normalized_lines.append((indent + body) if body else "")
            else:
                normalized_lines.append(_MULTI_SPACE_RE.sub(" ", line).strip(" \t"))
        cleaned = "\n".join(normalized_lines)

    if cfg.max_consecutive_newlines >= 1:
        cleaned = _EXCESS_BLANK_LINES_RE.sub("\n" * cfg.max_consecutive_newlines, cleaned)

    cleaned = cleaned.strip()
    if not cleaned:
        if stats is not None:
            stats.dropped_empty += 1
        return None

    if cfg.dedup_paragraphs and "\n\n" in cleaned:
        seen_paras: Set[bytes] = set()
        kept_paras: List[str] = []
        for para in cleaned.split("\n\n"):
            para_norm = para.strip()
            if not para_norm:
                continue
            digest = hashlib.sha256(para_norm.encode("utf-8")).digest()
            if digest in seen_paras:
                if stats is not None:
                    stats.duplicate_paragraphs_removed += 1
                continue
            seen_paras.add(digest)
            kept_paras.append(para)
        cleaned = "\n\n".join(kept_paras).strip()

    if not cleaned:
        if stats is not None:
            stats.dropped_empty += 1
        return None

    if len(cleaned) < cfg.min_chars:
        if stats is not None:
            stats.dropped_too_short += 1
        return None

    # Drop degenerate repeated-line garbage without penalizing short normal prose.
    non_empty_lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    if len(non_empty_lines) >= 6:
        unique_lines = len(set(non_empty_lines))
        repeated_ratio = 1.0 - (unique_lines / float(len(non_empty_lines)))
        if repeated_ratio > cfg.max_repeated_line_ratio:
            if stats is not None:
                stats.dropped_repetitive += 1
            return None

    if stats is not None:
        stats.kept += 1
    return cleaned


def clean_corpus_stream(
    input_jsonl: Union[str, Path],
    output_jsonl: Union[str, Path],
    config: Optional[CleaningConfig] = None,
) -> CleaningStats:
    """Stream-clean a JSONL staging corpus and return detailed audit stats."""
    cfg = config or CleaningConfig()
    stats = CleaningStats()
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")

    with tmp_path.open("w", encoding="utf-8") as handle:
        clean_ts = datetime.now(timezone.utc).isoformat()
        for record in iter_jsonl_records(input_jsonl):
            cleaned = clean_text(record.get("text", ""), config=cfg, stats=stats)
            if cleaned is None:
                continue
            history = list(record.get("processing_history") or [])
            history.append({"stage": "clean", "timestamp_utc": clean_ts})
            out_record = {**record, "text": cleaned, "processing_history": history}
            handle.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    tmp_path.replace(out_path)
    return stats


@dataclass
class DeduplicationConfig:
    """Exact + MinHash/LSH near-duplicate detection settings."""

    enable_exact: bool = True
    enable_near: bool = True
    shingle_size: int = 5
    num_perm: int = 64
    num_bands: int = 16
    jaccard_threshold: float = 0.85
    min_shingles_for_near: int = 8

    def __post_init__(self) -> None:
        if self.num_perm <= 0 or self.num_bands <= 0 or self.num_perm % self.num_bands != 0:
            raise ValueError("num_perm must be positive and evenly divisible by num_bands.")
        if not (0.0 < self.jaccard_threshold <= 1.0):
            raise ValueError("jaccard_threshold must be in (0.0, 1.0].")
        if self.shingle_size <= 0:
            raise ValueError("shingle_size must be positive.")


@dataclass
class DeduplicationStats:
    """Exact and near-duplicate counters."""

    total_seen: int = 0
    kept: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0

    @property
    def duplicate_rate(self) -> float:
        if self.total_seen == 0:
            return 0.0
        return (self.exact_duplicates + self.near_duplicates) / float(self.total_seen)

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "duplicate_rate": self.duplicate_rate}


def _normalize_for_exact_hash(text: str) -> bytes:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).digest()


def _extract_shingles(text: str, shingle_size: int) -> Set[bytes]:
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) < shingle_size:
        return set()
    return {
        hashlib.blake2b(" ".join(tokens[i : i + shingle_size]).encode("utf-8"), digest_size=8).digest()
        for i in range(len(tokens) - shingle_size + 1)
    }


def _minhash_signature(shingles: Set[bytes], num_perm: int) -> Tuple[int, ...]:
    """Compute a deterministic MinHash signature using BLAKE2b family salts."""
    sig: List[int] = []
    for perm_idx in range(num_perm):
        salt = struct.pack("<I", perm_idx)
        min_val: Optional[int] = None
        for sh in shingles:
            h = struct.unpack("<Q", hashlib.blake2b(sh, digest_size=8, person=salt).digest())[0]
            if min_val is None or h < min_val:
                min_val = h
        sig.append(0 if min_val is None else min_val)
    return tuple(sig)


def _sig_similarity(sig_a: Tuple[int, ...], sig_b: Tuple[int, ...]) -> float:
    matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return matches / float(len(sig_a))


def deduplicate_corpus_stream(
    input_jsonl: Union[str, Path],
    output_jsonl: Union[str, Path],
    config: Optional[DeduplicationConfig] = None,
) -> DeduplicationStats:
    """Stream exact + LSH MinHash near-duplicate removal with deterministic ordering."""
    cfg = config or DeduplicationConfig()
    stats = DeduplicationStats()

    exact_seen: Set[bytes] = set()
    rows_per_band = cfg.num_perm // cfg.num_bands
    buckets: List[Dict[bytes, List[int]]] = [{} for _ in range(cfg.num_bands)]
    signatures: List[Tuple[int, ...]] = []

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")

    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in iter_jsonl_records(input_jsonl):
            stats.total_seen += 1
            text = record.get("text", "")

            if cfg.enable_exact:
                digest = _normalize_for_exact_hash(text)
                if digest in exact_seen:
                    stats.exact_duplicates += 1
                    continue
                exact_seen.add(digest)

            is_near_dup = False
            sig: Optional[Tuple[int, ...]] = None
            if cfg.enable_near:
                shingles = _extract_shingles(text, cfg.shingle_size)
                if len(shingles) >= cfg.min_shingles_for_near:
                    sig = _minhash_signature(shingles, cfg.num_perm)
                    candidates: Set[int] = set()
                    band_keys: List[bytes] = []
                    for band_idx in range(cfg.num_bands):
                        start = band_idx * rows_per_band
                        band_bytes = struct.pack(f"<{rows_per_band}Q", *sig[start : start + rows_per_band])
                        band_key = hashlib.blake2b(band_bytes, digest_size=8).digest()
                        band_keys.append(band_key)
                        candidates.update(buckets[band_idx].get(band_key, ()))

                    for cand_idx in candidates:
                        if _sig_similarity(sig, signatures[cand_idx]) >= cfg.jaccard_threshold:
                            is_near_dup = True
                            break

                    if not is_near_dup:
                        doc_idx = len(signatures)
                        signatures.append(sig)
                        for band_idx, band_key in enumerate(band_keys):
                            buckets[band_idx].setdefault(band_key, []).append(doc_idx)

            if is_near_dup:
                stats.near_duplicates += 1
                continue

            stats.kept += 1
            history = list(record.get("processing_history") or [])
            history.append({"stage": "deduplicate", "timestamp_utc": datetime.now(timezone.utc).isoformat()})
            out_record = {**record, "processing_history": history}
            handle.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    tmp_path.replace(out_path)
    return stats


def _detect_script_language(text: str) -> str:
    """Lightweight character-script heuristic when metadata language is missing."""
    counts = {"latin": 0, "cyrillic": 0, "arabic": 0, "cjk": 0}
    for ch in text[:500]:
        code = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= code <= 0x024F):
            counts["latin"] += 1
        elif 0x0400 <= code <= 0x04FF:
            counts["cyrillic"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["arabic"] += 1
        elif (0x4E00 <= code <= 0x9FFF) or (0x3040 <= code <= 0x30FF) or (0xAC00 <= code <= 0xD7AF):
            counts["cjk"] += 1
    total = sum(counts.values())
    if total == 0:
        return "other"
    best, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count / float(total) < 0.6:
        return "mixed"
    return best


def evaluate_dataset_quality(
    input_jsonl: Union[str, Path],
    tokenizer: Optional[BrainstineTokenizer] = None,
    import_stats: Optional[ImportStats] = None,
    cleaning_stats: Optional[CleaningStats] = None,
    dedup_stats: Optional[DeduplicationStats] = None,
) -> Dict[str, Any]:
    """Compute transparent dataset quality metrics with documented derivation notes."""
    doc_count = 0
    char_count = 0
    min_chars: Optional[int] = None
    max_chars = 0
    empty_docs = 0
    invalid_docs = 0
    exact_seen: Set[bytes] = set()
    inline_dups = 0
    source_dist: Counter[str] = Counter()
    lang_dist: Counter[str] = Counter()
    unique_token_ids: Set[int] = set()
    byte_fallback_tokens = 0
    total_tokens = 0
    repeated_4grams = 0
    total_4grams = 0

    byte_token_ids = (
        set(tokenizer._byte_id_to_val.keys())
        if tokenizer is not None and tokenizer.byte_fallback
        else set()
    )

    for record in iter_jsonl_records(input_jsonl):
        doc_count += 1
        raw_text = record.get("text")
        if not isinstance(raw_text, str):
            invalid_docs += 1
            continue
        if not raw_text.strip():
            empty_docs += 1
            continue

        n_chars = len(raw_text)
        char_count += n_chars
        min_chars = n_chars if min_chars is None else min(min_chars, n_chars)
        max_chars = max(max_chars, n_chars)

        digest = _normalize_for_exact_hash(raw_text)
        if digest in exact_seen:
            inline_dups += 1
        else:
            exact_seen.add(digest)

        source_dist[str(record.get("source", "unspecified"))] += 1
        lang_val = str(record.get("language", "")).strip() or _detect_script_language(raw_text)
        lang_dist[lang_val] += 1

        # 4-gram word repetition rate inside document.
        words = _WORD_RE.findall(raw_text.lower())
        if len(words) >= 4:
            grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            total_4grams += len(grams)
            repeated_4grams += len(grams) - len(set(grams))

        if tokenizer is not None:
            ids = tokenizer.encode(raw_text)
            total_tokens += len(ids)
            unique_token_ids.update(ids)
            if byte_token_ids:
                byte_fallback_tokens += sum(1 for tok in ids if tok in byte_token_ids)

    avg_chars = (char_count / float(doc_count)) if doc_count > 0 else 0.0
    estimated_tokens = total_tokens if tokenizer is not None else int(round(char_count / 4.0))
    vocab_coverage = (
        len(unique_token_ids) / float(tokenizer.vocab_size)
        if tokenizer is not None and tokenizer.vocab_size > 0
        else None
    )
    byte_fallback_rate = (
        byte_fallback_tokens / float(total_tokens)
        if tokenizer is not None and tokenizer.byte_fallback and total_tokens > 0
        else 0.0 if tokenizer is not None and tokenizer.byte_fallback else None
    )
    repetition_rate = (repeated_4grams / float(total_4grams)) if total_4grams > 0 else 0.0

    # Derive empty/invalid/duplicate rates using upstream audit stats when available.
    if dedup_stats is not None:
        duplicate_rate = dedup_stats.duplicate_rate
    else:
        duplicate_rate = (inline_dups / float(doc_count)) if doc_count > 0 else 0.0

    if cleaning_stats is not None and cleaning_stats.total_seen > 0:
        empty_rate = cleaning_stats.dropped_empty / float(cleaning_stats.total_seen)
        invalid_rate = (
            cleaning_stats.dropped_corrupted_unicode / float(cleaning_stats.total_seen)
        )
    elif import_stats is not None and import_stats.records_read > 0:
        empty_rate = import_stats.empty_records / float(import_stats.records_read)
        invalid_rate = import_stats.malformed_records / float(import_stats.records_read)
    else:
        empty_rate = (empty_docs / float(doc_count)) if doc_count > 0 else 0.0
        invalid_rate = (invalid_docs / float(doc_count)) if doc_count > 0 else 0.0

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(input_jsonl),
        "document_count": doc_count,
        "char_count": char_count,
        "estimated_token_count": estimated_tokens,
        "token_count_method": "exact_brainstine_tokenizer" if tokenizer is not None else "heuristic_chars_div_4",
        "avg_doc_chars": round(avg_chars, 2),
        "min_doc_chars": 0 if min_chars is None else min_chars,
        "max_doc_chars": max_chars,
        "language_distribution": dict(sorted(lang_dist.items())),
        "source_distribution": dict(sorted(source_dist.items())),
        "duplicate_rate": round(duplicate_rate, 6),
        "empty_document_rate": round(empty_rate, 6),
        "invalid_text_rate": round(invalid_rate, 6),
        "vocabulary_coverage": round(vocab_coverage, 6) if vocab_coverage is not None else None,
        "unique_tokens_observed": len(unique_token_ids) if tokenizer is not None else None,
        "byte_fallback_token_rate": round(byte_fallback_rate, 6) if byte_fallback_rate is not None else None,
        "repetition_4gram_rate": round(repetition_rate, 6),
        "metric_definitions": {
            "estimated_token_count": "Exact count from BrainstineTokenizer when provided, otherwise round(char_count / 4.0).",
            "duplicate_rate": "(exact_duplicates + near_duplicates) / total_seen from dedup stats, or inline exact hash duplicates / document_count.",
            "empty_document_rate": "dropped_empty / total_seen (upstream stats) or empty_docs / document_count.",
            "invalid_text_rate": "corrupted_unicode or malformed_records / total_seen (upstream stats) or non-string text records / document_count.",
            "vocabulary_coverage": "unique_token_ids_observed / tokenizer.vocab_size.",
            "repetition_4gram_rate": "(total_4grams - unique_4grams) / total_4grams summed across documents.",
        },
        "upstream_stats": {
            "import": import_stats.to_dict() if import_stats else None,
            "cleaning": cleaning_stats.to_dict() if cleaning_stats else None,
            "deduplication": dedup_stats.to_dict() if dedup_stats else None,
        },
    }


def render_quality_report_markdown(report: Dict[str, Any]) -> str:
    """Render a human-readable Markdown dataset quality report."""
    lines = [
        "# Brainstine Dataset Quality Report",
        "",
        f"- **Input file:** `{report['input_file']}`",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Document count:** `{report['document_count']}`",
        f"- **Character count:** `{report['char_count']}`",
        f"- **Estimated tokens:** `{report['estimated_token_count']}` (`{report['token_count_method']}`)",
        f"- **Document length (chars):** avg `{report['avg_doc_chars']}`, min `{report['min_doc_chars']}`, max `{report['max_doc_chars']}`",
        f"- **Duplicate rate:** `{report['duplicate_rate'] * 100:.2f}%`",
        f"- **Empty document rate:** `{report['empty_document_rate'] * 100:.2f}%`",
        f"- **Invalid text rate:** `{report['invalid_text_rate'] * 100:.2f}%`",
        f"- **4-gram repetition rate:** `{report['repetition_4gram_rate'] * 100:.2f}%`",
    ]
    if report["vocabulary_coverage"] is not None:
        lines.append(
            f"- **Vocabulary coverage:** `{report['vocabulary_coverage'] * 100:.2f}%` "
            f"(`{report['unique_tokens_observed']}` unique tokens)"
        )
    if report["byte_fallback_token_rate"] is not None:
        lines.append(
            f"- **Byte-fallback token rate:** `{report['byte_fallback_token_rate'] * 100:.2f}%`"
        )

    lines.extend(["", "## Language Distribution", ""])
    for lang, count in report["language_distribution"].items():
        lines.append(f"- `{lang}`: {count}")

    lines.extend(["", "## Source Distribution", ""])
    for src, count in report["source_distribution"].items():
        lines.append(f"- `{src}`: {count}")

    lines.extend(["", "## Metric Definitions", ""])
    for metric, definition in report["metric_definitions"].items():
        lines.append(f"- **`{metric}`:** {definition}")

    return "\n".join(lines) + "\n"


def save_quality_report(
    report: Dict[str, Any],
    output_dir: Union[str, Path],
    stem: str = "quality_report",
) -> Tuple[Path, Path]:
    """Write both JSON and Markdown quality reports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_quality_report_markdown(report), encoding="utf-8")
    return json_path, md_path


def split_documents_jsonl(
    input_jsonl: Union[str, Path],
    output_dir: Union[str, Path],
    val_fraction: float = 0.1,
    seed: int = 42,
    preserve_existing: bool = False,
    test_fraction: float = 0.0,
    split_ledger_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Reproducibly split JSONL documents into non-overlapping train/val(/test) files.

    Guarantees zero document-hash leakage between splits while preserving full
    source/license metadata on every record. When ``preserve_existing=True``,
    previously split document hashes are tracked in a disk-backed SQLite ledger
    (``splits/.split_ledger.sqlite``) so existing assignments remain locked and
    only new documents are deterministically routed and appended without loading
    the entire corpus hash set into RAM.
    """
    if not (0.0 < val_fraction < 1.0):
        raise DataImportError(f"val_fraction must be in (0.0, 1.0), got {val_fraction}.")
    if not (0.0 <= test_fraction < 1.0):
        raise DataImportError(f"test_fraction must be in [0.0, 1.0), got {test_fraction}.")
    if val_fraction + test_fraction >= 1.0:
        raise DataImportError(
            f"val_fraction ({val_fraction}) + test_fraction ({test_fraction}) must be < 1.0."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_docs.jsonl"
    val_path = out_dir / "val_docs.jsonl"
    test_path = out_dir / "test_docs.jsonl"
    ledger_file = Path(split_ledger_path) if split_ledger_path is not None else out_dir / ".split_ledger.sqlite"
    seed_prefix = f"{seed}:".encode("utf-8")

    def _deterministic_split(doc_hash: bytes) -> str:
        digest = hashlib.sha256(seed_prefix + doc_hash).digest()
        ratio = int.from_bytes(digest[:8], "big") / float(1 << 64)
        if ratio < val_fraction:
            return "val"
        if test_fraction > 0.0 and ratio < (val_fraction + test_fraction):
            return "test"
        return "train"

    if preserve_existing and (train_path.is_file() and val_path.is_file()):
        with SQLiteHashLedger(ledger_file) as ledger:
            # Backfill SQLite ledger once if migrating from legacy split JSONL files without a ledger.
            if ledger.count() == 0:
                seed_entries: List[Tuple[bytes, str, Optional[Dict[str, Any]]]] = []
                backfill_targets = [("train", train_path), ("val", val_path)]
                if test_path.is_file():
                    backfill_targets.append(("test", test_path))
                for sp_name, sp_file in backfill_targets:
                    for record in iter_jsonl_records(sp_file):
                        text = record.get("text", "")
                        if not isinstance(text, str) or not text.strip():
                            continue
                        seed_entries.append((_normalize_for_exact_hash(text), sp_name, None))
                        if len(seed_entries) >= 2000:
                            try:
                                ledger.add_batch(seed_entries, reject_cross_split=True)
                            except SplitLeakageError as exc:
                                raise DataImportError(f"Existing split leakage detected: {exc}") from exc
                            seed_entries.clear()
                if seed_entries:
                    try:
                        ledger.add_batch(seed_entries, reject_cross_split=True)
                    except SplitLeakageError as exc:
                        raise DataImportError(f"Existing split leakage detected: {exc}") from exc

            counts_before = ledger.split_counts()
            existing_train_count = counts_before["train"]
            existing_val_count = counts_before["val"]
            existing_test_count = counts_before["test"]

            new_train = 0
            new_val = 0
            new_test = 0
            pending_batch: List[Tuple[bytes, str, Optional[Dict[str, Any]]]] = []

            test_handle = test_path.open("a", encoding="utf-8") if test_fraction > 0.0 else None
            try:
                with (
                    train_path.open("a", encoding="utf-8") as train_h,
                    val_path.open("a", encoding="utf-8") as val_h,
                ):
                    for record in iter_jsonl_records(input_jsonl):
                        text = record.get("text", "")
                        if not isinstance(text, str) or not text.strip():
                            continue
                        h = _normalize_for_exact_hash(text)
                        if ledger.get_split(h) is not None:
                            continue
                        if existing_val_count == 0 and new_val == 0 and (existing_train_count + new_train) > 0:
                            assigned = "val"
                        elif existing_train_count == 0 and new_train == 0:
                            assigned = "train"
                        else:
                            assigned = _deterministic_split(h)

                        # Commit hash to SQLite before or alongside append; flush in bounded batches.
                        doc_meta = {
                            "doc_id": record.get("doc_id"),
                            "source": record.get("source"),
                            "source_url": record.get("source_url"),
                            "license": record.get("license"),
                            "acquisition_date": record.get("download_date") or record.get("fetched_at_utc"),
                            "language": record.get("language"),
                            "processing_status": "split_assigned",
                        }
                        line = json.dumps(record, ensure_ascii=False) + "\n"
                        if assigned == "val":
                            val_h.write(line)
                            new_val += 1
                        elif assigned == "test" and test_handle is not None:
                            test_handle.write(line)
                            new_test += 1
                        else:
                            train_h.write(line)
                            new_train += 1
                            assigned = "train"

                        pending_batch.append((h, assigned, doc_meta))
                        if len(pending_batch) >= 2000:
                            ledger.add_batch(pending_batch, reject_cross_split=True)
                            pending_batch.clear()
                if pending_batch:
                    ledger.add_batch(pending_batch, reject_cross_split=True)
                    pending_batch.clear()
            finally:
                if test_handle is not None:
                    test_handle.close()

            counts_after = ledger.split_counts()
            total_train = counts_after["train"]
            total_val = counts_after["val"]
            total_test = counts_after["test"]
            if total_train == 0 or total_val == 0:
                raise DataImportError(
                    f"Document-level split produced an empty split (train={total_train}, val={total_val})."
                )

            result: Dict[str, Any] = {
                "train_path": str(train_path),
                "val_path": str(val_path),
                "train_documents": total_train,
                "val_documents": total_val,
                "new_train_documents": new_train,
                "new_val_documents": new_val,
                "seed": seed,
                "val_fraction": val_fraction,
                "test_fraction": test_fraction,
                "overlap_documents": 0,
                "split_ledger_path": str(ledger_file),
            }
            if test_fraction > 0.0 or total_test > 0:
                result["test_path"] = str(test_path)
                result["test_documents"] = total_test
                result["new_test_documents"] = new_test
            return result

    # First pass: collect compact (line_idx, hash) pairs only (no full text kept in RAM).
    doc_entries: List[Tuple[int, bytes]] = []
    for idx, record in enumerate(iter_jsonl_records(input_jsonl)):
        text = record.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        doc_entries.append((idx, _normalize_for_exact_hash(text)))

    if len(doc_entries) < 2:
        raise DataImportError(
            f"Need at least 2 documents for document-level train/val split, found {len(doc_entries)}."
        )

    indices = [idx for idx, _ in doc_entries]
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(len(indices) * val_fraction)))
    if val_count >= len(indices):
        val_count = 1
    test_count = 0
    if test_fraction > 0.0 and len(indices) >= 3:
        test_count = max(1, int(round(len(indices) * test_fraction)))
        if val_count + test_count >= len(indices):
            test_count = max(0, len(indices) - val_count - 1)
    val_indices: Set[int] = set(indices[-val_count:])
    test_indices: Set[int] = (
        set(indices[-(val_count + test_count) : -val_count]) if test_count > 0 else set()
    )

    # Assign identical normalized hashes to the same split to prevent duplicate leakage.
    hash_to_split: Dict[bytes, str] = {}
    for idx, h in doc_entries:
        if h not in hash_to_split:
            if idx in val_indices:
                hash_to_split[h] = "val"
            elif idx in test_indices:
                hash_to_split[h] = "test"
            else:
                hash_to_split[h] = "train"

    train_count = 0
    val_count_actual = 0
    test_count_actual = 0
    train_hashes: Set[bytes] = set()
    val_hashes: Set[bytes] = set()
    test_hashes: Set[bytes] = set()

    test_h = test_path.open("w", encoding="utf-8") if test_fraction > 0.0 else None
    try:
        with (
            train_path.open("w", encoding="utf-8") as train_h,
            val_path.open("w", encoding="utf-8") as val_h,
        ):
            for record in iter_jsonl_records(input_jsonl):
                text = record.get("text", "")
                if not isinstance(text, str) or not text.strip():
                    continue
                h = _normalize_for_exact_hash(text)
                assigned = hash_to_split[h]
                line = json.dumps(record, ensure_ascii=False) + "\n"
                if assigned == "val":
                    val_h.write(line)
                    val_hashes.add(h)
                    val_count_actual += 1
                elif assigned == "test" and test_h is not None:
                    test_h.write(line)
                    test_hashes.add(h)
                    test_count_actual += 1
                else:
                    train_h.write(line)
                    train_hashes.add(h)
                    train_count += 1
    finally:
        if test_h is not None:
            test_h.close()

    # Ensure neither train nor val split is empty if all documents had identical hash.
    if train_count == 0 or val_count_actual == 0:
        raise DataImportError(
            f"Document-level split produced an empty split (train={train_count}, val={val_count_actual}). "
            "Run deduplication or add more distinct documents."
        )

    overlap = (
        len(train_hashes & val_hashes)
        + len(train_hashes & test_hashes)
        + len(val_hashes & test_hashes)
    )
    if overlap != 0:
        raise DataImportError(f"Split leakage detected: {overlap} shared document hashes.")

    if preserve_existing:
        for suffix in ("", "-wal", "-shm"):
            Path(str(ledger_file) + suffix).unlink(missing_ok=True)
        with SQLiteHashLedger(ledger_file) as ledger:
            batch: List[Tuple[bytes, str, Optional[Dict[str, Any]]]] = []
            for h_val in train_hashes:
                batch.append((h_val, "train", None))
            for h_val in val_hashes:
                batch.append((h_val, "val", None))
            for h_val in test_hashes:
                batch.append((h_val, "test", None))
            if batch:
                ledger.add_batch(batch, reject_cross_split=True)

    out_payload: Dict[str, Any] = {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_documents": train_count,
        "val_documents": val_count_actual,
        "new_train_documents": train_count,
        "new_val_documents": val_count_actual,
        "seed": seed,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "overlap_documents": overlap,
    }
    if preserve_existing:
        out_payload["split_ledger_path"] = str(ledger_file)
    if test_fraction > 0.0:
        out_payload["test_path"] = str(test_path)
        out_payload["test_documents"] = test_count_actual
        out_payload["new_test_documents"] = test_count_actual
    return out_payload


def encode_jsonl_to_jsonl(
    input_jsonl: Union[str, Path],
    output_jsonl: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    add_bos: bool = True,
    add_eos: bool = True,
) -> Dict[str, Any]:
    """Stream-encode documents to token-ID JSONL and collect encoding stats."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    doc_count = 0
    total_tokens = 0

    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in iter_jsonl_records(input_jsonl):
            text = record.get("text", "")
            if not isinstance(text, str) or not text:
                continue
            token_ids = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
            doc_count += 1
            total_tokens += len(token_ids)
            out_rec = {
                "doc_id": record.get("doc_id"),
                "source": record.get("source"),
                "token_ids": token_ids,
            }
            handle.write(json.dumps(out_rec) + "\n")

    tmp_path.replace(out_path)
    return {
        "output_path": str(out_path),
        "document_count": doc_count,
        "total_tokens": total_tokens,
        "vocab_size": tokenizer.vocab_size,
        "byte_fallback": tokenizer.byte_fallback,
    }


def build_shards_from_doc_jsonl(
    input_jsonl: Union[str, Path],
    tokenizer: BrainstineTokenizer,
    output_dir: Union[str, Path],
    tokens_per_shard: int = 100_000,
    val_fraction: float = 0.1,
    seed: int = 42,
    registry: Optional[DatasetRegistry] = None,
    max_buffer_tokens: Optional[int] = None,
    resume: bool = False,
    overwrite: bool = False,
    deduplicate: Optional[bool] = None,
    disk_safety_margin: float = DEFAULT_DISK_SAFETY_MARGIN,
    min_free_disk_bytes: int = 0,
    test_fraction: float = 0.0,
    ledger_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Split JSONL documents reproducibly and emit verified binary shards + manifests."""
    out_dir = Path(output_dir)
    splits_dir = out_dir / "splits"
    preserve_splits = bool(resume and not overwrite)
    split_info = split_documents_jsonl(
        input_jsonl=input_jsonl,
        output_dir=splits_dir,
        val_fraction=val_fraction,
        seed=seed,
        preserve_existing=preserve_splits,
        test_fraction=test_fraction,
    )

    sources_seen: Set[str] = set()
    licenses_seen: Set[str] = set()
    provenance_counts: Counter[str] = Counter()
    retrieval_dates: Set[str] = set()
    processing_stages: Set[str] = set()
    for rec in iter_jsonl_records(input_jsonl):
        if rec.get("source"):
            sources_seen.add(str(rec["source"]))
        if rec.get("license"):
            licenses_seen.add(
                validate_license(
                    str(rec["license"]),
                    source_name=str(rec.get("source", "")),
                    attribution=rec.get("attribution"),
                    source_url=rec.get("source_url"),
                    require_attribution=str(rec["license"]).strip() in ATTRIBUTION_REQUIRED_LICENSES,
                )
            )
        if rec.get("download_date"):
            retrieval_dates.add(str(rec["download_date"]))
        if rec.get("provenance_status"):
            provenance_counts[str(rec["provenance_status"])] += 1
        elif rec.get("source_url"):
            provenance_counts[classify_provenance_status(str(rec["source_url"]))] += 1
        for evt in rec.get("processing_history") or []:
            if isinstance(evt, dict) and evt.get("stage"):
                processing_stages.add(str(evt["stage"]))

    source_metadata: List[Dict[str, Any]] = []
    if registry is not None:
        for name in sorted(sources_seen):
            if name in registry.sources:
                source_metadata.append(registry.sources[name].to_dict())

    dataset_meta: Dict[str, Any] = {
        "sources": sorted(sources_seen),
        "licenses": sorted(licenses_seen),
        "retrieval_dates": sorted(retrieval_dates),
        "provenance_breakdown": dict(sorted(provenance_counts.items())),
        "processing_history": sorted(processing_stages | {"shard"}),
        "source_details": source_metadata,
        "split_seed": seed,
        "val_fraction": val_fraction,
        "overlap_documents": split_info["overlap_documents"],
    }
    if test_fraction > 0.0:
        dataset_meta["test_fraction"] = test_fraction

    resolved_dedup = bool(resume) if deduplicate is None else bool(deduplicate)
    test_gen = (
        iter_jsonl_records(split_info["test_path"])
        if split_info.get("test_path") and Path(split_info["test_path"]).is_file()
        else None
    )
    manifest_path = prepare_sharded_dataset_from_splits(
        train_texts=iter_jsonl_records(split_info["train_path"]),
        val_texts=iter_jsonl_records(split_info["val_path"]),
        test_texts=test_gen,
        tokenizer=tokenizer,
        output_dir=out_dir,
        tokens_per_shard=tokens_per_shard,
        add_bos=True,
        add_eos=True,
        dataset_metadata=dataset_meta,
        max_buffer_tokens=max_buffer_tokens,
        resume=resume,
        overwrite=overwrite,
        deduplicate=resolved_dedup,
        disk_safety_margin=disk_safety_margin,
        min_free_disk_bytes=min_free_disk_bytes,
        ledger_path=ledger_path,
    )
    return {**split_info, "manifest_path": str(manifest_path), "dataset_metadata": dataset_meta}
