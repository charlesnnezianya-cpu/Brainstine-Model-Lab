"""Persistent, disk-backed exact SHA-256 deduplication and provenance ledger.

Uses Python's built-in ``sqlite3`` in WAL mode with indexed SHA-256 primary keys
so multi-million-document corpora never require loading the full hash set into RAM.
Guarantees:
- Exact SHA-256 duplicate detection across runs and restarts.
- Strict cross-split isolation (a normalized document hash can belong to at most
  one split: ``train``, ``val``, or ``test``).
- Transactional, crash-safe batch commits with automatic rollback on failure.
- Idempotent backward-compatible migration from legacy ``.committed_hashes_{split}.hex``
  files without losing previously committed hashes.
- Optional document-level provenance metadata recording.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

VALID_LEDGER_SPLITS: Tuple[str, ...] = ("train", "val", "test")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS doc_hashes (
    hash BLOB PRIMARY KEY,
    split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    doc_id TEXT,
    source TEXT,
    source_url TEXT,
    license TEXT,
    acquisition_date TEXT,
    language TEXT,
    token_count INTEGER,
    processing_status TEXT,
    committed_at_utc TEXT NOT NULL
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_doc_hashes_split ON doc_hashes(split);

CREATE TABLE IF NOT EXISTS ledger_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS migrated_files (
    filename TEXT PRIMARY KEY,
    hashes_imported INTEGER NOT NULL,
    migrated_at_utc TEXT NOT NULL
);
"""


class DedupLedgerError(RuntimeError):
    """Raised when the persistent deduplication ledger encounters a conflict or error."""


class SplitLeakageError(DedupLedgerError):
    """Raised when a document hash is registered to conflicting dataset splits."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_doc_sha256_bytes(text: str) -> bytes:
    """Compute canonical whitespace-normalized SHA-256 digest (32 bytes)."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).digest()


def _coerce_digest_bytes(digest: Union[bytes, bytearray, str]) -> bytes:
    if isinstance(digest, (bytes, bytearray)):
        raw = bytes(digest)
        if len(raw) != 32:
            raise DedupLedgerError(f"Expected 32-byte SHA-256 digest, got {len(raw)} bytes.")
        return raw
    if isinstance(digest, str):
        cleaned = digest.strip().lower()
        if len(cleaned) != 64:
            raise DedupLedgerError(f"Expected 64-char hex SHA-256 digest, got length {len(cleaned)}.")
        try:
            return bytes.fromhex(cleaned)
        except ValueError as exc:
            raise DedupLedgerError(f"Invalid hex SHA-256 digest: {cleaned!r}") from exc
    raise DedupLedgerError(f"Unsupported digest type: {type(digest).__name__}.")


class SQLiteHashLedger:
    """Transactional disk-backed exact SHA-256 ledger enforcing split isolation."""

    def __init__(
        self,
        db_path: Union[str, Path],
        cache_size_kib: int = 16_384,
        busy_timeout_ms: int = 15_000,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=busy_timeout_ms / 1000.0,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK control.
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute(f"PRAGMA cache_size=-{max(1024, int(cache_size_kib))};")
        self._conn.execute("PRAGMA temp_store=FILE;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA_SQL)
        self._closed = False

    def __enter__(self) -> "SQLiteHashLedger":
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._conn.close()
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise DedupLedgerError("SQLiteHashLedger is closed.")

    def get_split(self, digest: Union[bytes, str]) -> Optional[str]:
        """Return the split name registered for ``digest``, or ``None`` if unseen."""
        self._ensure_open()
        raw = _coerce_digest_bytes(digest)
        row = self._conn.execute(
            "SELECT split FROM doc_hashes WHERE hash = ?",
            (raw,),
        ).fetchone()
        return str(row[0]) if row is not None else None

    def contains(self, digest: Union[bytes, str], split: Optional[str] = None) -> bool:
        """Check whether ``digest`` exists (globally or specifically in ``split``)."""
        existing = self.get_split(digest)
        if existing is None:
            return False
        if split is not None:
            return existing == split
        return True

    def contains_text(self, text: str, split: Optional[str] = None) -> bool:
        return self.contains(normalize_doc_sha256_bytes(text), split=split)

    def count(self, split: Optional[str] = None) -> int:
        self._ensure_open()
        if split is not None:
            if split not in VALID_LEDGER_SPLITS:
                raise DedupLedgerError(f"Invalid split {split!r}; expected one of {VALID_LEDGER_SPLITS}.")
            row = self._conn.execute(
                "SELECT COUNT(*) FROM doc_hashes WHERE split = ?",
                (split,),
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM doc_hashes").fetchone()
        return int(row[0]) if row else 0

    def split_counts(self) -> Dict[str, int]:
        self._ensure_open()
        counts = {sp: 0 for sp in VALID_LEDGER_SPLITS}
        for sp, cnt in self._conn.execute("SELECT split, COUNT(*) FROM doc_hashes GROUP BY split"):
            if sp in counts:
                counts[sp] = int(cnt)
        return counts

    def add_batch(
        self,
        entries: Iterable[Tuple[Union[bytes, str], str, Optional[Dict[str, Any]]]],
        reject_cross_split: bool = True,
    ) -> Tuple[int, int]:
        """Transactionally insert ``(digest, split, optional_metadata)`` entries.

        Returns ``(inserted_count, skipped_duplicate_count)``. Rolls back the entire
        transaction if any error or cross-split leakage conflict occurs.
        """
        self._ensure_open()
        inserted = 0
        skipped = 0
        ts = _utc_now_iso()

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            for raw_digest, split, meta in entries:
                if split not in VALID_LEDGER_SPLITS:
                    raise DedupLedgerError(
                        f"Invalid split {split!r}; expected one of {VALID_LEDGER_SPLITS}."
                    )
                digest = _coerce_digest_bytes(raw_digest)
                existing_row = self._conn.execute(
                    "SELECT split FROM doc_hashes WHERE hash = ?",
                    (digest,),
                ).fetchone()
                if existing_row is not None:
                    existing_split = str(existing_row[0])
                    if reject_cross_split and existing_split != split:
                        raise SplitLeakageError(
                            f"Cross-split duplicate detected for hash {digest.hex()[:16]}...: "
                            f"already committed to {existing_split!r}, attempted {split!r}."
                        )
                    skipped += 1
                    continue

                m = meta or {}
                self._conn.execute(
                    """
                    INSERT INTO doc_hashes (
                        hash, split, doc_id, source, source_url, license,
                        acquisition_date, language, token_count, processing_status,
                        committed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        digest,
                        split,
                        str(m["doc_id"]) if m.get("doc_id") is not None else None,
                        str(m["source"]) if m.get("source") is not None else None,
                        str(m["source_url"]) if m.get("source_url") is not None else None,
                        str(m["license"]) if m.get("license") is not None else None,
                        str(m["acquisition_date"]) if m.get("acquisition_date") is not None else None,
                        str(m["language"]) if m.get("language") is not None else None,
                        int(m["token_count"]) if m.get("token_count") is not None else None,
                        str(m["processing_status"]) if m.get("processing_status") is not None else "committed",
                        ts,
                    ),
                )
                inserted += 1
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
        return inserted, skipped

    def add_hashes(
        self,
        digests: Iterable[Union[bytes, str]],
        split: str,
        reject_cross_split: bool = True,
    ) -> Tuple[int, int]:
        """Convenience transactional batch insert for bare hashes assigned to ``split``."""
        return self.add_batch(
            ((d, split, None) for d in digests),
            reject_cross_split=reject_cross_split,
        )

    def migrate_hex_ledger(
        self,
        hex_path: Union[str, Path],
        split: str,
        batch_size: int = 5000,
    ) -> int:
        """Idempotently import a legacy ``.committed_hashes_{split}.hex`` file into SQLite.

        Never deletes or modifies the legacy file. Safe to call repeatedly across restarts.
        Returns the number of newly inserted hashes from this migration call.
        """
        self._ensure_open()
        if split not in VALID_LEDGER_SPLITS:
            raise DedupLedgerError(f"Invalid split {split!r}; expected one of {VALID_LEDGER_SPLITS}.")
        path = Path(hex_path)
        if not path.is_file():
            return 0

        already = self._conn.execute(
            "SELECT hashes_imported FROM migrated_files WHERE filename = ?",
            (path.name,),
        ).fetchone()
        if already is not None:
            return 0

        total_inserted = 0
        chunk: List[Tuple[bytes, str, Optional[Dict[str, Any]]]] = []
        ts = _utc_now_iso()

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    s = line.strip()
                    if len(s) != 64:
                        continue
                    try:
                        raw = bytes.fromhex(s)
                    except ValueError:
                        continue
                    chunk.append((raw, split, {"processing_status": "migrated_hex"}))
                    if len(chunk) >= batch_size:
                        total_inserted += self._insert_in_tx(chunk)
                        chunk.clear()
            if chunk:
                total_inserted += self._insert_in_tx(chunk)
                chunk.clear()

            self._conn.execute(
                "INSERT OR REPLACE INTO migrated_files (filename, hashes_imported, migrated_at_utc) VALUES (?, ?, ?)",
                (path.name, total_inserted, ts),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
        return total_inserted

    def _insert_in_tx(
        self,
        chunk: Sequence[Tuple[bytes, str, Optional[Dict[str, Any]]]],
    ) -> int:
        inserted = 0
        ts = _utc_now_iso()
        for raw, split, meta in chunk:
            existing = self._conn.execute(
                "SELECT split FROM doc_hashes WHERE hash = ?",
                (raw,),
            ).fetchone()
            if existing is not None:
                existing_split = str(existing[0])
                if existing_split != split:
                    raise SplitLeakageError(
                        f"Migration conflict for hash {raw.hex()[:16]}...: "
                        f"ledger has {existing_split!r}, hex file assigns {split!r}."
                    )
                continue
            status = str((meta or {}).get("processing_status") or "committed")
            self._conn.execute(
                """
                INSERT INTO doc_hashes (hash, split, processing_status, committed_at_utc)
                VALUES (?, ?, ?, ?)
                """,
                (raw, split, status, ts),
            )
            inserted += 1
        return inserted

    def set_meta(self, key: str, value: str) -> None:
        self._ensure_open()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO ledger_meta (key, value) VALUES (?, ?)",
                (str(key), str(value)),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        self._ensure_open()
        row = self._conn.execute("SELECT value FROM ledger_meta WHERE key = ?", (str(key),)).fetchone()
        return str(row[0]) if row is not None else default

    def disk_size_bytes(self) -> int:
        """Return total on-disk bytes occupied by the SQLite DB plus WAL/SHM sidecars."""
        total = 0
        for candidate in (
            self.db_path,
            Path(str(self.db_path) + "-wal"),
            Path(str(self.db_path) + "-shm"),
        ):
            if candidate.is_file():
                total += candidate.stat().st_size
        return total

    def verify_integrity(self) -> Dict[str, Any]:
        """Run SQLite integrity check and return split counts and storage footprint."""
        self._ensure_open()
        row = self._conn.execute("PRAGMA integrity_check;").fetchone()
        ok = row is not None and str(row[0]).lower() == "ok"
        counts = self.split_counts()
        return {
            "db_path": str(self.db_path),
            "integrity_ok": ok,
            "integrity_message": str(row[0]) if row is not None else "unknown",
            "total_hashes": sum(counts.values()),
            "split_counts": counts,
            "disk_size_bytes": self.disk_size_bytes(),
        }
