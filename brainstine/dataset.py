"""Memory-mapped binary shard dataset utilities for Brainstine Model Lab.

Reads tokenized datasets directly from disk via ``mmap`` without loading the
entire corpus into RAM. Uses only the Python standard library + PyTorch so it
works cleanly in minimal CPU environments and Google Colab without extra packages.

Binary shard layout (little-endian, 28-byte header):
- bytes  0..7 : Magic bytes ``b"BSTNSHD1"``
- bytes  8..11: ``format_version`` (uint32, currently ``1``)
- bytes 12..15: ``dtype_code`` (uint32: ``2`` = uint16, ``4`` = uint32)
- bytes 16..23: ``num_tokens`` (uint64)
- bytes 24..27: ``vocab_size`` (uint32)
- bytes 28..  : Contiguous little-endian token IDs
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import shutil
import struct
import sys
from typing import TYPE_CHECKING, Any, BinaryIO, Counter as TypingCounter, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union

if TYPE_CHECKING:
    import torch
    from .training import PreparedBatch

from .dedup_store import SQLiteHashLedger, SplitLeakageError, normalize_doc_sha256_bytes
from .tokenizer import BrainstineTokenizer

SHARD_MAGIC = b"BSTNSHD1"
SHARD_FORMAT_VERSION = 1
_HEADER_STRUCT = struct.Struct("<8sIIQI")
HEADER_SIZE = _HEADER_STRUCT.size  # 28 bytes
MANIFEST_FORMAT_VERSION = 1

_DTYPE_CODE_UINT16 = 2
_DTYPE_CODE_UINT32 = 4

DEFAULT_MAX_BUFFER_TOKENS: int = 65_536
DEFAULT_DISK_SAFETY_MARGIN: float = 1.5


class DatasetError(ValueError):
    """Raised when a binary token shard or dataset manifest is missing, corrupt, or incompatible."""


class ShardConflictError(DatasetError):
    """Raised when existing shards or manifests conflict with expected state or fail verification."""


class InsufficientDiskSpaceError(DatasetError):
    """Raised when free disk space is below the required write size plus safety margin."""


@dataclass
class ShardMetadata:
    """Header metadata read from a single binary token shard."""

    path: Path
    format_version: int
    dtype_code: int
    itemsize: int
    num_tokens: int
    vocab_size: int
    sha256: Optional[str] = None


def compute_file_sha256(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest for a file without loading it into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _select_dtype_code(vocab_size: int, dtype: Optional[str] = None) -> Tuple[int, str]:
    if dtype is None:
        if vocab_size <= 65536:
            return _DTYPE_CODE_UINT16, "H"
        return _DTYPE_CODE_UINT32, "I"
    normalized = dtype.lower()
    if normalized == "uint16":
        if vocab_size > 65536:
            raise DatasetError(
                f"Cannot store vocab_size={vocab_size} in uint16 shard (max 65536)."
            )
        return _DTYPE_CODE_UINT16, "H"
    if normalized == "uint32":
        return _DTYPE_CODE_UINT32, "I"
    raise DatasetError(f"Unsupported shard dtype {dtype!r}; expected 'uint16' or 'uint32'.")


def _array_type_for_code(dtype_code: int) -> Tuple[str, int]:
    if dtype_code == _DTYPE_CODE_UINT16:
        return "H", 2
    if dtype_code == _DTYPE_CODE_UINT32:
        return "I", 4
    raise DatasetError(f"Unsupported shard dtype_code={dtype_code}.")


def write_token_shard(
    path: Union[str, Path],
    token_ids: Sequence[int],
    vocab_size: int,
    dtype: Optional[str] = None,
) -> ShardMetadata:
    """Atomically write token IDs to a self-describing binary shard file."""
    if vocab_size <= 0:
        raise DatasetError(f"vocab_size must be positive, got {vocab_size}.")

    dtype_code, typecode = _select_dtype_code(vocab_size, dtype=dtype)
    buf = array(typecode)
    for idx, raw_id in enumerate(token_ids):
        tok = int(raw_id)
        if tok < 0 or tok >= vocab_size:
            raise DatasetError(
                f"Token ID {tok} at offset {idx} is out of range [0, {vocab_size})."
            )
        buf.append(tok)

    if sys.byteorder != "little":
        buf.byteswap()

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    header = _HEADER_STRUCT.pack(
        SHARD_MAGIC,
        SHARD_FORMAT_VERSION,
        dtype_code,
        len(buf),
        vocab_size,
    )
    with tmp_path.open("wb") as handle:
        handle.write(header)
        buf.tofile(handle)
    tmp_path.replace(target)

    return ShardMetadata(
        path=target,
        format_version=SHARD_FORMAT_VERSION,
        dtype_code=dtype_code,
        itemsize=buf.itemsize,
        num_tokens=len(buf),
        vocab_size=vocab_size,
        sha256=compute_file_sha256(target),
    )


def read_shard_metadata(path: Union[str, Path]) -> ShardMetadata:
    """Validate a binary shard's header and file size and return metadata."""
    shard_path = Path(path)
    if not shard_path.is_file():
        raise DatasetError(f"Dataset shard not found: {shard_path}")

    file_size = shard_path.stat().st_size
    if file_size < HEADER_SIZE:
        raise DatasetError(
            f"Corrupt shard {shard_path}: file size ({file_size} bytes) is smaller than header ({HEADER_SIZE} bytes)."
        )

    with shard_path.open("rb") as handle:
        raw_header = handle.read(HEADER_SIZE)

    magic, version, dtype_code, num_tokens, vocab_size = _HEADER_STRUCT.unpack(raw_header)
    if magic != SHARD_MAGIC:
        raise DatasetError(
            f"Corrupt or unrecognized shard {shard_path}: bad magic bytes {magic!r}."
        )
    if version != SHARD_FORMAT_VERSION:
        raise DatasetError(
            f"Unsupported shard format_version={version} in {shard_path} (expected {SHARD_FORMAT_VERSION})."
        )
    _, itemsize = _array_type_for_code(dtype_code)
    if vocab_size <= 0:
        raise DatasetError(f"Invalid vocab_size={vocab_size} in shard {shard_path}.")

    expected_size = HEADER_SIZE + (num_tokens * itemsize)
    if file_size != expected_size:
        raise DatasetError(
            f"Corrupt or truncated shard {shard_path}: expected {expected_size} bytes "
            f"for {num_tokens} tokens, found {file_size} bytes."
        )

    return ShardMetadata(
        path=shard_path,
        format_version=version,
        dtype_code=dtype_code,
        itemsize=itemsize,
        num_tokens=int(num_tokens),
        vocab_size=int(vocab_size),
    )


class _MappedShard:
    """Read-only memory-mapped view over a validated binary token shard."""

    def __init__(self, metadata: ShardMetadata) -> None:
        self.metadata = metadata
        self.typecode, self.itemsize = _array_type_for_code(metadata.dtype_code)
        self._file = metadata.path.open("rb")
        self._mmap: Optional[mmap.mmap] = None
        if metadata.num_tokens > 0:
            self._mmap = mmap.mmap(self._file.fileno(), length=0, access=mmap.ACCESS_READ)

    def read_slice(self, start: int, end: int) -> List[int]:
        """Read ``[start, end)`` token IDs from the mmap without loading the whole file."""
        if start < 0 or end > self.metadata.num_tokens or start > end:
            raise DatasetError(
                f"Invalid slice [{start}, {end}) for shard {self.metadata.path} "
                f"with {self.metadata.num_tokens} tokens."
            )
        if start == end:
            return []
        assert self._mmap is not None
        byte_start = HEADER_SIZE + start * self.itemsize
        byte_end = HEADER_SIZE + end * self.itemsize
        raw = self._mmap[byte_start:byte_end]
        values = array(self.typecode)
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        out = values.tolist()
        vocab_size = self.metadata.vocab_size
        for tok in out:
            if tok >= vocab_size:
                raise DatasetError(
                    f"Corrupt token ID {tok} >= vocab_size={vocab_size} in {self.metadata.path}."
                )
        return out

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if not self._file.closed:
            self._file.close()


class ShardedTokenDataset:
    """Memory-mapped tokenized dataset spanning multiple binary shards.

    Reads arbitrary windows transparently across shard boundaries without
    loading the full dataset into RAM or silently skipping tokens.
    """

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        split: str = "train",
        seq_len: int = 256,
        expected_vocab_size: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise DatasetError(f"split must be 'train', 'val', or 'test', got {split!r}.")
        if seq_len <= 0:
            raise DatasetError(f"seq_len must be positive, got {seq_len}.")

        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.seq_len = seq_len

        manifest_path = self.dataset_dir / "manifest.json"
        if not manifest_path.is_file():
            raise DatasetError(f"Dataset manifest not found: {manifest_path}")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"Corrupt dataset manifest {manifest_path}: {exc}") from exc

        if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
            raise DatasetError(
                f"Unsupported manifest format_version={manifest.get('format_version')!r} "
                f"in {manifest_path} (expected {MANIFEST_FORMAT_VERSION})."
            )

        manifest_vocab = int(manifest.get("vocab_size", 0))
        if manifest_vocab <= 0:
            raise DatasetError(f"Invalid vocab_size={manifest_vocab} in {manifest_path}.")
        if expected_vocab_size is not None and manifest_vocab != expected_vocab_size:
            raise DatasetError(
                f"Dataset vocab_size ({manifest_vocab}) does not match expected "
                f"vocab_size ({expected_vocab_size})."
            )

        self.vocab_size = manifest_vocab
        self.pad_token_id = (
            int(manifest.get("pad_token_id", 0)) if pad_token_id is None else int(pad_token_id)
        )
        self.bos_token_id = int(manifest.get("bos_token_id", 2))
        self.eos_token_id = int(manifest.get("eos_token_id", 3))
        self.manifest = manifest

        split_entries = manifest.get("splits", {}).get(split)
        if not isinstance(split_entries, list) or not split_entries:
            raise DatasetError(f"Dataset manifest {manifest_path} has no shards for split={split!r}.")

        self._shards: List[_MappedShard] = []
        self._offsets: List[int] = [0]
        total = 0

        try:
            for entry in split_entries:
                rel_name = entry["filename"]
                shard_path = self.dataset_dir / rel_name
                meta = read_shard_metadata(shard_path)
                if meta.vocab_size != self.vocab_size:
                    raise DatasetError(
                        f"Shard {shard_path} vocab_size={meta.vocab_size} does not match "
                        f"manifest vocab_size={self.vocab_size}."
                    )
                expected_count = int(entry["num_tokens"])
                if meta.num_tokens != expected_count:
                    raise DatasetError(
                        f"Shard {shard_path} token count ({meta.num_tokens}) does not match "
                        f"manifest ({expected_count})."
                    )
                self._shards.append(_MappedShard(meta))
                total += meta.num_tokens
                self._offsets.append(total)
        except Exception:
            self.close()
            raise

        self.num_tokens = total
        if self.num_tokens < 2:
            self.close()
            raise DatasetError(
                f"Split {split!r} in {self.dataset_dir} has only {self.num_tokens} tokens; "
                "need at least 2 tokens for next-token prediction."
            )

        # Each full sequence requires (seq_len + 1) tokens to shift input/target by 1.
        self.stride = seq_len + 1
        self.num_full_sequences = self.num_tokens // self.stride
        self.remainder_tokens = self.num_tokens % self.stride

    def __enter__(self) -> "ShardedTokenDataset":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        for shard in getattr(self, "_shards", []):
            shard.close()

    def __del__(self) -> None:
        self.close()

    def _locate_shard(self, token_index: int) -> int:
        # Linear scan is fast for typical shard counts; binary search handles thousands.
        lo, hi = 0, len(self._shards) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._offsets[mid] <= token_index < self._offsets[mid + 1]:
                return mid
            if token_index < self._offsets[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        raise DatasetError(f"Token index {token_index} out of bounds [0, {self.num_tokens}).")

    def read_tokens(self, start: int, end: int) -> List[int]:
        """Read ``[start, end)`` tokens seamlessly across shard boundaries."""
        if start < 0 or end > self.num_tokens or start > end:
            raise DatasetError(
                f"Invalid token range [{start}, {end}) for dataset length {self.num_tokens}."
            )
        if start == end:
            return []

        result: List[int] = []
        cursor = start
        shard_idx = self._locate_shard(cursor)
        while cursor < end:
            shard_start = self._offsets[shard_idx]
            shard_end = self._offsets[shard_idx + 1]
            local_start = cursor - shard_start
            local_end = min(end, shard_end) - shard_start
            result.extend(self._shards[shard_idx].read_slice(local_start, local_end))
            cursor += local_end - local_start
            shard_idx += 1
        return result

    def get_sequence(self, index: int) -> List[int]:
        """Return full sequence ``index`` containing ``seq_len + 1`` tokens."""
        if index < 0 or index >= self.num_full_sequences:
            raise IndexError(
                f"Sequence index {index} out of range for {self.num_full_sequences} full sequences."
            )
        start = index * self.stride
        return self.read_tokens(start, start + self.stride)

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 42,
        include_remainder: bool = True,
        device: Optional[Union[str, torch.device]] = None,
        mask_cross_document_targets: bool = False,
    ) -> Iterator[PreparedBatch]:
        """Yield shifted :class:`PreparedBatch` objects without silently dropping data.

        When ``include_remainder=True`` (default), any trailing slice of length
        ``>= 2`` shorter than ``seq_len + 1`` is included as a padded sequence
        so no usable token pairs are silently skipped.
        """
        if batch_size <= 0:
            raise DatasetError(f"batch_size must be positive, got {batch_size}.")
        from .training import prepare_causal_lm_batch

        indices = list(range(self.num_full_sequences))
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(indices)

        pending: List[List[int]] = []
        for idx in indices:
            pending.append(self.get_sequence(idx))
            if len(pending) == batch_size:
                yield prepare_causal_lm_batch(
                    pending,
                    pad_token_id=self.pad_token_id,
                    max_seq_len=self.seq_len,
                    device=device,
                    eos_token_id=self.eos_token_id,
                    mask_cross_document_targets=mask_cross_document_targets,
                )
                pending = []

        if include_remainder and self.remainder_tokens >= 2:
            tail_start = self.num_full_sequences * self.stride
            pending.append(self.read_tokens(tail_start, self.num_tokens))

        if pending:
            yield prepare_causal_lm_batch(
                pending,
                pad_token_id=self.pad_token_id,
                max_seq_len=self.seq_len,
                device=device,
                eos_token_id=self.eos_token_id,
                mask_cross_document_targets=mask_cross_document_targets,
            )


def _write_split_shards(
    output_dir: Path,
    split: str,
    tokens: Sequence[int],
    vocab_size: int,
    tokens_per_shard: int,
) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []
    if not tokens:
        return entries
    shard_num = 0
    for start in range(0, len(tokens), tokens_per_shard):
        chunk = tokens[start : start + tokens_per_shard]
        filename = f"{split}_{shard_num:04d}.bin"
        meta = write_token_shard(output_dir / filename, chunk, vocab_size=vocab_size)
        entries.append(
            {
                "filename": filename,
                "num_tokens": meta.num_tokens,
                "dtype_code": meta.dtype_code,
                "sha256": meta.sha256,
            }
        )
        shard_num += 1
    return entries


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return path


def get_available_disk_bytes(path: Union[str, Path]) -> int:
    """Return available free bytes on the filesystem containing ``path``."""
    target = Path(path)
    check_path = target if target.exists() else target.parent
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent
    return int(shutil.disk_usage(check_path).free)


def check_disk_space_for_write(
    target_dir: Union[str, Path],
    required_bytes: int,
    safety_margin: float = DEFAULT_DISK_SAFETY_MARGIN,
    min_free_bytes: int = 0,
) -> Tuple[int, int]:
    """Verify sufficient disk space is available for a write with a safety margin.

    Returns ``(available_bytes, required_with_margin_bytes)`` or raises
    ``InsufficientDiskSpaceError``.
    """
    if safety_margin < 1.0:
        raise DatasetError(f"safety_margin must be >= 1.0, got {safety_margin}.")
    if min_free_bytes < 0:
        raise DatasetError(f"min_free_bytes must be >= 0, got {min_free_bytes}.")
    available = get_available_disk_bytes(target_dir)
    required_total = int(math.ceil(max(0, required_bytes) * safety_margin)) + int(min_free_bytes)
    if available < required_total:
        raise InsufficientDiskSpaceError(
            f"Insufficient free disk space in {target_dir}: need at least {required_total:,} bytes "
            f"({required_bytes:,} bytes * {safety_margin:.2f} margin + {min_free_bytes:,} min free), "
            f"only {available:,} bytes available."
        )
    return available, required_total


def _normalize_doc_hash(text: str) -> bytes:
    return normalize_doc_sha256_bytes(text)


def _build_tokenizer_metadata_dict(tokenizer: BrainstineTokenizer) -> Dict[str, Any]:
    return {
        "vocab_size": tokenizer.vocab_size,
        "max_vocab_size": tokenizer.max_vocab_size,
        "byte_fallback": tokenizer.byte_fallback,
        "format_version": getattr(tokenizer, "format_version", 2 if tokenizer.byte_fallback else 1),
        "special_tokens": dict(getattr(tokenizer, "special_tokens", {})),
        "vocab_sha256": getattr(tokenizer, "vocab_sha256", None),
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token_id": tokenizer.unk_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "system_token_id": getattr(tokenizer, "system_token_id", None),
        "user_token_id": getattr(tokenizer, "user_token_id", None),
        "assistant_token_id": getattr(tokenizer, "assistant_token_id", None),
        "end_turn_token_id": getattr(tokenizer, "end_turn_token_id", None),
    }


@dataclass
class _SplitStreamState:
    """Mutable per-split streaming buffer and committed shard tracking."""

    split: str
    typecode: str
    completed_shards: List[Dict[str, Any]]
    committed_tokens: int = 0
    committed_docs: int = 0
    partial_doc: Optional[Dict[str, Any]] = None

    active_tmp_path: Optional[Path] = None
    active_handle: Optional[BinaryIO] = None
    active_shard_tokens: int = 0
    mem_buf: array = None  # type: ignore[assignment]
    uncommitted_doc_entries: List[Tuple[bytes, str, Optional[Dict[str, Any]]]] = None  # type: ignore[assignment]
    pending_hashes_set: Set[bytes] = None  # type: ignore[assignment]
    uncommitted_doc_count: int = 0

    def __post_init__(self) -> None:
        if self.mem_buf is None:
            self.mem_buf = array(self.typecode)
        if self.uncommitted_doc_entries is None:
            self.uncommitted_doc_entries = []
        if self.pending_hashes_set is None:
            self.pending_hashes_set = set()


class StreamingShardWriter:
    """Production-oriented, bounded-memory, resumable binary corpus shard writer.

    Features:
    - Streams documents incrementally without ever loading the full corpus or token
      list into RAM. Token buffer is strictly bounded by ``max_buffer_tokens``.
    - Writes binary shards in the compatible ``BSTNSHD1`` format using temporary
      ``.bin.tmp`` files, ``fsync``, header/SHA-256 verification, and atomic rename.
    - Cleanly rolls over across shard boundaries even when single documents exceed
      remaining shard capacity.
    - Recovers from interrupted runs by cleaning stale temporary files, verifying all
      existing finalized shards via SHA-256, resuming from the last committed document
      or mid-document boundary token offset, and preventing duplicate ingestion.
    - Checks available free disk space with a configurable safety margin before writes,
      stopping cleanly while preserving completed shards and updating manifests.
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        tokenizer: BrainstineTokenizer,
        tokens_per_shard: int = 100_000,
        max_buffer_tokens: Optional[int] = None,
        add_bos: bool = True,
        add_eos: bool = True,
        dtype: Optional[str] = None,
        resume: bool = True,
        overwrite: bool = False,
        deduplicate: bool = True,
        disk_safety_margin: float = DEFAULT_DISK_SAFETY_MARGIN,
        min_free_disk_bytes: int = 0,
        dataset_metadata: Optional[Dict[str, Any]] = None,
        ledger_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if tokens_per_shard <= 0:
            raise DatasetError(f"tokens_per_shard must be positive, got {tokens_per_shard}.")
        if tokenizer.vocab_size <= 0:
            raise DatasetError(f"tokenizer.vocab_size must be positive, got {tokenizer.vocab_size}.")

        resolved_buffer = (
            min(tokens_per_shard, DEFAULT_MAX_BUFFER_TOKENS)
            if max_buffer_tokens is None
            else int(max_buffer_tokens)
        )
        if resolved_buffer <= 0:
            raise DatasetError(f"max_buffer_tokens must be positive, got {resolved_buffer}.")
        if disk_safety_margin < 1.0:
            raise DatasetError(f"disk_safety_margin must be >= 1.0, got {disk_safety_margin}.")
        if min_free_disk_bytes < 0:
            raise DatasetError(f"min_free_disk_bytes must be >= 0, got {min_free_disk_bytes}.")

        self.output_dir = Path(output_dir)
        self.tokenizer = tokenizer
        self.vocab_size = int(tokenizer.vocab_size)
        self.tokens_per_shard = int(tokens_per_shard)
        self.max_buffer_tokens = resolved_buffer
        self.add_bos = bool(add_bos)
        self.add_eos = bool(add_eos)
        self.dtype_code, self.typecode = _select_dtype_code(self.vocab_size, dtype=dtype)
        self.itemsize = 2 if self.dtype_code == _DTYPE_CODE_UINT16 else 4
        self.resume = bool(resume)
        self.overwrite = bool(overwrite)
        self.deduplicate = bool(deduplicate)
        self.disk_safety_margin = float(disk_safety_margin)
        self.min_free_disk_bytes = int(min_free_disk_bytes)
        self.dataset_metadata: Dict[str, Any] = dict(dataset_metadata or {})
        self.created_at_utc = datetime.now(timezone.utc).isoformat()
        self.recovered_temp_files: List[str] = []
        self.duplicates_skipped: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
        self.migrated_legacy_hashes: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
        self._finalized = False
        self._closed = False

        self._states: Dict[str, _SplitStreamState] = {
            "train": _SplitStreamState(split="train", typecode=self.typecode, completed_shards=[]),
            "val": _SplitStreamState(split="val", typecode=self.typecode, completed_shards=[]),
            "test": _SplitStreamState(split="test", typecode=self.typecode, completed_shards=[]),
        }
        self.ledger_path: Path = (
            Path(ledger_path) if ledger_path is not None else self.output_dir / ".dedup_ledger.sqlite"
        )
        self._ledger: Optional[SQLiteHashLedger] = None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._initialize_state()

    def _state_file_path(self) -> Path:
        return self.output_dir / ".streaming_state.json"

    def _hash_ledger_path(self, split: str) -> Path:
        return self.output_dir / f".committed_hashes_{split}.hex"

    def _open_ledger(self) -> SQLiteHashLedger:
        if self._ledger is None:
            self._ledger = SQLiteHashLedger(self.ledger_path)
        return self._ledger

    def _initialize_state(self) -> None:
        manifest_path = self.output_dir / "manifest.json"
        existing_bins = sorted(
            p.name for p in self.output_dir.glob("*.bin")
            if p.name.startswith(("train_", "val_", "test_"))
        )
        existing_tmps = sorted(
            list(self.output_dir.glob("*.tmp")) + list(self.output_dir.glob(".*.tmp"))
        )

        if self.overwrite and not self.resume:
            for tmp_p in existing_tmps:
                tmp_p.unlink(missing_ok=True)
            for bin_name in existing_bins:
                (self.output_dir / bin_name).unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            for sp in ("train", "val", "test"):
                (self.output_dir / f"manifest_{sp}.json").unlink(missing_ok=True)
                self._hash_ledger_path(sp).unlink(missing_ok=True)
            self._state_file_path().unlink(missing_ok=True)
            for suffix in ("", "-wal", "-shm"):
                Path(str(self.ledger_path) + suffix).unlink(missing_ok=True)
            self._open_ledger()
            return

        if not self.resume:
            if manifest_path.exists() or existing_bins:
                raise ShardConflictError(
                    f"Output directory {self.output_dir} already contains existing shards or manifest.json "
                    "and resume=False (never overwrite valid shards silently)."
                )
            for tmp_p in existing_tmps:
                self.recovered_temp_files.append(tmp_p.name)
                tmp_p.unlink(missing_ok=True)
            self._open_ledger()
            return

        # Resume mode: detect and remove incomplete temporary files first.
        for tmp_p in existing_tmps:
            self.recovered_temp_files.append(tmp_p.name)
            tmp_p.unlink(missing_ok=True)

        if not manifest_path.exists():
            if existing_bins:
                raise ShardConflictError(
                    f"Found orphan binary shards {existing_bins} in {self.output_dir} without manifest.json."
                )
            ledger = self._open_ledger()
            for sp in ("train", "val", "test"):
                self.migrated_legacy_hashes[sp] = ledger.migrate_hex_ledger(
                    self._hash_ledger_path(sp), split=sp
                )
            return

        # Verify existing manifest and every finalized shard listed in it.
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ShardConflictError(f"Corrupt manifest.json in {self.output_dir}: {exc}") from exc

        if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
            raise ShardConflictError(
                f"Incompatible manifest format_version={manifest.get('format_version')!r}."
            )
        if int(manifest.get("vocab_size", 0)) != self.vocab_size:
            raise ShardConflictError(
                f"Manifest vocab_size ({manifest.get('vocab_size')}) conflicts with tokenizer ({self.vocab_size})."
            )
        if int(manifest.get("pad_token_id", -1)) != self.tokenizer.pad_token_id:
            raise ShardConflictError("Manifest pad_token_id conflicts with tokenizer.")
        if int(manifest.get("bos_token_id", -1)) != self.tokenizer.bos_token_id:
            raise ShardConflictError("Manifest bos_token_id conflicts with tokenizer.")
        if int(manifest.get("eos_token_id", -1)) != self.tokenizer.eos_token_id:
            raise ShardConflictError("Manifest eos_token_id conflicts with tokenizer.")

        if manifest.get("created_at_utc"):
            self.created_at_utc = str(manifest["created_at_utc"])
        if isinstance(manifest.get("dataset"), dict):
            merged_meta = dict(manifest["dataset"])
            merged_meta.update(self.dataset_metadata)
            self.dataset_metadata = merged_meta

        manifest_filenames: Set[str] = set()
        splits_map = manifest.get("splits", {})
        if not isinstance(splits_map, dict):
            raise ShardConflictError("Manifest 'splits' field is invalid.")

        for sp in ("train", "val", "test"):
            entries = splits_map.get(sp, [])
            if not isinstance(entries, list):
                raise ShardConflictError(f"Manifest split {sp!r} entries must be a list.")
            state = self._states[sp]
            for expected_idx, entry in enumerate(entries):
                fname = str(entry.get("filename", ""))
                if not fname:
                    raise ShardConflictError(f"Empty shard filename in manifest split {sp!r}.")
                shard_path = self.output_dir / fname
                if not shard_path.is_file():
                    raise ShardConflictError(f"Shard listed in manifest is missing: {shard_path}")
                try:
                    meta = read_shard_metadata(shard_path)
                except DatasetError as exc:
                    raise ShardConflictError(f"Existing shard {shard_path} failed validation: {exc}") from exc

                if meta.vocab_size != self.vocab_size:
                    raise ShardConflictError(
                        f"Shard {shard_path} vocab_size={meta.vocab_size} != expected {self.vocab_size}."
                    )
                if meta.num_tokens != int(entry.get("num_tokens", -1)):
                    raise ShardConflictError(
                        f"Shard {shard_path} num_tokens={meta.num_tokens} != manifest {entry.get('num_tokens')}."
                    )
                expected_sha = entry.get("sha256")
                if not expected_sha:
                    raise ShardConflictError(
                        f"Manifest entry for {fname} lacks required SHA-256 checksum."
                    )
                actual_sha = compute_file_sha256(shard_path)
                if actual_sha != expected_sha:
                    raise ShardConflictError(
                        f"SHA-256 mismatch for shard {fname}: expected {expected_sha}, got {actual_sha}."
                    )

                manifest_filenames.add(fname)
                state.completed_shards.append(
                    {
                        "filename": fname,
                        "num_tokens": int(meta.num_tokens),
                        "dtype_code": int(meta.dtype_code),
                        "sha256": actual_sha,
                    }
                )
                state.committed_tokens += int(meta.num_tokens)

        orphan_bins = [b for b in existing_bins if b not in manifest_filenames]
        if orphan_bins:
            raise ShardConflictError(
                f"Existing shards on disk conflict with manifest.json (unlisted files: {orphan_bins})."
            )

        # Restore document counts, partial boundary state, and disk-backed SQLite hash ledger.
        self._states["train"].committed_docs = int(manifest.get("train_documents", 0) or 0)
        self._states["val"].committed_docs = int(manifest.get("val_documents", 0) or 0)
        self._states["test"].committed_docs = int(manifest.get("test_documents", 0) or 0)

        state_file = self._state_file_path()
        if state_file.is_file():
            try:
                saved_state = json.loads(state_file.read_text(encoding="utf-8"))
                for sp in ("train", "val", "test"):
                    sp_info = saved_state.get("splits", {}).get(sp, {})
                    if "committed_docs" in sp_info:
                        self._states[sp].committed_docs = int(sp_info["committed_docs"])
                    if sp_info.get("partial_doc"):
                        self._states[sp].partial_doc = dict(sp_info["partial_doc"])
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ShardConflictError(f"Corrupt streaming resume state {state_file}: {exc}") from exc

        ledger = self._open_ledger()
        for sp in ("train", "val", "test"):
            hex_path = self._hash_ledger_path(sp)
            if hex_path.is_file():
                try:
                    self.migrated_legacy_hashes[sp] = ledger.migrate_hex_ledger(hex_path, split=sp)
                except SplitLeakageError as exc:
                    raise ShardConflictError(str(exc)) from exc

    def _cleanup_aborted_active_shard(self, state: _SplitStreamState) -> None:
        if state.active_handle is not None:
            try:
                state.active_handle.close()
            except OSError:
                pass
            state.active_handle = None
        if state.active_tmp_path is not None:
            try:
                state.active_tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            state.active_tmp_path = None
        del state.mem_buf[:]
        state.active_shard_tokens = 0
        state.uncommitted_doc_entries.clear()
        state.pending_hashes_set.clear()
        state.uncommitted_doc_count = 0

    def _handle_disk_full(self, state: _SplitStreamState, exc: InsufficientDiskSpaceError) -> None:
        # Discard any incomplete active temporary shard and preserve all finalized shards.
        for sp_state in self._states.values():
            self._cleanup_aborted_active_shard(sp_state)
        # Ensure manifest reflects already-completed shards if any exist.
        if any(s.completed_shards for s in self._states.values()):
            try:
                self._write_manifests_atomic(streaming_status="halted_insufficient_disk")
            except OSError:
                pass
        raise exc

    def _ensure_active_shard(self, state: _SplitStreamState) -> None:
        if state.active_handle is not None:
            return
        shard_idx = len(state.completed_shards)
        final_name = f"{state.split}_{shard_idx:04d}.bin"
        final_path = self.output_dir / final_name
        if final_path.exists():
            raise ShardConflictError(
                f"Cannot overwrite existing verified shard {final_path}."
            )
        tmp_path = self.output_dir / f"{final_name}.tmp"
        if tmp_path.exists():
            tmp_path.unlink()

        est_shard_bytes = HEADER_SIZE + (self.tokens_per_shard * self.itemsize) + 4096
        try:
            check_disk_space_for_write(
                self.output_dir,
                required_bytes=est_shard_bytes,
                safety_margin=self.disk_safety_margin,
                min_free_bytes=self.min_free_disk_bytes,
            )
        except InsufficientDiskSpaceError as exc:
            self._handle_disk_full(state, exc)

        handle = tmp_path.open("wb")
        # Write placeholder 28-byte header; will be updated with exact num_tokens on finalization.
        placeholder = _HEADER_STRUCT.pack(
            SHARD_MAGIC,
            SHARD_FORMAT_VERSION,
            self.dtype_code,
            0,
            self.vocab_size,
        )
        handle.write(placeholder)
        state.active_handle = handle
        state.active_tmp_path = tmp_path
        state.active_shard_tokens = 0

    def _flush_buffer(self, state: _SplitStreamState) -> None:
        if not state.mem_buf:
            return
        assert state.active_handle is not None
        bytes_needed = len(state.mem_buf) * self.itemsize + 1024
        try:
            check_disk_space_for_write(
                self.output_dir,
                required_bytes=bytes_needed,
                safety_margin=self.disk_safety_margin,
                min_free_bytes=self.min_free_disk_bytes,
            )
        except InsufficientDiskSpaceError as exc:
            self._handle_disk_full(state, exc)

        if sys.byteorder != "little":
            state.mem_buf.byteswap()
        state.mem_buf.tofile(state.active_handle)
        del state.mem_buf[:]

    def _append_committed_hashes(self, state: _SplitStreamState) -> None:
        if not state.uncommitted_doc_entries:
            return
        ledger = self._open_ledger()
        try:
            ledger.add_batch(
                state.uncommitted_doc_entries,
                reject_cross_split=self.deduplicate,
            )
        except SplitLeakageError as exc:
            raise ShardConflictError(str(exc)) from exc
        state.uncommitted_doc_entries.clear()
        state.pending_hashes_set.clear()

    def _write_manifests_atomic(self, streaming_status: str = "in_progress") -> Path:
        train_state = self._states["train"]
        val_state = self._states["val"]
        test_state = self._states["test"]
        tokenizer_meta = _build_tokenizer_metadata_dict(self.tokenizer)
        common_meta: Dict[str, Any] = {
            "format_version": MANIFEST_FORMAT_VERSION,
            "created_at_utc": self.created_at_utc,
            "vocab_size": self.vocab_size,
            "pad_token_id": self.tokenizer.pad_token_id,
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "tokenizer": tokenizer_meta,
            "dataset": dict(self.dataset_metadata),
        }

        splits_payload: Dict[str, List[Dict[str, Any]]] = {
            "train": list(train_state.completed_shards),
            "val": list(val_state.completed_shards),
        }
        if test_state.completed_shards:
            splits_payload["test"] = list(test_state.completed_shards)

        manifest: Dict[str, Any] = {
            **common_meta,
            "streaming_status": streaming_status,
            "total_train_tokens": train_state.committed_tokens,
            "total_val_tokens": val_state.committed_tokens,
            "train_documents": train_state.committed_docs,
            "val_documents": val_state.committed_docs,
            "dedup_ledger": self.ledger_path.name,
            "splits": splits_payload,
        }
        if test_state.completed_shards or test_state.committed_docs > 0:
            manifest["total_test_tokens"] = test_state.committed_tokens
            manifest["test_documents"] = test_state.committed_docs

        for sp_name, sp_state in (("train", train_state), ("val", val_state), ("test", test_state)):
            if sp_state.completed_shards:
                _write_json_atomic(
                    self.output_dir / f"manifest_{sp_name}.json",
                    {
                        **common_meta,
                        "split": sp_name,
                        "total_tokens": sp_state.committed_tokens,
                        "document_count": sp_state.committed_docs,
                        "shards": list(sp_state.completed_shards),
                    },
                )
        _write_json_atomic(
            self._state_file_path(),
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "splits": {
                    sp: {
                        "committed_docs": st.committed_docs,
                        "committed_tokens": st.committed_tokens,
                        "partial_doc": st.partial_doc,
                    }
                    for sp, st in self._states.items()
                },
            },
        )
        return _write_json_atomic(self.output_dir / "manifest.json", manifest)

    def _finalize_active_shard(
        self,
        state: _SplitStreamState,
        partial_doc: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if state.active_handle is None:
            return None
        if state.active_shard_tokens == 0:
            self._cleanup_aborted_active_shard(state)
            return None

        self._flush_buffer(state)

        assert state.active_tmp_path is not None
        tmp_path = state.active_tmp_path
        shard_idx = len(state.completed_shards)
        final_path = self.output_dir / f"{state.split}_{shard_idx:04d}.bin"
        if final_path.exists():
            raise ShardConflictError(
                f"Target shard {final_path} already exists; refusing to overwrite."
            )

        # Check space for manifests & hash ledger before committing final shard.
        try:
            check_disk_space_for_write(
                self.output_dir,
                required_bytes=65_536,
                safety_margin=self.disk_safety_margin,
                min_free_bytes=self.min_free_disk_bytes,
            )
        except InsufficientDiskSpaceError as exc:
            self._handle_disk_full(state, exc)

        # Write exact 28-byte header with actual shard token count and fsync.
        header = _HEADER_STRUCT.pack(
            SHARD_MAGIC,
            SHARD_FORMAT_VERSION,
            self.dtype_code,
            state.active_shard_tokens,
            self.vocab_size,
        )
        state.active_handle.seek(0)
        state.active_handle.write(header)
        state.active_handle.flush()
        os.fsync(state.active_handle.fileno())
        state.active_handle.close()
        state.active_handle = None

        # Verify temp shard header/length before atomic rename.
        tmp_meta = read_shard_metadata(tmp_path)
        if tmp_meta.num_tokens != state.active_shard_tokens or tmp_meta.vocab_size != self.vocab_size:
            raise DatasetError(
                f"Temp shard {tmp_path} verification mismatch: meta={tmp_meta}, expected tokens={state.active_shard_tokens}."
            )
        sha256 = compute_file_sha256(tmp_path)

        # Atomic rename and post-rename verification.
        tmp_path.replace(final_path)
        state.active_tmp_path = None
        verified_meta = read_shard_metadata(final_path)
        if compute_file_sha256(final_path) != sha256:
            raise DatasetError(f"Post-rename SHA-256 verification failed for {final_path}.")

        entry = {
            "filename": final_path.name,
            "num_tokens": int(verified_meta.num_tokens),
            "dtype_code": int(verified_meta.dtype_code),
            "sha256": sha256,
        }
        state.completed_shards.append(entry)
        state.committed_tokens += int(verified_meta.num_tokens)
        state.committed_docs += state.uncommitted_doc_count
        state.uncommitted_doc_count = 0
        state.active_shard_tokens = 0
        state.partial_doc = partial_doc

        self._append_committed_hashes(state)
        self._write_manifests_atomic(streaming_status="in_progress")
        return entry

    def add_document(
        self,
        document: Union[str, Dict[str, Any]],
        split: str = "train",
    ) -> int:
        """Incrementally tokenize and buffer a single document into the target split.

        Returns the number of new tokens written for this document (0 if skipped as empty/duplicate).
        """
        if self._closed:
            raise DatasetError("Cannot add documents to a closed StreamingShardWriter.")
        if split not in ("train", "val", "test"):
            raise DatasetError(f"split must be 'train', 'val', or 'test', got {split!r}.")

        doc_meta: Optional[Dict[str, Any]] = None
        if isinstance(document, dict):
            text = document.get("text", "")
            doc_meta = {
                "doc_id": document.get("doc_id"),
                "source": document.get("source"),
                "source_url": document.get("source_url"),
                "license": document.get("license"),
                "acquisition_date": document.get("download_date") or document.get("fetched_at_utc"),
                "language": document.get("language"),
                "processing_status": "committed",
            }
        else:
            text = document
        if not isinstance(text, str) or not text:
            return 0

        state = self._states[split]
        doc_hash = _normalize_doc_hash(text)
        doc_hash_hex = doc_hash.hex()

        if self.deduplicate:
            if doc_hash in state.pending_hashes_set:
                self.duplicates_skipped[split] += 1
                return 0
            ledger = self._open_ledger()
            existing_split = ledger.get_split(doc_hash)
            if existing_split is not None:
                if existing_split != split:
                    raise ShardConflictError(
                        f"Cross-split duplicate rejected for hash {doc_hash_hex[:16]}...: "
                        f"already committed to {existing_split!r}, attempted {split!r}."
                    )
                self.duplicates_skipped[split] += 1
                return 0
            for other_sp, other_state in self._states.items():
                if other_sp != split and doc_hash in other_state.pending_hashes_set:
                    raise ShardConflictError(
                        f"Cross-split pending duplicate rejected for hash {doc_hash_hex[:16]}...: "
                        f"pending in {other_sp!r}, attempted {split!r}."
                    )

        start_offset = 0
        if state.partial_doc is not None and state.partial_doc.get("doc_hash") == doc_hash_hex:
            start_offset = int(state.partial_doc.get("tokens_written", 0))

        full_token_ids = self.tokenizer.encode(text, add_bos=self.add_bos, add_eos=self.add_eos)
        full_token_count = len(full_token_ids)
        if doc_meta is not None:
            doc_meta["token_count"] = full_token_count

        token_ids = full_token_ids
        if start_offset > 0:
            if start_offset >= full_token_count:
                if doc_hash not in state.pending_hashes_set:
                    state.uncommitted_doc_entries.append((doc_hash, split, doc_meta))
                    state.pending_hashes_set.add(doc_hash)
                state.uncommitted_doc_count += 1
                return 0
            token_ids = full_token_ids[start_offset:]

        if not token_ids:
            return 0

        offset = 0
        doc_total = len(token_ids)
        finalized_exact_end = False

        while offset < doc_total:
            self._ensure_active_shard(state)
            shard_remaining = self.tokens_per_shard - state.active_shard_tokens
            buf_remaining = self.max_buffer_tokens - len(state.mem_buf)
            take = min(doc_total - offset, shard_remaining, buf_remaining)

            for i in range(offset, offset + take):
                tok = int(token_ids[i])
                if tok < 0 or tok >= self.vocab_size:
                    raise DatasetError(
                        f"Token ID {tok} is out of range [0, {self.vocab_size})."
                    )
                state.mem_buf.append(tok)

            state.active_shard_tokens += take
            offset += take

            if len(state.mem_buf) >= self.max_buffer_tokens:
                self._flush_buffer(state)

            if state.active_shard_tokens >= self.tokens_per_shard:
                if offset < doc_total:
                    partial_info: Optional[Dict[str, Any]] = {
                        "doc_hash": doc_hash_hex,
                        "tokens_written": start_offset + offset,
                        "total_doc_tokens": start_offset + doc_total,
                    }
                    finalized_exact_end = False
                else:
                    partial_info = None
                    if doc_hash not in state.pending_hashes_set:
                        state.uncommitted_doc_entries.append((doc_hash, split, doc_meta))
                        state.pending_hashes_set.add(doc_hash)
                    state.uncommitted_doc_count += 1
                    finalized_exact_end = True
                self._finalize_active_shard(state, partial_doc=partial_info)

        if not finalized_exact_end:
            if doc_hash not in state.pending_hashes_set:
                state.uncommitted_doc_entries.append((doc_hash, split, doc_meta))
                state.pending_hashes_set.add(doc_hash)
            state.uncommitted_doc_count += 1

        return doc_total

    def add_documents(
        self,
        documents: Iterable[Union[str, Dict[str, Any]]],
        split: str = "train",
    ) -> int:
        """Stream an iterable of documents into ``split`` and return total new tokens written."""
        written = 0
        for doc in documents:
            written += self.add_document(doc, split=split)
        return written

    def finalize(self, require_both_splits: bool = False) -> Path:
        """Flush all remaining buffered tokens, finalize active shards, and write final manifests."""
        if self._finalized:
            return self.output_dir / "manifest.json"

        for sp in ("train", "val", "test"):
            state = self._states[sp]
            if state.active_handle is not None and state.active_shard_tokens > 0:
                self._finalize_active_shard(state, partial_doc=None)
            elif state.uncommitted_doc_entries:
                state.committed_docs += state.uncommitted_doc_count
                state.uncommitted_doc_count = 0
                state.partial_doc = None
                self._append_committed_hashes(state)
            else:
                state.partial_doc = None

        train_toks = self._states["train"].committed_tokens
        val_toks = self._states["val"].committed_tokens
        if require_both_splits and (train_toks < 2 or val_toks < 2):
            raise DatasetError(
                f"Train ({train_toks}) and val ({val_toks}) splits must each contain at least 2 tokens."
            )

        manifest_path = self._write_manifests_atomic(streaming_status="completed")
        self._finalized = True
        self.close(finalize_active=False)
        return manifest_path

    def close(self, finalize_active: bool = False) -> None:
        """Close open file handles and SQLite ledger cleanly; optionally finalize partial shards."""
        if self._closed:
            return
        if finalize_active and not self._finalized:
            self.finalize(require_both_splits=False)
            return
        for state in self._states.values():
            if state.active_handle is not None:
                try:
                    state.active_handle.flush()
                    state.active_handle.close()
                except OSError:
                    pass
                state.active_handle = None
        if self._ledger is not None:
            self._ledger.close()
            self._ledger = None
        self._closed = True

    def summary(self) -> Dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "vocab_size": self.vocab_size,
            "tokens_per_shard": self.tokens_per_shard,
            "max_buffer_tokens": self.max_buffer_tokens,
            "train_tokens": self._states["train"].committed_tokens,
            "val_tokens": self._states["val"].committed_tokens,
            "test_tokens": self._states["test"].committed_tokens,
            "train_documents": self._states["train"].committed_docs,
            "val_documents": self._states["val"].committed_docs,
            "test_documents": self._states["test"].committed_docs,
            "train_shards": len(self._states["train"].completed_shards),
            "val_shards": len(self._states["val"].completed_shards),
            "test_shards": len(self._states["test"].completed_shards),
            "duplicates_skipped": dict(self.duplicates_skipped),
            "migrated_legacy_hashes": dict(self.migrated_legacy_hashes),
            "recovered_temp_files": list(self.recovered_temp_files),
            "ledger_path": str(self.ledger_path),
        }

    def __enter__(self) -> "StreamingShardWriter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is None:
            self.finalize(require_both_splits=False)
        else:
            self.close(finalize_active=False)


def prepare_sharded_dataset_from_splits(
    train_texts: Iterable[Union[str, Dict[str, Any]]],
    val_texts: Iterable[Union[str, Dict[str, Any]]],
    tokenizer: BrainstineTokenizer,
    output_dir: Union[str, Path],
    tokens_per_shard: int = 100_000,
    add_bos: bool = True,
    add_eos: bool = True,
    dataset_metadata: Optional[Dict[str, Any]] = None,
    max_buffer_tokens: Optional[int] = None,
    resume: bool = False,
    overwrite: bool = False,
    deduplicate: bool = False,
    disk_safety_margin: float = DEFAULT_DISK_SAFETY_MARGIN,
    min_free_disk_bytes: int = 0,
    test_texts: Optional[Iterable[Union[str, Dict[str, Any]]]] = None,
    ledger_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Stream-encode pre-split train/val(/test) documents into binary shards + manifests.

    Delegates to ``StreamingShardWriter`` so the corpus is never accumulated in RAM.
    """
    writer = StreamingShardWriter(
        output_dir=output_dir,
        tokenizer=tokenizer,
        tokens_per_shard=tokens_per_shard,
        max_buffer_tokens=max_buffer_tokens,
        add_bos=add_bos,
        add_eos=add_eos,
        resume=resume,
        overwrite=overwrite,
        deduplicate=deduplicate,
        disk_safety_margin=disk_safety_margin,
        min_free_disk_bytes=min_free_disk_bytes,
        dataset_metadata=dataset_metadata,
        ledger_path=ledger_path,
    )
    try:
        writer.add_documents(train_texts, split="train")
        writer.add_documents(val_texts, split="val")
        if test_texts is not None:
            writer.add_documents(test_texts, split="test")
        return writer.finalize(require_both_splits=True)
    except Exception:
        writer.close(finalize_active=False)
        raise


def prepare_sharded_dataset(
    texts: Iterable[str],
    tokenizer: BrainstineTokenizer,
    output_dir: Union[str, Path],
    tokens_per_shard: int = 100_000,
    val_fraction: float = 0.1,
    add_bos: bool = True,
    add_eos: bool = True,
    shuffle_docs: bool = True,
    seed: int = 42,
    dataset_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Tokenize documents and write sharded train/val binary files + combined/split manifests."""
    if tokens_per_shard <= 0:
        raise DatasetError(f"tokens_per_shard must be positive, got {tokens_per_shard}.")
    if not (0.0 < val_fraction < 1.0):
        raise DatasetError(f"val_fraction must be strictly between 0 and 1, got {val_fraction}.")

    docs = [text for text in texts if isinstance(text, str) and text]
    if not docs:
        raise DatasetError("Cannot prepare dataset: no non-empty text documents provided.")

    if shuffle_docs and len(docs) > 1:
        rng = random.Random(seed)
        rng.shuffle(docs)

    if len(docs) >= 2:
        val_doc_count = max(1, int(round(len(docs) * val_fraction)))
        if val_doc_count >= len(docs):
            val_doc_count = 1
        train_docs = docs[:-val_doc_count]
        val_docs = docs[-val_doc_count:]
        return prepare_sharded_dataset_from_splits(
            train_texts=train_docs,
            val_texts=val_docs,
            tokenizer=tokenizer,
            output_dir=output_dir,
            tokens_per_shard=tokens_per_shard,
            add_bos=add_bos,
            add_eos=add_eos,
            dataset_metadata=dataset_metadata,
        )

    # Single document fallback: split deterministically by token count.
    flat = tokenizer.encode(docs[0], add_bos=add_bos, add_eos=add_eos)
    if len(flat) < 4:
        raise DatasetError(
            f"Single document encoded to only {len(flat)} tokens; need at least 4 to split train/val."
        )
    split_idx = max(2, int(round(len(flat) * (1.0 - val_fraction))))
    split_idx = min(split_idx, len(flat) - 2)
    train_tokens = flat[:split_idx]
    val_tokens = flat[split_idx:]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_entries = _write_split_shards(
        out_dir, "train", train_tokens, tokenizer.vocab_size, tokens_per_shard
    )
    val_entries = _write_split_shards(
        out_dir, "val", val_tokens, tokenizer.vocab_size, tokens_per_shard
    )
    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "total_train_tokens": len(train_tokens),
        "total_val_tokens": len(val_tokens),
        "dataset": dict(dataset_metadata or {}),
        "splits": {"train": train_entries, "val": val_entries},
    }
    return _write_json_atomic(out_dir / "manifest.json", manifest)


def validate_dataset_dir(
    dataset_dir: Union[str, Path],
    expected_vocab_size: Optional[int] = None,
    verify_checksums: bool = True,
    verify_token_bounds: bool = True,
) -> Dict[str, Any]:
    """Validate manifest, headers, SHA-256 checksums, and token bounds for all splits."""
    ds_dir = Path(dataset_dir)
    manifest_path = ds_dir / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetError(f"Dataset manifest not found: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Corrupt dataset manifest {manifest_path}: {exc}") from exc

    vocab_size = int(manifest.get("vocab_size", 0))
    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise DatasetError(
            f"Manifest vocab_size ({vocab_size}) != expected ({expected_vocab_size})."
        )

    report: Dict[str, Any] = {
        "dataset_dir": str(ds_dir),
        "vocab_size": vocab_size,
        "splits": {},
        "valid": True,
    }
    for split, entries in manifest.get("splits", {}).items():
        if not isinstance(entries, list) or not entries:
            raise DatasetError(f"Split {split!r} has no shard entries.")
        split_tokens = 0
        for entry in entries:
            shard_path = ds_dir / entry["filename"]
            meta = read_shard_metadata(shard_path)
            if meta.vocab_size != vocab_size:
                raise DatasetError(
                    f"Shard {shard_path} vocab_size={meta.vocab_size} != manifest {vocab_size}."
                )
            if meta.num_tokens != int(entry["num_tokens"]):
                raise DatasetError(
                    f"Shard {shard_path} num_tokens={meta.num_tokens} != manifest {entry['num_tokens']}."
                )
            expected_sha = entry.get("sha256")
            if verify_checksums and expected_sha:
                actual_sha = compute_file_sha256(shard_path)
                if actual_sha != expected_sha:
                    raise DatasetError(
                        f"Checksum mismatch for {shard_path}: expected {expected_sha}, got {actual_sha}."
                    )
            if verify_token_bounds and meta.num_tokens > 0:
                mapped = _MappedShard(meta)
                try:
                    chunk_size = 65536
                    for start in range(0, meta.num_tokens, chunk_size):
                        mapped.read_slice(start, min(meta.num_tokens, start + chunk_size))
                finally:
                    mapped.close()
            split_tokens += meta.num_tokens
        report["splits"][split] = {
            "num_shards": len(entries),
            "num_tokens": split_tokens,
        }
    return report


def generate_synthetic_dataset(
    output_dir: Union[str, Path],
    vocab_size: int = 128,
    num_train_tokens: int = 512,
    num_val_tokens: int = 128,
    tokens_per_shard: int = 200,
    seed: int = 42,
) -> Path:
    """Create a tiny deterministic synthetic binary shard dataset strictly for tests/demos."""
    if vocab_size < 8:
        raise DatasetError(f"vocab_size must be >= 8 for synthetic dataset, got {vocab_size}.")
    if num_train_tokens < 2 or num_val_tokens < 2:
        raise DatasetError("Synthetic train and val token counts must each be >= 2.")
    if tokens_per_shard <= 0:
        raise DatasetError("tokens_per_shard must be positive.")

    rng = random.Random(seed)
    # Use IDs in [4, vocab_size) so synthetic data contains real non-special tokens.
    train_tokens = [rng.randint(4, vocab_size - 1) for _ in range(num_train_tokens)]
    val_tokens = [rng.randint(4, vocab_size - 1) for _ in range(num_val_tokens)]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_entries = _write_split_shards(out_dir, "train", train_tokens, vocab_size, tokens_per_shard)
    val_entries = _write_split_shards(out_dir, "val", val_tokens, vocab_size, tokens_per_shard)

    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "synthetic": True,
        "vocab_size": vocab_size,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "total_train_tokens": len(train_tokens),
        "total_val_tokens": len(val_tokens),
        "splits": {
            "train": train_entries,
            "val": val_entries,
        },
    }
    manifest_path = out_dir / "manifest.json"
    tmp_manifest = out_dir / ".manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_manifest.replace(manifest_path)
    return manifest_path
