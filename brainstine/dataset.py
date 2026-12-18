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
import json
import mmap
from pathlib import Path
import random
import struct
import sys
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch

from .tokenizer import BrainstineTokenizer
from .training import PreparedBatch, prepare_causal_lm_batch

SHARD_MAGIC = b"BSTNSHD1"
SHARD_FORMAT_VERSION = 1
_HEADER_STRUCT = struct.Struct("<8sIIQI")
HEADER_SIZE = _HEADER_STRUCT.size  # 28 bytes
MANIFEST_FORMAT_VERSION = 1

_DTYPE_CODE_UINT16 = 2
_DTYPE_CODE_UINT32 = 4


class DatasetError(ValueError):
    """Raised when a binary token shard or dataset manifest is missing, corrupt, or incompatible."""


@dataclass
class ShardMetadata:
    """Header metadata read from a single binary token shard."""

    path: Path
    format_version: int
    dtype_code: int
    itemsize: int
    num_tokens: int
    vocab_size: int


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
        if split not in ("train", "val"):
            raise DatasetError(f"split must be 'train' or 'val', got {split!r}.")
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
    ) -> Iterator[PreparedBatch]:
        """Yield shifted :class:`PreparedBatch` objects without silently dropping data.

        When ``include_remainder=True`` (default), any trailing slice of length
        ``>= 2`` shorter than ``seq_len + 1`` is included as a padded sequence
        so no usable token pairs are silently skipped.
        """
        if batch_size <= 0:
            raise DatasetError(f"batch_size must be positive, got {batch_size}.")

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
            }
        )
        shard_num += 1
    return entries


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
) -> Path:
    """Tokenize documents and write sharded train/val binary files + manifest.json."""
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

    all_tokens_by_doc = [
        tokenizer.encode(doc, add_bos=add_bos, add_eos=add_eos) for doc in docs
    ]

    if len(all_tokens_by_doc) >= 2:
        val_doc_count = max(1, int(round(len(all_tokens_by_doc) * val_fraction)))
        if val_doc_count >= len(all_tokens_by_doc):
            val_doc_count = 1
        train_docs = all_tokens_by_doc[:-val_doc_count]
        val_docs = all_tokens_by_doc[-val_doc_count:]
        train_tokens = [tok for doc in train_docs for tok in doc]
        val_tokens = [tok for doc in val_docs for tok in doc]
    else:
        # Single document: split deterministically by token count so both splits exist.
        flat = all_tokens_by_doc[0]
        if len(flat) < 4:
            raise DatasetError(
                f"Single document encoded to only {len(flat)} tokens; need at least 4 to split train/val."
            )
        split_idx = max(2, int(round(len(flat) * (1.0 - val_fraction))))
        split_idx = min(split_idx, len(flat) - 2)
        train_tokens = flat[:split_idx]
        val_tokens = flat[split_idx:]

    if len(train_tokens) < 2 or len(val_tokens) < 2:
        raise DatasetError(
            f"Train ({len(train_tokens)}) and val ({len(val_tokens)}) splits must each contain at least 2 tokens."
        )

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
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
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
