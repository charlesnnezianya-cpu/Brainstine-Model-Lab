"""Independent pure-Python subword BPE tokenizer for Brainstine Model Lab.

Zero external tokenizer APIs and zero pretrained vocabularies.
Builds its vocabulary directly from user-provided training text using
regex pre-tokenization and iterative Byte-Pair Encoding (BPE) merges.

Phase 2.1 adds lossless UTF-8 byte-level fallback (``format_version=2``):
- Special tokens remain fixed at ``<PAD>=0``, ``<UNK>=1``, ``<BOS>=2``, ``<EOS>=3``.
- All 256 byte tokens (``<0x00>``..``<0xFF>``) are reserved at IDs ``4..259``
  when ``byte_fallback=True`` (the default for ``vocab_size >= 260``).
- Any unseen character (rare Unicode, emoji, CJK, Arabic, symbols, etc.) is
  encoded as its exact UTF-8 byte tokens instead of collapsing to ``<UNK>``,
  and reconstructed identically during ``decode()``.
- Legacy ``format_version=1`` tokenizer JSON files remain loadable with
  ``byte_fallback=False`` for backward compatibility.

Known limitations:
- Pure-Python BPE training is suitable for small-to-medium experimentation
  corpora (kilobytes to a few megabytes). For gigabyte-scale pretraining in a
  later phase, replace the trainer loop with a faster native backend while
  keeping the same saved vocabulary schema.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS: Dict[str, int] = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1,
    BOS_TOKEN: 2,
    EOS_TOKEN: 3,
}

BYTE_TOKENS: Tuple[str, ...] = tuple(f"<0x{byte_val:02X}>" for byte_val in range(256))
BYTE_TOKEN_TO_VAL: Dict[str, int] = {tok: idx for idx, tok in enumerate(BYTE_TOKENS)}
MIN_BYTE_FALLBACK_VOCAB_SIZE = len(SPECIAL_TOKENS) + len(BYTE_TOKENS)  # 260

# Splits text into reversible chunks: whitespace runs, word runs, or single punctuation/symbols.
_PRETOKEN_PATTERN = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)
_TOKENIZER_FORMAT_VERSION_V1 = 1
_TOKENIZER_FORMAT_VERSION_V2 = 2


class BrainstineTokenizer:
    """From-scratch subword BPE tokenizer with optional lossless byte-level fallback."""

    def __init__(
        self,
        vocab_size: int = 4096,
        token_to_id: Optional[Dict[str, int]] = None,
        merges: Optional[Sequence[Tuple[str, str]]] = None,
        byte_fallback: Optional[bool] = None,
    ) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ValueError(f"vocab_size must be an integer, got {type(vocab_size).__name__}.")
        if vocab_size < len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be at least {len(SPECIAL_TOKENS)} to hold special tokens "
                f"{list(SPECIAL_TOKENS.keys())}, got {vocab_size}."
            )

        if byte_fallback is None:
            if token_to_id is not None:
                # Auto-detect whether an existing vocabulary includes all 256 byte tokens.
                byte_fallback = all(tok in token_to_id for tok in BYTE_TOKENS)
            else:
                byte_fallback = vocab_size >= MIN_BYTE_FALLBACK_VOCAB_SIZE

        if byte_fallback and vocab_size < MIN_BYTE_FALLBACK_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be at least {MIN_BYTE_FALLBACK_VOCAB_SIZE} when "
                f"byte_fallback=True (4 special + 256 byte tokens), got {vocab_size}."
            )

        self.max_vocab_size = vocab_size
        self.byte_fallback = bool(byte_fallback)
        self.special_tokens = dict(SPECIAL_TOKENS)
        self.pad_token_id = SPECIAL_TOKENS[PAD_TOKEN]
        self.unk_token_id = SPECIAL_TOKENS[UNK_TOKEN]
        self.bos_token_id = SPECIAL_TOKENS[BOS_TOKEN]
        self.eos_token_id = SPECIAL_TOKENS[EOS_TOKEN]

        if token_to_id is None:
            self.token_to_id: Dict[str, int] = dict(SPECIAL_TOKENS)
            if self.byte_fallback:
                for tok in BYTE_TOKENS:
                    self.token_to_id[tok] = len(self.token_to_id)
        else:
            self.token_to_id = dict(token_to_id)

        self.merges: List[Tuple[str, str]] = [tuple(pair) for pair in (merges or [])]  # type: ignore[misc]
        self._merge_ranks: Dict[Tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._special_regex = re.compile(
            "("
            + "|".join(
                re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)
            )
            + ")"
        )
        self._id_to_token: Dict[int, str] = {}
        self._byte_id_to_val: Dict[int, int] = {}
        self._rebuild_and_validate()

    def _rebuild_and_validate(self) -> None:
        """Validate special tokens, byte tokens, ID uniqueness, contiguity, and max vocab size."""
        if len(self.token_to_id) > self.max_vocab_size:
            raise ValueError(
                f"Vocabulary has {len(self.token_to_id)} tokens, exceeding "
                f"max_vocab_size={self.max_vocab_size}."
            )

        for tok, expected_id in self.special_tokens.items():
            if self.token_to_id.get(tok) != expected_id:
                raise ValueError(
                    f"Special token {tok!r} must have ID {expected_id}, "
                    f"got {self.token_to_id.get(tok)!r}."
                )

        if self.byte_fallback:
            missing_bytes = [tok for tok in BYTE_TOKENS if tok not in self.token_to_id]
            if missing_bytes:
                raise ValueError(
                    f"byte_fallback=True requires all 256 byte tokens; "
                    f"missing {len(missing_bytes)} (first: {missing_bytes[0]!r})."
                )

        ids = list(self.token_to_id.values())
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
            raise ValueError("All token IDs must be non-negative integers.")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate token IDs detected in vocabulary.")

        expected_range = set(range(len(self.token_to_id)))
        if set(ids) != expected_range:
            raise ValueError(
                f"Token IDs must be contiguous from 0 to {len(self.token_to_id) - 1}."
            )

        self._id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}
        self._byte_id_to_val = (
            {self.token_to_id[tok]: val for tok, val in BYTE_TOKEN_TO_VAL.items()}
            if self.byte_fallback
            else {}
        )

    @property
    def vocab_size(self) -> int:
        """Current number of tokens in the vocabulary."""
        return len(self.token_to_id)

    def _add_token(self, token: str) -> int:
        if token in self.token_to_id:
            return self.token_to_id[token]
        if len(self.token_to_id) >= self.max_vocab_size:
            raise ValueError(
                f"Cannot add token {token!r}: vocabulary reached max_vocab_size={self.max_vocab_size}."
            )
        new_id = len(self.token_to_id)
        self.token_to_id[token] = new_id
        self._id_to_token[new_id] = token
        return new_id

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_pair_freq: int = 2,
        byte_fallback: Optional[bool] = None,
    ) -> "BrainstineTokenizer":
        """Build a BPE vocabulary from raw training texts.

        Args:
            texts: Iterable of training text strings.
            vocab_size: Maximum total vocabulary size including special tokens
                (and the 256 byte-fallback tokens when ``byte_fallback=True``).
            min_pair_freq: Minimum corpus frequency required to merge a token pair.
            byte_fallback: Enable lossless UTF-8 byte fallback. Defaults to ``True``
                when ``vocab_size >= 260`` and ``False`` otherwise for small test vocabs.
        """
        if min_pair_freq < 1:
            raise ValueError(f"min_pair_freq must be >= 1, got {min_pair_freq}.")

        tokenizer = cls(vocab_size=vocab_size, byte_fallback=byte_fallback)
        chunk_counts: Counter[str] = Counter()
        char_counts: Counter[str] = Counter()

        special_pattern = tokenizer._special_regex
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(f"Expected text string, got {type(text).__name__}.")
            if not text:
                continue
            for segment in special_pattern.split(text):
                if not segment or segment in tokenizer.special_tokens:
                    continue
                for chunk in _PRETOKEN_PATTERN.findall(segment):
                    chunk_counts[chunk] += 1
                    for ch in chunk:
                        char_counts[ch] += 1

        # Add base characters in deterministic frequency-then-codepoint order.
        for ch, _ in sorted(char_counts.items(), key=lambda item: (-item[1], item[0])):
            if tokenizer.vocab_size >= tokenizer.max_vocab_size:
                break
            tokenizer._add_token(ch)

        # Build word symbol tuples weighted by chunk counts for BPE merging.
        word_freqs: Dict[Tuple[str, ...], int] = {
            tuple(chunk): count
            for chunk, count in chunk_counts.items()
            if len(chunk) > 1 and all(ch in tokenizer.token_to_id for ch in chunk)
        }

        while tokenizer.vocab_size < tokenizer.max_vocab_size and word_freqs:
            pair_counts: Counter[Tuple[str, str]] = Counter()
            for symbols, freq in word_freqs.items():
                for i in range(len(symbols) - 1):
                    pair_counts[(symbols[i], symbols[i + 1])] += freq

            if not pair_counts:
                break

            # Deterministic tie-breaking: highest frequency first, then lexicographical.
            best_freq = max(pair_counts.values())
            best_pair = min(pair for pair, count in pair_counts.items() if count == best_freq)

            if best_freq < min_pair_freq:
                break

            merged_token = best_pair[0] + best_pair[1]
            if merged_token in tokenizer.token_to_id:
                word_freqs = _apply_merge_to_corpus(word_freqs, best_pair, merged_token)
                continue

            tokenizer._add_token(merged_token)
            tokenizer.merges.append(best_pair)
            word_freqs = _apply_merge_to_corpus(word_freqs, best_pair, merged_token)

        pad_idx = 0
        while tokenizer.vocab_size < tokenizer.max_vocab_size:
            dummy_tok = f"<unused_{pad_idx}>"
            if dummy_tok not in tokenizer.token_to_id:
                tokenizer._add_token(dummy_tok)
            pad_idx += 1

        tokenizer._merge_ranks = {pair: rank for rank, pair in enumerate(tokenizer.merges)}
        tokenizer._rebuild_and_validate()
        return tokenizer

    def _encode_symbol_to_ids(self, sym: str) -> List[int]:
        """Map a symbol to its ID, falling back to UTF-8 byte tokens when enabled."""
        tok_id = self.token_to_id.get(sym)
        if tok_id is not None:
            return [tok_id]
        if self.byte_fallback:
            return [self.token_to_id[BYTE_TOKENS[b]] for b in sym.encode("utf-8")]
        return [self.unk_token_id]

    def _bpe_encode_chunk(self, chunk: str) -> List[int]:
        symbols = list(chunk)
        if not symbols:
            return []

        if len(symbols) > 1 and self._merge_ranks:
            while len(symbols) > 1:
                best_rank: Optional[int] = None
                best_pair: Optional[Tuple[str, str]] = None
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    rank = self._merge_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                merged = best_pair[0] + best_pair[1]
                new_symbols: List[str] = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

        ids: List[int] = []
        for sym in symbols:
            ids.extend(self._encode_symbol_to_ids(sym))
        return ids

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode text into a list of integer token IDs without silently dropping characters."""
        if not isinstance(text, str):
            raise TypeError(f"Expected text string, got {type(text).__name__}.")

        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)

        for segment in self._special_regex.split(text):
            if not segment:
                continue
            if segment in self.special_tokens:
                ids.append(self.special_tokens[segment])
                continue
            for chunk in _PRETOKEN_PATTERN.findall(segment):
                ids.extend(self._bpe_encode_chunk(chunk))

        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode integer token IDs back into text, reconstructing UTF-8 byte-fallback runs."""
        parts: List[str] = []
        byte_buffer = bytearray()
        special_ids = set(self.special_tokens.values())

        def flush_bytes() -> None:
            if byte_buffer:
                parts.append(bytes(byte_buffer).decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for raw_id in token_ids:
            token_id = int(raw_id)
            if token_id not in self._id_to_token:
                raise ValueError(
                    f"Unknown token ID {token_id}; valid range is [0, {self.vocab_size - 1}]."
                )

            byte_val = self._byte_id_to_val.get(token_id)
            if byte_val is not None:
                byte_buffer.append(byte_val)
                continue

            flush_bytes()
            if skip_special_tokens and token_id in special_ids:
                continue
            parts.append(self._id_to_token[token_id])

        flush_bytes()
        return "".join(parts)

    def token_from_id(self, token_id: int) -> str:
        """Return string token for an ID, raising ValueError if out of range."""
        if token_id not in self._id_to_token:
            raise ValueError(f"Token ID {token_id} not in vocabulary.")
        return self._id_to_token[token_id]

    def id_from_token(self, token: str) -> int:
        """Return ID for a token string, falling back to ``<UNK>`` ID."""
        return self.token_to_id.get(token, self.unk_token_id)

    def save(self, path: Union[str, Path]) -> Path:
        """Save vocabulary, special tokens, byte-fallback flag, and BPE merges to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        format_version = (
            _TOKENIZER_FORMAT_VERSION_V2 if self.byte_fallback else _TOKENIZER_FORMAT_VERSION_V1
        )
        payload = {
            "format_version": format_version,
            "tokenizer_type": "brainstine_bpe",
            "max_vocab_size": self.max_vocab_size,
            "byte_fallback": self.byte_fallback,
            "special_tokens": self.special_tokens,
            "token_to_id": self.token_to_id,
            "merges": [[a, b] for a, b in self.merges],
        }
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(target)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BrainstineTokenizer":
        """Load and validate a saved Brainstine tokenizer JSON file (v1 or v2)."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("tokenizer_type") != "brainstine_bpe":
            raise ValueError(
                f"Unsupported tokenizer_type: {payload.get('tokenizer_type')!r}."
            )
        version = payload.get("format_version")
        if version not in (_TOKENIZER_FORMAT_VERSION_V1, _TOKENIZER_FORMAT_VERSION_V2):
            raise ValueError(f"Unsupported tokenizer format_version: {version!r}.")

        merges = [tuple(pair) for pair in payload.get("merges", [])]
        if version == _TOKENIZER_FORMAT_VERSION_V1:
            byte_fallback = bool(payload.get("byte_fallback", False))
        else:
            byte_fallback = bool(payload.get("byte_fallback", True))

        return cls(
            vocab_size=int(payload["max_vocab_size"]),
            token_to_id=dict(payload["token_to_id"]),
            merges=merges,  # type: ignore[arg-type]
            byte_fallback=byte_fallback,
        )


def _apply_merge_to_corpus(
    word_freqs: Dict[Tuple[str, ...], int],
    pair: Tuple[str, str],
    merged_token: str,
) -> Dict[Tuple[str, ...], int]:
    """Replace all non-overlapping occurrences of ``pair`` in the corpus table."""
    first, second = pair
    updated: Dict[Tuple[str, ...], int] = {}
    for symbols, freq in word_freqs.items():
        if len(symbols) < 2:
            updated[symbols] = updated.get(symbols, 0) + freq
            continue
        new_symbols: List[str] = []
        i = 0
        changed = False
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == first and symbols[i + 1] == second:
                new_symbols.append(merged_token)
                i += 2
                changed = True
            else:
                new_symbols.append(symbols[i])
                i += 1
        key = tuple(new_symbols) if changed else symbols
        updated[key] = updated.get(key, 0) + freq
    return updated
