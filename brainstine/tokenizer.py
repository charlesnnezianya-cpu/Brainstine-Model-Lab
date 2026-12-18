"""Independent pure-Python subword BPE tokenizer for Brainstine Model Lab.

Zero external tokenizer APIs and zero pretrained vocabularies.
Builds its vocabulary directly from user-provided training text using
regex pre-tokenization and iterative Byte-Pair Encoding (BPE) merges.

Known limitations:
- Pure-Python BPE training is suitable for small-to-medium experimentation
  corpora (kilobytes to a few megabytes). For gigabyte-scale pretraining in a
  later phase, replace the trainer loop with a faster native backend while
  keeping the same saved vocabulary schema.
- Unseen characters not present in the training corpus map to ``<UNK>``,
  which loses the original symbol during decoding. (A future byte-fallback
  upgrade can eliminate ``<UNK>`` completely.)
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

# Splits text into reversible chunks: whitespace runs, word runs, or single punctuation/symbols.
_PRETOKEN_PATTERN = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)
_TOKENIZER_FORMAT_VERSION = 1


class BrainstineTokenizer:
    """From-scratch subword BPE tokenizer with special token support and JSON persistence."""

    def __init__(
        self,
        vocab_size: int = 4096,
        token_to_id: Optional[Dict[str, int]] = None,
        merges: Optional[Sequence[Tuple[str, str]]] = None,
    ) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ValueError(f"vocab_size must be an integer, got {type(vocab_size).__name__}.")
        if vocab_size < len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be at least {len(SPECIAL_TOKENS)} to hold special tokens "
                f"{list(SPECIAL_TOKENS.keys())}, got {vocab_size}."
            )

        self.max_vocab_size = vocab_size
        self.special_tokens = dict(SPECIAL_TOKENS)
        self.pad_token_id = SPECIAL_TOKENS[PAD_TOKEN]
        self.unk_token_id = SPECIAL_TOKENS[UNK_TOKEN]
        self.bos_token_id = SPECIAL_TOKENS[BOS_TOKEN]
        self.eos_token_id = SPECIAL_TOKENS[EOS_TOKEN]

        if token_to_id is None:
            self.token_to_id: Dict[str, int] = dict(SPECIAL_TOKENS)
        else:
            self.token_to_id = dict(token_to_id)

        self.merges: List[Tuple[str, str]] = [tuple(pair) for pair in (merges or [])]  # type: ignore[misc]
        self._merge_ranks: Dict[Tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._special_regex = re.compile(
            "(" + "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )
        self._id_to_token: Dict[int, str] = {}
        self._rebuild_and_validate()

    def _rebuild_and_validate(self) -> None:
        """Validate special tokens, ID uniqueness, contiguity, and max vocab size."""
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
    ) -> "BrainstineTokenizer":
        """Build a BPE vocabulary from raw training texts.

        Args:
            texts: Iterable of training text strings.
            vocab_size: Maximum total vocabulary size including special tokens.
            min_pair_freq: Minimum corpus frequency required to merge a token pair.
        """
        if min_pair_freq < 1:
            raise ValueError(f"min_pair_freq must be >= 1, got {min_pair_freq}.")

        tokenizer = cls(vocab_size=vocab_size)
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
                # Avoid duplicate tokens in vocab; stop merging identical forms.
                word_freqs = _apply_merge_to_corpus(word_freqs, best_pair, merged_token)
                continue

            tokenizer._add_token(merged_token)
            tokenizer.merges.append(best_pair)
            word_freqs = _apply_merge_to_corpus(word_freqs, best_pair, merged_token)

        tokenizer._merge_ranks = {pair: rank for rank, pair in enumerate(tokenizer.merges)}
        tokenizer._rebuild_and_validate()
        return tokenizer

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

        return [self.token_to_id.get(sym, self.unk_token_id) for sym in symbols]

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode text into a list of integer token IDs."""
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
        """Decode integer token IDs back into text."""
        parts: List[str] = []
        special_ids = set(self.special_tokens.values())
        for raw_id in token_ids:
            token_id = int(raw_id)
            if token_id not in self._id_to_token:
                raise ValueError(
                    f"Unknown token ID {token_id}; valid range is [0, {self.vocab_size - 1}]."
                )
            if skip_special_tokens and token_id in special_ids:
                continue
            parts.append(self._id_to_token[token_id])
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
        """Save vocabulary, special tokens, and BPE merges to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": _TOKENIZER_FORMAT_VERSION,
            "tokenizer_type": "brainstine_bpe",
            "max_vocab_size": self.max_vocab_size,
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
        """Load and validate a saved Brainstine tokenizer JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("tokenizer_type") != "brainstine_bpe":
            raise ValueError(
                f"Unsupported tokenizer_type: {payload.get('tokenizer_type')!r}."
            )
        if payload.get("format_version") != _TOKENIZER_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported tokenizer format_version: {payload.get('format_version')!r}."
            )
        merges = [tuple(pair) for pair in payload.get("merges", [])]
        return cls(
            vocab_size=int(payload["max_vocab_size"]),
            token_to_id=dict(payload["token_to_id"]),
            merges=merges,  # type: ignore[arg-type]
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
