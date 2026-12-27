"""Independent pure-Python subword BPE tokenizer for Brainstine Model Lab.

Zero external tokenizer APIs and zero pretrained vocabularies.
Builds its vocabulary directly from user-provided training text using
regex pre-tokenization and iterative Byte-Pair Encoding (BPE) merges.

Format versions:
- ``format_version=1`` (legacy): 4 base special tokens (``<PAD>=0``, ``<UNK>=1``,
  ``<BOS>=2``, ``<EOS>=3``) without byte fallback.
- ``format_version=2`` (legacy): 4 base special tokens plus 256 lossless UTF-8
  byte-fallback tokens (``<0x00>``..``<0xFF>`` at IDs ``4..259``).
- ``format_version=3`` (current): 8 reserved atomic special tokens
  (``<PAD>=0``, ``<UNK>=1``, ``<BOS>=2``, ``<EOS>=3``, ``[SYSTEM]=4``,
  ``[USER]=5``, ``[ASSISTANT]=6``, ``[END_TURN]=7``) plus optional 256 UTF-8
  byte-fallback tokens at IDs ``8..263`` (``min_vocab_size=264``).

Migration note:
- Legacy ``v1`` and ``v2`` tokenizer JSON files remain loadable with their
  original 4-token ``special_tokens`` header, while newly trained/saved
  tokenizers use ``format_version=3`` and are rejected cleanly against
  incompatible legacy checkpoints via ``vocab_sha256`` and ``special_tokens``
  validation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SYSTEM_TOKEN = "[SYSTEM]"
USER_TOKEN = "[USER]"
ASSISTANT_TOKEN = "[ASSISTANT]"
END_TURN_TOKEN = "[END_TURN]"

BASE_SPECIAL_TOKENS: Dict[str, int] = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1,
    BOS_TOKEN: 2,
    EOS_TOKEN: 3,
}

CONVERSATION_SPECIAL_TOKENS: Dict[str, int] = {
    SYSTEM_TOKEN: 4,
    USER_TOKEN: 5,
    ASSISTANT_TOKEN: 6,
    END_TURN_TOKEN: 7,
}

SPECIAL_TOKENS: Dict[str, int] = {
    **BASE_SPECIAL_TOKENS,
    **CONVERSATION_SPECIAL_TOKENS,
}

BYTE_TOKENS: Tuple[str, ...] = tuple(f"<0x{byte_val:02X}>" for byte_val in range(256))
BYTE_TOKEN_TO_VAL: Dict[str, int] = {tok: idx for idx, tok in enumerate(BYTE_TOKENS)}
MIN_BYTE_FALLBACK_VOCAB_SIZE = len(SPECIAL_TOKENS) + len(BYTE_TOKENS)  # 264

# Splits text into reversible chunks: whitespace runs, word runs, or single punctuation/symbols.
_PRETOKEN_PATTERN = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)
_TOKENIZER_FORMAT_VERSION_V1 = 1
_TOKENIZER_FORMAT_VERSION_V2 = 2
_TOKENIZER_FORMAT_VERSION_V3 = 3


class BrainstineTokenizer:
    """From-scratch subword BPE tokenizer with atomic conversation specials and UTF-8 byte fallback."""

    def __init__(
        self,
        vocab_size: int = 4096,
        token_to_id: Optional[Dict[str, int]] = None,
        merges: Optional[Sequence[Tuple[str, str]]] = None,
        byte_fallback: Optional[bool] = None,
        special_tokens: Optional[Dict[str, int]] = None,
    ) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ValueError(f"vocab_size must be an integer, got {type(vocab_size).__name__}.")
        if vocab_size < len(BASE_SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be at least {len(BASE_SPECIAL_TOKENS)} to hold base special tokens "
                f"{list(BASE_SPECIAL_TOKENS.keys())}, got {vocab_size}."
            )

        resolved_specials = dict(SPECIAL_TOKENS if special_tokens is None else special_tokens)
        for tok, expected_id in BASE_SPECIAL_TOKENS.items():
            if resolved_specials.get(tok) != expected_id:
                raise ValueError(
                    f"Base special token {tok!r} must map to ID {expected_id}, got {resolved_specials.get(tok)!r}."
                )

        if vocab_size < len(resolved_specials):
            raise ValueError(
                f"vocab_size must be at least {len(resolved_specials)} to hold special tokens "
                f"{list(resolved_specials.keys())}, got {vocab_size}."
            )

        if byte_fallback is None:
            if token_to_id is not None:
                byte_fallback = all(tok in token_to_id for tok in BYTE_TOKENS)
            else:
                byte_fallback = vocab_size >= (len(resolved_specials) + len(BYTE_TOKENS))

        min_byte_vocab = len(resolved_specials) + len(BYTE_TOKENS)
        if byte_fallback and vocab_size < min_byte_vocab:
            raise ValueError(
                f"vocab_size must be at least {min_byte_vocab} when "
                f"byte_fallback=True ({len(resolved_specials)} special + 256 byte tokens), got {vocab_size}."
            )

        self.max_vocab_size = vocab_size
        self.byte_fallback = bool(byte_fallback)
        self.special_tokens = resolved_specials
        self.pad_token_id = self.special_tokens[PAD_TOKEN]
        self.unk_token_id = self.special_tokens[UNK_TOKEN]
        self.bos_token_id = self.special_tokens[BOS_TOKEN]
        self.eos_token_id = self.special_tokens[EOS_TOKEN]
        self.system_token_id = self.special_tokens.get(SYSTEM_TOKEN)
        self.user_token_id = self.special_tokens.get(USER_TOKEN)
        self.assistant_token_id = self.special_tokens.get(ASSISTANT_TOKEN)
        self.end_turn_token_id = self.special_tokens.get(END_TURN_TOKEN)

        if all(self.special_tokens.get(tok) == idx for tok, idx in SPECIAL_TOKENS.items()):
            self.format_version = _TOKENIZER_FORMAT_VERSION_V3
        elif self.byte_fallback:
            self.format_version = _TOKENIZER_FORMAT_VERSION_V2
        else:
            self.format_version = _TOKENIZER_FORMAT_VERSION_V1

        if token_to_id is None:
            self.token_to_id: Dict[str, int] = dict(self.special_tokens)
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
        self._chunk_cache: Dict[str, Tuple[int, ...]] = {}
        self._rebuild_and_validate()

    def _rebuild_and_validate(self) -> None:
        """Validate special tokens, byte tokens, ID uniqueness, contiguity, and max vocab size."""
        if len(self.token_to_id) > self.max_vocab_size:
            raise ValueError(
                f"Vocabulary has {len(self.token_to_id)} tokens, exceeding "
                f"max_vocab_size={self.max_vocab_size}."
            )

        for tok, expected_id in BASE_SPECIAL_TOKENS.items():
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

    @property
    def vocab_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of specials, vocabulary mapping, and merge rules."""
        canonical = json.dumps(
            {
                "format_version": self.format_version,
                "max_vocab_size": self.max_vocab_size,
                "byte_fallback": self.byte_fallback,
                "special_tokens": self.special_tokens,
                "token_to_id": self.token_to_id,
                "merges": [[a, b] for a, b in self.merges],
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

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
        """Build a BPE vocabulary from raw training texts using an incremental pair index.

        Args:
            texts: Iterable of training text strings.
            vocab_size: Maximum total vocabulary size including the 8 special tokens
                (and the 256 byte-fallback tokens when ``byte_fallback=True``).
            min_pair_freq: Minimum corpus frequency required to merge a token pair.
            byte_fallback: Enable lossless UTF-8 byte fallback. Defaults to ``True``
                when ``vocab_size >= 264`` and ``False`` otherwise for small test vocabs.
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

        # Build indexed word symbol lists weighted by chunk counts for O(delta) BPE merges.
        word_splits: List[Tuple[str, ...]] = []
        word_counts: List[int] = []
        for chunk, count in chunk_counts.items():
            if len(chunk) > 1 and all(ch in tokenizer.token_to_id for ch in chunk):
                word_splits.append(tuple(chunk))
                word_counts.append(count)

        pair_counts: Counter[Tuple[str, str]] = Counter()
        pair_to_words: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
        for w_idx, (syms, freq) in enumerate(zip(word_splits, word_counts)):
            for i in range(len(syms) - 1):
                pair = (syms[i], syms[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(w_idx)

        # Lazy max-heap storing (-freq, pair) breaks ties identically to min(pair) on Python tuples.
        heap: List[Tuple[int, Tuple[str, str]]] = [(-freq, pair) for pair, freq in pair_counts.items()]
        heapq.heapify(heap)

        while tokenizer.vocab_size < tokenizer.max_vocab_size and heap:
            best_pair: Optional[Tuple[str, str]] = None
            best_freq = 0
            while heap:
                neg_freq, candidate = heapq.heappop(heap)
                freq = -neg_freq
                if freq <= 0:
                    continue
                if pair_counts.get(candidate, 0) == freq:
                    best_pair = candidate
                    best_freq = freq
                    break

            if best_pair is None or best_freq < min_pair_freq:
                break

            first, second = best_pair
            merged_token = first + second
            if merged_token not in tokenizer.token_to_id:
                tokenizer._add_token(merged_token)
                tokenizer.merges.append(best_pair)

            affected_indices = list(pair_to_words.get(best_pair, ()))
            if not affected_indices:
                pair_counts.pop(best_pair, None)
                pair_to_words.pop(best_pair, None)
                continue

            changed_pairs: Set[Tuple[str, str]] = set()
            for w_idx in affected_indices:
                syms = word_splits[w_idx]
                if len(syms) < 2:
                    continue
                new_syms_list: List[str] = []
                i = 0
                changed = False
                n_syms = len(syms)
                while i < n_syms:
                    if i < n_syms - 1 and syms[i] == first and syms[i + 1] == second:
                        new_syms_list.append(merged_token)
                        i += 2
                        changed = True
                    else:
                        new_syms_list.append(syms[i])
                        i += 1
                if not changed:
                    continue

                freq = word_counts[w_idx]
                for i in range(n_syms - 1):
                    old_p = (syms[i], syms[i + 1])
                    pair_counts[old_p] -= freq
                    pair_to_words[old_p].discard(w_idx)
                    changed_pairs.add(old_p)

                new_syms = tuple(new_syms_list)
                word_splits[w_idx] = new_syms
                for i in range(len(new_syms) - 1):
                    new_p = (new_syms[i], new_syms[i + 1])
                    pair_counts[new_p] += freq
                    pair_to_words[new_p].add(w_idx)
                    changed_pairs.add(new_p)

            for pair in changed_pairs:
                updated_freq = pair_counts.get(pair, 0)
                if updated_freq > 0:
                    heapq.heappush(heap, (-updated_freq, pair))
                else:
                    pair_counts.pop(pair, None)
                    pair_to_words.pop(pair, None)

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
        if len(chunk) <= 64:
            cached = self._chunk_cache.get(chunk)
            if cached is not None:
                return list(cached)
        if len(chunk) == 1:
            ids = self._encode_symbol_to_ids(chunk)
            if len(self._chunk_cache) < 524288:
                self._chunk_cache[chunk] = tuple(ids)
            return ids
        symbols = list(chunk)
        if not symbols:
            return []

        merge_ranks = self._merge_ranks
        if len(symbols) > 1 and merge_ranks:
            while len(symbols) > 1:
                best_rank: Optional[int] = None
                best_pair: Optional[Tuple[str, str]] = None
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    rank = merge_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                merged = best_pair[0] + best_pair[1]
                new_symbols: List[str] = []
                i = 0
                n_syms = len(symbols)
                while i < n_syms:
                    if i < n_syms - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

        ids: List[int] = []
        tok_get = self.token_to_id.get
        for sym in symbols:
            tid = tok_get(sym)
            if tid is not None:
                ids.append(tid)
            else:
                ids.extend(self._encode_symbol_to_ids(sym))
        if len(chunk) <= 64 and len(self._chunk_cache) < 524288:
            self._chunk_cache[chunk] = tuple(ids)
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

        cache_get = self._chunk_cache.get
        bpe_fn = self._bpe_encode_chunk
        extend = ids.extend
        special_tokens = self.special_tokens
        findall = _PRETOKEN_PATTERN.findall
        for segment in self._special_regex.split(text):
            if not segment:
                continue
            sp_id = special_tokens.get(segment)
            if sp_id is not None:
                ids.append(sp_id)
                continue
            for chunk in findall(segment):
                cached = cache_get(chunk)
                if cached is not None:
                    extend(cached)
                else:
                    extend(bpe_fn(chunk))

        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(
        self,
        token_ids: Iterable[int],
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

    def whitespace_structure_token_ids(self) -> Tuple[int, ...]:
        """Return single-character structural whitespace token IDs (e.g. ``' '``, ``'\\n'``).

        Single word-separator spaces must be preserved during repetition-penalty
        decoding so penalizing repeated content words never suppresses spaces
        between words. Multi-space runs (``'  '`` or wider) remain unexempted.
        """
        ids: List[int] = []
        for ch in (" ", "\n"):
            tid = self.token_to_id.get(ch)
            if tid is not None:
                ids.append(int(tid))
            elif self.byte_fallback:
                b_tok = BYTE_TOKENS[ord(ch)]
                b_id = self.token_to_id.get(b_tok)
                if b_id is not None:
                    ids.append(int(b_id))
        return tuple(sorted(set(ids)))

    def save(self, path: Union[str, Path]) -> Path:
        """Save vocabulary, special tokens, byte-fallback flag, BPE merges, and SHA-256 to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.format_version,
            "tokenizer_type": "brainstine_bpe",
            "max_vocab_size": self.max_vocab_size,
            "byte_fallback": self.byte_fallback,
            "special_tokens": self.special_tokens,
            "special_token_ids": self.special_tokens,
            "vocab_sha256": self.vocab_sha256,
            "token_to_id": self.token_to_id,
            "merges": [[a, b] for a, b in self.merges],
        }
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(target)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BrainstineTokenizer":
        """Load and validate a saved Brainstine tokenizer JSON file (v1, v2, or v3)."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("tokenizer_type") != "brainstine_bpe":
            raise ValueError(
                f"Unsupported tokenizer_type: {payload.get('tokenizer_type')!r}."
            )
        version = payload.get("format_version")
        if version not in (
            _TOKENIZER_FORMAT_VERSION_V1,
            _TOKENIZER_FORMAT_VERSION_V2,
            _TOKENIZER_FORMAT_VERSION_V3,
        ):
            raise ValueError(f"Unsupported tokenizer format_version: {version!r}.")

        merges = [tuple(pair) for pair in payload.get("merges", [])]
        if version == _TOKENIZER_FORMAT_VERSION_V1:
            byte_fallback = bool(payload.get("byte_fallback", False))
            loaded_specials = dict(payload.get("special_tokens") or BASE_SPECIAL_TOKENS)
        elif version == _TOKENIZER_FORMAT_VERSION_V2:
            byte_fallback = bool(payload.get("byte_fallback", True))
            loaded_specials = dict(payload.get("special_tokens") or BASE_SPECIAL_TOKENS)
        else:
            byte_fallback = bool(payload.get("byte_fallback", True))
            loaded_specials = dict(payload.get("special_tokens") or SPECIAL_TOKENS)
            if loaded_specials != SPECIAL_TOKENS:
                raise ValueError(
                    f"Tokenizer format_version=3 requires exact special_tokens={SPECIAL_TOKENS}, "
                    f"got {loaded_specials}."
                )

        tokenizer = cls(
            vocab_size=int(payload["max_vocab_size"]),
            token_to_id=dict(payload["token_to_id"]),
            merges=merges,  # type: ignore[arg-type]
            byte_fallback=byte_fallback,
            special_tokens=loaded_specials,
        )
        expected_sha = payload.get("vocab_sha256")
        if isinstance(expected_sha, str) and expected_sha and tokenizer.vocab_sha256 != expected_sha:
            raise ValueError(
                f"Tokenizer vocab_sha256 mismatch: expected {expected_sha}, computed {tokenizer.vocab_sha256}."
            )
        return tokenizer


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


DEFAULT_ROUNDTRIP_TEST_SAMPLES: Tuple[str, ...] = (
    "Water is important because every cell depends on it.",
    " Leading space and trailing space ",
    "Line one\nLine two\n\nParagraph two with\ttab.",
    "Numbers: 0, 1, 42, 3.14159, 100%, and 2+2=4.",
    "Punctuation: \"Hello, world!\" — (a/b) [x:y]; 'ok'?",
    "Unicode: café naïve résumé π Δ ∑ ≤ ≥ € £ ∞ 🚀",
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
)


def verify_tokenizer_roundtrip(
    tokenizer: Any,
    samples: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Verify exact lossless encode->decode round-trips across edge cases."""
    cases = tuple(samples) if samples is not None else DEFAULT_ROUNDTRIP_TEST_SAMPLES
    failures: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []

    for idx, text in enumerate(cases):
        encoded = tokenizer.encode(text, add_bos=False, add_eos=False)
        decoded = tokenizer.decode(encoded, skip_special_tokens=True)
        roundtrip_bos_eos = tokenizer.decode(
            tokenizer.encode(text, add_bos=True, add_eos=True),
            skip_special_tokens=True,
        )
        ok = decoded == text and roundtrip_bos_eos == text
        entry = {
            "index": idx,
            "ok": ok,
            "token_count": len(encoded),
            "decoded_matches": decoded == text,
            "bos_eos_matches": roundtrip_bos_eos == text,
        }
        if not ok:
            entry["expected"] = text
            entry["decoded"] = decoded
            entry["decoded_with_bos_eos"] = roundtrip_bos_eos
            failures.append(entry)
        results.append(entry)

    return {
        "all_passed": len(failures) == 0,
        "total_cases": len(cases),
        "passed_cases": len(cases) - len(failures),
        "failures": failures,
        "vocab_size": int(tokenizer.vocab_size),
        "vocab_sha256": str(getattr(tokenizer, "vocab_sha256", "")),
        "format_version": int(getattr(tokenizer, "format_version", 0)),
    }


def _extract_tokenizer_contract(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return {
            "vocab_size": obj.get("vocab_size"),
            "format_version": obj.get("format_version"),
            "vocab_sha256": obj.get("vocab_sha256"),
            "pad_token_id": obj.get("pad_token_id"),
            "unk_token_id": obj.get("unk_token_id"),
            "bos_token_id": obj.get("bos_token_id"),
            "eos_token_id": obj.get("eos_token_id"),
            "special_tokens": obj.get("special_tokens"),
        }
    return {
        "vocab_size": int(obj.vocab_size),
        "format_version": int(getattr(obj, "format_version", 0)),
        "vocab_sha256": getattr(obj, "vocab_sha256", None),
        "pad_token_id": int(obj.pad_token_id),
        "unk_token_id": int(obj.unk_token_id),
        "bos_token_id": int(obj.bos_token_id),
        "eos_token_id": int(obj.eos_token_id),
        "special_tokens": dict(getattr(obj, "special_tokens", {})),
    }


def assert_tokenizer_compatibility(
    expected: Any,
    observed: Any,
    context: str = "train/eval/inference",
) -> Dict[str, Any]:
    """Ensure two tokenizers or saved tokenizer metadata dictionaries match exactly."""
    exp = _extract_tokenizer_contract(expected)
    obs = _extract_tokenizer_contract(observed)
    mismatches: List[str] = []
    for key in (
        "vocab_size",
        "format_version",
        "pad_token_id",
        "unk_token_id",
        "bos_token_id",
        "eos_token_id",
        "special_tokens",
        "vocab_sha256",
    ):
        ev = exp.get(key)
        ov = obs.get(key)
        if ev is not None and ov is not None and ev != ov:
            mismatches.append(f"{key}: expected={ev!r}, observed={ov!r}")
    if mismatches:
        raise ValueError(
            f"Tokenizer parity check failed ({context}): " + "; ".join(mismatches)
        )
    return {"compatible": True, "vocab_size": exp.get("vocab_size"), "vocab_sha256": exp.get("vocab_sha256")}

