"""Experimental Brainstine Tokenizer v4 — Leading-Space Subword BPE (Non-Breaking).

Kept strictly separate from ``BrainstineTokenizer`` v3 so existing v3 tokenizers,
shards, and checkpoints remain 100% untouched and incompatible formats cannot mix.

Key architectural change vs v3:
- v3 pre-tokenization ``r"\\s+|\\w+|[^\\w\\s]"`` isolates every space as a standalone
  token (``' '`` = 36.53% of ``corpus_phase16_v1`` train tokens).
- v4 attaches a single leading space directly to the following word, number, or
  punctuation run (GPT-2-style pre-tokenization, keeping exact UTF-8 losslessness
  with the same 8 special tokens at IDs ``0..7`` and 256 byte-fallback tokens at
  IDs ``8..263``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .tokenizer import (
    BASE_SPECIAL_TOKENS,
    BYTE_TOKEN_TO_VAL,
    BYTE_TOKENS,
    SPECIAL_TOKENS,
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    END_TURN_TOKEN,
)

# Leading-space pre-tokenization: attaches a single ASCII space to the following token chunk,
# preserving exact lossless round-trip for trailing spaces, multi-space runs, and newlines.
_PRETOKEN_PATTERN_V4 = re.compile(
    r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s*[\r\n]+|\s+(?!\S)|\s+",
    re.UNICODE,
)
_FORMAT_VERSION_V4 = 4
_TOKENIZER_TYPE_V4 = "brainstine_bpe_v4"


class BrainstineTokenizerV4:
    """Non-breaking experimental leading-space BPE tokenizer with UTF-8 byte fallback."""

    def __init__(
        self,
        vocab_size: int = 4096,
        token_to_id: Optional[Dict[str, int]] = None,
        merges: Optional[Sequence[Tuple[str, str]]] = None,
        byte_fallback: bool = True,
        special_tokens: Optional[Dict[str, int]] = None,
    ) -> None:
        resolved_specials = dict(SPECIAL_TOKENS if special_tokens is None else special_tokens)
        if resolved_specials != SPECIAL_TOKENS:
            raise ValueError(
                f"Tokenizer v4 requires exact special_tokens={SPECIAL_TOKENS}, got {resolved_specials}."
            )
        min_vocab = len(resolved_specials) + (len(BYTE_TOKENS) if byte_fallback else 0)
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be >= {min_vocab}, got {vocab_size}.")

        self.max_vocab_size = int(vocab_size)
        self.byte_fallback = bool(byte_fallback)
        self.special_tokens = resolved_specials
        self.format_version = _FORMAT_VERSION_V4
        self.tokenizer_type = _TOKENIZER_TYPE_V4

        self.pad_token_id = self.special_tokens[PAD_TOKEN]
        self.unk_token_id = self.special_tokens[UNK_TOKEN]
        self.bos_token_id = self.special_tokens[BOS_TOKEN]
        self.eos_token_id = self.special_tokens[EOS_TOKEN]
        self.system_token_id = self.special_tokens[SYSTEM_TOKEN]
        self.user_token_id = self.special_tokens[USER_TOKEN]
        self.assistant_token_id = self.special_tokens[ASSISTANT_TOKEN]
        self.end_turn_token_id = self.special_tokens[END_TURN_TOKEN]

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
        if len(self.token_to_id) > self.max_vocab_size:
            raise ValueError("Vocabulary exceeds max_vocab_size.")
        for tok, expected_id in BASE_SPECIAL_TOKENS.items():
            if self.token_to_id.get(tok) != expected_id:
                raise ValueError(f"Special token {tok!r} must map to {expected_id}.")
        ids = list(self.token_to_id.values())
        if len(set(ids)) != len(ids) or set(ids) != set(range(len(ids))):
            raise ValueError("Token IDs must be unique and contiguous from 0.")
        self._id_to_token = {i: t for t, i in self.token_to_id.items()}
        self._byte_id_to_val = (
            {self.token_to_id[tok]: val for tok, val in BYTE_TOKEN_TO_VAL.items()}
            if self.byte_fallback
            else {}
        )

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def vocab_sha256(self) -> str:
        canonical = json.dumps(
            {
                "format_version": self.format_version,
                "tokenizer_type": self.tokenizer_type,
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
            raise ValueError(f"Vocabulary reached max_vocab_size={self.max_vocab_size}.")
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
        byte_fallback: bool = True,
    ) -> "BrainstineTokenizerV4":
        """Train leading-space BPE strictly on provided training texts."""
        if min_pair_freq < 1:
            raise ValueError(f"min_pair_freq must be >= 1, got {min_pair_freq}.")

        tok = cls(vocab_size=vocab_size, byte_fallback=byte_fallback)
        chunk_counts: Counter[str] = Counter()
        char_counts: Counter[str] = Counter()
        special_pattern = tok._special_regex

        for text in texts:
            if not text:
                continue
            for seg in special_pattern.split(text):
                if not seg or seg in tok.special_tokens:
                    continue
                for chunk in _PRETOKEN_PATTERN_V4.findall(seg):
                    chunk_counts[chunk] += 1
                    for ch in chunk:
                        char_counts[ch] += 1

        for ch, _ in sorted(char_counts.items(), key=lambda item: (-item[1], item[0])):
            if tok.vocab_size >= tok.max_vocab_size:
                break
            tok._add_token(ch)

        word_splits: List[Tuple[str, ...]] = []
        word_counts: List[int] = []
        for chunk, count in chunk_counts.items():
            if len(chunk) > 1 and all(ch in tok.token_to_id for ch in chunk):
                word_splits.append(tuple(chunk))
                word_counts.append(count)

        pair_counts: Counter[Tuple[str, str]] = Counter()
        pair_to_words: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
        for w_idx, (syms, freq) in enumerate(zip(word_splits, word_counts)):
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                pair_counts[p] += freq
                pair_to_words[p].add(w_idx)

        heap: List[Tuple[int, Tuple[str, str]]] = [(-freq, p) for p, freq in pair_counts.items()]
        heapq.heapify(heap)

        while tok.vocab_size < tok.max_vocab_size and heap:
            best_pair: Optional[Tuple[str, str]] = None
            best_freq = 0
            while heap:
                neg_freq, cand = heapq.heappop(heap)
                freq = -neg_freq
                if freq > 0 and pair_counts.get(cand, 0) == freq:
                    best_pair = cand
                    best_freq = freq
                    break
            if best_pair is None or best_freq < min_pair_freq:
                break

            first, second = best_pair
            merged = first + second
            if merged not in tok.token_to_id:
                tok._add_token(merged)
                tok.merges.append(best_pair)

            affected = list(pair_to_words.get(best_pair, ()))
            if not affected:
                pair_counts.pop(best_pair, None)
                pair_to_words.pop(best_pair, None)
                continue

            changed: Set[Tuple[str, str]] = set()
            for w_idx in affected:
                syms = word_splits[w_idx]
                n = len(syms)
                if n < 2:
                    continue
                new_list: List[str] = []
                i = 0
                did_change = False
                while i < n:
                    if i < n - 1 and syms[i] == first and syms[i + 1] == second:
                        new_list.append(merged)
                        i += 2
                        did_change = True
                    else:
                        new_list.append(syms[i])
                        i += 1
                if not did_change:
                    continue
                freq = word_counts[w_idx]
                for i in range(n - 1):
                    op = (syms[i], syms[i + 1])
                    pair_counts[op] -= freq
                    pair_to_words[op].discard(w_idx)
                    changed.add(op)
                ns = tuple(new_list)
                word_splits[w_idx] = ns
                for i in range(len(ns) - 1):
                    np_pair = (ns[i], ns[i + 1])
                    pair_counts[np_pair] += freq
                    pair_to_words[np_pair].add(w_idx)
                    changed.add(np_pair)

            for p in changed:
                uf = pair_counts.get(p, 0)
                if uf > 0:
                    heapq.heappush(heap, (-uf, p))
                else:
                    pair_counts.pop(p, None)
                    pair_to_words.pop(p, None)

        pad_idx = 0
        while tok.vocab_size < tok.max_vocab_size:
            dt = f"<unused_{pad_idx}>"
            if dt not in tok.token_to_id:
                tok._add_token(dt)
            pad_idx += 1

        tok._merge_ranks = {p: r for r, p in enumerate(tok.merges)}
        tok._rebuild_and_validate()
        return tok

    def _encode_sym(self, sym: str) -> List[int]:
        tid = self.token_to_id.get(sym)
        if tid is not None:
            return [tid]
        if self.byte_fallback:
            return [self.token_to_id[BYTE_TOKENS[b]] for b in sym.encode("utf-8")]
        return [self.unk_token_id]

    def _encode_chunk(self, chunk: str) -> List[int]:
        if len(chunk) <= 64:
            cached = self._chunk_cache.get(chunk)
            if cached is not None:
                return list(cached)
        if len(chunk) == 1:
            ids = self._encode_sym(chunk)
            if len(self._chunk_cache) < 524288:
                self._chunk_cache[chunk] = tuple(ids)
            return ids
        syms = list(chunk)
        merge_ranks = self._merge_ranks
        if len(syms) > 1 and merge_ranks:
            while len(syms) > 1:
                best_rank: Optional[int] = None
                best_pair: Optional[Tuple[str, str]] = None
                for i in range(len(syms) - 1):
                    p = (syms[i], syms[i + 1])
                    r = merge_ranks.get(p)
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_pair = p
                if best_pair is None:
                    break
                merged = best_pair[0] + best_pair[1]
                out_s: List[str] = []
                i = 0
                n_syms = len(syms)
                while i < n_syms:
                    if i < n_syms - 1 and (syms[i], syms[i + 1]) == best_pair:
                        out_s.append(merged)
                        i += 2
                    else:
                        out_s.append(syms[i])
                        i += 1
                syms = out_s
        ids: List[int] = []
        tok_get = self.token_to_id.get
        for s in syms:
            tid = tok_get(s)
            if tid is not None:
                ids.append(tid)
            else:
                ids.extend(self._encode_sym(s))
        if len(chunk) <= 64 and len(self._chunk_cache) < 524288:
            self._chunk_cache[chunk] = tuple(ids)
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}.")
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)
        cache_get = self._chunk_cache.get
        enc_fn = self._encode_chunk
        extend = ids.extend
        special_tokens = self.special_tokens
        findall = _PRETOKEN_PATTERN_V4.findall
        for seg in self._special_regex.split(text):
            if not seg:
                continue
            sp_id = special_tokens.get(seg)
            if sp_id is not None:
                ids.append(sp_id)
                continue
            for chunk in findall(seg):
                cached = cache_get(chunk)
                if cached is not None:
                    extend(cached)
                else:
                    extend(enc_fn(chunk))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        parts: List[str] = []
        byte_buf = bytearray()
        special_ids = set(self.special_tokens.values())

        def flush() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_id in token_ids:
            tid = int(raw_id)
            if tid not in self._id_to_token:
                raise ValueError(f"Unknown token ID {tid}.")
            bv = self._byte_id_to_val.get(tid)
            if bv is not None:
                byte_buf.append(bv)
                continue
            flush()
            if skip_special_tokens and tid in special_ids:
                continue
            parts.append(self._id_to_token[tid])
        flush()
        return "".join(parts)

    def token_from_id(self, token_id: int) -> str:
        if token_id not in self._id_to_token:
            raise ValueError(f"Token ID {token_id} not in vocab.")
        return self._id_to_token[token_id]

    def whitespace_structure_token_ids(self) -> Tuple[int, ...]:
        """Return single-character structural whitespace token IDs (e.g. ``' '``, ``'\\n'``)."""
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
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.format_version,
            "tokenizer_type": self.tokenizer_type,
            "max_vocab_size": self.max_vocab_size,
            "byte_fallback": self.byte_fallback,
            "special_tokens": self.special_tokens,
            "vocab_sha256": self.vocab_sha256,
            "token_to_id": self.token_to_id,
            "merges": [[a, b] for a, b in self.merges],
        }
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BrainstineTokenizerV4":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("tokenizer_type") != _TOKENIZER_TYPE_V4 or payload.get("format_version") != _FORMAT_VERSION_V4:
            raise ValueError(
                f"Expected {_TOKENIZER_TYPE_V4} v{_FORMAT_VERSION_V4}, got "
                f"{payload.get('tokenizer_type')!r} v{payload.get('format_version')!r}."
            )
        tok = cls(
            vocab_size=int(payload["max_vocab_size"]),
            token_to_id=dict(payload["token_to_id"]),
            merges=[tuple(p) for p in payload.get("merges", [])],  # type: ignore[arg-type]
            byte_fallback=bool(payload.get("byte_fallback", True)),
            special_tokens=dict(payload.get("special_tokens") or SPECIAL_TOKENS),
        )
        expected = payload.get("vocab_sha256")
        if expected and tok.vocab_sha256 != expected:
            raise ValueError("Tokenizer v4 vocab_sha256 mismatch.")
        return tok
