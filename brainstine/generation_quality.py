"""Pure-Python repetition-loop detection and text/token diversity diagnostics.

Contains zero PyTorch or external dependencies so corpus, CLI, and unit tests
can audit generated text and training-run outputs deterministically on any runtime.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Dict, Optional, Sequence

_WHITESPACE_ONLY_RE = re.compile(r"^\s+$")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _distinct_n(items: Sequence[Any], n: int) -> float:
    if len(items) < n or n <= 0:
        return 1.0 if items else 0.0
    total = len(items) - n + 1
    unique = len({tuple(items[i : i + n]) for i in range(total)})
    return round(unique / float(total), 6)


def _repeated_ngram_ratio(items: Sequence[Any], n: int) -> float:
    if len(items) < n or n <= 0:
        return 0.0
    grams = [tuple(items[i : i + n]) for i in range(len(items) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return round(repeated / float(len(grams)), 6)


def _max_consecutive_repeat(items: Sequence[Any]) -> int:
    if not items:
        return 0
    best = 1
    cur = 1
    prev = items[0]
    for item in items[1:]:
        if item == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            prev = item
            cur = 1
    return best


def analyze_generation_quality(
    output: str | Sequence[int],
    tokenizer: Optional[Any] = None,
    ngram_size: int = 3,
) -> Dict[str, Any]:
    """Analyze generated tokens or text for repetition loops, spacing health, and diversity."""
    token_ids: Sequence[int]
    text: str

    if isinstance(output, str):
        text = output
        if tokenizer is not None:
            token_ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        else:
            token_ids = []
    else:
        token_ids = [int(t) for t in output]
        text = tokenizer.decode(token_ids, skip_special_tokens=True) if tokenizer is not None else ""

    words = _WORD_RE.findall(text.lower())
    seq_for_metrics: Sequence[Any] = token_ids if token_ids else words

    top_token = None
    top_token_share = 0.0
    whitespace_token_ratio = 0.0
    if token_ids:
        tok_counts = Counter(token_ids)
        top_id, top_cnt = tok_counts.most_common(1)[0]
        top_token_share = round(top_cnt / float(len(token_ids)), 6)
        if tokenizer is not None:
            try:
                top_token = tokenizer.token_from_id(int(top_id))
            except Exception:
                top_token = str(top_id)
            ws_cnt = 0
            for tid in token_ids:
                try:
                    tok_str = tokenizer.token_from_id(int(tid))
                except Exception:
                    tok_str = ""
                if _WHITESPACE_ONLY_RE.match(tok_str):
                    ws_cnt += 1
            whitespace_token_ratio = round(ws_cnt / float(len(token_ids)), 6)
        else:
            top_token = str(top_id)

    top_word = None
    top_word_share = 0.0
    if words:
        word_counts = Counter(words)
        top_word, top_word_cnt = word_counts.most_common(1)[0]
        top_word_share = round(top_word_cnt / float(len(words)), 6)

    distinct_1 = _distinct_n(seq_for_metrics, 1)
    distinct_2 = _distinct_n(seq_for_metrics, 2)
    distinct_3 = _distinct_n(seq_for_metrics, 3)
    repeated_ngram_ratio = _repeated_ngram_ratio(words if len(words) >= ngram_size else seq_for_metrics, ngram_size)
    max_consec_tokens = _max_consecutive_repeat(token_ids)
    max_consec_words = _max_consecutive_repeat(words)

    has_loop = bool(
        (len(words) >= 8 and top_word_share >= 0.45)
        or (len(words) >= 6 and repeated_ngram_ratio >= 0.35)
        or max_consec_words >= 3
        or max_consec_tokens >= 5
        or (len(words) >= 8 and distinct_2 < 0.45)
    )

    # Check if words collapsed without spaces (e.g., abnormally long run of letters without spaces).
    glued_word_count = sum(1 for w in words if len(w) >= 24)

    return {
        "char_count": len(text),
        "word_count": len(words),
        "token_count": len(token_ids),
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "distinct_3": distinct_3,
        "repeated_ngram_ratio": repeated_ngram_ratio,
        "max_consecutive_token_repeat": max_consec_tokens,
        "max_consecutive_word_repeat": max_consec_words,
        "top_token": top_token,
        "top_token_share": top_token_share,
        "top_word": top_word,
        "top_word_share": top_word_share,
        "whitespace_token_ratio": whitespace_token_ratio,
        "glued_long_word_count": glued_word_count,
        "has_repetition_loop": has_loop,
    }


def detect_repetition_loop(
    output: str | Sequence[int],
    tokenizer: Optional[Any] = None,
    ngram_size: int = 3,
) -> bool:
    """Return True if generated output exhibits degenerate token or phrase looping."""
    return bool(analyze_generation_quality(output, tokenizer=tokenizer, ngram_size=ngram_size)["has_repetition_loop"])
