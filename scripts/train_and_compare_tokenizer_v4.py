#!/usr/bin/env python3
"""Train Tokenizer V4 (leading-space BPE) on balanced verified 49-subject data and compare vs V3.

Preserves production `data/corpus_phase10/tokenizer_v3.json` untouched.
Saves new experimental tokenizer to `data/corpus_v2_20m/tokenizer_v4.json` and
quantitative comparison report to `data/corpus_v2_20m/tokenizer_v3_vs_v4_report.json`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

CORPUS_DIR = ROOT / "data" / "corpus_v2_20m"
SPLITS_DIR = CORPUS_DIR / "splits"
TOK_V3_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
TOK_V4_OUT = CORPUS_DIR / "tokenizer_v4.json"
EVAL_49_PATH = ROOT / "data" / "eval_49subjects_neural_only_v1.json"
REPORT_OUT = CORPUS_DIR / "tokenizer_v3_vs_v4_report.json"


def _load_balanced_train_texts(path: Path, per_subject: int = 8, seed: int = 42) -> List[str]:
    by_subj: Dict[str, List[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = (r.get("text") or "").strip()
            if not txt:
                continue
            subj = str(r.get("canonical_subject") or r.get("subject") or "unknown")
            by_subj[subj].append(txt[:4000])
    rng = random.Random(seed)
    texts: List[str] = []
    for subj in sorted(by_subj):
        pool = by_subj[subj]
        rng.shuffle(pool)
        texts.extend(pool[:per_subject])
    return texts


def _load_all_texts(path: Path, max_docs: int = 0) -> List[str]:
    out: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = (r.get("text") or "").strip()
            if txt:
                out.append(txt)
            if max_docs > 0 and len(out) >= max_docs:
                break
    return out


def _eval_tokenizer(tok: Any, texts: List[str], *, space_token_ids: set[int]) -> Dict[str, Any]:
    total_tokens = 0
    total_bytes = 0
    standalone_space = 0
    eos_ok = 0
    bos_ok = 0
    roundtrip_exact = 0
    roundtrip_checked = 0

    for idx, txt in enumerate(texts):
        ids = tok.encode(txt, add_bos=True, add_eos=True)
        total_tokens += len(ids)
        total_bytes += len(txt.encode("utf-8"))
        standalone_space += sum(1 for tid in ids if tid in space_token_ids)
        if ids and ids[0] == tok.bos_token_id:
            bos_ok += 1
        if ids and ids[-1] == tok.eos_token_id:
            eos_ok += 1
        if idx < 40:
            roundtrip_checked += 1
            if tok.decode(ids, skip_special_tokens=True) == txt:
                roundtrip_exact += 1

    return {
        "docs": len(texts),
        "total_tokens": total_tokens,
        "total_utf8_bytes": total_bytes,
        "bytes_per_token": round(total_bytes / float(max(1, total_tokens)), 4),
        "standalone_space_tokens": standalone_space,
        "standalone_space_fraction": round(standalone_space / float(max(1, total_tokens)), 4),
        "bos_exact_count": bos_ok,
        "eos_exact_count": eos_ok,
        "roundtrip_exact": f"{roundtrip_exact}/{roundtrip_checked}",
        "roundtrip_all_exact": roundtrip_exact == roundtrip_checked,
    }


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    tok_v3 = BrainstineTokenizer.load(TOK_V3_PATH)
    train_sample_for_fit = _load_balanced_train_texts(SPLITS_DIR / "train_docs.jsonl", per_subject=6, seed=42)
    print(f"Training Tokenizer V4 (vocab_size=4096) on {len(train_sample_for_fit)} balanced 49-subject train excerpts...")
    tok_v4 = BrainstineTokenizerV4.train(train_sample_for_fit, vocab_size=4096, min_pair_freq=2, byte_fallback=True)
    tok_v4.save(TOK_V4_OUT)

    # Identify any pure-space token IDs in each tokenizer
    v3_space_ids = {i for t, i in tok_v3.token_to_id.items() if t == " "}
    v4_space_ids = {i for t, i in tok_v4.token_to_id.items() if t == " "}

    eval_sets = {
        "train_balanced_sample": _load_balanced_train_texts(SPLITS_DIR / "train_docs.jsonl", per_subject=6, seed=137),
        "val_full_163": _load_all_texts(SPLITS_DIR / "val_docs.jsonl"),
        "test_full_257": _load_all_texts(SPLITS_DIR / "test_docs.jsonl"),
        "probes_49subjects_55": [
            f"{p['prompt']} {p.get('reference_completion', '').strip()}"
            for p in json.loads(EVAL_49_PATH.read_text(encoding="utf-8"))
        ],
    }

    comparison: Dict[str, Any] = {}
    for name, texts in eval_sets.items():
        m3 = _eval_tokenizer(tok_v3, texts, space_token_ids=v3_space_ids)
        m4 = _eval_tokenizer(tok_v4, texts, space_token_ids=v4_space_ids)
        comp = round(m3["total_tokens"] / float(max(1, m4["total_tokens"])), 4)
        comparison[name] = {
            "v3": m3,
            "v4": m4,
            "v3_to_v4_token_ratio": comp,
            "token_reduction_pct": round((1.0 - (m4["total_tokens"] / float(max(1, m3["total_tokens"])))) * 100.0, 2),
        }

    report = {
        "report_version": "brainstine_tokenizer_v3_vs_v4_pure_python_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_v3_preserved": True,
        "v3_promoted_or_replaced": False,
        "v4_promoted_to_production": False,
        "promotion_note": (
            "Pure-Python tokenization benchmark only. Neural perplexity/BPB validation on GPU "
            "is still required before promoting V4 over V3 in production."
        ),
        "v3": {
            "path": str(TOK_V3_PATH.relative_to(ROOT)),
            "vocab_size": tok_v3.vocab_size,
            "vocab_sha256": tok_v3.vocab_sha256,
            "file_sha256": _file_sha256(TOK_V3_PATH),
            "pure_space_token_ids": sorted(v3_space_ids),
        },
        "v4": {
            "path": str(TOK_V4_OUT.relative_to(ROOT)),
            "vocab_size": tok_v4.vocab_size,
            "vocab_sha256": tok_v4.vocab_sha256,
            "file_sha256": _file_sha256(TOK_V4_OUT),
            "pure_space_token_ids": sorted(v4_space_ids),
            "trained_on_docs": len(train_sample_for_fit),
        },
        "comparison": comparison,
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["comparison"], indent=2))
    print(f"Saved {TOK_V4_OUT} and {REPORT_OUT}")


if __name__ == "__main__":
    main()
