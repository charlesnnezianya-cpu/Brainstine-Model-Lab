"""Brainstine Phase 8.2 — Versioned 16,384-Vocab Tokenizer V2 (Strictly Separate from V3)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .tokenizer import BrainstineTokenizer, DEFAULT_ROUNDTRIP_TEST_SAMPLES
from .tokenizer_v4 import BrainstineTokenizerV4

DEFAULT_V2_VOCAB_SIZE = 16_384
TOKENIZER_V3_PATH = Path("data/corpus_phase10/tokenizer_v3.json")

EXTENDED_ROUNDTRIP_SAMPLES: Tuple[str, ...] = DEFAULT_ROUNDTRIP_TEST_SAMPLES + (
    "Español: ¿Cómo estás? ¡Maßnahme! Français: œuvre, naïve, façade.",
    "Mathematics: ∀x ∈ ℝ, x² ≥ 0; ∫₀¹ e⁻ˣ dx ≈ 0.6321; ∑ᵢ₌₁ⁿ i = n(n+1)/2.",
    "Multilingual: 日本語テスト 한국어 العربية हिन्दी Ελληνικά",
    "Indentation:\n    def f(x):\n        if x > 0:\n            return x * 2\n        return 0\n",
    "Whitespace edge cases:   triple space\t\tdouble tab\r\nCRLF line.",
)

SPECIAL_TAG_ROUNDTRIP_SAMPLE = "Special tags: [SYSTEM] hello [USER] 2+2? [ASSISTANT] 4 [END_TURN]"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tokenizer_v2_roundtrip(
    tokenizer: BrainstineTokenizerV4,
    samples: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    cases = tuple(samples) if samples is not None else EXTENDED_ROUNDTRIP_SAMPLES
    failures: List[Dict[str, Any]] = []
    byte_fallback_uses = 0
    total_tokens = 0
    total_chars = 0
    byte_ids = set(tokenizer._byte_id_to_val.keys())

    for idx, text in enumerate(cases):
        ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        ids_be = tokenizer.encode(text, add_bos=True, add_eos=True)
        decoded_be = tokenizer.decode(ids_be, skip_special_tokens=True)
        ok = decoded == text and decoded_be == text
        total_tokens += len(ids)
        total_chars += len(text)
        byte_fallback_uses += sum(1 for t in ids if t in byte_ids)
        if not ok:
            failures.append(
                {
                    "index": idx,
                    "expected": text,
                    "decoded": decoded,
                    "decoded_with_bos_eos": decoded_be,
                }
            )

    # Separately verify atomic special tokens survive intact when skip_special_tokens=False
    sp_ids = tokenizer.encode(SPECIAL_TAG_ROUNDTRIP_SAMPLE, add_bos=False, add_eos=False)
    sp_decoded = tokenizer.decode(sp_ids, skip_special_tokens=False)
    sp_ok = sp_decoded == SPECIAL_TAG_ROUNDTRIP_SAMPLE
    if not sp_ok:
        failures.append(
            {
                "index": "special_tags",
                "expected": SPECIAL_TAG_ROUNDTRIP_SAMPLE,
                "decoded": sp_decoded,
            }
        )

    return {
        "all_passed": len(failures) == 0,
        "total_cases": len(cases) + 1,
        "passed_cases": len(cases) + 1 - len(failures),
        "special_tags_preserved_when_skip_false": sp_ok,
        "failures": failures,
        "total_tokens": total_tokens,
        "total_chars": total_chars,
        "chars_per_token": round(total_chars / max(1, total_tokens), 4),
        "byte_fallback_tokens_used": byte_fallback_uses,
        "vocab_size": int(tokenizer.vocab_size),
        "vocab_sha256": tokenizer.vocab_sha256,
        "format_version": int(tokenizer.format_version),
        "tokenizer_type": tokenizer.tokenizer_type,
    }


def benchmark_tokenizer_efficiency(
    tok_v3: BrainstineTokenizer,
    tok_v2: BrainstineTokenizerV4,
    texts: Sequence[str],
) -> Dict[str, Any]:
    total_chars = 0
    total_bytes = 0
    v3_tokens = 0
    v2_tokens = 0
    v3_space_id = tok_v3.token_to_id.get(" ")
    v2_space_id = tok_v2.token_to_id.get(" ")
    v3_space_toks = 0
    v2_space_toks = 0

    for text in texts:
        if not text:
            continue
        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))
        e3 = tok_v3.encode(text)
        e2 = tok_v2.encode(text)
        v3_tokens += len(e3)
        v2_tokens += len(e2)
        if v3_space_id is not None:
            v3_space_toks += sum(1 for t in e3 if t == v3_space_id)
        if v2_space_id is not None:
            v2_space_toks += sum(1 for t in e2 if t == v2_space_id)

    token_reduction_pct = (1.0 - (v2_tokens / max(1, v3_tokens))) * 100.0
    return {
        "num_docs": len(texts),
        "total_chars": total_chars,
        "total_utf8_bytes": total_bytes,
        "v3_4k": {
            "vocab_size": tok_v3.vocab_size,
            "total_tokens": v3_tokens,
            "chars_per_token": round(total_chars / max(1, v3_tokens), 4),
            "bytes_per_token": round(total_bytes / max(1, v3_tokens), 4),
            "standalone_space_share_pct": round(100.0 * v3_space_toks / max(1, v3_tokens), 2),
        },
        "v2_16k": {
            "vocab_size": tok_v2.vocab_size,
            "total_tokens": v2_tokens,
            "chars_per_token": round(total_chars / max(1, v2_tokens), 4),
            "bytes_per_token": round(total_bytes / max(1, v2_tokens), 4),
            "standalone_space_share_pct": round(100.0 * v2_space_toks / max(1, v2_tokens), 2),
        },
        "v2_token_reduction_vs_v3_pct": round(token_reduction_pct, 2),
        "effective_context_gain_multiplier": round(v3_tokens / max(1, v2_tokens), 3),
    }


def train_and_save_tokenizer_v2_16k(
    train_texts: Iterable[str],
    output_dir: Union[str, Path],
    *,
    vocab_size: int = DEFAULT_V2_VOCAB_SIZE,
    min_pair_freq: int = 2,
    efficiency_eval_texts: Optional[Sequence[str]] = None,
    tokenizer_v3_path: Union[str, Path] = TOKENIZER_V3_PATH,
    source_note: str = "approved_local_train_split_only",
) -> Tuple[BrainstineTokenizerV4, Dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    text_list = [t for t in train_texts if isinstance(t, str) and t]
    if not text_list:
        raise ValueError("Cannot train Tokenizer V2 with empty training text collection.")

    tok = BrainstineTokenizerV4.train(
        text_list,
        vocab_size=vocab_size,
        min_pair_freq=min_pair_freq,
        byte_fallback=True,
    )
    tok_path = out / "tokenizer_v2_16k.json"
    tok.save(tok_path)
    sha = _sha256_file(tok_path)
    tok_path.with_name(tok_path.name + ".sha256").write_text(
        f"{sha}  {tok_path.name}\n", encoding="utf-8"
    )

    roundtrip = verify_tokenizer_v2_roundtrip(tok)
    unused_count = sum(1 for k in tok.token_to_id if k.startswith("<unused_"))

    efficiency: Optional[Dict[str, Any]] = None
    v3_p = Path(tokenizer_v3_path)
    if v3_p.is_file() and efficiency_eval_texts:
        tok_v3 = BrainstineTokenizer.load(v3_p)
        efficiency = benchmark_tokenizer_efficiency(tok_v3, tok, efficiency_eval_texts)

    meta = {
        "schema_version": "brainstine_tokenizer_v2_16k_meta_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(tok_path),
        "artifact_sha256": sha,
        "artifact_bytes": int(tok_path.stat().st_size),
        "tokenizer_type": tok.tokenizer_type,
        "format_version": int(tok.format_version),
        "vocab_size": int(tok.vocab_size),
        "max_vocab_size": int(tok.max_vocab_size),
        "learned_merges": len(tok.merges),
        "unused_padding_slots": int(unused_count),
        "byte_fallback": bool(tok.byte_fallback),
        "vocab_sha256": tok.vocab_sha256,
        "training_docs_used": len(text_list),
        "training_chars_used": sum(len(t) for t in text_list),
        "source_note": source_note,
        "compatible_with_v1_checkpoints": False,
        "roundtrip_verification": roundtrip,
        "efficiency_vs_v3": efficiency,
    }
    (out / "tokenizer_v2_16k.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return tok, meta


def assert_model_tokenizer_compatible(model: Any, tokenizer: Any) -> Dict[str, Any]:
    cfg = model.config
    tok_v = int(tokenizer.vocab_size)
    cfg_v = int(cfg.vocab_size)
    if tok_v != cfg_v:
        raise ValueError(
            f"TOKENIZER_MODEL_INCOMPATIBLE: tokenizer.vocab_size={tok_v} != model.config.vocab_size={cfg_v}. "
            "Do NOT mix V1/Tokenizer-V3 (4096) IDs with V2/Tokenizer-V2 (16384) models."
        )
    for field in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if int(getattr(tokenizer, field)) != int(getattr(cfg, field)):
            raise ValueError(
                f"TOKENIZER_MODEL_INCOMPATIBLE: {field} mismatch "
                f"tokenizer={getattr(tokenizer, field)} vs model={getattr(cfg, field)}"
            )
    return {
        "compatible": True,
        "vocab_size": tok_v,
        "tokenizer_format_version": int(getattr(tokenizer, "format_version", 0)),
        "tokenizer_vocab_sha256": str(getattr(tokenizer, "vocab_sha256", "")),
    }
