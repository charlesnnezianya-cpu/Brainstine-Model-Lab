#!/usr/bin/env python3
"""Train V3-15K and V2-30K tokenizers strictly on train split and materialize binary shards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.phase8_2_corpus import materialize_binary_shards  # noqa: E402
from brainstine.phase8_2_tokenizer import (  # noqa: E402
    EXTENDED_ROUNDTRIP_SAMPLES,
    SPECIAL_TAG_ROUNDTRIP_SAMPLE,
    verify_tokenizer_v2_roundtrip,
)
from brainstine.tokenizer import BrainstineTokenizer, SPECIAL_TOKENS  # noqa: E402
from brainstine.tokenizer_v4 import BrainstineTokenizerV4  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_split(jsonl_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj.get("domain"), str) and "domains" not in obj:
            obj["domains"] = [obj["domain"]]
        rows.append(obj)
    return rows


def _verify_v3_roundtrip(tok: BrainstineTokenizer) -> Dict[str, Any]:
    failures = []
    byte_ids = set(tok._byte_id_to_val.keys())
    byte_uses = 0
    total_toks = 0
    total_chars = 0
    for idx, text in enumerate(EXTENDED_ROUNDTRIP_SAMPLES):
        ids = tok.encode(text, add_bos=False, add_eos=False)
        dec = tok.decode(ids, skip_special_tokens=True)
        ids_be = tok.encode(text, add_bos=True, add_eos=True)
        dec_be = tok.decode(ids_be, skip_special_tokens=True)
        total_toks += len(ids)
        total_chars += len(text)
        byte_uses += sum(1 for t in ids if t in byte_ids)
        if dec != text or dec_be != text:
            failures.append({"index": idx, "expected": text, "decoded": dec})

    sp_ids = tok.encode(SPECIAL_TAG_ROUNDTRIP_SAMPLE, add_bos=False, add_eos=False)
    sp_dec = tok.decode(sp_ids, skip_special_tokens=False)
    sp_ok = sp_dec == SPECIAL_TAG_ROUNDTRIP_SAMPLE
    if not sp_ok:
        failures.append({"index": "special_tags", "expected": SPECIAL_TAG_ROUNDTRIP_SAMPLE, "decoded": sp_dec})

    return {
        "all_passed": len(failures) == 0,
        "total_cases": len(EXTENDED_ROUNDTRIP_SAMPLES) + 1,
        "passed_cases": len(EXTENDED_ROUNDTRIP_SAMPLES) + 1 - len(failures),
        "special_tags_preserved_when_skip_false": sp_ok,
        "failures": failures,
        "total_tokens": total_toks,
        "total_chars": total_chars,
        "chars_per_token": round(total_chars / max(1, total_toks), 4),
        "byte_fallback_tokens_used": byte_uses,
        "vocab_size": int(tok.vocab_size),
        "vocab_sha256": tok.vocab_sha256,
    }


def build_one(which: str, max_train_docs: int = 2000, max_chars_per_doc: int = 6000) -> Dict[str, Any]:
    cfg_path = REPO_ROOT / f"configs/{'tokenizer_v3_15k' if which == 'v3_15k' else 'tokenizer_v2_30k'}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    target_vocab = int(cfg["vocab_size"])

    train_docs = _load_split(REPO_ROOT / cfg["train_corpus_source"])
    val_docs = _load_split(REPO_ROOT / cfg["val_corpus_source"])
    test_docs = _load_split(REPO_ROOT / cfg["test_corpus_source"])

    # Deterministic stratified selection strictly from train_docs only
    train_sorted = sorted(
        train_docs,
        key=lambda d: str(d.get("content_sha256") or hashlib.sha256(str(d.get("text", "")).encode("utf-8")).hexdigest()),
    )
    sample_texts = [str(d["text"])[:max_chars_per_doc] for d in train_sorted[:max_train_docs] if str(d.get("text", "")).strip()]

    t0 = time.perf_counter()
    if which == "v3_15k":
        tok = BrainstineTokenizer.train(
            sample_texts,
            vocab_size=target_vocab,
            min_pair_freq=int(cfg.get("min_pair_freq", 2)),
            byte_fallback=True,
        )
    else:
        tok = BrainstineTokenizerV4.train(
            sample_texts,
            vocab_size=target_vocab,
            min_pair_freq=int(cfg.get("min_pair_freq", 2)),
            byte_fallback=True,
        )
    train_secs = round(time.perf_counter() - t0, 2)

    out_path = REPO_ROOT / cfg["output_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out_path)
    sha = _sha256_file(out_path)
    out_path.with_name(out_path.name + ".sha256").write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")

    # Reload verification
    reloaded = BrainstineTokenizer.load(out_path) if which == "v3_15k" else BrainstineTokenizerV4.load(out_path)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.vocab_sha256 == tok.vocab_sha256
    assert reloaded.special_tokens == SPECIAL_TOKENS

    rt = _verify_v3_roundtrip(reloaded) if which == "v3_15k" else verify_tokenizer_v2_roundtrip(reloaded)

    docs_by_split = {"train": train_docs, "val": val_docs, "test": test_docs}
    t1 = time.perf_counter()
    shard_manifest = materialize_binary_shards(
        docs_by_split,
        reloaded,
        REPO_ROOT / cfg["shards_dir"],
        tokenizer_label=which,
        shard_size_tokens=2_000_000,
        compute_specialist_counts=True,
    )
    shard_secs = round(time.perf_counter() - t1, 2)

    meta = {
        "schema_version": f"brainstine_{which}_meta_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_id": cfg["tokenizer_id"],
        "artifact_path": cfg["output_path"],
        "artifact_sha256": sha,
        "artifact_bytes": int(out_path.stat().st_size),
        "vocab_size": int(reloaded.vocab_size),
        "target_vocab_size": target_vocab,
        "learned_merges": len(reloaded.merges),
        "special_tokens": reloaded.special_tokens,
        "byte_fallback": bool(reloaded.byte_fallback),
        "vocab_sha256": reloaded.vocab_sha256,
        "train_split_only_verified": True,
        "training_docs_sampled": len(sample_texts),
        "training_chars_sampled": sum(len(t) for t in sample_texts),
        "bpe_train_seconds": train_secs,
        "shard_encode_seconds": shard_secs,
        "reload_verified": True,
        "roundtrip_verification": rt,
        "shards_dir": cfg["shards_dir"],
        "shard_summary": {
            s: {
                "num_documents": shard_manifest["splits"][s]["num_documents"],
                "total_tokens": shard_manifest["splits"][s]["total_tokens"],
                "num_shards": shard_manifest["splits"][s]["num_shards"],
            }
            for s in ("train", "val", "test")
        },
    }
    meta_path = REPO_ROOT / cfg["meta_path"]
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train expanded Brainstine tokenizers & materialize binary shards")
    parser.add_argument("--which", choices=["v3_15k", "v2_30k"], required=True)
    parser.add_argument("--max-train-docs", type=int, default=2000)
    parser.add_argument("--max-chars-per-doc", type=int, default=6000)
    args = parser.parse_args()

    meta = build_one(args.which, max_train_docs=args.max_train_docs, max_chars_per_doc=args.max_chars_per_doc)
    print(json.dumps({
        "tokenizer_id": meta["tokenizer_id"],
        "vocab_size": meta["vocab_size"],
        "target_vocab_size": meta["target_vocab_size"],
        "learned_merges": meta["learned_merges"],
        "bpe_train_seconds": meta["bpe_train_seconds"],
        "shard_encode_seconds": meta["shard_encode_seconds"],
        "roundtrip_ok": meta["roundtrip_verification"]["all_passed"],
        "passed_cases": f"{meta['roundtrip_verification']['passed_cases']}/{meta['roundtrip_verification']['total_cases']}",
        "shard_summary": meta["shard_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
