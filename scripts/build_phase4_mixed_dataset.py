"""Brainstine Model Lab — Phase 4 Mixed-Corpus V3 Replay Shard Builder.

Builds an isolated, checksum-verified mixed-corpus dataset at
`data/corpus_phase4_mixed/shards/` to counteract the mild domain-shift drift
observed after Phase 3's Gutenberg-heavy 50-step delta run.

Composition (train split — interleaved at block boundaries preserving EOS):
- ~50% replay from `data/corpus_v3_curated/shards` (49-subject balanced V3 baseline)
- ~48% new tokens from `data/corpus_phase3/shards` (unique Phase 3 delta)
- ~2% STEM tutoring tokens from `corpus_phase3_secondary` + `corpus_phase3_secondary_ext`

Validation and Test splits:
- Exact isolated copies of `data/corpus_v3_curated/shards` `val` & `test` splits
  so val/test metrics are directly comparable to Phase 1/2/3 and never contaminated.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List

import numpy as np

from brainstine.dataset import (
    _MappedShard,
    compute_file_sha256,
    read_shard_metadata,
    validate_dataset_dir,
    write_token_shard,
)
from brainstine.engine import check_split_leakage
from brainstine.tokenizer import BrainstineTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
V3_DIR = REPO_ROOT / "data" / "corpus_v3_curated" / "shards"
P3_DIR = REPO_ROOT / "data" / "corpus_phase3" / "shards"
SEC1_DIR = REPO_ROOT / "data" / "corpus_phase3_secondary" / "shards"
SEC2_DIR = REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "shards"
OUT_DIR = REPO_ROOT / "data" / "corpus_phase4_mixed" / "shards"


def _read_split_array(shards_dir: Path, split: str) -> np.ndarray:
    manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
    parts: List[np.ndarray] = []
    for entry in manifest.get("splits", {}).get(split, []):
        meta = read_shard_metadata(shards_dir / entry["filename"])
        ms = _MappedShard(meta)
        try:
            vals = ms.read_slice(0, meta.num_tokens)
            parts.append(np.asarray(vals, dtype=np.uint16))
        finally:
            ms.close()
    return np.concatenate(parts) if parts else np.empty((0,), dtype=np.uint16)


def main() -> None:
    tok = BrainstineTokenizer.load(TOK_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Clear only our own Phase 4 mixed output dir if re-running.
    for old in OUT_DIR.glob("*"):
        if old.is_file():
            old.unlink()

    v3_train = _read_split_array(V3_DIR, "train")
    p3_train = _read_split_array(P3_DIR, "train")
    sec1_train = _read_split_array(SEC1_DIR, "train")
    sec2_train = _read_split_array(SEC2_DIR, "train")
    sec_train = np.concatenate([sec1_train, sec2_train])

    # Interleave 500k-style blocks deterministically: 1.50M V3 replay + 1.44M P3 + all ~57K STEM.
    # Keeps every block strictly separated by EOS token so document isolation holds.
    eos = np.array([tok.eos_token_id], dtype=np.uint16)
    block_size = 64_000
    v3_take = min(len(v3_train), 1_500_000)
    p3_take = min(len(p3_train), 1_440_000)

    chunks: List[np.ndarray] = []
    v3_pos = 0
    p3_pos = 0
    sec_pos = 0
    v3_used = 0
    p3_used = 0
    sec_used = 0
    sec_chunk_size = max(1, min(len(sec_train), 4_000))

    while v3_pos < v3_take or p3_pos < p3_take or sec_pos < len(sec_train):
        if v3_pos < v3_take:
            end = min(v3_pos + block_size, v3_take)
            chunks.append(v3_train[v3_pos:end])
            chunks.append(eos)
            v3_used += int(end - v3_pos)
            v3_pos = end
        if p3_pos < p3_take:
            end = min(p3_pos + block_size, p3_take)
            chunks.append(p3_train[p3_pos:end])
            chunks.append(eos)
            p3_used += int(end - p3_pos)
            p3_pos = end
        if sec_pos < len(sec_train):
            end = min(sec_pos + sec_chunk_size, len(sec_train))
            chunks.append(sec_train[sec_pos:end])
            chunks.append(eos)
            sec_used += int(end - sec_pos)
            sec_pos = end

    mixed_train = np.concatenate(chunks)
    shard_size = 500_000
    train_entries: List[Dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(mixed_train), shard_size)):
        seg = mixed_train[start : start + shard_size]
        fname = f"train_{idx:04d}.bin"
        meta = write_token_shard(OUT_DIR / fname, seg.tolist(), vocab_size=tok.vocab_size)
        train_entries.append(
            {
                "filename": fname,
                "num_tokens": int(meta.num_tokens),
                "dtype_code": int(meta.dtype_code),
                "sha256": str(meta.sha256),
            }
        )

    # Copy exact isolated V3 val & test shards untouched so comparisons stay apples-to-apples.
    v3_manifest = json.loads((V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    val_entries: List[Dict[str, Any]] = []
    test_entries: List[Dict[str, Any]] = []
    for split_name, target_list in (("val", val_entries), ("test", test_entries)):
        for entry in v3_manifest["splits"][split_name]:
            shutil.copy2(V3_DIR / entry["filename"], OUT_DIR / entry["filename"])
            target_list.append(dict(entry))

    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "vocab_size": tok.vocab_size,
        "pad_token_id": tok.pad_token_id,
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "tokenizer": v3_manifest["tokenizer"],
        "dataset": {
            "name": "corpus_phase4_mixed_v3_replay",
            "sources": {
                "v3_curated_replay_tokens": v3_used,
                "phase3_delta_tokens": p3_used,
                "secondary_stem_tokens": sec_used,
                "v3_replay_fraction": round(v3_used / max(1, v3_used + p3_used + sec_used), 4),
                "phase3_delta_fraction": round(p3_used / max(1, v3_used + p3_used + sec_used), 4),
                "secondary_stem_fraction": round(sec_used / max(1, v3_used + p3_used + sec_used), 4),
            },
            "val_test_source": "exact_copy_of_corpus_v3_curated_isolated",
        },
        "streaming_status": "completed",
        "total_train_tokens": int(len(mixed_train)),
        "total_val_tokens": int(sum(e["num_tokens"] for e in val_entries)),
        "total_test_tokens": int(sum(e["num_tokens"] for e in test_entries)),
        "splits": {"train": train_entries, "val": val_entries, "test": test_entries},
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Save per-split convenience manifests too.
    for s_name, s_entries in (("train", train_entries), ("val", val_entries), ("test", test_entries)):
        (OUT_DIR / f"manifest_{s_name}.json").write_text(
            json.dumps({"split": s_name, "shards": s_entries, "num_tokens": sum(e["num_tokens"] for e in s_entries)}, indent=2) + "\n",
            encoding="utf-8",
        )

    ds_val = validate_dataset_dir(OUT_DIR, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)
    leak = check_split_leakage(OUT_DIR, ngram_size=16, fail_on_doc_overlap=True)
    summary = {
        "valid": ds_val.get("valid"),
        "manifest_sha256": compute_file_sha256(manifest_path),
        "total_train_tokens": manifest["total_train_tokens"],
        "total_val_tokens": manifest["total_val_tokens"],
        "total_test_tokens": manifest["total_test_tokens"],
        "composition": manifest["dataset"]["sources"],
        "leakage_detected": leak.get("leakage_detected"),
    }
    (OUT_DIR.parent / "mix_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
