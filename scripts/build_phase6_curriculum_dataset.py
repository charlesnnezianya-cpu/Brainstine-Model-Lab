"""Brainstine Model Lab — Phase 6 Structured Curriculum Dataset & Isolated Eval Splits Builder."""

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
from brainstine.phase6_curriculum import (
    audit_phase6_curriculum,
    build_isolated_capability_eval_splits,
    build_multiturn_sft_records,
)
from brainstine.tokenizer import BrainstineTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
V3_DIR = REPO_ROOT / "data" / "corpus_v3_curated" / "shards"
P5_DIR = REPO_ROOT / "data" / "corpus_phase5" / "shards"
P6_DIR = REPO_ROOT / "data" / "corpus_phase6" / "shards"
SEC6_DIR = REPO_ROOT / "data" / "corpus_phase6_secondary" / "shards"
CURR_ROOT = REPO_ROOT / "data" / "corpus_phase6_curriculum"
OUT_SHARDS = CURR_ROOT / "shards"


def _read_split_array(shards_dir: Path, split: str) -> np.ndarray:
    m_path = shards_dir / "manifest.json"
    if not m_path.is_file():
        return np.empty((0,), dtype=np.uint16)
    m = json.loads(m_path.read_text(encoding="utf-8"))
    parts: List[np.ndarray] = []
    for entry in m.get("splits", {}).get(split, []):
        meta = read_shard_metadata(shards_dir / entry["filename"])
        ms = _MappedShard(meta)
        try:
            parts.append(np.asarray(ms.read_slice(0, meta.num_tokens), dtype=np.uint16))
        finally:
            ms.close()
    return np.concatenate(parts) if parts else np.empty((0,), dtype=np.uint16)


def _format_reasoning_train(tok: BrainstineTokenizer) -> np.ndarray:
    rs_path = REPO_ROOT / "data" / "reasoning_suite_phase6" / "train.jsonl"
    ids: List[int] = []
    if rs_path.is_file():
        for ln in rs_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            txt = (
                f"[USER] Question: {rec['prompt']} [END_TURN]\n"
                f"[ASSISTANT] {rec['solution_steps']} Final answer: {rec['final_answer']} [END_TURN]"
            )
            ids.extend(tok.encode(txt, add_bos=True, add_eos=True))
    return np.asarray(ids, dtype=np.uint16)


def main() -> None:
    CURR_ROOT.mkdir(parents=True, exist_ok=True)
    eval_dir = CURR_ROOT / "eval_splits"
    eval_dir.mkdir(parents=True, exist_ok=True)
    OUT_SHARDS.mkdir(parents=True, exist_ok=True)
    for old in OUT_SHARDS.glob("*"):
        if old.is_file():
            old.unlink()

    # 1. Write isolated val/test capability evaluation splits (33 + 33) and multi-turn SFT train set (120)
    mt_records = build_multiturn_sft_records()
    mt_path = CURR_ROOT / "multiturn_train.jsonl"
    mt_path.write_text("\n".join(json.dumps(r) for r in mt_records) + "\n", encoding="utf-8")

    cap_splits = build_isolated_capability_eval_splits()
    val_jsonl = eval_dir / "val_by_capability.jsonl"
    test_jsonl = eval_dir / "test_by_capability.jsonl"
    val_jsonl.write_text("\n".join(json.dumps(r) for r in cap_splits["val"]) + "\n", encoding="utf-8")
    test_jsonl.write_text("\n".join(json.dumps(r) for r in cap_splits["test"]) + "\n", encoding="utf-8")

    # 2. Strict contamination audit BEFORE sharding
    audit = audit_phase6_curriculum(REPO_ROOT)
    if not audit["contamination_free"]:
        raise RuntimeError(f"HARD STOP: curriculum contamination detected: {audit['leakage_hits']}")

    tok = BrainstineTokenizer.load(TOK_PATH)
    v3_tr = _read_split_array(V3_DIR, "train")
    p6_tr = _read_split_array(P6_DIR, "train")
    p5_tr = _read_split_array(P5_DIR, "train")
    sec6_tr = _read_split_array(SEC6_DIR, "train")
    rs6_raw = _format_reasoning_train(tok)

    mt_ids: List[int] = []
    for rec in mt_records:
        mt_ids.extend(tok.encode(rec["text"], add_bos=True, add_eos=True))
    sft_path = REPO_ROOT / "data" / "instruction" / "brainstine_sft_train_v2_cc0.jsonl"
    if sft_path.is_file():
        for ln in sft_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            parts = [f"[{str(m.get('role', '')).upper()}] {str(m.get('content', '')).strip()} [END_TURN]" for m in rec.get("messages", [])]
            if parts:
                mt_ids.extend(tok.encode("\n".join(parts), add_bos=True, add_eos=True))
    mt_arr = np.asarray(mt_ids, dtype=np.uint16)

    # Anti-forgetting replay schedule (~2.06M mixture tokens)
    v3_stream = v3_tr[: min(len(v3_tr), 800_000)]
    p6_stream = p6_tr[: min(len(p6_tr), 350_000)]
    p5_stream = p5_tr[: min(len(p5_tr), 250_000)]
    mt_stream = np.tile(mt_arr, 12)[:180_000] if len(mt_arr) else mt_arr
    rs_stream = rs6_raw[:300_000] if len(rs6_raw) else rs6_raw
    sec_stream = sec6_tr[:180_000] if len(sec6_tr) else sec6_tr

    eos = np.array([tok.eos_token_id], dtype=np.uint16)
    streams = [
        ("v3_replay", v3_stream, 40_000),
        ("phase6_main", p6_stream, 18_000),
        ("phase5_main", p5_stream, 12_000),
        ("stage2_multiturn_sft", mt_stream, 9_000),
        ("stages3_5_reasoning_p6", rs_stream, 15_000),
        ("stage6_secondary_stem_p6", sec_stream, 9_000),
    ]
    positions = {k: 0 for k, _, _ in streams}
    used = {k: 0 for k, _, _ in streams}
    chunks: List[np.ndarray] = []
    while any(positions[k] < len(arr) for k, arr, _ in streams):
        for k, arr, blk in streams:
            pos = positions[k]
            if pos < len(arr):
                end = min(pos + blk, len(arr))
                chunks.append(arr[pos:end])
                chunks.append(eos)
                used[k] += int(end - pos)
                positions[k] = end

    mixed_train = np.concatenate(chunks)
    shard_size = 550_000
    train_entries: List[Dict[str, Any]] = []
    for idx, st in enumerate(range(0, len(mixed_train), shard_size)):
        seg = mixed_train[st : st + shard_size]
        fname = f"train_{idx:04d}.bin"
        meta = write_token_shard(OUT_SHARDS / fname, seg.tolist(), vocab_size=tok.vocab_size)
        train_entries.append({"filename": fname, "num_tokens": int(meta.num_tokens), "dtype_code": int(meta.dtype_code), "sha256": str(meta.sha256)})

    v3_manifest = json.loads((V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    val_entries: List[Dict[str, Any]] = []
    test_entries: List[Dict[str, Any]] = []
    for sp, lst in (("val", val_entries), ("test", test_entries)):
        for entry in v3_manifest["splits"][sp]:
            shutil.copy2(V3_DIR / entry["filename"], OUT_SHARDS / entry["filename"])
            lst.append(dict(entry))

    total_tok = max(1, sum(used.values()))
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "vocab_size": tok.vocab_size,
        "pad_token_id": tok.pad_token_id,
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "tokenizer": v3_manifest["tokenizer"],
        "dataset": {
            "name": "corpus_phase6_curriculum_stages_1_to_6",
            "is_derived_curriculum_mixture": True,
            "adds_new_unique_corpus_tokens": False,
            "scheduled_mixture_tokens": used,
            "scheduled_fractions": {k: round(v / total_tok, 4) for k, v in used.items()},
        },
        "streaming_status": "completed",
        "total_train_tokens": int(len(mixed_train)),
        "total_val_tokens": int(sum(e["num_tokens"] for e in val_entries)),
        "total_test_tokens": int(sum(e["num_tokens"] for e in test_entries)),
        "splits": {"train": train_entries, "val": val_entries, "test": test_entries},
    }
    (OUT_SHARDS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for s_name, s_entries in (("train", train_entries), ("val", val_entries), ("test", test_entries)):
        (OUT_SHARDS / f"manifest_{s_name}.json").write_text(
            json.dumps({"split": s_name, "shards": s_entries, "num_tokens": sum(e["num_tokens"] for e in s_entries)}, indent=2) + "\n",
            encoding="utf-8",
        )

    ds_val = validate_dataset_dir(OUT_SHARDS, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)
    leak = check_split_leakage(OUT_SHARDS, ngram_size=16, fail_on_doc_overlap=True)
    summary = {
        "valid": bool(ds_val.get("valid")),
        "leakage_detected": bool(leak.get("leakage_detected")),
        "contamination_free": audit["contamination_free"],
        "manifest_sha256": compute_file_sha256(OUT_SHARDS / "manifest.json"),
        "total_train_tokens": manifest["total_train_tokens"],
        "total_val_tokens": manifest["total_val_tokens"],
        "total_test_tokens": manifest["total_test_tokens"],
        "scheduled_fractions": manifest["dataset"]["scheduled_fractions"],
        "audit": audit,
    }
    (CURR_ROOT / "curriculum_mix_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
