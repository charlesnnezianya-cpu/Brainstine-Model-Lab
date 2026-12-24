"""Brainstine Model Lab — Phase 5 Stage 1–6 Curriculum + V3 Replay Shard Builder.

Builds an isolated, checksum-verified curriculum replay mixture dataset at
``data/corpus_phase5_curriculum/shards/`` combining:
  - Stage 1 Foundational Replay: Curated V3 + Phase 5 Main Corpus (Wikipedia EN + Gutenberg STEM)
  - Stage 2 Instruction & Dialogue: ``brainstine_sft_train_v2_cc0.jsonl`` & ``brainstine_instruction_cc0.jsonl``
    encoded with atomic Tokenizer V3 role markers (``[SYSTEM]``, ``[USER]``, ``[ASSISTANT]``, ``[END_TURN]``)
  - Stages 3–5 Verified Reasoning: ``data/reasoning_suite_phase5/train.jsonl`` (2,940 items)
  - Stage 6 Educational Explanations: Phase 3/5 Secondary STEM primers

Accounting & Isolation Rules:
  - This is a derived replay/curriculum training mixture; it adds ZERO unique corpus tokens.
  - Validation and Test splits are exact untouched copies of ``data/corpus_v3_curated/shards``
    and pass ``check_split_leakage(ngram_size=16, fail_on_doc_overlap=True)``.
  - Strictly excludes every held-out evaluation prompt (``PHASE2_GENERALIZATION_CASES`` &
    ``PHASE5_UNSEEN_EVAL_CASES``) as well as ``reasoning_suite_phase5/val.jsonl`` & ``test_ood.jsonl``.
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
from brainstine.phase5_curriculum import audit_phase5_curriculum
from brainstine.tokenizer import BrainstineTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
V3_DIR = REPO_ROOT / "data" / "corpus_v3_curated" / "shards"
P5_DIR = REPO_ROOT / "data" / "corpus_phase5" / "shards"
SEC3_DIR = REPO_ROOT / "data" / "corpus_phase3_secondary" / "shards"
SEC3E_DIR = REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "shards"
SEC5_DIR = REPO_ROOT / "data" / "corpus_phase5_secondary" / "shards"
OUT_DIR = REPO_ROOT / "data" / "corpus_phase5_curriculum" / "shards"


def _read_split_array(shards_dir: Path, split: str) -> np.ndarray:
    m_path = shards_dir / "manifest.json"
    if not m_path.is_file():
        return np.empty((0,), dtype=np.uint16)
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    parts: List[np.ndarray] = []
    for entry in manifest.get("splits", {}).get(split, []):
        meta = read_shard_metadata(shards_dir / entry["filename"])
        ms = _MappedShard(meta)
        try:
            parts.append(np.asarray(ms.read_slice(0, meta.num_tokens), dtype=np.uint16))
        finally:
            ms.close()
    return np.concatenate(parts) if parts else np.empty((0,), dtype=np.uint16)


def _format_sft_dialogues(tok: BrainstineTokenizer) -> np.ndarray:
    ids: List[int] = []
    sft_path = REPO_ROOT / "data" / "instruction" / "brainstine_sft_train_v2_cc0.jsonl"
    if sft_path.is_file():
        for ln in sft_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            parts: List[str] = []
            for m in rec.get("messages", []):
                role = str(m.get("role") or "").lower()
                content = str(m.get("content") or "").strip()
                if role == "system":
                    parts.append(f"[SYSTEM] {content} [END_TURN]")
                elif role == "user":
                    parts.append(f"[USER] {content} [END_TURN]")
                elif role == "assistant":
                    parts.append(f"[ASSISTANT] {content} [END_TURN]")
            if parts:
                ids.extend(tok.encode("\n".join(parts), add_bos=True, add_eos=True))

    inst_path = REPO_ROOT / "data" / "intelligence" / "brainstine_instruction_cc0.jsonl"
    if inst_path.is_file():
        for ln in inst_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            instr = str(rec.get("instruction") or "").strip()
            ctx = str(rec.get("context") or "").strip()
            steps = str(rec.get("reasoning_steps") or "").strip()
            resp = str(rec.get("response") or "").strip()
            user_txt = f"{instr}\nContext: {ctx}".strip() if ctx else instr
            asst_txt = f"{steps}\nAnswer: {resp}".strip() if steps else resp
            text = f"[SYSTEM] Provide clear, accurate reasoning and answers. [END_TURN]\n[USER] {user_txt} [END_TURN]\n[ASSISTANT] {asst_txt} [END_TURN]"
            ids.extend(tok.encode(text, add_bos=True, add_eos=True))
    return np.asarray(ids, dtype=np.uint16)


def _format_reasoning_train(tok: BrainstineTokenizer) -> np.ndarray:
    rs_path = REPO_ROOT / "data" / "reasoning_suite_phase5" / "train.jsonl"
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
    audit = audit_phase5_curriculum(REPO_ROOT)
    if not audit["contamination_free"]:
        raise RuntimeError(f"Contamination detected before dataset build: {audit['heldout_eval_leakage_hits']}")

    tok = BrainstineTokenizer.load(TOK_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*"):
        if old.is_file():
            old.unlink()

    v3_train = _read_split_array(V3_DIR, "train")
    p5_train = _read_split_array(P5_DIR, "train")
    sec_train = np.concatenate(
        [
            _read_split_array(SEC3_DIR, "train"),
            _read_split_array(SEC3E_DIR, "train"),
            _read_split_array(SEC5_DIR, "train"),
        ]
    )
    sft_raw = _format_sft_dialogues(tok)
    rs_raw = _format_reasoning_train(tok)

    # Bounded replay/curriculum budgets (interleaved at block boundaries with EOS isolation):
    # Note: raw_sft_tokens (~14K) and raw_rs_tokens (~163K) are up-weighted via curriculum replay
    # so SFT/QA/reasoning actually appear inside a 150–500 step run without overwhelming V3 prose.
    v3_take = min(len(v3_train), 1_200_000)
    p5_take = min(len(p5_train), 800_000)
    sft_stream = np.tile(sft_raw, 12)[:180_000] if len(sft_raw) else sft_raw
    rs_stream = np.tile(rs_raw, 2)[:320_000] if len(rs_raw) else rs_raw
    sec_stream = np.tile(sec_train, 2)[:140_000] if len(sec_train) else sec_train

    eos = np.array([tok.eos_token_id], dtype=np.uint16)
    streams = [
        ("v3_replay", v3_train[:v3_take], 48_000),
        ("phase5_main", p5_train[:p5_take], 32_000),
        ("stage2_sft_qa", sft_stream, 8_000),
        ("stages3_5_reasoning", rs_stream, 14_000),
        ("stage6_secondary_stem", sec_stream, 6_000),
    ]
    positions = {name: 0 for name, _, _ in streams}
    used = {name: 0 for name, _, _ in streams}
    chunks: List[np.ndarray] = []

    while any(positions[name] < len(arr) for name, arr, _ in streams):
        for name, arr, blk in streams:
            pos = positions[name]
            if pos < len(arr):
                end = min(pos + blk, len(arr))
                chunks.append(arr[pos:end])
                chunks.append(eos)
                used[name] += int(end - pos)
                positions[name] = end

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

    v3_manifest = json.loads((V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    val_entries: List[Dict[str, Any]] = []
    test_entries: List[Dict[str, Any]] = []
    for split_name, target_list in (("val", val_entries), ("test", test_entries)):
        for entry in v3_manifest["splits"][split_name]:
            shutil.copy2(V3_DIR / entry["filename"], OUT_DIR / entry["filename"])
            target_list.append(dict(entry))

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
            "name": "corpus_phase5_curriculum_stages_1_to_6",
            "is_derived_curriculum_mixture": True,
            "adds_new_unique_corpus_tokens": False,
            "raw_unique_source_tokens": {
                "stage2_sft_qa": int(len(sft_raw)),
                "stages3_5_reasoning": int(len(rs_raw)),
                "stage6_secondary_stem": int(len(sec_train)),
            },
            "scheduled_mixture_tokens": used,
            "scheduled_fractions": {k: round(v / total_tok, 4) for k, v in used.items()},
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
    for s_name, s_entries in (("train", train_entries), ("val", val_entries), ("test", test_entries)):
        (OUT_DIR / f"manifest_{s_name}.json").write_text(
            json.dumps({"split": s_name, "shards": s_entries, "num_tokens": sum(e["num_tokens"] for e in s_entries)}, indent=2) + "\n",
            encoding="utf-8",
        )

    ds_val = validate_dataset_dir(OUT_DIR, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)
    leak = check_split_leakage(OUT_DIR, ngram_size=16, fail_on_doc_overlap=True)
    summary = {
        "valid": bool(ds_val.get("valid", False)),
        "manifest_sha256": compute_file_sha256(manifest_path),
        "total_train_tokens": manifest["total_train_tokens"],
        "total_val_tokens": manifest["total_val_tokens"],
        "total_test_tokens": manifest["total_test_tokens"],
        "curriculum_audit_contamination_free": audit["contamination_free"],
        "raw_unique_source_tokens": manifest["dataset"]["raw_unique_source_tokens"],
        "scheduled_mixture_tokens": used,
        "scheduled_fractions": manifest["dataset"]["scheduled_fractions"],
        "leakage_detected": bool(leak.get("leakage_detected", False)),
    }
    (OUT_DIR.parent / "curriculum_mix_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
