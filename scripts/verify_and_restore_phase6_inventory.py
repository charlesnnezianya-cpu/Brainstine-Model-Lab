"""Brainstine Model Lab — Phase 6 Independent Inventory Audit & Non-Destructive Shard Rematerialization.

1. Audits all expected Phase 1–5 checkpoints (2,000, 2,050, 2,200, 2,275, 2,350) and
   records exact on-disk status without ever assuming reported artifacts are present.
2. Rematerializes `.bin` token shards from the preserved source `.jsonl` splits when
   `.gitignore`-excluded `.bin` binaries are missing after a container respawn, then
   runs strict checksum, vocab-bound, and n-gram leakage verification.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from brainstine import (
    BrainstineTokenizer,
    build_shards_from_doc_jsonl,
    compute_file_sha256,
    prepare_sharded_dataset_from_splits,
    validate_dataset_dir,
)
from brainstine.data_pipeline import iter_jsonl_records
from brainstine.engine import check_split_leakage

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
EXPECTED_TOK_VOCAB_SHA256 = "4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7"

EXPECTED_HISTORICAL_CHECKPOINTS: List[Dict[str, Any]] = [
    {
        "path": "checkpoints/phase1_lm/best_val.pt",
        "step": 2000,
        "expected_bytes": 74574243,
        "expected_sha256": "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d",
    },
    {
        "path": "checkpoints/phase3_lm/brainstine_step_002050.pt",
        "step": 2050,
        "expected_bytes": 74571875,
        "expected_sha256": "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4",
    },
    {
        "path": "checkpoints/phase4_lm/brainstine_step_002200.pt",
        "step": 2200,
        "expected_bytes": 74572771,
        "expected_sha256": "364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666",
    },
    {
        "path": "checkpoints/phase4_lm/best_val_phase4.pt",
        "step": 2200,
        "expected_bytes": 74572771,
        "expected_sha256": "364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666",
    },
    {
        "path": "checkpoints/phase5_lm/best_val_phase5.pt",
        "step": 2275,
        "expected_bytes": 74573091,
        "expected_sha256": "e96ff9f6f78421286f1ec03bed54a2091b0d589be13e8ceea8b9a6f69b6ef39d",
    },
    {
        "path": "checkpoints/phase5_lm/brainstine_step_002350.pt",
        "step": 2350,
        "expected_bytes": 74573411,
        "expected_sha256": "f4fdb40f7da40ef470bd76900cfd7f012f6ac5b81b7e2c6c003bd93e89cefaf9",
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _shards_present(shards_dir: Path) -> bool:
    m_path = shards_dir / "manifest.json"
    if not m_path.is_file():
        return False
    m = json.loads(m_path.read_text(encoding="utf-8"))
    entries = [e for sp in m.get("splits", {}).values() for e in sp]
    return bool(entries) and all((shards_dir / e["filename"]).is_file() for e in entries)


def main() -> None:
    tok = BrainstineTokenizer.load(TOK_PATH)
    assert tok.vocab_sha256 == EXPECTED_TOK_VOCAB_SHA256, "Tokenizer V3 vocab hash mismatch!"

    # 1. Audit checkpoints independently on disk (never assume presence)
    ckpt_audit: List[Dict[str, Any]] = []
    any_pt_found = sorted(str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.rglob("*.pt") if ".venv" not in p.parts)
    for item in EXPECTED_HISTORICAL_CHECKPOINTS:
        p = REPO_ROOT / item["path"]
        exists = p.is_file()
        actual_sha = _sha256(p) if exists else None
        actual_bytes = p.stat().st_size if exists else 0
        ckpt_audit.append(
            {
                **item,
                "exists_on_disk": exists,
                "actual_bytes": actual_bytes,
                "actual_sha256": actual_sha,
                "sha256_match": (actual_sha == item["expected_sha256"]) if exists else False,
            }
        )

    # 2. Rematerialize missing .bin shards strictly from preserved source JSONLs
    restored: List[Dict[str, Any]] = []

    v3_shards = REPO_ROOT / "data" / "corpus_v3_curated" / "shards"
    if not _shards_present(v3_shards):
        splits = REPO_ROOT / "data" / "corpus_v3_curated" / "splits"
        tr = list(iter_jsonl_records(splits / "train_docs.jsonl"))
        va = list(iter_jsonl_records(splits / "val_docs.jsonl"))
        te = list(iter_jsonl_records(splits / "test_docs.jsonl"))
        prepare_sharded_dataset_from_splits(
            train_texts=tr,
            val_texts=va,
            test_texts=te,
            tokenizer=tok,
            output_dir=v3_shards,
            tokens_per_shard=500_000,
            overwrite=True,
            deduplicate=True,
            dataset_metadata={"name": "corpus_v3_curated_restored", "rematerialized_from_splits": True},
        )
        restored.append({"dataset": "corpus_v3_curated", "action": "rematerialized_from_jsonl_splits"})

    doc_jsonl_targets = [
        ("corpus_phase3", REPO_ROOT / "data" / "corpus_phase3" / "phase3_new_docs.jsonl", REPO_ROOT / "data" / "corpus_phase3" / "shards", 3001),
        ("corpus_phase3_secondary", REPO_ROOT / "data" / "corpus_phase3_secondary" / "secondary_docs.jsonl", REPO_ROOT / "data" / "corpus_phase3_secondary" / "shards", 3002),
        ("corpus_phase3_secondary_ext", REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "secondary_ext_docs.jsonl", REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "shards", 3003),
        ("corpus_phase5", REPO_ROOT / "data" / "corpus_phase5" / "phase5_new_docs.jsonl", REPO_ROOT / "data" / "corpus_phase5" / "shards", 5001),
        ("corpus_phase5_secondary", REPO_ROOT / "data" / "corpus_phase5_secondary" / "secondary_phase5_docs.jsonl", REPO_ROOT / "data" / "corpus_phase5_secondary" / "shards", 5002),
    ]
    for name, src_jsonl, sh_dir, seed in doc_jsonl_targets:
        if src_jsonl.is_file() and not _shards_present(sh_dir):
            build_shards_from_doc_jsonl(
                src_jsonl,
                tok,
                sh_dir,
                tokens_per_shard=500_000,
                val_fraction=0.1,
                seed=seed,
                overwrite=True,
                deduplicate=True,
            )
            restored.append({"dataset": name, "action": "rematerialized_from_doc_jsonl"})

    # 3. Validate all preserved shard dirs & update manifests if rematerialized
    dataset_status: Dict[str, Any] = {}
    for name, sh_dir in [
        ("corpus_v3_curated", v3_shards),
        ("corpus_phase3", REPO_ROOT / "data" / "corpus_phase3" / "shards"),
        ("corpus_phase3_secondary", REPO_ROOT / "data" / "corpus_phase3_secondary" / "shards"),
        ("corpus_phase3_secondary_ext", REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "shards"),
        ("corpus_phase5", REPO_ROOT / "data" / "corpus_phase5" / "shards"),
        ("corpus_phase5_secondary", REPO_ROOT / "data" / "corpus_phase5_secondary" / "shards"),
    ]:
        if not (sh_dir / "manifest.json").is_file():
            continue
        chk = validate_dataset_dir(sh_dir, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)
        leak = check_split_leakage(sh_dir, ngram_size=16, fail_on_doc_overlap=True)
        m = json.loads((sh_dir / "manifest.json").read_text(encoding="utf-8"))
        dataset_status[name] = {
            "valid": bool(chk.get("valid")),
            "leakage_detected": bool(leak.get("leakage_detected")),
            "train_tokens": sum(int(s["num_tokens"]) for s in m.get("splits", {}).get("train", [])),
            "val_tokens": sum(int(s["num_tokens"]) for s in m.get("splits", {}).get("val", [])),
            "test_tokens": sum(int(s["num_tokens"]) for s in m.get("splits", {}).get("test", [])),
            "manifest_sha256": compute_file_sha256(sh_dir / "manifest.json"),
        }

    # Check reasoning suite phase 5 integrity
    rs5_manifest = REPO_ROOT / "data" / "reasoning_suite_phase5" / "manifest.json"
    rs5_ok = rs5_manifest.is_file() and (REPO_ROOT / "data" / "reasoning_suite_phase5" / "train.jsonl").is_file()

    all_present = all(c["sha256_match"] for c in ckpt_audit)
    report = {
        "schema_version": "phase6_verified_inventory_v1",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_v3_vocab_sha256": tok.vocab_sha256,
        "tokenizer_v3_verified": tok.vocab_sha256 == EXPECTED_TOK_VOCAB_SHA256,
        "checkpoints_discovered_on_disk": any_pt_found,
        "all_historical_anchors_present_and_verified": all_present,
        "step_2350_present_on_disk": any(c["step"] == 2350 and c["sha256_match"] for c in ckpt_audit),
        "missing_checkpoint_root_cause": (
            None
            if all_present
            else ".gitignore excludes checkpoints/, *.pt, and *.bin; after container reset/respawn, non-committed binary artifacts were not restored into /app/applet/."
        ),
        "checkpoint_audit": ckpt_audit,
        "rematerialized_shard_dirs": restored,
        "dataset_verification": dataset_status,
        "reasoning_suite_phase5_present": rs5_ok,
    }
    out = REPO_ROOT / "docs" / "PHASE_6_VERIFIED_INVENTORY.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
