"""Independently inspect and verify Phase 1–5 checkpoints, datasets, and Phase 5 baseline metrics."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from brainstine.checkpoint import (
    build_tokenizer_metadata,
    load_checkpoint,
    validate_checkpoint_compatibility,
    verify_checkpoint_integrity,
)
from brainstine.config import BrainstineConfig
from brainstine.dataset import compute_file_sha256, validate_dataset_dir
from brainstine.engine import check_split_leakage
from brainstine.model import BrainstineLM
from brainstine.phase2_intelligence_eval import evaluate_phase2_intelligence
from brainstine.phase5_curriculum import (
    PHASE5_UNSEEN_EVAL_CASES,
    evaluate_reasoning_ood_subset,
)
from brainstine.tokenizer import BrainstineTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_phase6_starting_inventory() -> Dict[str, Any]:
    tok_path = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    tokenizer = BrainstineTokenizer.load(tok_path)
    tok_meta = build_tokenizer_metadata(tokenizer)

    anchors = [
        ("phase1_best_val", REPO_ROOT / "checkpoints" / "phase1_lm" / "best_val.pt"),
        ("phase3_step_2050", REPO_ROOT / "checkpoints" / "phase3_lm" / "brainstine_step_002050.pt"),
        ("phase4_step_2200", REPO_ROOT / "checkpoints" / "phase4_lm" / "brainstine_step_002200.pt"),
        ("phase4_best_val", REPO_ROOT / "checkpoints" / "phase4_lm" / "best_val_phase4.pt"),
        ("phase5_best_val", REPO_ROOT / "checkpoints" / "phase5_lm" / "best_val_phase5.pt"),
        ("phase5_step_2350", REPO_ROOT / "checkpoints" / "phase5_lm" / "brainstine_step_002350.pt"),
    ]

    ckpt_rows: List[Dict[str, Any]] = []
    for label, p in anchors:
        if not p.is_file():
            ckpt_rows.append({"label": label, "path": str(p.relative_to(REPO_ROOT)), "exists": False})
            continue
        sha = sha256_file(p)
        sidecar = p.with_name(p.name + ".sha256")
        sidecar_ok = False
        if sidecar.is_file():
            sidecar_ok = sidecar.read_text(encoding="utf-8", errors="replace").strip().split()[0] == sha
        integ = verify_checkpoint_integrity(p)
        raw = load_checkpoint(p, map_location="cpu")
        cfg = BrainstineConfig.from_dict(raw["model_config"])
        m = BrainstineLM(cfg)
        validate_checkpoint_compatibility(raw, model=m, expected_tokenizer_metadata=tok_meta)
        sched = raw.get("scheduler_state_dict") or {}
        ckpt_rows.append(
            {
                "label": label,
                "path": str(p.relative_to(REPO_ROOT)),
                "exists": True,
                "bytes": p.stat().st_size,
                "sha256": sha,
                "sidecar_present_and_match": sidecar_ok,
                "integrity_valid": bool(integ.get("valid", False)),
                "exact_continuation_compatible": True,
                "step": int(raw.get("step", -1)),
                "param_count": int(m.num_parameters),
                "has_optimizer_state": bool(raw.get("optimizer_state_dict")),
                "scheduler_step": int(sched.get("current_step", -1)) if sched else None,
                "scheduler_max_steps": int(sched.get("max_steps", -1)) if sched else None,
                "scheduler_reset_needed_on_resume": bool(
                    sched and int(sched.get("current_step", 0)) >= int(sched.get("max_steps", 0))
                ),
                "non_pad_tokens_seen": int((raw.get("metrics") or {}).get("total_non_pad_tokens_seen", 0)),
            }
        )

    datasets_to_check = [
        ("v3_curated", REPO_ROOT / "data" / "corpus_v3_curated" / "shards"),
        ("phase3_main", REPO_ROOT / "data" / "corpus_phase3" / "shards"),
        ("phase3_secondary", REPO_ROOT / "data" / "corpus_phase3_secondary" / "shards"),
        ("phase3_secondary_ext", REPO_ROOT / "data" / "corpus_phase3_secondary_ext" / "shards"),
        ("phase5_main", REPO_ROOT / "data" / "corpus_phase5" / "shards"),
        ("phase5_secondary", REPO_ROOT / "data" / "corpus_phase5_secondary" / "shards"),
        ("phase5_curriculum", REPO_ROOT / "data" / "corpus_phase5_curriculum" / "shards"),
    ]
    ds_rows: List[Dict[str, Any]] = []
    for name, sdir in datasets_to_check:
        mpath = sdir / "manifest.json"
        if not mpath.is_file():
            ds_rows.append({"name": name, "exists": False})
            continue
        chk = validate_dataset_dir(sdir, expected_vocab_size=tokenizer.vocab_size, verify_checksums=True, verify_token_bounds=True)
        leak = check_split_leakage(sdir, ngram_size=16, fail_on_doc_overlap=True)
        mjson = json.loads(mpath.read_text(encoding="utf-8"))
        ds_rows.append(
            {
                "name": name,
                "shards_dir": str(sdir.relative_to(REPO_ROOT)),
                "manifest_sha256": compute_file_sha256(mpath),
                "valid": bool(chk.get("valid", False)),
                "leakage_detected": bool(leak.get("leakage_detected", False)),
                "total_train_tokens": int(mjson.get("total_train_tokens", 0)),
                "total_val_tokens": int(mjson.get("total_val_tokens", 0)),
                "total_test_tokens": int(mjson.get("total_test_tokens", 0)),
                "is_derived_mixture": bool((mjson.get("dataset") or {}).get("is_derived_curriculum_mixture", False)),
            }
        )

    # Independent reproduction of Step 2,350 baseline metrics
    p2350 = REPO_ROOT / "checkpoints" / "phase5_lm" / "brainstine_step_002350.pt"
    ck2350 = load_checkpoint(p2350, map_location="cpu")
    m2350 = BrainstineLM(BrainstineConfig.from_dict(ck2350["model_config"]))
    m2350.load_state_dict(ck2350["model_state_dict"])
    m2350.eval()

    unseen = evaluate_phase2_intelligence(
        m2350,
        tokenizer,
        label="phase5_step_2350_repro",
        train_docs_path=None,
        generalization_cases=PHASE5_UNSEEN_EVAL_CASES,
        num_memorization_probes=0,
        max_new_tokens=24,
    )
    ood = evaluate_reasoning_ood_subset(
        m2350,
        tokenizer,
        REPO_ROOT / "data" / "reasoning_suite_phase5" / "test_ood.jsonl",
        max_items=39,
    )

    report = {
        "schema_version": "phase6_verified_inventory_v1",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_detected": {
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "tokenizer_v3": {
            "path": "data/corpus_phase10/tokenizer_v3.json",
            "vocab_size": tokenizer.vocab_size,
            "vocab_sha256": tokenizer.vocab_sha256,
            "file_sha256": sha256_file(tok_path),
        },
        "checkpoints": ckpt_rows,
        "datasets": ds_rows,
        "corpus_totals_verified_non_duplicate": {
            "main_unique_train_tokens": sum(
                d["total_train_tokens"] for d in ds_rows if d["name"] in ("v3_curated", "phase3_main", "phase5_main")
            ),
            "secondary_unique_tokens": sum(
                (d["total_train_tokens"] + d["total_val_tokens"])
                for d in ds_rows
                if d["name"] in ("phase3_secondary", "phase3_secondary_ext", "phase5_secondary")
            ),
        },
        "baseline_step_2350_reproduction": {
            "phase5_unseen_11cap_mcq_accuracy": unseen["generalization_summary"]["mcq_accuracy"],
            "phase5_unseen_mean_loss_nats": unseen["generalization_summary"]["mean_loss_nats"],
            "phase5_unseen_mean_ppl": unseen["generalization_summary"]["mean_perplexity"],
            "reasoning_test_ood_mean_answer_loss_nats": ood["mean_answer_loss_nats"],
            "reasoning_test_ood_mean_answer_ppl": ood["mean_answer_perplexity"],
        },
    }
    out_p = REPO_ROOT / "docs" / "PHASE_6_VERIFIED_INVENTORY.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(verify_phase6_starting_inventory(), indent=2))
