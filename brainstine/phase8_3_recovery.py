"""Brainstine Phase 8.3 — Checkpoint Recovery, Lineage Verification & Integrity Manager.

Strictly preserves historical records. Never generates random weights labeled as historical
checkpoints, and never claims exact continuation when optimizer/scheduler states are missing.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

PHASE7_EXPECTED_PATHS: Tuple[str, ...] = (
    "checkpoints/phase7_lm/brainstine_step_002650.pt",
    "checkpoints/phase7_lm/best_val_phase7.pt",
    "checkpoints/phase6_lm/brainstine_step_002500.pt",
    "checkpoints/phase5_lm/brainstine_step_002350.pt",
    "checkpoints/phase4_lm/brainstine_step_002200.pt",
    "checkpoints/phase3_lm/brainstine_step_002050.pt",
    "artifacts/runs/track03_p19_v1_continued/brainstine_step_000400.pt",
    "artifacts/checkpoints/brainstine_best_phase7.pt",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sidecar(path: Path) -> Dict[str, Any]:
    sc = path.with_name(path.name + ".sha256")
    if not sc.is_file():
        return {"sidecar_exists": False, "sidecar_match": None, "computed_sha256": sha256_file(path)}
    expected = sc.read_text(encoding="utf-8", errors="replace").strip().split()[0].lower()
    computed = sha256_file(path).lower()
    return {
        "sidecar_exists": True,
        "expected_sha256": expected,
        "computed_sha256": computed,
        "sidecar_match": expected == computed,
    }


def inspect_checkpoint(path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {
            "path": str(p),
            "exists": False,
            "integrity_ok": False,
            "lineage_status": "missing",
            "error": "FILE_NOT_FOUND",
        }
    try:
        side = verify_sidecar(p)
        payload = torch.load(p, map_location="cpu", weights_only=True)
        sd = payload.get("model_state_dict") or payload.get("state_dict") or {}
        if not isinstance(sd, dict) or not sd:
            return {
                "path": str(p),
                "exists": True,
                "size_bytes": int(p.stat().st_size),
                "integrity_ok": False,
                "lineage_status": "corrupt_no_state_dict",
                "sidecar": side,
            }
        has_opt = payload.get("optimizer_state_dict") is not None
        has_sched = payload.get("scheduler_state_dict") is not None
        has_scaler = payload.get("scaler_state_dict") is not None
        has_rng = payload.get("rng_states") is not None
        param_count = payload.get("num_parameters")
        if param_count is None:
            param_count = sum(int(t.numel()) for t in sd.values() if isinstance(t, torch.Tensor))
        all_finite = True
        for t in sd.values():
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                if not bool(torch.isfinite(t).all().item()):
                    all_finite = False
                    break
        if payload.get("is_authentic_phase7_continuation"):
            lineage = "recovered_historical_phase7"
        elif has_opt and has_sched:
            lineage = "exact_continuation_ready"
        else:
            lineage = "weights_only_no_exact_continuation"
        if side["sidecar_match"] is False or not all_finite:
            integrity_ok = False
        else:
            integrity_ok = True
        return {
            "path": str(p),
            "exists": True,
            "size_bytes": int(p.stat().st_size),
            "integrity_ok": integrity_ok,
            "all_weights_finite": all_finite,
            "model_family": payload.get("model_family", "unknown"),
            "architecture_config": payload.get("architecture_config"),
            "tensor_count": len(sd),
            "num_parameters": int(param_count),
            "global_step": int(payload.get("global_step", payload.get("step", -1))),
            "tokens_seen": int(payload.get("tokens_seen", 0)),
            "best_val_loss": payload.get("best_val_loss"),
            "tokenizer_version": payload.get("tokenizer_version"),
            "tokenizer_sha256": payload.get("tokenizer_sha256"),
            "has_optimizer_state": has_opt,
            "has_scheduler_state": has_sched,
            "has_scaler_state": has_scaler,
            "has_rng_states": has_rng,
            "continuation_eligibility": "exact_continuation" if (has_opt and has_sched) else "weights_only_fresh_optimizer",
            "lineage_status": lineage,
            "is_authentic_phase7_continuation": bool(payload.get("is_authentic_phase7_continuation", False)),
            "sidecar": side,
        }
    except Exception as exc:
        return {
            "path": str(p),
            "exists": True,
            "size_bytes": int(p.stat().st_size),
            "integrity_ok": False,
            "lineage_status": "corrupt_load_failed",
            "error": str(exc)[:400],
        }


def run_recovery_audit(repo_root: Union[str, Path] = ".") -> Dict[str, Any]:
    root = Path(repo_root)
    searched_historical: List[Dict[str, Any]] = []
    any_historical_found = False
    for rel in PHASE7_EXPECTED_PATHS:
        fp = root / rel
        if fp.is_file():
            info = inspect_checkpoint(fp)
            info["relative_path"] = rel
            searched_historical.append(info)
            any_historical_found = True
        else:
            searched_historical.append({"relative_path": rel, "exists": False, "lineage_status": "missing"})

    all_pt_files: List[Dict[str, Any]] = []
    for base_name in ("checkpoints", "artifacts"):
        base = root / base_name
        if base.is_dir():
            for fp in sorted(base.rglob("*.pt")):
                # Avoid re-loading 400MB V2-100M repeatedly in lightweight audit if huge; inspect metadata cleanly
                all_pt_files.append({
                    "relative_path": str(fp.relative_to(root)),
                    "size_bytes": int(fp.stat().st_size),
                    "sidecar_exists": fp.with_name(fp.name + ".sha256").is_file(),
                })

    git_present = (root / ".git").is_dir()
    phase7_found = any(e["relative_path"].endswith("brainstine_step_002650.pt") and e["exists"] for e in searched_historical)

    return {
        "schema_version": "brainstine_phase8_3_recovery_audit_v1",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_history_available": git_present,
        "historical_phase7_step2650_recovered": phase7_found,
        "any_historical_checkpoint_recovered": any_historical_found,
        "decision": (
            "RECOVERED_HISTORICAL" if phase7_found
            else "NEW_PHASE8_3_LINEAGE_REQUIRED (Phase 7 Step 2650 absent from repo/storage; never fabricate random weights as historical)."
        ),
        "searched_historical_paths": searched_historical,
        "discovered_pt_files_on_disk": all_pt_files,
        "storage_locations_note": (
            "Local workspace and configured checkpoint/artifact directories searched. "
            "No .git directory is mounted; Google Drive is not mounted inside this container."
        ),
    }
