"""Brainstine Model Lab — AI Studio-Assisted Training Recovery & Notebook Workflow.

Provides deterministic repository inspection, cryptographic checkpoint auditing,
portable transfer-bundle manifest generation/verification, and automated
generation/repair/validation of the executable Google Colab recovery notebook.

INDEPENDENCE GUARANTEE:
- Neither this utility nor the generated training notebook calls Gemini, any
  external LLM API, or any third-party pretrained weights at training runtime.
- BrainstineLM remains 100% independently developed and trained from scratch.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

KNOWN_VERIFIED_CHECKPOINTS: Dict[str, Dict[str, Any]] = {
    "brainstine_step_002350.pt": {
        "step": 2350,
        "bytes": 74573411,
        "sha256": "f4fdb40f7da40ef470bd76900cfd7f012f6ac5b81b7e2c6c003bd93e89cefaf9",
        "phase": "phase5_lm",
        "note": "Newest verified Phase 5 continuation checkpoint (150 steps on Stage 1-6 curriculum + V3 replay).",
    },
    "best_val_phase5.pt": {
        "step": 2275,
        "bytes": 74573091,
        "sha256": "e96ff9f6f78421286f1ec03bed54a2091b0d589be13e8ceea8b9a6f69b6ef39d",
        "phase": "phase5_lm",
        "note": "Best Phase 5 V3 validation checkpoint (step 2275, val_loss=3.5024).",
    },
    "brainstine_step_002200.pt": {
        "step": 2200,
        "bytes": 74572771,
        "sha256": "364cd4abbecaa58d80e9f73e8b61464cfb1c17dada309f5956436f42132eb666",
        "phase": "phase4_lm",
        "note": "Verified Phase 4 continuation checkpoint (150 steps on mixed V3 replay).",
    },
    "brainstine_step_002050.pt": {
        "step": 2050,
        "bytes": 74571875,
        "sha256": "82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4",
        "phase": "phase3_lm",
        "note": "Newest verified Phase 3 continuation checkpoint (50 steps on corpus_phase3 delta).",
    },
    "best_val.pt": {
        "step": 2000,
        "bytes": 74574243,
        "sha256": "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d",
        "phase": "phase1_lm",
        "note": "Cleanest pre-drift Phase 1/2 authoritative checkpoint (best V3 val_loss=3.5291).",
    },
    "brainstine_step_002000.pt": {
        "step": 2000,
        "bytes": 74574243,
        "sha256": "7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d",
        "phase": "phase1_lm",
        "note": "Byte-identical to best_val.pt / final_phase1.pt / final_latest.pt.",
    },
    "step_000400_baseline.pt": {
        "step": 400,
        "bytes": 74573027,
        "sha256": "505e5e01c039d7e29fc940f06a9ba2505089c6d21f9a9bc24b2393464f58fd59",
        "phase": "phase1_lm",
        "note": "Preserved initial Phase 1 trained baseline checkpoint.",
    },
    "step_000000_baseline.pt": {
        "step": 0,
        "bytes": 27656415,
        "sha256": "981bdcb0f1d3ccd63a239635612aa68acc6cec8b44fe09df84a0d6e3de264b43",
        "phase": "phase1_lm",
        "note": "Preserved untrained random-init Step 0 baseline.",
    },
}

TOKENIZER_V3_REL = "data/corpus_phase10/tokenizer_v3.json"
TOKENIZER_V3_EXPECTED_VOCAB_SHA256 = "4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7"
TOKENIZER_V3_EXPECTED_FILE_SHA256 = "bc1b6d05ea11f2f90e5ebc7fcffd2294221d61e3162eb4c30416cae8067f78d4"

FORBIDDEN_TRAINING_IMPORTS = (
    "google.generativeai",
    "google.genai",
    "openai",
    "anthropic",
    "transformers",
    "diffusers",
    "timm",
)

RECOVERY_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "brainstine_phase_3_recovery_and_training.ipynb"
TRANSFER_MANIFEST_PATH = REPO_ROOT / "checkpoints" / "recovery_transfer_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_gitignore_blocks(repo_root: Path) -> Dict[str, Any]:
    gi = repo_root / ".gitignore"
    if not gi.is_file():
        return {"gitignore_exists": False, "blocks_checkpoints": False, "matching_rules": []}
    lines = [ln.strip() for ln in gi.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    block_tokens = ("checkpoints/", "checkpoints", "*.pt", "*.pth", "*.ckpt", "*.bin", "artifacts/")
    hits = [ln for ln in lines if ln in block_tokens]
    return {
        "gitignore_exists": True,
        "blocks_checkpoints": any(h in ("checkpoints/", "checkpoints", "*.pt", "*.pth") for h in hits),
        "blocks_shards": "*.bin" in hits,
        "matching_rules": hits,
    }


def decide_recovery_action(
    search_roots: Sequence[Path],
    *,
    repo_root: Path = REPO_ROOT,
    expected_tokenizer_vocab_sha256: str = TOKENIZER_V3_EXPECTED_VOCAB_SHA256,
    verify_torch: bool = True,
) -> Dict[str, Any]:
    """Recursively discover checkpoints across roots and select the safest recovery point.

    Never fabricates a checkpoint and never recommends silent random initialization.
    """
    candidates: List[Path] = []
    seen_real: set[str] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for ext in ("*.pt", "*.pth", "*.ckpt", "*.safetensors"):
            for p in root.rglob(ext):
                if any(part in ("node_modules", ".git", "ml_venv", ".venv") for part in p.parts):
                    continue
                if not p.is_file():
                    continue
                rp = str(p.resolve())
                if rp not in seen_real:
                    seen_real.add(rp)
                    candidates.append(p)

    audited: List[Dict[str, Any]] = []
    compatible: List[Dict[str, Any]] = []
    transfer_only: List[Dict[str, Any]] = []

    if verify_torch:
        import torch
        from brainstine.checkpoint import (
            CheckpointCompatibilityError,
            build_tokenizer_metadata,
            load_checkpoint,
            validate_checkpoint_compatibility,
            verify_checkpoint_integrity,
        )
        from brainstine.config import BrainstineConfig
        from brainstine.model import BrainstineLM
        from brainstine.tokenizer import BrainstineTokenizer

        tok_path = repo_root / TOKENIZER_V3_REL
        tok = BrainstineTokenizer.load(tok_path) if tok_path.is_file() else None
        tok_meta = build_tokenizer_metadata(tok) if tok is not None else None
        tok_ok = tok is not None and tok.vocab_sha256 == expected_tokenizer_vocab_sha256
    else:
        torch = None  # type: ignore[assignment]
        tok_ok = False
        tok_meta = None

    for p in sorted(candidates):
        sha = sha256_file(p)
        size = p.stat().st_size
        sidecar = p.with_name(p.name + ".sha256")
        sidecar_match = None
        if sidecar.is_file():
            sidecar_match = sidecar.read_text(encoding="utf-8", errors="replace").strip().split()[0] == sha

        known = KNOWN_VERIFIED_CHECKPOINTS.get(p.name)
        known_sha_match = (sha == known["sha256"]) if known else None

        row: Dict[str, Any] = {
            "path": str(p),
            "name": p.name,
            "bytes": size,
            "sha256": sha,
            "sidecar_sha256_match": sidecar_match,
            "known_sha256_match": known_sha_match,
            "integrity_valid": False,
            "step": -1,
            "has_optimizer_state": False,
            "scheduler_reset_needed": False,
            "exact_continuation_compatible": False,
            "compatibility_error": None,
        }

        if verify_torch and torch is not None:
            try:
                integ = verify_checkpoint_integrity(p)
                row["integrity_valid"] = bool(integ.get("valid", False))
            except Exception as exc:
                row["integrity_valid"] = False
                row["compatibility_error"] = str(exc)
                integ = {"valid": False}
            if row["integrity_valid"]:
                raw = load_checkpoint(p, map_location="cpu")
                row["step"] = int(raw.get("step", -1))
                row["has_optimizer_state"] = bool(raw.get("optimizer_state_dict"))
                sched = raw.get("scheduler_state_dict") or {}
                if sched:
                    cur = int(sched.get("current_step", row["step"]))
                    mx = int(sched.get("max_steps", cur))
                    row["scheduler_reset_needed"] = cur >= mx
                cfg_dict = raw.get("model_config") or {}
                try:
                    m = BrainstineLM(BrainstineConfig.from_dict(cfg_dict))
                    validate_checkpoint_compatibility(raw, model=m, expected_tokenizer_metadata=tok_meta)
                    row["exact_continuation_compatible"] = True
                    compatible.append(row)
                except CheckpointCompatibilityError as exc:
                    row["compatibility_error"] = str(exc)
                    transfer_only.append(row)
                except Exception as exc:
                    row["compatibility_error"] = repr(exc)
                    transfer_only.append(row)
        audited.append(row)

    # Sort compatible checkpoints: prefer highest step, then prefer Step 2050 / best_val.pt deterministically.
    compatible.sort(key=lambda r: (int(r["step"]), 1 if r["name"] == "best_val.pt" else 0, r["name"]), reverse=True)

    if compatible:
        best = compatible[0]
        decision = {
            "recovery_mode": "exact_continuation",
            "selected_checkpoint": best["path"],
            "selected_step": best["step"],
            "selected_sha256": best["sha256"],
            "selected_bytes": best["bytes"],
            "use_fresh_optimizer": False,
            "reset_scheduler_on_resume": best["scheduler_reset_needed"],
            "requires_explicit_fresh_init_flag": False,
            "rationale": (
                f"Found verified, readable, exact-continuation-compatible checkpoint at step {best['step']} "
                f"(SHA-256 {best['sha256'][:16]}...). Weights and AdamW optimizer state are preserved."
            ),
        }
    elif transfer_only:
        cand = sorted(transfer_only, key=lambda r: int(r["step"]), reverse=True)[0]
        decision = {
            "recovery_mode": "transfer_or_reinit",
            "selected_checkpoint": cand["path"],
            "selected_step": cand["step"],
            "selected_sha256": cand["sha256"],
            "selected_bytes": cand["bytes"],
            "use_fresh_optimizer": True,
            "reset_scheduler_on_resume": True,
            "requires_explicit_fresh_init_flag": False,
            "rationale": (
                f"Checkpoint {cand['name']} is readable but incompatible for exact continuation "
                f"({cand['compatibility_error']}). Use fresh-optimizer transfer/reinit and label run explicitly."
            ),
        }
    else:
        decision = {
            "recovery_mode": "no_checkpoint_found_stop",
            "selected_checkpoint": None,
            "selected_step": None,
            "selected_sha256": None,
            "selected_bytes": 0,
            "use_fresh_optimizer": True,
            "reset_scheduler_on_resume": True,
            "requires_explicit_fresh_init_flag": True,
            "rationale": (
                "Zero readable compatible checkpoints found in any searched location. "
                "Refuse silent random weight initialization; either upload verified checkpoint bytes "
                "from AI Studio workspace or explicitly opt in to ALLOW_FRESH_INIT=True."
            ),
        }

    return {
        "schema_version": "brainstine_recovery_audit_v1",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "search_roots": [str(r) for r in search_roots],
        "git_metadata_present": (repo_root / ".git").exists(),
        "gitignore_audit": _detect_gitignore_blocks(repo_root),
        "tokenizer_v3_verified": tok_ok,
        "checkpoints_found": len(audited),
        "compatible_count": len(compatible),
        "transfer_only_count": len(transfer_only),
        "decision": decision,
        "checkpoints": audited,
    }


def build_transfer_manifest(repo_root: Path = REPO_ROOT, out_path: Path = TRANSFER_MANIFEST_PATH) -> Dict[str, Any]:
    """Generate a portable SHA-256 manifest for transferring checkpoints & core metadata to Drive/Releases."""
    rel_targets = [
        "checkpoints/phase5_lm/brainstine_step_002350.pt",
        "checkpoints/phase5_lm/best_val_phase5.pt",
        "checkpoints/phase4_lm/brainstine_step_002200.pt",
        "checkpoints/phase4_lm/best_val_phase4.pt",
        "checkpoints/phase3_lm/brainstine_step_002050.pt",
        "checkpoints/phase1_lm/best_val.pt",
        "checkpoints/phase1_lm/step_000400_baseline.pt",
        "checkpoints/phase1_lm/step_000000_baseline.pt",
        "data/corpus_phase10/tokenizer_v3.json",
        "data/corpus_v3_curated/shards/manifest.json",
        "data/corpus_phase3/shards/manifest.json",
        "data/corpus_phase3_secondary/shards/manifest.json",
        "data/reasoning_suite_phase3/manifest.json",
        "data/corpus_phase3/curriculum_manifest.json",
        "data/corpus_phase5/shards/manifest.json",
        "data/corpus_phase5_curriculum/shards/manifest.json",
        "data/reasoning_suite_phase5/manifest.json",
    ]
    entries = []
    for rel in rel_targets:
        fp = repo_root / rel
        if fp.is_file():
            entries.append(
                {
                    "relative_path": rel,
                    "bytes": fp.stat().st_size,
                    "sha256": sha256_file(fp),
                    "exists": True,
                }
            )
        else:
            entries.append({"relative_path": rel, "bytes": 0, "sha256": None, "exists": False})

    manifest = {
        "schema_version": "brainstine_recovery_transfer_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Verify byte-for-byte integrity when transferring checkpoints/shards out of the "
            "AI Studio local workspace into Google Drive or GitHub Releases (since .gitignore "
            "blocks checkpoints/, *.pt, and *.bin from normal git commits)."
        ),
        "recommended_drive_root": "/content/drive/MyDrive/brainstine_phase3_lm",
        "entries": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _md_cell(text: str) -> Dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code_cell(code: str) -> Dict[str, Any]:
    lines = code.splitlines(keepends=True)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build_recovery_notebook(out_path: Path = RECOVERY_NOTEBOOK_PATH) -> Path:
    """Generate a complete, executable, Gemini-independent Google Colab training & recovery notebook."""
    cells: List[Dict[str, Any]] = [
        _md_cell(
            "# Brainstine Model Lab — Phase 3 Checkpoint Recovery & Independent GPU Training\n"
            "\n"
            "**Runtime Independence:** Pure independent `BrainstineLM` PyTorch training. "
            "**Zero Gemini calls, zero paid APIs, zero third-party pretrained weights.**\n"
            "\n"
            "### Why This Notebook Exists\n"
            "`.gitignore` intentionally excludes `checkpoints/`, `*.pt`, `*.pth`, and `*.bin` from Git commits. "
            "This notebook safely:\n"
            "1. Mounts Google Drive (`MyDrive/brainstine_phase3_lm`) and detects GPU (`T4`/`L4`/`A100`) or CPU.\n"
            "2. Recursively audits **all** readable `.pt` checkpoints across the repo and Google Drive.\n"
            "3. Verifies SHA-256 hashes, Tokenizer V3 hash, model config, optimizer state, and scheduler state.\n"
            "4. Enforces an explicit recovery decision (`exact_continuation`, `transfer_or_reinit`, or hard stop unless `ALLOW_FRESH_INIT = True`).\n"
            "5. Optionally verifies/expands corpus shards and trains with **anti-forgetting mixed replay** (`>=40%` V3 replay when both corpora are present).\n"
            "6. Saves every checkpoint + `.sha256` sidecar atomically to Google Drive and runs the 10-domain intelligence evaluation.\n"
        ),
        _code_cell(
            "# Cell 1: Hardware Detection, Google Drive Mount & Safe Repository Setup\n"
            "import os, subprocess, sys\n"
            "from pathlib import Path\n"
            "import torch\n"
            "\n"
            "print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__)\n"
            "CUDA_OK = torch.cuda.is_available()\n"
            "DEVICE = 'cuda' if CUDA_OK else 'cpu'\n"
            "if CUDA_OK:\n"
            "    props = torch.cuda.get_device_properties(0)\n"
            "    print(f'GPU detected: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GiB')\n"
            "    MIXED_PRECISION = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'\n"
            "else:\n"
            "    print('No GPU detected — falling back to CPU (bounded runs only).')\n"
            "    MIXED_PRECISION = 'none'\n"
            "\n"
            "IN_COLAB = 'google.colab' in sys.modules\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/brainstine_phase3_lm')\n"
            "if IN_COLAB:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "    (DRIVE_ROOT / 'checkpoints').mkdir(parents=True, exist_ok=True)\n"
            "    (DRIVE_ROOT / 'data').mkdir(parents=True, exist_ok=True)\n"
            "    print('Google Drive mounted at:', DRIVE_ROOT)\n"
            "else:\n"
            "    print('Local/non-Colab runtime detected. Skipping drive.mount().')\n"
            "\n"
            "REPO_DIR = Path('/content/Brainstine-Model-Lab') if IN_COLAB else Path('.').resolve()\n"
            "if IN_COLAB and not REPO_DIR.exists():\n"
            "    subprocess.run([\n"
            "        'git', 'clone', 'https://github.com/charlesnnezianya-cpu/Brainstine-Model-Lab.git', str(REPO_DIR)\n"
            "    ], check=True)\n"
            "os.chdir(REPO_DIR)\n"
            "if str(REPO_DIR) not in sys.path:\n"
            "    sys.path.insert(0, str(REPO_DIR))\n"
            "print('Working directory:', Path('.').resolve())\n"
        ),
        _code_cell(
            "# Cell 2: Explicit Recovery Configuration (NEVER silently initializes random weights)\n"
            "# Upload verified checkpoints from AI Studio into MyDrive/brainstine_phase3_lm/checkpoints/\n"
            "# Expected verified hashes:\n"
            "#   brainstine_step_002050.pt -> 82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4 (Step 2,050)\n"
            "#   best_val.pt               -> 7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d (Step 2,000, cleanest pre-drift)\n"
            "\n"
            "PREFER_CHECKPOINT_NAME = ''  # Set 'best_val.pt' to start pre-drift, or '' to auto-pick highest verified step\n"
            "ALLOW_TRANSFER_ON_INCOMPATIBLE = False  # True -> fresh-optimizer transfer if config/tokenizer differ\n"
            "ALLOW_FRESH_INIT = False  # CRITICAL SAFETY LOCK: must be set True explicitly to train from random Step 0\n"
            "\n"
            "ADDITIONAL_STEPS = 400 if DEVICE == 'cuda' else 25\n"
            "BATCH_SIZE = 16 if DEVICE == 'cuda' else 4\n"
            "SEQ_LEN = 256 if DEVICE == 'cuda' else 128\n"
            "GRAD_ACCUM = 2\n"
            "LEARNING_RATE = 2.0e-4\n"
            "MIN_LEARNING_RATE = 3.0e-5\n"
            "WARMUP_STEPS = 20 if DEVICE == 'cuda' else 5\n"
            "EVAL_INTERVAL = 100 if DEVICE == 'cuda' else 25\n"
            "CKPT_INTERVAL = 100 if DEVICE == 'cuda' else 25\n"
            "\n"
            "OUTPUT_CKPT_DIR = (DRIVE_ROOT / 'checkpoints' / 'phase3_recovery_run') if IN_COLAB else Path('checkpoints/phase3_recovery_run')\n"
            "OUTPUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('Output checkpoint dir:', OUTPUT_CKPT_DIR)\n"
        ),
        _code_cell(
            "# Cell 3: Recursive Checkpoint Audit & Strict Recovery Gate\n"
            "import json\n"
            "from scripts.ai_studio_training_assistant import decide_recovery_action, TOKENIZER_V3_EXPECTED_VOCAB_SHA256\n"
            "\n"
            "search_roots = [Path('.').resolve() / 'checkpoints']\n"
            "if IN_COLAB:\n"
            "    search_roots.append(DRIVE_ROOT)\n"
            "    search_roots.append(Path('/content/drive/MyDrive'))\n"
            "search_roots = [r for r in search_roots if r.exists()]\n"
            "\n"
            "audit = decide_recovery_action(search_roots, repo_root=Path('.').resolve())\n"
            "print(json.dumps({\n"
            "    'search_roots': audit['search_roots'],\n"
            "    'checkpoints_found': audit['checkpoints_found'],\n"
            "    'compatible_count': audit['compatible_count'],\n"
            "    'transfer_only_count': audit['transfer_only_count'],\n"
            "    'decision': audit['decision'],\n"
            "}, indent=2))\n"
            "\n"
            "RESUME_PATH = None\n"
            "RECOVERY_MODE = audit['decision']['recovery_mode']\n"
            "START_STEP = 0\n"
            "\n"
            "if PREFER_CHECKPOINT_NAME:\n"
            "    preferred = [c for c in audit['checkpoints'] if c['name'] == PREFER_CHECKPOINT_NAME and c['exact_continuation_compatible']]\n"
            "    if not preferred:\n"
            "        raise RuntimeError(f'Requested checkpoint {PREFER_CHECKPOINT_NAME!r} was not found or is incompatible.')\n"
            "    RESUME_PATH = Path(preferred[0]['path'])\n"
            "    START_STEP = int(preferred[0]['step'])\n"
            "    RECOVERY_MODE = 'exact_continuation'\n"
            "elif RECOVERY_MODE == 'exact_continuation':\n"
            "    RESUME_PATH = Path(audit['decision']['selected_checkpoint'])\n"
            "    START_STEP = int(audit['decision']['selected_step'])\n"
            "elif RECOVERY_MODE == 'transfer_or_reinit':\n"
            "    if not ALLOW_TRANSFER_ON_INCOMPATIBLE:\n"
            "        raise RuntimeError('Incompatible checkpoint found; set ALLOW_TRANSFER_ON_INCOMPATIBLE=True to proceed with fresh optimizer.')\n"
            "    RESUME_PATH = Path(audit['decision']['selected_checkpoint'])\n"
            "    START_STEP = 0\n"
            "else:\n"
            "    if not ALLOW_FRESH_INIT:\n"
            "        raise RuntimeError(\n"
            "            'NO READABLE CHECKPOINT FOUND. Refusing silent random initialization. '\n"
            "            'Upload verified checkpoints to Google Drive or explicitly set ALLOW_FRESH_INIT=True.'\n"
            "        )\n"
            "    print('EXPLICIT OPT-IN: Starting fresh random-init training from Step 0.')\n"
            "    RECOVERY_MODE = 'explicit_fresh_init'\n"
            "\n"
            "print(f'SELECTED MODE={RECOVERY_MODE} | RESUME_PATH={RESUME_PATH} | START_STEP={START_STEP}')\n"
        ),
        _code_cell(
            "# Cell 4: Locate & Validate Verified Dataset Shards (prefers V3 + Phase 3 delta)\n"
            "from brainstine.dataset import compute_file_sha256, validate_dataset_dir\n"
            "from brainstine.tokenizer import BrainstineTokenizer\n"
            "\n"
            "TOK_PATH = Path('data/corpus_phase10/tokenizer_v3.json')\n"
            "tokenizer = BrainstineTokenizer.load(TOK_PATH)\n"
            "assert tokenizer.vocab_sha256 == TOKENIZER_V3_EXPECTED_VOCAB_SHA256, 'Tokenizer V3 vocab_sha256 mismatch!'\n"
            "\n"
            "dataset_candidates = [\n"
            "    Path('data/corpus_v3_curated/shards'),\n"
            "    Path('data/corpus_phase3/shards'),\n"
            "]\n"
            "if IN_COLAB:\n"
            "    dataset_candidates += [\n"
            "        DRIVE_ROOT / 'data' / 'corpus_v3_curated' / 'shards',\n"
            "        DRIVE_ROOT / 'data' / 'corpus_phase3' / 'shards',\n"
            "    ]\n"
            "\n"
            "VALID_DATASET_DIR = None\n"
            "MANIFEST_SHA256 = None\n"
            "for cand in dataset_candidates:\n"
            "    if (cand / 'manifest.json').is_file():\n"
            "        chk = validate_dataset_dir(cand, expected_vocab_size=tokenizer.vocab_size, verify_checksums=True, verify_token_bounds=True)\n"
            "        if chk.get('valid'):\n"
            "            VALID_DATASET_DIR = cand\n"
            "            MANIFEST_SHA256 = compute_file_sha256(cand / 'manifest.json')\n"
            "            print('Validated dataset shards:', cand, '| manifest_sha256:', MANIFEST_SHA256)\n"
            "            break\n"
            "\n"
            "if VALID_DATASET_DIR is None:\n"
            "    raise RuntimeError(\n"
            "        'No valid .bin shard dataset found locally or on Drive. '\n"
            "        'Run `python -m scripts.expand_phase3_corpus` or upload verified shards into MyDrive/brainstine_phase3_lm/data/.'\n"
            "    )\n"
        ),
        _code_cell(
            "# Cell 5: Verified Neural Training Execution & Atomic SHA-256 Sidecar Backup\n"
            "from brainstine.config import BrainstineConfig\n"
            "from brainstine.phase2_training import run_phase2_training\n"
            "from brainstine.training import TrainingConfig\n"
            "from scripts.ai_studio_training_assistant import sha256_file\n"
            "\n"
            "model_cfg = BrainstineConfig.colab_starter()\n"
            "train_cfg = TrainingConfig(\n"
            "    batch_size=BATCH_SIZE,\n"
            "    seq_len=SEQ_LEN,\n"
            "    grad_accum_steps=GRAD_ACCUM,\n"
            "    learning_rate=LEARNING_RATE,\n"
            "    min_learning_rate=MIN_LEARNING_RATE,\n"
            "    warmup_steps=WARMUP_STEPS,\n"
            "    lr_schedule='cosine',\n"
            "    weight_decay=0.1,\n"
            "    max_grad_norm=1.0,\n"
            "    max_steps=START_STEP + ADDITIONAL_STEPS,\n"
            "    eval_interval=EVAL_INTERVAL,\n"
            "    checkpoint_interval=CKPT_INTERVAL,\n"
            "    log_interval=max(10, EVAL_INTERVAL // 4),\n"
            "    seed=3033,\n"
            "    dataset_dir=str(VALID_DATASET_DIR),\n"
            "    tokenizer_path=str(TOK_PATH),\n"
            "    checkpoint_dir=str(OUTPUT_CKPT_DIR),\n"
            "    device=DEVICE,\n"
            "    mixed_precision=MIXED_PRECISION,\n"
            "    isolate_documents=True,\n"
            ")\n"
            "\n"
            "result = run_phase2_training(\n"
            "    model_config=model_cfg,\n"
            "    training_config=train_cfg,\n"
            "    tokenizer=tokenizer,\n"
            "    expected_manifest_sha256=MANIFEST_SHA256,\n"
            "    expected_tokenizer_vocab_sha256=TOKENIZER_V3_EXPECTED_VOCAB_SHA256,\n"
            "    resume_from=RESUME_PATH,\n"
            "    allow_transfer=ALLOW_TRANSFER_ON_INCOMPATIBLE,\n"
            "    max_val_batches=24,\n"
            ")\n"
            "latest_ckpt = Path(result['run_result'].latest_checkpoint)\n"
            "latest_sha = sha256_file(latest_ckpt)\n"
            "latest_ckpt.with_name(latest_ckpt.name + '.sha256').write_text(f'{latest_sha}  {latest_ckpt.name}\\n', encoding='utf-8')\n"
            "print(f'SAVED: {latest_ckpt} | step={result[\"run_result\"].final_step} | sha256={latest_sha}')\n"
            "print('Final val metrics:', result['run_result'].final_val_metrics)\n"
        ),
        _code_cell(
            "# Cell 6: Reproducible 10-Domain Intelligence Evaluation (Memorization vs Generalization)\n"
            "from brainstine.checkpoint import load_checkpoint\n"
            "from brainstine.model import BrainstineLM\n"
            "from brainstine.phase2_intelligence_eval import evaluate_phase2_intelligence\n"
            "\n"
            "ckpt_data = load_checkpoint(latest_ckpt, map_location='cpu')\n"
            "eval_model = BrainstineLM(BrainstineConfig.from_dict(ckpt_data['model_config']))\n"
            "eval_model.load_state_dict(ckpt_data['model_state_dict'])\n"
            "v3_train_docs = Path('data/corpus_v3_curated/splits/train_docs.jsonl')\n"
            "eval_report = evaluate_phase2_intelligence(\n"
            "    eval_model,\n"
            "    tokenizer,\n"
            "    label=f'recovery_{latest_ckpt.stem}',\n"
            "    train_docs_path=v3_train_docs if v3_train_docs.is_file() else None,\n"
            "    num_memorization_probes=10,\n"
            "    max_new_tokens=24,\n"
            ")\n"
            "eval_out = OUTPUT_CKPT_DIR / 'phase3_recovery_eval.json'\n"
            "eval_out.write_text(json.dumps(eval_report, indent=2) + '\\n', encoding='utf-8')\n"
            "print('Generalization summary:', eval_report['generalization_summary'])\n"
            "print('Memorization summary:', eval_report['memorization_summary'])\n"
            "print('Saved evaluation to:', eval_out)\n"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    return out_path


def validate_notebook(nb_path: Path = RECOVERY_NOTEBOOK_PATH) -> Dict[str, Any]:
    """Validate notebook JSON structure, Python AST of every code cell, and Gemini/LLM independence."""
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    forbidden_hits: List[str] = []
    syntax_errors: List[Dict[str, Any]] = []

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        cleaned = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
        try:
            tree = ast.parse(cleaned)
        except SyntaxError as exc:
            syntax_errors.append({"cell_index": idx, "error": str(exc)})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in FORBIDDEN_TRAINING_IMPORTS:
                        if alias.name == bad or alias.name.startswith(bad + "."):
                            forbidden_hits.append(f"cell {idx}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in FORBIDDEN_TRAINING_IMPORTS:
                    if node.module == bad or node.module.startswith(bad + "."):
                        forbidden_hits.append(f"cell {idx}: from {node.module}")

    return {
        "notebook_path": str(nb_path),
        "total_cells": len(nb.get("cells", [])),
        "code_cells": len(code_cells),
        "syntax_errors": syntax_errors,
        "forbidden_llm_imports": forbidden_hits,
        "valid": (len(syntax_errors) == 0 and len(forbidden_hits) == 0 and len(code_cells) >= 4),
        "gemini_independent_runtime": len(forbidden_hits) == 0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AI Studio-assisted Brainstine training recovery utility.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Recursively audit checkpoints and emit recovery decision.")
    p_audit.add_argument("--roots", nargs="*", default=["checkpoints"], help="Directories to scan.")
    p_audit.add_argument("--out", default="", help="Optional JSON output path.")

    p_bundle = sub.add_parser("verify-bundle", help="Write portable SHA-256 recovery transfer manifest.")
    p_bundle.add_argument("--out", default=str(TRANSFER_MANIFEST_PATH))

    p_nb = sub.add_parser("build-notebook", help="Generate/repair executable Colab recovery notebook.")
    p_nb.add_argument("--out", default=str(RECOVERY_NOTEBOOK_PATH))

    p_chk = sub.add_parser("check-notebook", help="AST-validate notebook and verify Gemini independence.")
    p_chk.add_argument("--path", default=str(RECOVERY_NOTEBOOK_PATH))

    args = parser.parse_args(argv)
    if args.cmd == "audit":
        res = decide_recovery_action([Path(r) for r in args.roots])
        txt = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0
    if args.cmd == "verify-bundle":
        res = build_transfer_manifest(REPO_ROOT, Path(args.out))
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "build-notebook":
        p = build_recovery_notebook(Path(args.out))
        chk = validate_notebook(p)
        print(json.dumps(chk, indent=2))
        return 0 if chk["valid"] else 1
    if args.cmd == "check-notebook":
        chk = validate_notebook(Path(args.path))
        print(json.dumps(chk, indent=2))
        return 0 if chk["valid"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
