"""Brainstine Model Lab — Phase 4 Checkpoint Transfer Package Builder.

Creates a self-contained, SHA-256-verified `.tar.gz` transfer archive inside
`artifacts/phase4_transfer/` (gitignored — zero large binaries committed to GitHub)
for reliable upload into Google Drive (`MyDrive/brainstine_phase3_lm/checkpoints/`).

Preserves every historical checkpoint and report byte-for-byte untouched.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "artifacts" / "phase4_transfer"
ARCHIVE_PATH = OUT_DIR / "brainstine_phase4_transfer_bundle.tar.gz"
MANIFEST_OUT = OUT_DIR / "transfer_package_manifest.json"

TRANSFER_ITEMS: List[Dict[str, str]] = [
    {"src": "checkpoints/phase3_lm/brainstine_step_002050.pt", "arc": "checkpoints/brainstine_step_002050.pt"},
    {"src": "checkpoints/phase3_lm/brainstine_step_002050.pt.sha256", "arc": "checkpoints/brainstine_step_002050.pt.sha256"},
    {"src": "checkpoints/phase1_lm/best_val.pt", "arc": "checkpoints/best_val.pt"},
    {"src": "checkpoints/phase1_lm/best_val.pt.sha256", "arc": "checkpoints/best_val.pt.sha256"},
    {"src": "checkpoints/recovery_transfer_manifest.json", "arc": "checkpoints/recovery_transfer_manifest.json"},
    {"src": "data/corpus_phase10/tokenizer_v3.json", "arc": "metadata/tokenizer_v3.json"},
    {"src": "data/corpus_v3_curated/shards/manifest.json", "arc": "metadata/corpus_v3_curated_manifest.json"},
    {"src": "data/corpus_phase3/shards/manifest.json", "arc": "metadata/corpus_phase3_manifest.json"},
    {"src": "data/corpus_phase3_secondary/shards/manifest.json", "arc": "metadata/corpus_phase3_secondary_manifest.json"},
    {"src": "data/corpus_phase3_secondary_ext/shards/manifest.json", "arc": "metadata/corpus_phase3_secondary_ext_manifest.json"},
    {"src": "data/reasoning_suite_phase3/manifest.json", "arc": "metadata/reasoning_suite_phase3_manifest.json"},
    {"src": "data/corpus_phase3/curriculum_manifest.json", "arc": "metadata/curriculum_manifest.json"},
]

RESTORE_README = """# Brainstine Model Lab — Phase 4 Transfer Restore Guide

Target Google Drive directory:
`/content/drive/MyDrive/brainstine_phase3_lm/`

1. Extract this archive into `/content/drive/MyDrive/brainstine_phase3_lm/` (or upload the files inside `checkpoints/` directly to `MyDrive/brainstine_phase3_lm/checkpoints/`).
2. Verify hashes before training:
   - `brainstine_step_002050.pt`: `74,571,875` B, SHA-256 `82d2948a8dbc799198182cadefeef605554a4878c16c8c1137d79254b0daaca4`
   - `best_val.pt` (Step 2,000): `74,574,243` B, SHA-256 `7c861acbfdc8616adbd55130260aa68a4d81eac1172d0e59497cf67b6210fa7d`
3. Open `notebooks/brainstine_phase_4_gpu_training.ipynb` in Google Colab (Runtime -> T4 GPU).
4. Cells 1-4 verify every hash, load Step 2,050 preserving model weights + AdamW state, reset the completed cosine LR scheduler safely, and hard-stop on any mismatch.
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_transfer_package() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files_meta: List[Dict[str, Any]] = []
    for item in TRANSFER_ITEMS:
        fp = REPO_ROOT / item["src"]
        if not fp.is_file():
            raise FileNotFoundError(f"Required transfer item missing: {fp}")
        files_meta.append(
            {
                "source_path": item["src"],
                "archive_path": item["arc"],
                "bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            }
        )

    bundle_index_path = OUT_DIR / "BUNDLE_CONTENTS_SHA256.json"
    bundle_index = {
        "schema_version": "phase4_transfer_bundle_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_drive_dir": "MyDrive/brainstine_phase3_lm/checkpoints/",
        "files": files_meta,
    }
    bundle_index_path.write_text(json.dumps(bundle_index, indent=2) + "\n", encoding="utf-8")

    readme_path = OUT_DIR / "RESTORE_INSTRUCTIONS.md"
    readme_path.write_text(RESTORE_README, encoding="utf-8")

    with tarfile.open(ARCHIVE_PATH, "w:gz", compresslevel=1) as tf:
        for item in TRANSFER_ITEMS:
            tf.add(REPO_ROOT / item["src"], arcname=item["arc"])
        tf.add(bundle_index_path, arcname="BUNDLE_CONTENTS_SHA256.json")
        tf.add(readme_path, arcname="RESTORE_INSTRUCTIONS.md")

    archive_sha = sha256_file(ARCHIVE_PATH)
    archive_bytes = ARCHIVE_PATH.stat().st_size
    ARCHIVE_PATH.with_name(ARCHIVE_PATH.name + ".sha256").write_text(
        f"{archive_sha}  {ARCHIVE_PATH.name}\n", encoding="utf-8"
    )

    pkg_manifest = {
        "schema_version": "phase4_transfer_package_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_path": str(ARCHIVE_PATH.relative_to(REPO_ROOT)),
        "archive_filename": ARCHIVE_PATH.name,
        "archive_bytes": archive_bytes,
        "archive_sha256": archive_sha,
        "target_drive_directory": "MyDrive/brainstine_phase3_lm/checkpoints/",
        "gitignored": True,
        "file_count": len(files_meta),
        "files": files_meta,
        "browser_download_endpoints": {
            "manifest": "/api/phase4/transfer-manifest",
            "full_archive": "/api/phase4/transfer-package",
            "single_file_pattern": "/api/phase4/transfer-file/<filename>",
        },
    }
    MANIFEST_OUT.write_text(json.dumps(pkg_manifest, indent=2) + "\n", encoding="utf-8")
    return pkg_manifest


if __name__ == "__main__":
    print(json.dumps(build_transfer_package(), indent=2))
