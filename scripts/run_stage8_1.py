#!/usr/bin/env python3
"""Stage 8.1 CLI Runner — Part 1 (Validation & Stage 7 Audit) and Part 2 (CPU Train & Reload Check).

Uses the single shared implementation in `brainstine.stage8_1` so local CLI runs
and Google Colab notebooks share identical dataset parsing, speaker separation,
strict Stage 7 restoration, CPU training, and reload prediction verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.stage8_1 import (  # noqa: E402
    DEFAULT_STAGE7_CKPT_DIR,
    DEFAULT_STAGE8_1_OUT_DIR,
    Stage81Config,
    prepare_stage8_1_part1,
    run_stage8_1_part2,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Brainstine Stage 8.1 vision & audio validation, restoration, training, and reload verification."
    )
    parser.add_argument("--oxford-pet-dir", default="data/oxford_pet", help="Path to extracted Oxford-IIIT Pet dataset.")
    parser.add_argument("--audio-dir", default="data/speech_commands", help="Path to speaker-labeled WAV audio dataset.")
    parser.add_argument(
        "--stage7-vision-ckpt",
        default=str(DEFAULT_STAGE7_CKPT_DIR / "frontier_vision_dev.pt"),
        help="Optional Stage 7 vision checkpoint path (never modified).",
    )
    parser.add_argument(
        "--stage7-audio-ckpt",
        default=str(DEFAULT_STAGE7_CKPT_DIR / "audio_encoders_dev.pt"),
        help="Optional Stage 7 audio checkpoint path (never modified).",
    )
    parser.add_argument("--no-stage7-ckpts", action="store_true", help="Run without loading Stage 7 checkpoints.")
    parser.add_argument("--output-dir", default=str(DEFAULT_STAGE8_1_OUT_DIR), help="Brand-new Stage 8.1 output root.")
    parser.add_argument("--run-name", default="stage8_1_cli_run", help="Run subdirectory under output-dir.")
    parser.add_argument("--vision-epochs", type=int, default=2)
    parser.add_argument("--audio-epochs", type=int, default=2)
    parser.add_argument("--vision-batch-size", type=int, default=8)
    parser.add_argument("--audio-batch-size", type=int, default=8)
    parser.add_argument("--max-vision-train-samples", type=int, default=None)
    parser.add_argument("--max-vision-val-samples", type=int, default=None)
    parser.add_argument("--max-vision-test-samples", type=int, default=None)
    parser.add_argument("--max-audio-train-samples", type=int, default=None)
    parser.add_argument("--max-audio-val-samples", type=int, default=None)
    parser.add_argument("--max-audio-test-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-if-available", action="store_true", help="Use CUDA when available instead of forcing CPU.")
    parser.add_argument(
        "--part1-only",
        action="store_true",
        help="Execute only Part 1 (dataset path matching, WAV/image validation, speaker split checks).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stage7_vis = None if args.no_stage7_ckpts else (args.stage7_vision_ckpt if Path(args.stage7_vision_ckpt).is_file() else None)
    stage7_aud = None if args.no_stage7_ckpts else (args.stage7_audio_ckpt if Path(args.stage7_audio_ckpt).is_file() else None)

    cfg = Stage81Config(
        run_name=args.run_name,
        seed=args.seed,
        cpu_only=not args.gpu_if_available,
        oxford_pet_dir=args.oxford_pet_dir,
        audio_dir=args.audio_dir,
        stage7_vision_ckpt=stage7_vis,
        stage7_audio_ckpt=stage7_aud,
        output_dir=args.output_dir,
        vision_epochs=args.vision_epochs,
        audio_epochs=args.audio_epochs,
        vision_batch_size=args.vision_batch_size,
        audio_batch_size=args.audio_batch_size,
        max_vision_train_samples=args.max_vision_train_samples,
        max_vision_val_samples=args.max_vision_val_samples,
        max_vision_test_samples=args.max_vision_test_samples,
        max_audio_train_samples=args.max_audio_train_samples,
        max_audio_val_samples=args.max_audio_val_samples,
        max_audio_test_samples=args.max_audio_test_samples,
    )

    part1 = prepare_stage8_1_part1(cfg)
    part1_summary = {
        "phase": "part1_ready",
        "run_dir": str(part1["run_dir"]),
        "vision_paths": part1["vision_data"]["paths"],
        "vision_num_classes": part1["vision_data"]["num_classes"],
        "vision_stats": part1["vision_data"]["stats"],
        "audio_num_classes": part1["audio_data"]["num_classes"],
        "audio_stats": part1["audio_data"]["stats"],
        "stage7_fingerprints": part1["stage7_fingerprints"],
    }
    print(json.dumps(part1_summary, indent=2), flush=True)

    if args.part1_only:
        return 0

    results = run_stage8_1_part2(part1)
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
