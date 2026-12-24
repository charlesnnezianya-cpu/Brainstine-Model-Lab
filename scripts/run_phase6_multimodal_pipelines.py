"""Runner for Brainstine Phase 6 Real-Data 7-Track Multimodal Pipelines."""

from __future__ import annotations

import json
from pathlib import Path

from brainstine.phase6_multimodal_pipelines import run_all_7_tracks

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    report = run_all_7_tracks(REPO_ROOT)
    print(
        json.dumps(
            {
                "workspace_media_totals": report["real_media_acquisition"]["workspace_totals"],
                "all_tracks_loss_decreased": report["all_tracks_loss_decreased"],
                "all_6_subsystem_checkpoints_reloaded": report["all_6_subsystem_checkpoints_reloaded"],
                "tracks": [
                    {
                        "track": t["track"],
                        "name": t["name"],
                        "start": t.get("train_loss_start"),
                        "end": t.get("train_loss_end"),
                        "loss_decreased": t.get("loss_decreased"),
                    }
                    for t in report["tracks"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
