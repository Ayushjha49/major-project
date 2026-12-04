"""Train one experiment, then calibrate on validation (temperature + RED threshold τ).

    uv run python scripts/train.py smoke_synthetic
    uv run python scripts/train.py smoke_synthetic model=pose_logreg
    uv run python scripts/train.py timesformer_pose data=mock_ed train.batch_size=2
    uv run python scripts/train.py timesformer_pose --resume outputs/runs/.../checkpoints/last.pt

Overrides: ``group=name`` swaps a config file, ``a.b=value`` sets a key (triage.core.config).
Output: outputs/runs/<experiment>/<timestamp>/ (see triage/training/run.py). The test split is not
touched; evaluate on it once, at the end (M7).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from triage.core.config import load_config
from triage.training.run import run_experiment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="name in configs/experiment/ or a path")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--resume", type=Path, help="checkpoints/last.pt of an interrupted run")
    ap.add_argument("--run-dir", type=Path, help="write into this folder (default: a new timestamped one)")
    args = ap.parse_args()
    cfg = load_config(args.experiment, args.overrides)
    run_dir = args.run_dir or (args.resume.parent.parent if args.resume else None)
    res = run_experiment(cfg, run_dir=run_dir, resume=args.resume)
    print(json.dumps({"run_dir": str(res.run_dir), **res.record["calibration"],
                      "watermark": res.record["provenance"]["watermark"]}, indent=2))  # fmt: skip


if __name__ == "__main__":
    main()
