"""Final evaluation of finished runs on the TEST split — once per run (ADR-035).

    uv run python scripts/evaluate.py --out outputs/eval/final \\
        fusion=outputs/runs/timesformer_pose/<ts> pose=outputs/runs/smoke_synthetic/<ts>
    uv run python scripts/evaluate.py --research ...   # PAHS data only; anything else is refused

The first run listed is the reference for comparisons (or --reference). Each run's own validation
temperature and τ are applied. A run whose test split was already evaluated is refused unless
--force (the re-evaluation is recorded in its test_access.json and shown in the report).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR
from triage.experiments.final_eval import evaluate_runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=run_dir pairs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference")
    ap.add_argument("--eval", default="default", help="name in configs/eval/")
    ap.add_argument("--research", action="store_true", help="refuse unless all test data is PAHS")
    ap.add_argument(
        "--force", action="store_true", help="re-evaluate a run whose test split was already used"
    )
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    summary = evaluate_runs(
        runs,
        args.out,
        eval_cfg=OmegaConf.load(CONFIG_DIR / "eval" / f"{args.eval}.yaml"),
        reference=args.reference,
        research=args.research,
        force=args.force,
        device=args.device,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
