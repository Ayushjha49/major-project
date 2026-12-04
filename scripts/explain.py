"""Explain a finished run (docs/modules/xai.md).

    uv run python scripts/explain.py outputs/runs/<exp>/<ts> [--split val|test] [key=value ...]

Overrides apply to configs/xai/default.yaml, e.g. ``select.mode=missed_red select.n_clips=10``,
``methods.gradcam=false``, ``target=predicted``. The test split is allowed only after the run's
final evaluation (ADR-038). Output: <run>/xai/<split>-<timestamp>/ unless --out is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from triage.experiments.explain import explain_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("overrides", nargs="*", help="xai config overrides, key=value")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cfg = OmegaConf.from_dotlist(args.overrides) if args.overrides else None
    res = explain_run(args.run_dir, split=args.split, cfg=cfg, out_dir=args.out, device=args.device)
    s = res.summary
    if s["provenance"]["watermark"]:
        print(s["provenance"]["watermark"])
    print(json.dumps({k: s[k] for k in ("split", "selected", "skipped_methods", "classical") if k in s},
                     indent=2, default=str))  # fmt: skip
    print(f"written to {res.out_dir}")


if __name__ == "__main__":
    main()
