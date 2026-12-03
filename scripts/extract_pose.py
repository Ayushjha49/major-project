"""Extract and cache poses for every clip in a data source's manifest.

    uv run python scripts/extract_pose.py --data mock_ed                  # configs/data/mock_ed.yaml
    uv run python scripts/extract_pose.py --data mock_ed backend.device=cpu --overwrite

Non-destructive by default: the manifest with ``pose_path`` filled in is written next to the
cache (``<root>/pose_cache/<tag>/manifest.csv``). ``--update-manifest`` replaces
``<root>/manifest.csv`` instead.

Note: the synthetic source already ships its generator's (observed) poses; YOLO is not meant to
detect stick figures.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from omegaconf import OmegaConf

from triage.core.config import CONFIG_DIR, to_dict
from triage.core.logging import get_logger
from triage.core.paths import PROJECT_ROOT
from triage.data.schema import read_manifest, write_manifest
from triage.pose import build_backend
from triage.pose.cache import extract_manifest
from triage.preprocess.temporal import build_sampler

log = get_logger("triage.scripts.extract_pose")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="name in configs/data/")
    ap.add_argument("--pose", default="yolov8n", help="name in configs/pose/")
    ap.add_argument("overrides", nargs="*", help="dotted overrides for the pose config")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()

    data_cfg = OmegaConf.load(CONFIG_DIR / "data" / f"{args.data}.yaml")
    cfg = OmegaConf.merge(
        OmegaConf.load(CONFIG_DIR / "pose" / f"{args.pose}.yaml"), OmegaConf.from_dotlist(args.overrides)
    )
    root = PROJECT_ROOT / str(data_cfg.root)
    manifest = read_manifest(root / "manifest.csv")
    backend = build_backend(cfg.backend)
    sampler_desc = to_dict(cfg.sampler)  # type: ignore[arg-type]
    out, summary = extract_manifest(
        manifest,
        root,
        backend,
        sampler=build_sampler(cfg.sampler),
        sampler_desc=sampler_desc,
        selection=to_dict(cfg.selection),
        overwrite=args.overwrite,  # type: ignore[arg-type]
    )
    target = (
        root / "manifest.csv"
        if args.update_manifest
        else root / "pose_cache" / summary["tag"] / "manifest.csv"
    )
    write_manifest(out, target)
    det = summary.pop("detected_frac")
    summary["detected_frac_median"] = float(np.median(det)) if det else None
    log.info("pose cache %s; manifest -> %s", summary["cache_dir"], target)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
