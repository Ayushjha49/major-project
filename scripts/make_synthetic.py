"""Generate the synthetic pipeline-test dataset and assign splits.

    uv run python scripts/make_synthetic.py                       # uses configs/data/synthetic.yaml
    uv run python scripts/make_synthetic.py build.num_patients=50 --regenerate

Output: data/synthetic/processed/{clips,pose}/ + manifest.csv (with split column).
"""

from __future__ import annotations

import argparse

from omegaconf import OmegaConf

from triage.core.config import CONFIG_DIR, to_dict
from triage.core.logging import get_logger
from triage.core.paths import PROJECT_ROOT
from triage.data.schema import write_manifest
from triage.data.sources import SOURCES
from triage.data.sources import synthetic as _  # noqa: F401  (registers the source)
from triage.data.splits import check_leakage, make_split, split_summary

log = get_logger("triage.scripts.make_synthetic")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. build.num_patients=50")
    ap.add_argument("--regenerate", action="store_true")
    args = ap.parse_args()

    cfg = OmegaConf.merge(OmegaConf.load(CONFIG_DIR / "data" / "synthetic.yaml"),
                          OmegaConf.from_dotlist(args.overrides))  # fmt: skip
    root = PROJECT_ROOT / cfg.root
    build = to_dict(cfg.build)  # type: ignore[arg-type]
    df = SOURCES.build({"name": "synthetic", "root": str(root), "regenerate": args.regenerate, **build})
    df = make_split(df, cfg.split.strategy, tuple(cfg.split.fracs), seed=int(build.get("seed", 0)))
    problems = check_leakage(df)
    if problems:
        raise SystemExit(f"leakage check failed: {problems}")
    write_manifest(df, root / "manifest.csv")
    log.info("wrote %d clips to %s", len(df), root)
    print(split_summary(df).to_string())


if __name__ == "__main__":
    main()
