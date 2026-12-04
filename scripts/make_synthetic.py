"""Generate the synthetic pipeline-test dataset and assign splits.

    uv run python scripts/make_synthetic.py                       # uses configs/data/synthetic.yaml
    uv run python scripts/make_synthetic.py build.num_patients=50 --regenerate

Output: data/synthetic/processed/{clips,pose}/ + manifest.csv (with split column).
"""

from __future__ import annotations

import argparse

from omegaconf import OmegaConf

from triage.core.config import CONFIG_DIR
from triage.core.logging import get_logger
from triage.core.paths import PROJECT_ROOT
from triage.data.sources.synthetic import prepare
from triage.data.splits import split_summary

log = get_logger("triage.scripts.make_synthetic")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. build.num_patients=50")
    ap.add_argument("--regenerate", action="store_true")
    args = ap.parse_args()

    cfg = OmegaConf.merge(OmegaConf.load(CONFIG_DIR / "data" / "synthetic.yaml"),
                          OmegaConf.from_dotlist(args.overrides))  # fmt: skip
    df = prepare(cfg, regenerate=args.regenerate)
    root = PROJECT_ROOT / cfg.root
    log.info("wrote %d clips to %s", len(df), root)
    print(split_summary(df).to_string())


if __name__ == "__main__":
    main()
