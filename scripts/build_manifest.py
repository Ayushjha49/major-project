"""Build a data source's manifest from its config: adapter → labels → split → leakage check.

    uv run python scripts/build_manifest.py --data mock_ed
    uv run python scripts/build_manifest.py --data mock_ed build.clip_s=4.0

Writes ``<root>/manifest.csv`` (and whatever the adapter writes, e.g. mock-ED clips). Prints the
patients per split × label. A source's adapter lives in ``triage/data/sources/<source>.py``.
"""

from __future__ import annotations

import argparse

from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR
from triage.data.build import build_source
from triage.data.splits import split_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="name in configs/data/")
    ap.add_argument("overrides", nargs="*", help="key=value overrides of the data config")
    args = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(CONFIG_DIR / "data" / f"{args.data}.yaml"),
                          OmegaConf.from_dotlist(list(args.overrides)))  # fmt: skip
    df = build_source(cfg)
    print(f"{len(df)} clips, {df['patient_id'].nunique()} patients, source {cfg.source}")
    print(split_summary(df).to_string())
    print(OmegaConf.to_yaml(cfg.get("split")))


if __name__ == "__main__":
    main()
