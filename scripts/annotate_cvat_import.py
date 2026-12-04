"""Check mock-ED CVAT exports against their recordings before any clip is cut (M13).

    uv run python scripts/annotate_cvat_import.py
    uv run python scripts/annotate_cvat_import.py --data mock_ed --out data/mock_ed/interim/cvat_tracks.csv

Reads ``build.recordings_csv``, ``build.recordings_dir`` and ``build.cvat_dir`` from configs/data/<data>.yaml,
parses every "CVAT for video 1.1" XML and checks it (frame count and size against the video, required
attributes, one acuity per encounter). Writes one row per patient track to ``--out`` for review and exits
with status 1 if there is any error. ``scripts/build_manifest.py --data mock_ed`` then cuts the clips.
Protocol: docs/sops/mock_ed_annotation.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR, PROJECT_ROOT
from triage.data.sources.mock_ed import import_annotations


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="mock_ed")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/mock_ed/interim/cvat_tracks.csv")
    args = ap.parse_args()
    build = OmegaConf.load(CONFIG_DIR / "data" / f"{args.data}.yaml")["build"]
    paths = [PROJECT_ROOT / str(build[k]) for k in ("recordings_csv", "recordings_dir", "cvat_dir")]
    if not paths[0].is_file():
        print(f"ERROR no {paths[0]}: record and annotate first (docs/sops/mock_ed_annotation.md)")
        return 1
    rep = import_annotations(*paths)
    for w in rep.warnings:
        print("WARN ", w)
    for e in rep.errors:
        print("ERROR", e)
    if not rep.tracks.empty:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rep.tracks.to_csv(args.out, index=False)
        enc = rep.tracks.drop_duplicates("encounter_id")
        n_actors = enc["actor_id"].nunique()
        print(f"{len(rep.tracks)} patient tracks, {len(enc)} encounters, {n_actors} actors → {args.out}")
        print(enc["acuity"].value_counts().to_string())
    print("OK" if rep.ok else f"{len(rep.errors)} errors: fix them in CVAT and export again")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
