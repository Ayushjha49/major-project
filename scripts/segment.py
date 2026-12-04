"""Cut one 5 s clip per arrival from a recording or a live entrance camera.

    uv run python scripts/segment.py --input rec.mp4 --source mock_ed \
        --out data/mock_ed/interim/seg_cam1 --start-time 2027-01-10T08:00:00+05:45
    uv run python scripts/segment.py --input rtsp://cam/stream --stream --source pahs \
        --out data/pahs/interim/live
    uv run python scripts/segment.py --demo              # synthetic scene, no weights (pipeline test)
    uv run python scripts/segment.py --input rec.mp4 --source mock_ed --out ... stride=2 \
        tracker.track_buffer_s=3

Writes ``<out>/clips/*.mp4`` + ``*.boxes.npz``, ``segments.csv`` and ``segmentation.json``. The
clips have no patient id or label: the source adapter links them to the EMR (docs/data_contract.md).
``--source`` is required and recorded; clips of one source cannot be written into another source's
data folder (ADR-004).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from triage.capture import ArraySource, build_source
from triage.core.config import CONFIG_DIR
from triage.core.logging import get_logger
from triage.core.paths import OUTPUT_DIR
from triage.core.types import DataSource
from triage.segmentation import Segmenter

log = get_logger("triage.scripts.segment")


def load_segmentation_config(name: str, overrides: list[str]) -> dict[str, Any]:
    cfg = OmegaConf.load(CONFIG_DIR / "segmentation" / "default.yaml")
    if name != "default":
        extra = OmegaConf.load(CONFIG_DIR / "segmentation" / f"{name}.yaml")
        extra.pop("defaults_from", None)
        cfg = OmegaConf.merge(cfg, extra)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    out = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(out, dict)
    return {str(k): v for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="video file, or a stream URL / webcam index with --stream")
    ap.add_argument("--stream", action="store_true", help="treat --input as a live stream")
    ap.add_argument("--source", choices=[s.value for s in DataSource], help="data source of the footage")
    ap.add_argument("--out", type=Path, help="output folder")
    ap.add_argument("--config", default="default", help="name in configs/segmentation/")
    ap.add_argument("--camera", default=None)
    ap.add_argument("--start-time", default=None, help="ISO time of the recording's first frame (files)")
    ap.add_argument("--fps", type=float, default=None, help="override fps (needed for .npy and some cameras)")
    ap.add_argument(
        "--demo", action="store_true", help="synthetic entrance scene with motion_blobs (no weights)"
    )
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. stride=2 clip.pre_roll_s=2")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.demo:
        from triage.segmentation.synthetic_scene import ScenePerson, make_entrance_scene

        cfg = load_segmentation_config("synthetic", args.overrides)
        scene = make_entrance_scene(
            200, [ScenePerson(20, -14, 100, 2.0), ScenePerson(110, -14, 110, 2.5, colour=(20, 90, 30))]
        )
        source: Any = ArraySource(scene.frames, scene.fps, start_time=args.start_time)
        data_source, out = "synthetic", args.out or OUTPUT_DIR / "segmentation_demo" / stamp
    else:
        if not (args.input and args.source and args.out):
            ap.error("--input, --source and --out are required (or use --demo)")
        cfg = load_segmentation_config(args.config, args.overrides)
        cap = dict(cfg.get("capture", {}))
        if args.stream:
            cap.update(name="stream", url=args.input)
        else:
            cap.update(name="file", path=args.input, start_time=args.start_time)
        if args.fps:
            cap["fps"] = args.fps
        source = build_source(cap)
        data_source, out = args.source, args.out
    cfg.pop("capture", None)
    res = Segmenter(cfg).run(source, out, data_source, camera=args.camera)
    c = res.summary["counts"]
    print(
        f"{c['frames']} frames, {c['arrivals']} arrivals, {c['clips']} clips ({c['clips_flagged']} flagged)"
    )
    print(f"detector ran on {100 * res.summary['detector_call_share']:.0f}% of processed frames")
    print(f"→ {res.out_dir}")


if __name__ == "__main__":
    main()
