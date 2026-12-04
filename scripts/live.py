"""Live triage loop on a recording or a camera: segmentation → engine → 5-minute re-scoring → alerts.

    uv run python scripts/live.py --run outputs/runs/<exp>/<ts> --input rec.mp4 --source mock_ed \
        --out outputs/live/mock_cam1 --start-time 2027-01-10T08:00:00+05:45
    uv run python scripts/live.py --run <run_dir> --input rtsp://cam --stream --source mock_ed --out ...
    uv run python scripts/live.py --demo        # synthetic deterioration scene, no weights (pipeline test)
    ... engine.device=cpu rescore.interval_s=300 --seg stride=2  (dotted overrides)

Writes ``<out>/predictions.csv``, ``events.jsonl`` (audit trail), ``live.json`` and ``segments/``.
Alerts stay PENDING: acknowledging them is the dashboard's job (M11/M12); this script never does it.
A model that was not trained on PAHS data is refused on a ``--source pahs`` stream (ADR-004).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from triage.capture import ArraySource, build_source
from triage.core.config import load_group_config
from triage.core.paths import OUTPUT_DIR
from triage.core.types import DataSource
from triage.inference import LiveTriage, load_bundle


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="finished training run folder (model + calibration.json)")
    ap.add_argument("--input", help="video file, or a stream URL / webcam index with --stream")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--source", choices=[s.value for s in DataSource], help="data source of the footage")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--config", default="default", help="name in configs/inference/")
    ap.add_argument("--seg-config", default="default", help="name in configs/segmentation/")
    ap.add_argument("--seg", nargs="*", default=[], help="dotted segmentation overrides")
    ap.add_argument("--camera", default=None)
    ap.add_argument("--start-time", default=None)
    ap.add_argument("--demo", action="store_true", help="synthetic deterioration scene (pipeline test)")
    ap.add_argument("overrides", nargs="*", help="dotted inference overrides, e.g. engine.device=cpu")
    args = ap.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    detector: Any = None

    if args.demo:
        from triage.inference.synthetic import make_deterioration_scene, posture_bundle
        from triage.segmentation.detectors import ScriptedDetector
        from triage.segmentation.synthetic_scene import truth_detections

        cfg = load_group_config("inference", "synthetic", args.overrides)
        seg_cfg = load_group_config("segmentation", "synthetic", args.seg)
        seg_cfg["clip"] = {**seg_cfg["clip"], "length_s": 2.0}
        bundle = posture_bundle(seed=0)
        scene = make_deterioration_scene(330, slump=(100, 220))
        boxes, scores = truth_detections(scene, np.random.default_rng(0), jitter_px=0.5)
        detector = ScriptedDetector(boxes, scores)  # truth boxes: a still person fades out of MOG2 blobs
        source: Any = ArraySource(scene.frames, scene.fps, start_time=args.start_time)
        data_source, out = "synthetic", args.out or OUTPUT_DIR / "live_demo" / stamp
    else:
        if not (args.run and args.input and args.source and args.out):
            ap.error("--run, --input, --source and --out are required (or use --demo)")
        cfg = load_group_config("inference", args.config, args.overrides)
        seg_cfg = load_group_config("segmentation", args.seg_config, args.seg)
        bundle = load_bundle(args.run)
        cap = dict(seg_cfg.get("capture", {}))
        if args.stream:
            cap.update(name="stream", url=args.input)
        else:
            cap.update(name="file", path=args.input, start_time=args.start_time)
        source = build_source(cap)
        data_source, out = args.source, args.out
    seg_cfg.pop("capture", None)

    live = LiveTriage.from_config(bundle, cfg, out_dir=out)
    res = live.run(source, seg_cfg, data_source, camera=args.camera, detector=detector)
    s = res.summary
    if s["watermark"]:
        print(s["watermark"])
    print(f"{s['clips_scored']} clips scored (τ = {bundle.calibration.tau:.3f}, "
          f"stable: {bundle.calibration.threshold_fit.stable})")  # fmt: skip
    for p in sorted(res.predictions, key=lambda p: (p.track_id or 0, p.meta["t_end"])):
        m = p.meta
        print(f"  track {p.track_id:>3}  {m['reason']:<7}  t_end {m['t_end']:7.1f} s  p_RED {p.p_red:.3f}"
              f"{'  ≥ τ' if p.alert else ''}  {p.latency_ms:6.1f} ms  {';'.join(m['flags'])}")  # fmt: skip
    for a in res.alerts:
        print(f"ALERT {a.alert_id} track {a.track_id}: {a.kind}, {a.status.value} — {a.reason}")
    t = s["latency_ms"].get("clip_ready_to_prediction")
    if t:
        print(f"clip ready → prediction: p50 {t['p50']:.1f} ms, p95 {t['p95']:.1f} ms (this machine)")
    print(f"→ {res.out_dir}")


if __name__ == "__main__":
    main()
