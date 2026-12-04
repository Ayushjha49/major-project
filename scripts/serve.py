"""Decision-support server: the live loop behind FastAPI (REST + WebSocket) with a SQLite audit log.

    uv run python scripts/serve.py --demo        # synthetic deterioration scene, no weights (pipeline test)
    uv run python scripts/serve.py --run outputs/runs/<exp>/<ts> --input rec.mp4 --source mock_ed \
        --out outputs/live/mock_cam1 [--realtime]
    uv run python scripts/serve.py --run <run_dir> --input rtsp://cam --stream --source mock_ed --out ...
    ... --serve port=8001 overdue_check_s=10 --seg stride=2 engine.device=cpu   (dotted overrides)

Then: http://127.0.0.1:8000/ui/ (dashboard, after `make dashboard-build`), /docs (OpenAPI), /health,
/queue, /alerts, ws://127.0.0.1:8000/ws.
Acknowledge an alert (a named nurse is required):
    curl -X POST localhost:8000/alerts/<id>/ack -H 'content-type: application/json' \
         -d '{"nurse_id": "N07", "decision": "confirm"}'

The server keeps running after a recording ends, so alerts can still be acknowledged and the overdue
timer keeps reporting patients who were not re-assessed. Stop with Ctrl-C (clips are flushed).
Binds to 127.0.0.1: M11 has no authentication (ADR-049).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from triage.capture import ArraySource, build_source
from triage.core.config import load_group_config
from triage.core.paths import OUTPUT_DIR, PROJECT_ROOT
from triage.core.types import DataSource
from triage.inference import LiveTriage, load_bundle
from triage.serve import TriageService


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="finished training run folder (model + calibration.json)")
    ap.add_argument("--input", help="video file, or a stream URL / webcam index with --stream")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--source", choices=[s.value for s in DataSource], help="data source of the footage")
    ap.add_argument("--out", type=Path, help="live output folder (audit.sqlite, events.jsonl, clips)")
    ap.add_argument("--config", default="default", help="name in configs/inference/")
    ap.add_argument("--serve-config", default="default", help="name in configs/serve/")
    ap.add_argument("--serve", nargs="*", default=[], help="dotted serve overrides, e.g. port=8001")
    ap.add_argument("--seg-config", default="default", help="name in configs/segmentation/")
    ap.add_argument("--seg", nargs="*", default=[], help="dotted segmentation overrides")
    ap.add_argument("--camera", default=None)
    ap.add_argument("--start-time", default=None)
    ap.add_argument("--realtime", action="store_true", help="pace a recording at its own fps")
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
        serve_cfg = load_group_config("serve", "synthetic", args.serve)
        seg_cfg = load_group_config("segmentation", "synthetic", args.seg)
        seg_cfg["clip"] = {**seg_cfg["clip"], "length_s": 2.0}
        bundle = posture_bundle(seed=0)
        scene = make_deterioration_scene(330, slump=(100, 220))
        boxes, scores = truth_detections(scene, np.random.default_rng(0), jitter_px=0.5)
        detector = ScriptedDetector(boxes, scores)
        source: Any = ArraySource(scene.frames, scene.fps, start_time=args.start_time)
        data_source, out = "synthetic", args.out or OUTPUT_DIR / "serve_demo" / stamp
    else:
        if not (args.run and args.input and args.source and args.out):
            ap.error("--run, --input, --source and --out are required (or use --demo)")
        cfg = load_group_config("inference", args.config, args.overrides)
        serve_cfg = load_group_config("serve", args.serve_config, args.serve)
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
    realtime = bool(args.realtime or serve_cfg.get("realtime_replay", False)) and not args.stream

    import uvicorn

    from triage.serve.app import create_app

    live = LiveTriage.from_config(bundle, cfg, out_dir=out)
    service = TriageService(live, data_source, db_name=serve_cfg["db_name"],
                            overdue_check_s=float(serve_cfg["overdue_check_s"]),
                            ws_queue=int(serve_cfg["ws_queue"]),
                            info={"serve_config": serve_cfg,
                                  "input": "demo" if args.demo else args.input})  # fmt: skip
    if service.watermark:
        print(service.watermark)
    print(f"session {service.session_id}; audit log {service.store.path}")

    def start() -> None:
        service.run_pipeline(source, seg_cfg, camera=args.camera, detector=detector, realtime=realtime)

    ui = serve_cfg.get("dashboard_dir")
    ui_dir = (PROJECT_ROOT / str(ui)) if ui else None
    if ui_dir is not None and not (ui_dir / "index.html").is_file():
        print(f"no built dashboard in {ui_dir}: API only (build it with `make dashboard-build`)")
        ui_dir = None
    app = create_app(service, max_page=int(serve_cfg["max_page"]), on_startup=start, dashboard_dir=ui_dir)
    if ui_dir is not None:
        print(f"dashboard: http://{serve_cfg['host']}:{serve_cfg['port']}/ui/")
    uvicorn.run(app, host=str(serve_cfg["host"]), port=int(serve_cfg["port"]), log_level="info")


if __name__ == "__main__":
    main()
