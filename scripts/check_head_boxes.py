"""Check the privacy head boxes (ADR-014) on REAL footage with the REAL pose backend.

    uv run python scripts/check_head_boxes.py data/mock_ed/raw/       # images and/or videos
    uv run python scripts/check_head_boxes.py --ultralytics-samples   # bundled photos (not CCTV)

For every detected person with a visible head it computes the head box exactly as the export
blur does, and writes to ``outputs/head_box_check/<timestamp>/``:

* ``sheet.png``    per person: crop with the head box drawn | the same crop after blurring
* ``people.csv``   box side / person-box height, keypoints used, whether ankles are visible
* ``summary.json`` counts, ratios, backend provenance, input list

There is no ground-truth head outline in real footage, so **a person must look at the sheet**
and confirm every face is covered. The size ratio is only a sanity check: for a standing adult
seen in full, head height is roughly 1/7–1/8 of body height (rule-of-thumb anthropometry).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from triage.core.config import CONFIG_DIR
from triage.core.paths import OUTPUT_DIR
from triage.data.video_io import iter_frames, video_info
from triage.pose import build_backend
from triage.preprocess.privacy import head_boxes_from_pose, obscure_region

IMG = {".jpg", ".jpeg", ".png", ".bmp"}
VID = {".mp4", ".avi", ".mkv", ".mov"}


def load_inputs(paths: list[Path], every_s: float) -> list[tuple[str, np.ndarray]]:
    items: list[tuple[str, np.ndarray]] = []
    files = [f for p in paths for f in (sorted(p.rglob("*")) if p.is_dir() else [p])]
    for f in files:
        if f.suffix.lower() in IMG:
            img = cv2.imread(str(f))
            if img is not None:
                items.append((f.name, img[..., ::-1].copy()))
        elif f.suffix.lower() in VID:
            n, fps = video_info(f)
            step = max(1, int(round((fps or 25) * every_s)))
            for i, frame in iter_frames(f, range(0, n, step)):
                items.append((f"{f.name}#{i}", frame))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--ultralytics-samples", action="store_true")
    ap.add_argument("--pose", default="yolov8n")
    ap.add_argument("--every-s", type=float, default=1.0, help="video sampling interval")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    paths = list(args.paths)
    if args.ultralytics_samples:
        import ultralytics

        paths.append(Path(os.path.dirname(ultralytics.__file__)) / "assets")
    items = load_inputs(paths, args.every_s)
    if not items:
        raise SystemExit("no images or videos found")

    cfg = OmegaConf.load(CONFIG_DIR / "pose" / f"{args.pose}.yaml")
    cfg.backend.device = args.device
    backend = build_backend(cfg.backend)
    min_conf = float(cfg.features.min_conf)
    rows, tiles = [], []
    for name, frame in items:
        H, W = frame.shape[:2]
        for j, d in enumerate(backend.detect(frame[None])[0]):
            kp = d.keypoints.copy()
            kp[:, 0] /= W
            kp[:, 1] /= H
            box = head_boxes_from_pose(kp[None], (H, W), min_conf=min_conf)[0]
            if not np.isfinite(box).all():
                continue
            person_h = float(d.box[3] - d.box[1])
            side = float(box[2] - box[0])
            rows.append(
                {
                    "input": name,
                    "person": j,
                    "person_score": round(d.score, 3),
                    "person_h_px": round(person_h, 1),
                    "head_box_px": round(side, 1),
                    "head_box_over_person_h": round(side / person_h, 3),
                    "head_kps_visible": int((d.keypoints[:5, 2] >= min_conf).sum()),
                    "torso_visible": bool((d.keypoints[[5, 6, 11, 12], 2] >= min_conf).all()),
                    "full_body_visible": bool((d.keypoints[[15, 16], 2] >= min_conf).all()),
                }
            )
            m = 0.15 * person_h
            x1, y1 = int(max(0, d.box[0] - m)), int(max(0, d.box[1] - m))
            x2, y2 = int(min(W, d.box[2] + m)), int(min(H, d.box[3] + m))
            shown = frame.copy()
            cv2.rectangle(shown, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (220, 60, 60), 2)
            blurred = obscure_region(frame, box, "gaussian")
            pair = [
                cv2.resize(a[y1:y2, x1:x2], (int(260 * (x2 - x1) / (y2 - y1)), 260)) for a in (shown, blurred)
            ]
            tiles.append(np.concatenate(pair, 1))
    if not rows:
        raise SystemExit("no person with a visible head was found")
    out = OUTPUT_DIR / "head_box_check" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "people.csv", index=False)
    width = max(t.shape[1] for t in tiles)
    sheet = np.concatenate(
        [np.pad(t, ((0, 6), (0, width - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
    )
    cv2.imwrite(str(out / "sheet.png"), sheet[..., ::-1])
    full = df[df.full_body_visible]
    summary = {
        "inputs": sorted({n.split("#")[0] for n, _ in items}),
        "frames": len(items),
        "people_with_head": len(df),
        "head_box_over_person_h_median_full_body": float(full.head_box_over_person_h.median())
        if len(full)
        else None,
        "head_box_over_person_h_range_full_body": [
            float(full.head_box_over_person_h.min()),
            float(full.head_box_over_person_h.max()),
        ]
        if len(full)
        else None,
        "n_full_body": int(len(full)),
        "backend": backend.describe(),
        "note": "No ground truth: coverage must be confirmed by looking at sheet.png.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "backend"}, indent=2), "\n->", out)


if __name__ == "__main__":
    main()
