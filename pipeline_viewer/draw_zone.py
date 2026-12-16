"""Draw the entrance zone for one phone clip by clicking the corners of the doorway area.

    uv run python -m pipeline_viewer.draw_zone samples/01_walk.mp4
    uv run python -m pipeline_viewer.draw_zone samples/01_walk.mp4 --frame 40   # use a later frame

A window shows the frame. Left-click to add a corner, right-click (or Backspace) to remove the last
one, R to restart, Enter or S to save, Esc or Q to quit without saving. At least 3 corners are needed.
The zone is saved next to the video as ``<name>.yaml`` (normalised coordinates), which precompute uses
instead of the default edge band. Re-run precompute with ``--force`` afterwards.

The frame is decoded with the project's own ``iter_frames`` (same orientation as the pipeline) and
stays on this computer: nothing is written except the small yaml file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from pipeline_viewer.zones import pixels_to_normalized, save_zone_file
from triage.data.video_io import iter_frames

WINDOW = "Entrance zone: click doorway corners | Enter=save  Backspace=undo  R=reset  Esc=quit"


def read_frame(path: Path, index: int) -> np.ndarray:
    for _, f in iter_frames(path, [index]):
        return f
    raise ValueError(f"{path}: frame {index} not found")


def fit(img: np.ndarray, max_w: int = 1280, max_h: int = 800) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def draw(base: np.ndarray, pts: list[tuple[int, int]]) -> np.ndarray:
    img = base.copy()
    if len(pts) >= 3:
        over = img.copy()
        cv2.fillPoly(over, [np.array(pts, np.int32)], (0, 215, 255))
        img = cv2.addWeighted(over, 0.3, img, 0.7, 0)
    if len(pts) >= 2:
        cv2.polylines(img, [np.array(pts, np.int32)], len(pts) >= 3, (0, 215, 255), 2)
    for p in pts:
        cv2.circle(img, p, 5, (255, 0, 255), -1)
    msg = f"{len(pts)} corner(s)" + ("  - press Enter to save" if len(pts) >= 3 else "  - need at least 3")
    cv2.putText(img, msg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, msg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--frame", type=int, default=0, help="frame index to draw on (default: the first)")
    args = ap.parse_args()
    frame = fit(cv2.cvtColor(read_frame(args.video, args.frame), cv2.COLOR_RGB2BGR))
    h, w = frame.shape[:2]
    pts: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    out = args.video.with_suffix(".yaml")
    try:
        while True:
            cv2.imshow(WINDOW, draw(frame, pts))
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                print("Quit without saving.")
                return
            if key in (8, 127) and pts:
                pts.pop()
            elif key == ord("r"):
                pts.clear()
            elif key in (13, 10, ord("s")) and len(pts) >= 3:
                save_zone_file(out, pixels_to_normalized(pts, w, h), args.video.name)
                print(f"Saved {out}. Now run: uv run python -m pipeline_viewer.precompute --force")
                return
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
