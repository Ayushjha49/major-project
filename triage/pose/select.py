"""Choose the patient when several people are in view (nurses, relatives, other patients).

Strategies (config ``selection.strategy``):

* ``iou_track`` (default): link detections across frames by box overlap (greedy IoU matching,
  tolerating short gaps) and keep the **dominant track**: present in the most frames, ties broken
  by mean box area. In an entry clip cut for one arrival, that is the arriving person.
* ``target_box``: take, per frame, the detection overlapping a given box most. Used once M9's
  tracker hands over a specific patient's box, which is the reliable way.
* ``largest`` / ``most_confident`` / ``center``: per-frame heuristics; simple baselines, but the
  chosen person can switch between frames.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from triage.core.types import NUM_KEYPOINTS, PoseSequence
from triage.pose.base import Detection

STRATEGIES = ("iou_track", "target_box", "largest", "most_confident", "center")


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def link_tracks(dets: list[list[Detection]], iou_thr: float = 0.3, max_gap: int = 5) -> list[dict[int, int]]:
    """Greedy IoU linking with constant-velocity prediction. Returns tracks as {frame: detection index}.

    Each track's box is extrapolated to the current frame with its last observed per-frame
    velocity before computing IoU. Without that, a walking person who is missed for a few frames
    has moved past their last box (zero overlap) and the track breaks. This is a simplified form of
    the Kalman prediction in SORT/ByteTrack, which M9 adds for live tracking.
    """
    tracks: list[dict[int, int]] = []
    last_box: list[np.ndarray] = []
    last_t: list[int] = []
    vel: list[np.ndarray] = []
    for t, frame in enumerate(dets):
        live = [k for k in range(len(tracks)) if t - last_t[k] <= max_gap + 1]
        pred = {k: last_box[k] + vel[k] * (t - last_t[k]) for k in live}
        pairs = sorted(((iou(pred[k], d.box), k, j) for k in live for j, d in enumerate(frame)), reverse=True)
        used_t: set[int] = set()
        used_d: set[int] = set()
        for ov, k, j in pairs:
            if ov < iou_thr:
                break
            if k in used_t or j in used_d:
                continue
            box = frame[j].box.astype(float)
            vel[k] = (box - last_box[k]) / (t - last_t[k])
            tracks[k][t] = j
            last_box[k], last_t[k] = box, t
            used_t.add(k)
            used_d.add(j)
        for j, d in enumerate(frame):
            if j not in used_d:
                tracks.append({t: j})
                last_box.append(d.box.astype(float))
                last_t.append(t)
                vel.append(np.zeros(4))
    return tracks


def _pick_per_frame(
    dets: list[list[Detection]], strategy: str, frame_hw: tuple[int, int]
) -> list[int | None]:
    H, W = frame_hw
    centre = np.array([W / 2, H / 2])
    out: list[int | None] = []
    for frame in dets:
        if not frame:
            out.append(None)
            continue
        if strategy == "largest":
            key = [d.area for d in frame]
        elif strategy == "most_confident":
            key = [d.score for d in frame]
        else:  # center
            key = [-float(np.linalg.norm((d.box[:2] + d.box[2:]) / 2 - centre)) for d in frame]
        out.append(int(np.argmax(key)))
    return out


def select_subject(
    dets: list[list[Detection]],
    frame_hw: tuple[int, int],
    strategy: str = "iou_track",
    *,
    target_box: np.ndarray | None = None,
    iou_thr: float = 0.3,
    max_gap: int = 5,
    meta: dict[str, Any] | None = None,
) -> PoseSequence:
    """Reduce multi-person detections to one subject's :class:`PoseSequence`."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown selection strategy {strategy!r}; choose from {STRATEGIES}")
    T = len(dets)
    H, W = frame_hw
    chosen: list[int | None]
    if strategy == "iou_track":
        tracks = link_tracks(dets, iou_thr, max_gap)
        if tracks:
            best = max(tracks, key=lambda tr: (len(tr), np.mean([dets[t][j].area for t, j in tr.items()])))
            chosen = [best.get(t) for t in range(T)]
        else:
            chosen = [None] * T
    elif strategy == "target_box":
        if target_box is None:
            raise ValueError("strategy 'target_box' needs target_box")
        tb = np.asarray(target_box, float)
        tb = np.broadcast_to(tb, (T, 4)) if tb.shape == (4,) else tb
        if tb.shape != (T, 4):
            raise ValueError(f"target_box must be (4,) or ({T}, 4)")
        chosen = []
        for t, frame in enumerate(dets):
            ious = [iou(tb[t], d.box) for d in frame] if np.isfinite(tb[t]).all() else []
            chosen.append(int(np.argmax(ious)) if ious and max(ious) >= iou_thr else None)
    else:
        chosen = _pick_per_frame(dets, strategy, frame_hw)

    kp = np.zeros((T, NUM_KEYPOINTS, 3), np.float32)
    boxes = np.full((T, 4), np.nan, np.float32)
    conf = np.zeros(T, np.float32)
    for t, j in enumerate(chosen):
        if j is None:
            continue
        d = dets[t][j]
        kp[t] = d.keypoints
        kp[t, :, 0] /= W
        kp[t, :, 1] /= H
        boxes[t], conf[t] = d.box, d.score
    info = {"selection": strategy, "frames_detected": int(sum(c is not None for c in chosen)), **(meta or {})}
    return PoseSequence(kp, boxes, conf, (H, W), info)
