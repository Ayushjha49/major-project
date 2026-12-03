"""De-identification of footage that leaves the secure environment (ADR-014).

Where it applies: clips shown in the dashboard's history, error-analysis galleries, figures in
reports and the thesis, and any export. It is **off for model input** by default. Pallor and
cyanosis are part of the clinical gestalt the project tries to capture, and they are visible in
the face; training data stays raw inside the approved, access-controlled storage.

How faces are found: from pose keypoints (nose, eyes, ears; available after M4), not from a
separate face detector. CCTV faces are small, often in profile or looking down, and frontal-face
detectors miss them, while body pose still finds the head. Gaps are filled from the nearest frame
with a head box. If a head is never found, the default is to blur the **whole frame**: a missed face
is a privacy leak, an over-blurred frame is only a nuisance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np

HEAD_KEYPOINTS = (0, 1, 2, 3, 4)  # COCO: nose, left/right eye, left/right ear
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
BlurMethod = Literal["gaussian", "pixelate", "solid"]


def head_boxes_from_pose(
    pose: np.ndarray,
    frame_hw: tuple[int, int],
    *,
    normalized: bool = True,
    min_conf: float = 0.3,
    scale: float = 2.0,
    torso_factor: float = 0.6,
    min_size_frac: float = 0.03,
    pad_px: float = 4.0,
) -> np.ndarray:
    """Per-frame head box (T, 4) xyxy in pixels; NaN where no head keypoint is confident.

    Box side = the largest of:
      * spread of the visible head keypoints × ``scale`` (nose/eyes/ears mark the face, not the
        whole head: hair and chin lie outside them),
      * ``torso_factor`` × torso length (shoulder midpoint to hip midpoint). An adult head is
        roughly half the torso length, so 0.6 leaves a margin. This term keeps the box big enough
        when only one or two face keypoints are visible, or the face is in profile,
      * 0.6 × shoulder width,
      * ``min_size_frac`` × frame height,
    plus ``pad_px`` on every side to absorb keypoint localisation noise of a few pixels.
    These are heuristics. The coverage test uses the synthetic renderer; it must be re-checked on
    real mock-ED footage when the pose backend exists (M4).
    """
    pose = np.asarray(pose, float)
    if pose.ndim != 3 or pose.shape[1:] != (17, 3):
        raise ValueError(f"expected pose (T, 17, 3), got {pose.shape}")
    H, W = frame_hw
    xy = pose[..., :2] * ([W, H] if normalized else [1.0, 1.0])
    conf = pose[..., 2]
    boxes = np.full((pose.shape[0], 4), np.nan)
    for t in range(pose.shape[0]):
        ok = [k for k in HEAD_KEYPOINTS if conf[t, k] >= min_conf]
        if not ok:
            continue
        pts = xy[t, ok]
        centre = pts.mean(0)
        spread = float(np.ptp(pts, axis=0).max()) if len(ok) > 1 else 0.0
        size = max(spread * scale, min_size_frac * H)
        sho_ok = conf[t, L_SHOULDER] >= min_conf and conf[t, R_SHOULDER] >= min_conf
        if sho_ok:
            size = max(size, 0.6 * float(np.linalg.norm(xy[t, L_SHOULDER] - xy[t, R_SHOULDER])))
            if conf[t, L_HIP] >= min_conf and conf[t, R_HIP] >= min_conf:
                torso = np.linalg.norm(
                    (xy[t, L_SHOULDER] + xy[t, R_SHOULDER]) / 2 - (xy[t, L_HIP] + xy[t, R_HIP]) / 2
                )
                size = max(size, torso_factor * float(torso))
        half = size / 2 + pad_px
        boxes[t] = [centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half]
    return boxes


def fill_missing_boxes(boxes: np.ndarray, max_gap: int = 15) -> np.ndarray:
    """Fill NaN rows with the nearest valid box within ``max_gap`` frames; others stay NaN."""
    b = np.asarray(boxes, float).copy()
    valid = np.flatnonzero(np.isfinite(b).all(1))
    if len(valid) == 0:
        return b
    for t in np.flatnonzero(~np.isfinite(b).all(1)):
        j = valid[np.argmin(np.abs(valid - t))]
        if abs(j - t) <= max_gap:
            b[t] = b[j]
    return b


def _clip_box(box: Sequence[float], H: int, W: int) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def obscure_region(img: np.ndarray, box: Sequence[float], method: BlurMethod = "gaussian") -> np.ndarray:
    """Return a copy of ``img`` with ``box`` obscured."""
    out = img.copy()
    H, W = img.shape[:2]
    b = _clip_box(box, H, W)
    if b is None:
        return out
    x1, y1, x2, y2 = b
    roi = out[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    if method == "solid":
        roi[:] = 0
    elif method == "pixelate":
        blocks = 6
        small = cv2.resize(roi, (max(1, w // max(1, w // blocks)), max(1, h // max(1, h // blocks))),
                           interpolation=cv2.INTER_AREA)  # fmt: skip
        roi[:] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    elif method == "gaussian":
        k = max(3, (max(h, w) // 2) | 1)  # odd kernel about half the box: strong, not reversible by eye
        roi[:] = cv2.GaussianBlur(roi, (k, k), 0)
    else:
        raise ValueError(f"unknown blur method {method!r}")
    return out


def anonymize_frames(
    frames: np.ndarray,
    boxes: np.ndarray | None,
    *,
    method: BlurMethod = "gaussian",
    on_missing: Literal["blur_frame", "keep"] = "blur_frame",
    max_gap: int = 15,
) -> tuple[np.ndarray, dict[str, int]]:
    """Obscure one box per frame. Returns (frames, stats).

    ``boxes`` (T, 4) pixel xyxy, NaN where unknown (e.g. from :func:`head_boxes_from_pose`).
    Frames whose box is still unknown after gap filling are fully obscured (``on_missing='blur_frame'``)
    or left as they are (``'keep'``, only for data that never leaves secure storage).
    """
    if frames.ndim != 4:
        raise ValueError(f"expected (T, H, W, 3), got {frames.shape}")
    T, H, W = frames.shape[:3]
    b = np.full((T, 4), np.nan) if boxes is None else fill_missing_boxes(boxes, max_gap)
    if b.shape != (T, 4):
        raise ValueError(f"boxes must be ({T}, 4), got {b.shape}")
    out = np.empty_like(frames)
    stats = {"frames": T, "blurred_box": 0, "blurred_full_frame": 0, "kept_unblurred": 0}
    for t in range(T):
        if np.isfinite(b[t]).all():
            out[t] = obscure_region(frames[t], b[t], method)
            stats["blurred_box"] += 1
        elif on_missing == "blur_frame":
            out[t] = obscure_region(frames[t], (0, 0, W, H), method)
            stats["blurred_full_frame"] += 1
        else:
            out[t] = frames[t]
            stats["kept_unblurred"] += 1
    return out, stats
