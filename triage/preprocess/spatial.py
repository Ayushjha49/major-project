"""Spatial transforms: bring frames of any size to the model's square input (default 224×224).

CCTV frames are 16:9 (1920×1080), the model wants 1:1. The options (ADR-012):

* ``letterbox`` (default): scale the long side to ``size`` and pad the short side. Nothing is
  lost and nothing is distorted, but the patient is small.
* ``center_crop``: scale the short side to ``size`` and crop the centre. **Cuts off patients
  near the frame edges.**
* ``squash``: resize straight to size×size (the proposal's wording). Distorts body
  proportions (gait, lean).
* ``person_crop``: crop a square around the person's box, then resize. Needs a box (from
  pose or a detector, M4).

``person_crop`` is the intended mode once boxes are available: the patient fills the frame,
so 224 px are spent on the body, not the waiting room. One box is used for the whole clip
(the union of per-frame boxes), so motion stays visible as motion inside the crop instead of
being cancelled by a moving crop window.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

RESIZE_MODES = ("letterbox", "center_crop", "squash", "person_crop")


def _check_frames(frames: np.ndarray) -> None:
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected frames of shape (T, H, W, 3), got {frames.shape}")
    if frames.dtype != np.uint8:
        raise ValueError(f"expected uint8 frames, got {frames.dtype}")
    if frames.shape[0] == 0:
        raise ValueError("no frames")


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    # INTER_AREA when shrinking avoids aliasing; INTER_LINEAR when enlarging
    shrink = w < img.shape[1] or h < img.shape[0]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def squash(frames: np.ndarray, size: int) -> np.ndarray:
    _check_frames(frames)
    return np.stack([_resize(f, size, size) for f in frames])


def letterbox(frames: np.ndarray, size: int, pad_value: int = 0) -> np.ndarray:
    _check_frames(frames)
    _, H, W, _ = frames.shape
    scale = size / max(H, W)
    nh, nw = max(1, round(H * scale)), max(1, round(W * scale))
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((frames.shape[0], size, size, 3), pad_value, np.uint8)
    for i, f in enumerate(frames):
        out[i, top : top + nh, left : left + nw] = _resize(f, nw, nh)
    return out


def center_crop(frames: np.ndarray, size: int) -> np.ndarray:
    _check_frames(frames)
    _, H, W, _ = frames.shape
    scale = size / min(H, W)
    nh, nw = max(size, round(H * scale)), max(size, round(W * scale))
    top, left = (nh - size) // 2, (nw - size) // 2
    return np.stack([_resize(f, nw, nh)[top : top + size, left : left + size] for f in frames])


def union_box(boxes: np.ndarray) -> np.ndarray:
    """Union of per-frame boxes (N, 4) in pixel xyxy, ignoring rows with NaN."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    b = b[np.isfinite(b).all(1)]
    if len(b) == 0:
        raise ValueError("no valid boxes")
    return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()])


def square_crop_window(
    box: Sequence[float], frame_hw: tuple[int, int], margin: float = 0.15
) -> tuple[int, int, int]:
    """Square window (x0, y0, side) around ``box`` (xyxy pixels) with a relative ``margin``.

    The side is clipped to the frame's short side and the window is shifted (not shrunk) to stay
    inside the frame, so the person stays fully visible whenever that is possible.
    """
    H, W = frame_hw
    x1, y1, x2, y2 = (float(v) for v in box)
    if not (x2 > x1 and y2 > y1):
        raise ValueError(f"degenerate box {box}")
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    side = int(round(min(max(side, 2.0), min(H, W))))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = int(round(np.clip(cx - side / 2, 0, W - side)))
    y0 = int(round(np.clip(cy - side / 2, 0, H - side)))
    return x0, y0, side


def person_crop(frames: np.ndarray, size: int, box: Sequence[float], margin: float = 0.15) -> np.ndarray:
    """Crop one square window (shared by all frames) around ``box`` and resize to ``size``."""
    _check_frames(frames)
    x0, y0, side = square_crop_window(box, (frames.shape[1], frames.shape[2]), margin)
    return np.stack([_resize(f[y0 : y0 + side, x0 : x0 + side], size, size) for f in frames])


def resize_frames(
    frames: np.ndarray,
    size: int,
    mode: str = "letterbox",
    *,
    box: Sequence[float] | None = None,
    pad_value: int = 0,
    margin: float = 0.15,
    fallback: str = "letterbox",
) -> np.ndarray:
    """Dispatch by ``mode``. ``person_crop`` without a box uses ``fallback``, never fails silently
    into a different behaviour: the fallback is explicit in config."""
    if mode not in RESIZE_MODES:
        raise ValueError(f"unknown resize mode {mode!r}; choose from {RESIZE_MODES}")
    if mode == "person_crop":
        if box is not None:
            return person_crop(frames, size, box, margin)
        if fallback == "person_crop":
            raise ValueError("person_crop needs a box")
        mode = fallback
    if mode == "letterbox":
        return letterbox(frames, size, pad_value)
    if mode == "center_crop":
        return center_crop(frames, size)
    return squash(frames, size)


def resize_geometry(
    frame_hw: tuple[int, int],
    size: int,
    mode: str = "letterbox",
    *,
    box: Sequence[float] | None = None,
    margin: float = 0.15,
    fallback: str = "letterbox",
) -> dict[str, float | str]:
    """Where an original-frame pixel lands in the model input made by :func:`resize_frames`:
    ``x_in = x * scale_x + offset_x`` and ``y_in = y * scale_y + offset_y`` (pixels).

    Lets consumers map model-input coordinates (explanation maps) back to the camera frame and
    face boxes forward into the model-input frames (ADR-038). ``mode`` is the mode actually applied
    (``person_crop`` without a box reports its fallback)."""
    if mode not in RESIZE_MODES:
        raise ValueError(f"unknown resize mode {mode!r}; choose from {RESIZE_MODES}")
    H, W = int(frame_hw[0]), int(frame_hw[1])
    if mode == "person_crop" and box is None:
        if fallback == "person_crop":
            raise ValueError("person_crop needs a box")
        mode = fallback
    if mode == "letterbox":
        s = size / max(H, W)
        nh, nw = max(1, round(H * s)), max(1, round(W * s))
        sx, sy, ox, oy = nw / W, nh / H, float((size - nw) // 2), float((size - nh) // 2)
    elif mode == "center_crop":
        s = size / min(H, W)
        nh, nw = max(size, round(H * s)), max(size, round(W * s))
        sx, sy, ox, oy = nw / W, nh / H, -float((nw - size) // 2), -float((nh - size) // 2)
    elif mode == "squash":
        sx, sy, ox, oy = size / W, size / H, 0.0, 0.0
    else:
        assert box is not None
        x0, y0, side = square_crop_window(box, (H, W), margin)
        sx = sy = size / side
        ox, oy = -x0 * sx, -y0 * sy
    return {"mode": mode, "size": float(size), "scale_x": sx, "scale_y": sy, "offset_x": ox, "offset_y": oy}
