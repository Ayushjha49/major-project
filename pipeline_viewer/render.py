"""Drawing for the page only: overlays, display resizing, JPEG writing and display-only face blur.

Nothing here changes what the pipeline computes. Face blur uses the project's own de-identification
(``head_boxes_from_pose`` + ``anonymize_frames``, ADR-014). It is applied to **displayed** images only;
the model input is computed from the unblurred frames, as in the real system.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from triage.preprocess.privacy import anonymize_frames, head_boxes_from_pose

# COCO-17 skeleton edges
SKELETON = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (0, 5),
    (0, 6),
]
PALETTE = [
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
]
ZONE_RGB = (255, 215, 0)
CROP_RGB = (0, 200, 255)


def colour(i: int) -> tuple[int, int, int]:
    return PALETTE[int(i) % len(PALETTE)]


def display_scale(frame_w: int, width: int) -> float:
    return width / float(frame_w)


def to_display(img: np.ndarray, width: int) -> np.ndarray:
    """Resize to ``width`` (nearest-neighbour when enlarging tiny synthetic frames, so pixels stay sharp)."""
    h, w = img.shape[:2]
    s = display_scale(w, width)
    interp = cv2.INTER_NEAREST if s > 1 else cv2.INTER_AREA
    return cv2.resize(img, (width, max(1, round(h * s))), interpolation=interp)


def save_jpg(path: Path, img_rgb: np.ndarray, quality: int = 88) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"could not write {path}")


def _thick(img: np.ndarray) -> int:
    return max(2, round(img.shape[1] / 320))


def label(
    img: np.ndarray, text: str, org: tuple[int, int], rgb: tuple[int, int, int] = (255, 255, 255)
) -> None:
    scale = max(0.6, img.shape[1] / 900)
    th = max(1, round(scale * 2))
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = int(org[0]), int(max(org[1], tht + 4))
    cv2.rectangle(img, (x, y - tht - 6), (x + tw + 6, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, rgb, th, cv2.LINE_AA)


def draw_box(
    img: np.ndarray, box: Sequence[float] | np.ndarray, rgb: tuple[int, int, int], text: str | None = None
) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), rgb, _thick(img))
    if text:
        label(img, text, (x1, y1 - 4), rgb)


def draw_polygon(
    img: np.ndarray,
    polygon: Sequence[Sequence[float]],
    rgb: tuple[int, int, int] = ZONE_RGB,
    alpha: float = 0.25,
) -> None:
    """``polygon`` normalised (x, y in [0, 1]); translucent fill plus outline."""
    h, w = img.shape[:2]
    pts = np.array([[x * (w - 1), y * (h - 1)] for x, y in polygon], np.int32)
    over = img.copy()
    cv2.fillPoly(over, [pts], rgb)
    img[:] = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    cv2.polylines(img, [pts], True, rgb, _thick(img))


def draw_skeleton(
    img: np.ndarray, kp_px: np.ndarray, rgb: tuple[int, int, int] = (0, 255, 128), min_conf: float = 0.3
) -> None:
    """``kp_px`` (17, 3) in pixels of ``img``."""
    th = _thick(img)
    ok = kp_px[:, 2] >= min_conf
    for a, b in SKELETON:
        if ok[a] and ok[b]:
            pa = (int(round(kp_px[a, 0])), int(round(kp_px[a, 1])))
            pb = (int(round(kp_px[b, 0])), int(round(kp_px[b, 1])))
            cv2.line(img, pa, pb, rgb, th, cv2.LINE_AA)
    for k in np.flatnonzero(ok):
        cv2.circle(img, (int(round(kp_px[k, 0])), int(round(kp_px[k, 1]))), th + 1, (255, 255, 255), -1)


def mask_overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Binary foreground mask (any size) → white-on-black RGB image the size of ``frame``."""
    m = cv2.resize(
        mask.astype(np.uint8) * 255, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    return np.repeat(m[..., None], 3, axis=2)


def side_by_side(a: np.ndarray, b: np.ndarray, gap: int = 6) -> np.ndarray:
    h = max(a.shape[0], b.shape[0])
    out = np.full((h, a.shape[1] + gap + b.shape[1], 3), 255, np.uint8)
    out[: a.shape[0], : a.shape[1]] = a
    out[: b.shape[0], a.shape[1] + gap :] = b
    return out


class FaceBlur:
    """Display-only face blur: every person the pose backend finds gets their head box obscured
    (``head_boxes_from_pose``); a frame where no head is found is blurred whole
    (``anonymize_frames``' default ``on_missing="blur_frame"``: a missed face is a leak, an
    over-blurred frame is only a nuisance)."""

    def __init__(self, backend: Any | None, method: str = "gaussian") -> None:
        self.backend, self.method = backend, method
        self.stats = {"frames": 0, "faces_blurred": 0, "full_frame_blurred": 0}
        self.last = "off"  # what happened to the latest frame: off | faces | full_frame

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.backend is None:
            self.last = "off"
            return frame
        H, W = frame.shape[:2]
        self.stats["frames"] += 1
        out = frame
        found = 0
        for det in self.backend.detect(frame[None])[0]:
            kp = det.keypoints.copy()
            kp[:, 0] /= W
            kp[:, 1] /= H
            hb = head_boxes_from_pose(kp[None], (H, W))
            if np.isfinite(hb).all():
                out, _ = anonymize_frames(out[None], hb, method=self.method)  # type: ignore[arg-type]
                out = out[0]
                found += 1
        if not found:
            out, _ = anonymize_frames(frame[None], None, method=self.method)  # type: ignore[arg-type]
            out = out[0]
            self.stats["full_frame_blurred"] += 1
        self.stats["faces_blurred"] += found
        self.last = "faces" if found else "full_frame"
        return out
