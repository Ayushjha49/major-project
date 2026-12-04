"""Synthetic material for testing the live loop. **PIPELINE TESTS ONLY, never research data.**

* ``make_deterioration_scene``: the M10 gate scene. A person walks in through the door, stops in the
  waiting area and, optionally, slowly goes from upright to lying (the box turns from tall to wide).
  It reuses the M9 entrance-scene background, with a known truth box in every frame.
* ``blob_skeleton`` pose backend: finds the person blobs by colour and draws a 17-keypoint skeleton
  whose trunk angle follows the blob's shape (tall = upright, wide = lying). YOLO cannot see painted
  boxes, so without this the synthetic scene would have no pose at all.
* ``posture_bundle``: a real ``pose_logreg`` model fitted on clips of this scene through the real
  feature code (``clip_feature_row``), with temperature and τ fitted on a separate synthetic
  validation set. GREEN = upright, YELLOW = slumped, RED = lying. It responds to posture by
  construction, so the gate tests the re-scoring and alert logic, not a model's clinical skill.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from triage.core.types import NUM_KEYPOINTS
from triage.pose.base import POSE_BACKENDS, Detection
from triage.segmentation.synthetic_scene import Scene, ScenePerson, _background

UPRIGHT_WH = (14.0, 40.0)
LYING_WH = (40.0, 14.0)
COLOUR = (40, 40, 150)
# position along the body axis (fraction of body length from the centre, + towards the head) and
# sideways offset, for the 17 COCO keypoints
_AXIS = np.array([0.46, 0.47, 0.47, 0.45, 0.45, 0.25, 0.25, 0.08, 0.08, -0.08, -0.08,
                  -0.05, -0.05, -0.27, -0.27, -0.47, -0.47])  # fmt: skip
_SIDE = np.array([0.0, 0.03, -0.03, 0.06, -0.06, 0.12, -0.12, 0.15, -0.15, 0.16, -0.16,
                  0.08, -0.08, 0.08, -0.08, 0.08, -0.08])  # fmt: skip


def posture_box_wh(lying: float) -> tuple[float, float]:
    """Box (w, h) for a posture between upright (0) and lying (1)."""
    f = float(np.clip(lying, 0.0, 1.0))
    return (
        UPRIGHT_WH[0] + (LYING_WH[0] - UPRIGHT_WH[0]) * f,
        UPRIGHT_WH[1] + (LYING_WH[1] - UPRIGHT_WH[1]) * f,
    )


def make_deterioration_scene(
    n_frames: int,
    *,
    fps: float = 10.0,
    hw: tuple[int, int] = (120, 160),
    appear: int = 10,
    stop: int = 40,
    slump: tuple[int, int] | None = (120, 220),
    y_foot: float = 100.0,
    vx: float = 2.0,
    noise_std: float = 2.0,
    seed: int = 0,
) -> Scene:
    """One person enters at the left edge at frame ``appear``, walks right until ``stop``, then stands.
    With ``slump=(a, b)`` the posture goes linearly from upright at frame a to lying at frame b and
    stays lying; with ``slump=None`` the person stays upright (the control scene)."""
    rng = np.random.default_rng(seed)
    H, W = hw
    bg = _background(H, W, rng)
    frames = np.empty((n_frames, H, W, 3), np.uint8)
    truth = np.full((n_frames, 4), np.nan, np.float32)
    x_left = -UPRIGHT_WH[0]
    for t in range(n_frames):
        img = bg.copy()
        if t >= appear:
            moved = min(t, stop) - appear
            cx = x_left + vx * moved + UPRIGHT_WH[0] / 2
            f = 0.0 if slump is None else float(np.clip((t - slump[0]) / max(slump[1] - slump[0], 1), 0, 1))
            w, h = posture_box_wh(f)
            box = np.array([cx - w / 2, y_foot - h, cx + w / 2, y_foot])
            xa, ya = int(round(max(box[0], 0))), int(round(max(box[1], 0)))
            xb, yb = int(round(min(box[2], W))), int(round(min(box[3], H)))
            if xb - xa >= 2 and yb - ya >= 2:
                img[ya:yb, xa:xb] = COLOUR
                truth[t] = [xa, ya, xb, yb]
        img = img + rng.normal(0, noise_std, img.shape)
        frames[t] = np.clip(img, 0, 255).astype(np.uint8)
    person = ScenePerson(appear, x_left, y_foot, vx, UPRIGHT_WH[0], UPRIGHT_WH[1], COLOUR, stop_frame=stop)
    return Scene(frames, fps, [truth], [person])


def skeleton_from_box(box: np.ndarray, conf: float = 0.9) -> np.ndarray:
    """(17, 3) pixel keypoints for a blob box: trunk angle from the box shape (0° tall … 90° wide)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    r = w / h
    (w0, h0), (w1, h1) = UPRIGHT_WH, LYING_WH
    lying = float(np.clip((r * h0 - w0) / ((w1 - w0) + r * (h0 - h1)), 0.0, 1.0))
    theta = np.radians(90.0 * lying)
    u = np.array([np.sin(theta), -np.cos(theta)])  # towards the head (image y points down)
    v = np.array([np.cos(theta), np.sin(theta)])
    length = 0.95 * max(w, h)
    c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    xy = c + length * (_AXIS[:, None] * u + _SIDE[:, None] * v)
    return np.concatenate([xy, np.full((NUM_KEYPOINTS, 1), conf)], 1).astype(np.float32)


@POSE_BACKENDS.register("blob_skeleton")
class BlobSkeletonBackend:
    """Pose backend for synthetic scenes only: person = connected region of the person colour
    (blue clearly above red), keypoints from :func:`skeleton_from_box`."""

    name = "blob_skeleton"

    def __init__(self, min_area: int = 30, blue_minus_red: int = 50, batch: int = 16, score: float = 0.9):
        self.min_area, self.thr, self.batch, self.score = (
            int(min_area),
            int(blue_minus_red),
            int(batch),
            score,
        )

    def detect(self, frames: np.ndarray) -> list[list[Detection]]:
        out: list[list[Detection]] = []
        for f in frames:
            mask = (f[..., 2].astype(np.int16) - f[..., 0].astype(np.int16) > self.thr).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            dets = []
            for i in range(1, n):
                x, y, w, h, area = (int(s) for s in stats[i])
                if area >= self.min_area:
                    box = np.array([x, y, x + w, y + h], np.float32)
                    dets.append(Detection(box, self.score, skeleton_from_box(box)))
            out.append(dets)
        return out

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "min_area": self.min_area, "blue_minus_red": self.thr,
                "pipeline_test": True}  # fmt: skip


POSTURE_FEATURES = ["trunk_angle_mean", "lying_frac"]
CLASS_LYING_RANGES = {0: (0.0, 0.35), 1: (0.3, 0.7), 2: (0.65, 1.0)}  # GREEN, YELLOW, RED (overlapping)


def _posture_features(lying: float, rng: np.random.Generator, fps: float = 10.0, n: int = 20) -> dict:
    from triage.pose.features import clip_feature_row

    backend = BlobSkeletonBackend()
    hw = (120, 160)
    w, h = posture_box_wh(lying)
    cx, y_foot = 80 + rng.uniform(-20, 20), 100.0
    kps = np.zeros((n, NUM_KEYPOINTS, 3), np.float32)
    for t in range(n):
        img = np.full((*hw, 3), 120, np.uint8)
        jit = rng.normal(0, 0.6, 2)
        xa, ya = int(round(cx - w / 2 + jit[0])), int(round(y_foot - h + jit[1]))
        img[ya : int(round(y_foot)), xa : xa + int(round(w))] = COLOUR
        dets = backend.detect(img[None])[0]
        if dets:
            kps[t] = dets[0].keypoints / np.array([hw[1], hw[0], 1.0], np.float32)
    return clip_feature_row(kps, hw, fps)


def posture_bundle(seed: int = 0, n_per_class: int = 30) -> Any:
    """A fitted, calibrated ``pose_logreg`` posture model as a :class:`ModelBundle` (synthetic,
    pipeline test). Training and validation clips are drawn independently."""
    import pandas as pd

    from triage.calibration import fit_calibration
    from triage.inference.bundle import ModelBundle
    from triage.models import build_model

    rng = np.random.default_rng(seed)

    def draw() -> tuple[pd.DataFrame, np.ndarray]:
        rows, ys = [], []
        for y, (lo, hi) in CLASS_LYING_RANGES.items():
            for _ in range(n_per_class):
                rows.append(_posture_features(rng.uniform(lo, hi), rng))
                ys.append(y)
        return pd.DataFrame(rows), np.array(ys)

    model_cfg = {"name": "pose_logreg", "features": POSTURE_FEATURES, "C": 1.0}
    model = build_model(model_cfg)
    X_tr, y_tr = draw()
    model.fit(X_tr, y_tr)
    X_va, y_va = draw()
    z = np.log(np.clip(model.predict_proba(X_va), 1e-7, 1.0))
    cal = fit_calibration(z, y_va, ["val"] * len(y_va), sources=["synthetic"] * len(y_va),
                          meta={"note": "synthetic posture model, pipeline test only"})  # fmt: skip
    return ModelBundle("posture_logreg_synthetic", model, cal, True, model_cfg,
                       meta={"pipeline_test": True})  # fmt: skip


__all__ = [
    "BlobSkeletonBackend",
    "make_deterioration_scene",
    "posture_box_wh",
    "posture_bundle",
    "skeleton_from_box",
]
