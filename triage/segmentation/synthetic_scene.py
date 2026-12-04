"""Synthetic entrance scenes with known truth, for **pipeline tests only** (never research data).

A static textured background with per-frame sensor noise; people are solid boxes (body + darker head)
that walk in from a frame edge (the "door") or appear inside the room, at known frames and speeds.
Optional: a sudden global brightness change ("lights on"). The truth gives each person's visible box
per frame and the arrival frame (first visible frame), so tests can check that arrivals are found,
clips are cut at the right place and track IDs stay with the right person.

Small frames (e.g. 120 × 160) keep memory and run time tiny.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ScenePerson:
    appear_frame: int
    x0: float  # left edge (px) at appear_frame; < 0 means starting outside the frame (walking in)
    y_foot: float  # floor position (px) of the feet
    vx: float  # px per frame (+ right, - left)
    width: float = 14.0
    height: float = 40.0
    colour: tuple[int, int, int] = (40, 40, 150)  # dark against the lighter background (grey ≈ 56)
    stop_frame: int | None = None  # stands still from this frame
    leave_frame: int | None = None  # disappears from this frame


@dataclass
class Scene:
    frames: np.ndarray  # (T, H, W, 3) uint8 RGB
    fps: float
    truth_boxes: list[np.ndarray]  # per person (T, 4) visible box xyxy px, NaN when not visible
    people: list[ScenePerson] = field(default_factory=list)

    def arrival_frame(self, k: int) -> int | None:
        vis = np.flatnonzero(np.isfinite(self.truth_boxes[k]).all(1))
        return int(vis[0]) if len(vis) else None


def _background(H: int, W: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    base = 90 + 50 * xx / W + 20 * yy / H
    tex = rng.normal(0, 8, (H // 4 + 1, W // 4 + 1)).repeat(4, 0).repeat(4, 1)[:H, :W]
    bg = np.stack([base + tex, base * 0.95 + tex, base * 0.9 + tex], -1)
    return np.clip(bg, 0, 255)


def make_entrance_scene(
    n_frames: int,
    people: list[ScenePerson],
    hw: tuple[int, int] = (120, 160),
    fps: float = 10.0,
    noise_std: float = 2.0,
    light_change_frame: int | None = None,
    light_gain: float = 1.4,
    seed: int = 0,
) -> Scene:
    rng = np.random.default_rng(seed)
    H, W = hw
    bg = _background(H, W, rng)
    frames = np.empty((n_frames, H, W, 3), np.uint8)
    truth = [np.full((n_frames, 4), np.nan, np.float32) for _ in people]
    for t in range(n_frames):
        img = bg.copy()
        for k, p in enumerate(people):
            if t < p.appear_frame or (p.leave_frame is not None and t >= p.leave_frame):
                continue
            moving_until = t if p.stop_frame is None else min(t, p.stop_frame)
            x1 = p.x0 + p.vx * (moving_until - p.appear_frame)
            box = np.array([x1, p.y_foot - p.height, x1 + p.width, p.y_foot])
            vis = np.array([max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H)])
            if vis[2] - vis[0] < 2 or vis[3] - vis[1] < 2:
                continue
            xa, ya, xb, yb = (int(round(v)) for v in vis)
            head = int(round(box[1] + p.height * 0.2))
            img[ya:yb, xa:xb] = p.colour
            img[ya : max(ya, min(head, yb)), xa:xb] = np.array(p.colour) * 0.6
            truth[k][t] = [xa, ya, xb, yb]
        if light_change_frame is not None and t >= light_change_frame:
            img = img * light_gain
        img = img + rng.normal(0, noise_std, img.shape)
        frames[t] = np.clip(img, 0, 255).astype(np.uint8)
    return Scene(frames, fps, truth, list(people))


def truth_detections(
    scene: Scene,
    rng: np.random.Generator,
    jitter_px: float = 1.0,
    miss_rate: float = 0.0,
    score: float = 0.9,
    low_score: dict[int, tuple[int, int]] | None = None,
    low_value: float = 0.3,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Detector output derived from the truth: box jitter, random misses, and optional low-score
    windows ``{person: (from_frame, to_frame)}`` (as when a person is partly hidden)."""
    T = len(scene.frames)
    boxes: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    for t in range(T):
        bt, st = [], []
        for k, tb in enumerate(scene.truth_boxes):
            if not np.isfinite(tb[t]).all() or rng.random() < miss_rate:
                continue
            bt.append(tb[t] + rng.normal(0, jitter_px, 4))
            lo = low_score.get(k) if low_score else None
            st.append(low_value if lo and lo[0] <= t < lo[1] else score)
        boxes.append(np.asarray(bt, np.float32).reshape(-1, 4))
        scores.append(np.asarray(st, np.float32))
    return boxes, scores
