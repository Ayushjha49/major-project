"""Constant-velocity Kalman filter for boxes, as in SORT / DeepSORT / ByteTrack.

State (8): box centre x, y, aspect ratio a = w / h, height h, and their velocities.
Measurement (4): x, y, a, h of a detection.

Why this parameterisation: aspect ratio changes little for a walking person, so it gets a tiny noise,
while position and height noise scale with the box height (a person 3× larger in the image moves 3×
more pixels per frame). The noise weights 1/20 (position) and 1/160 (velocity) are the values used by
DeepSORT and ByteTrack, so our tracker behaves like the published one.

The filter gives two things the tracker needs: a **prediction** of where each person will be in the
next frame (so they can be matched even after moving), and a smoothed box.
"""

from __future__ import annotations

import numpy as np

_STD_POS = 1.0 / 20
_STD_VEL = 1.0 / 160


def xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h])


def xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    x, y, a, h = (float(v) for v in m[:4])
    w = a * h
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


class KalmanBoxFilter:
    def __init__(self) -> None:
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)  # x_{t+1} = x_t + v_t (one frame)
        self.H = np.eye(4, 8)

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = z[3]
        mean = np.r_[z, np.zeros(4)]
        std = np.array(
            [2 * _STD_POS * h, 2 * _STD_POS * h, 1e-2, 2 * _STD_POS * h]
            + [10 * _STD_VEL * h, 10 * _STD_VEL * h, 1e-5, 10 * _STD_VEL * h]
        )
        return mean, np.diag(std**2)

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = np.array(
            [_STD_POS * h, _STD_POS * h, 1e-2, _STD_POS * h, _STD_VEL * h, _STD_VEL * h, 1e-5, _STD_VEL * h]
        )
        return self.F @ mean, self.F @ cov @ self.F.T + np.diag(std**2)

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        R = np.diag(np.array([_STD_POS * h, _STD_POS * h, 1e-1, _STD_POS * h]) ** 2)
        S = self.H @ cov @ self.H.T + R
        K = np.linalg.solve(S, self.H @ cov).T  # cov H^T S^-1 (S symmetric)
        mean = mean + K @ (z - self.H @ mean)
        cov = cov - K @ S @ K.T
        return mean, cov
