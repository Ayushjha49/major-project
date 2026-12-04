"""MOG2 motion gate: decide per frame whether the person detector needs to run at all.

Why a gate: the entrance camera shows an empty doorway most of the time (especially at night).
Background subtraction costs well under a millisecond on a downscaled grey image; a person detector
costs tens of milliseconds on CPU. So the detector runs only when something moves, and while anyone
is being tracked.

MOG2 (Zivkovic 2004/2006) models every pixel as a mixture of Gaussians learnt over the last
``history`` frames and adapts the number of components per pixel. A pixel that fits none of its
background components is foreground. It handles gradual lighting change and sensor noise better than
frame differencing, and marks shadows separately (value 127), which we count as background so a
shadow alone does not open the gate.

Gate rule (a small state machine):
* **warm-up**: for the first ``warmup_frames`` the background is not learnt yet → gate open
  (someone may already be in view when the system starts; better to run the detector than miss them);
* **open** when the foreground fraction inside the ROI is ≥ ``min_fg_frac`` for ``open_frames``
  frames in a row (one noisy frame does not open it);
* **held open** for ``hold_s`` after the last motion, and **while any track is active** (the caller
  passes ``keep_open=True``). A patient who stops moving stays tracked; otherwise the track would
  end and restart later as a false "new arrival".

A sudden global lighting change (lights switched on) makes most pixels foreground for a moment. The
gate opens, the detector finds nobody, no track starts, and MOG2 re-learns the background; the cost
is only some wasted detector calls. It is reported (``global_change`` frames).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class GateDecision:
    open: bool
    fg_frac: float
    reason: str  # "warmup" | "motion" | "hold" | "tracks" | "closed"


class MotionGate:
    def __init__(
        self,
        fps: float,
        roi: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
        scale_width: int = 320,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = True,
        learning_rate: float = -1.0,
        min_fg_frac: float = 0.002,
        open_frames: int = 2,
        hold_s: float = 2.0,
        warmup_frames: int = 30,
        morph_kernel: int = 3,
        global_change_frac: float = 0.5,
    ) -> None:
        import cv2

        x0, y0, x1, y1 = (float(v) for v in roi)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"roi must be normalised x0 y0 x1 y1 with x0 < x1, y0 < y1; got {roi}")
        self.roi = (x0, y0, x1, y1)
        self.fps, self.scale_width = float(fps), int(scale_width)
        self.learning_rate = float(learning_rate)
        self.min_fg_frac, self.open_frames = float(min_fg_frac), int(open_frames)
        self.hold_frames = int(round(hold_s * fps))
        self.warmup_frames = int(warmup_frames)
        self.global_change_frac = float(global_change_frac)
        self._mog = cv2.createBackgroundSubtractorMOG2(
            history=int(history), varThreshold=float(var_threshold), detectShadows=bool(detect_shadows)
        )
        self._kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
            if morph_kernel > 1
            else None
        )
        self._settings = {
            "roi": list(self.roi),
            "scale_width": self.scale_width,
            "history": int(history),
            "var_threshold": float(var_threshold),
            "detect_shadows": bool(detect_shadows),
            "learning_rate": self.learning_rate,
            "min_fg_frac": self.min_fg_frac,
            "open_frames": self.open_frames,
            "hold_s": hold_s,
            "warmup_frames": self.warmup_frames,
            "morph_kernel": morph_kernel,
            "global_change_frac": self.global_change_frac,
        }
        self.frames_seen = 0
        self._streak = 0
        self._since_motion = 10**9
        self.counts = {"warmup": 0, "motion": 0, "hold": 0, "tracks": 0, "closed": 0, "global_change": 0}

    def foreground(self, image: np.ndarray) -> np.ndarray:
        """Binary (h, w) uint8 foreground mask of the ROI at the working scale (shadows removed)."""
        import cv2

        H, W = image.shape[:2]
        x0, y0, x1, y1 = self.roi
        crop = image[
            int(y0 * H) : max(int(y1 * H), int(y0 * H) + 1), int(x0 * W) : max(int(x1 * W), int(x0 * W) + 1)
        ]
        h, w = crop.shape[:2]
        if w > self.scale_width:
            crop = cv2.resize(
                crop,
                (self.scale_width, max(1, round(h * self.scale_width / w))),
                interpolation=cv2.INTER_AREA,
            )
        grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        mask = self._mog.apply(grey, learningRate=self.learning_rate)
        fg = (mask == 255).astype(np.uint8)  # 127 = shadow → background
        if self._kernel is not None:
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel)
        return fg

    def update(self, image: np.ndarray, keep_open: bool = False) -> GateDecision:
        fg_frac = float(self.foreground(image).mean())
        self.frames_seen += 1
        if fg_frac >= self.global_change_frac:
            self.counts["global_change"] += 1
        moving = fg_frac >= self.min_fg_frac
        self._streak = self._streak + 1 if moving else 0
        if self._streak >= self.open_frames:
            self._since_motion = 0
        else:
            self._since_motion += 1
        if self.frames_seen <= self.warmup_frames:
            reason = "warmup"
        elif self._since_motion == 0:
            reason = "motion"
        elif keep_open:
            reason = "tracks"
        elif self._since_motion <= self.hold_frames:
            reason = "hold"
        else:
            reason = "closed"
        self.counts[reason] += 1
        return GateDecision(reason != "closed", fg_frac, reason)

    def describe(self) -> dict[str, Any]:
        return {"name": "mog2", **self._settings}
