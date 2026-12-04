"""Which new tracks count as **arrivals**.

A track is an arrival when the point where the person first appears lies inside the entrance zone
(a polygon in normalised frame coordinates, drawn once per camera in config) and the track has been
matched in at least ``min_track_frames`` processed frames.

Why the first position: people already inside (staff, relatives, a patient who was briefly hidden
and re-detected with a new ID after the lost-track buffer) first appear away from the door, so they do
not trigger a new clip. Why the bottom centre of the box as the anchor: it is where the feet touch
the floor, which stays in the doorway even when the upper body is cut off by the frame edge.
Why ``min_track_frames``: a one- or two-frame detection (reflection, flicker) is not an arrival.

What it cannot do: it does not know who is a patient. A relative or a nurse walking in from outside
is an arrival too; the clip is linked to a patient only later, through the EMR (data adapter) or by
the nurse on the dashboard. Direction is not checked (someone leaving who was first seen in the
doorway would already have a track from their arrival).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

ANCHORS = ("bottom_center", "center")


class EntryZone:
    def __init__(
        self,
        polygon: Sequence[Sequence[float]] = ((0, 0), (1, 0), (1, 1), (0, 1)),
        anchor: str = "bottom_center",
        min_track_frames: int = 3,
    ) -> None:
        poly = np.asarray(polygon, float)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
            raise ValueError("polygon needs >= 3 (x, y) points")
        if ((poly < 0) | (poly > 1)).any():
            raise ValueError("polygon points are normalised: 0 <= x, y <= 1")
        if anchor not in ANCHORS:
            raise ValueError(f"anchor must be one of {ANCHORS}")
        self.polygon, self.anchor, self.min_track_frames = poly, anchor, int(min_track_frames)

    def anchor_point(self, box: np.ndarray, frame_hw: tuple[int, int]) -> tuple[float, float]:
        H, W = frame_hw
        x1, y1, x2, y2 = (float(v) for v in box)
        y = y2 if self.anchor == "bottom_center" else (y1 + y2) / 2
        return min(max((x1 + x2) / 2 / W, 0.0), 1.0), min(max(y / H, 0.0), 1.0)

    def contains(self, box: np.ndarray, frame_hw: tuple[int, int]) -> bool:
        x, y = self.anchor_point(box, frame_hw)
        return _point_in_polygon(x, y, self.polygon)

    def describe(self) -> dict[str, Any]:
        return {
            "polygon": self.polygon.tolist(),
            "anchor": self.anchor,
            "min_track_frames": self.min_track_frames,
        }


def _point_in_polygon(x: float, y: float, poly: np.ndarray) -> bool:
    """Ray casting; points on the boundary count as inside."""
    n = len(poly)
    inside = False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        # on the edge?
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if (
            abs(cross) < 1e-12
            and min(x1, x2) - 1e-12 <= x <= max(x1, x2) + 1e-12
            and (min(y1, y2) - 1e-12 <= y <= max(y1, y2) + 1e-12)
        ):
            return True
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside
