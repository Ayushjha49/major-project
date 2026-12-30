"""Entrance-zone choice for the viewer: a per-clip ``<name>.yaml``, the project config, or a default.

Order of preference (the page says which one was used):

1. ``samples/<name>.yaml`` with ``entry_polygon``, drawn with ``python -m pipeline_viewer.draw_zone``;
2. for synthetic clips, the polygon in ``configs/segmentation/synthetic.yaml`` (the left edge is the door);
3. otherwise a **default band** along the frame edge nearest to where the first tracked person
   appeared (their foot point, the same anchor ``EntryZone`` uses).

The zone itself is checked by the project's ``EntryZone`` class, so an invalid polygon fails here.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from triage.segmentation.entry import EntryZone

WHOLE_FRAME = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def load_zone_file(path: Path) -> list[list[float]] | None:
    """``entry_polygon`` from a zone yaml, or None if the file does not exist."""
    if not path.is_file():
        return None
    data = yaml.safe_load(path.read_text()) or {}
    poly = data.get("entry_polygon")
    if poly is None:
        raise ValueError(f"{path}: no 'entry_polygon' key")
    EntryZone(polygon=poly)  # validates: >= 3 points, normalised coordinates
    return [[float(x), float(y)] for x, y in poly]


def save_zone_file(path: Path, polygon: Sequence[Sequence[float]], video_name: str) -> None:
    poly = [[round(float(x), 4), round(float(y), 4)] for x, y in polygon]
    EntryZone(polygon=poly)
    header = (
        f"# Entrance zone for {video_name} (pipeline viewer, demo only).\n"
        "# Normalised frame coordinates: x and y from 0 (left/top) to 1 (right/bottom).\n"
        "# A person whose feet are first seen inside this polygon counts as an arrival.\n"
    )
    path.write_text(header + yaml.safe_dump({"entry_polygon": poly}, default_flow_style=None))


def pixels_to_normalized(points: Sequence[Sequence[float]], width: int, height: int) -> list[list[float]]:
    """Clicked pixel points on a ``width`` × ``height`` image → normalised, clipped to [0, 1]."""
    return [[min(max(float(x) / width, 0.0), 1.0), min(max(float(y) / height, 0.0), 1.0)] for x, y in points]


def auto_zone(first_box: np.ndarray, frame_hw: tuple[int, int], band: float = 0.3) -> dict[str, Any]:
    """Band along the frame edge nearest to the foot point of ``first_box`` (xyxy pixels).

    The band is ``band`` wide, widened if needed so that the foot point lies inside it."""
    x, y = EntryZone().anchor_point(first_box, frame_hw)
    dist = {"left": x, "right": 1 - x, "top": y, "bottom": 1 - y}
    edge = min(dist, key=lambda k: dist[k])
    w = float(min(1.0, max(band, dist[edge] + 0.05)))
    polys: dict[str, list[list[float]]] = {
        "left": [[0, 0], [w, 0], [w, 1], [0, 1]],
        "right": [[1 - w, 0], [1, 0], [1, 1], [1 - w, 1]],
        "top": [[0, 0], [1, 0], [1, w], [0, w]],
        "bottom": [[0, 1 - w], [1, 1 - w], [1, 1], [0, 1]],
    }
    poly = polys[edge]
    return {
        "polygon": [[float(a), float(b)] for a, b in poly],
        "edge": edge,
        "width": w,
        "anchor": [float(x), float(y)],
    }
