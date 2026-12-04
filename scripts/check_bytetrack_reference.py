"""Check our ByteTrack (triage.segmentation.tracker) against ultralytics' reference BYTETracker.

Both trackers get identical synthetic detections (an entrance scene with 4 people, two crossings,
box jitter, optional random misses and low-score windows) for 5 seeds × 2 miss rates × 2 low-score
settings. For every frame we compare which detections each tracker outputs and whether the track IDs
map one-to-one. Pipeline/method check only: no patient data.

    uv run python scripts/check_bytetrack_reference.py      # → outputs/segmentation_checks/<ts>/

Needs the ``lap`` package, which ultralytics' tracker imports. It is not a project dependency (our
tracker uses scipy). Install it for this check only (``uv pip install lap``). The script disables
ultralytics' automatic package installation, so it fails instead of changing the environment.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from types import SimpleNamespace
from typing import Any

os.environ["YOLO_AUTOINSTALL"] = "false"  # before importing ultralytics

import numpy as np

from triage.core.paths import OUTPUT_DIR, git_revision
from triage.segmentation import ByteTracker
from triage.segmentation.synthetic_scene import ScenePerson, make_entrance_scene, truth_detections

FPS = 10.0
SETTINGS = {"track_high_thresh": 0.5, "track_low_thresh": 0.1, "new_track_thresh": 0.6, "match_thresh": 0.8}


class _Boxes:
    """Minimal results interface read by BYTETracker.update (conf, cls, xywh, boolean indexing)."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy, self.conf = xyxy.reshape(-1, 4).astype(float), conf.reshape(-1).astype(float)
        self.cls = np.zeros(len(self.conf))
        self.xywh = np.c_[(self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2, self.xyxy[:, 2:] - self.xyxy[:, :2]]

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: Any) -> _Boxes:
        return _Boxes(self.xyxy[mask], self.conf[mask])


def compare(seed: int, miss_rate: float, low_windows: bool) -> dict[str, Any]:
    from ultralytics.trackers.byte_tracker import BYTETracker

    people = [
        ScenePerson(20, -14, 100, 1.6),
        ScenePerson(30, 110, 96, -1.2, leave_frame=120),
        ScenePerson(95, -14, 104, 2.0),
        ScenePerson(60, 160, 108, -2.2),
    ]
    scene = make_entrance_scene(200, people, fps=FPS, seed=seed)
    low = {1: (60, 75), 0: (100, 108)} if low_windows else None
    boxes, scores = truth_detections(
        scene, np.random.default_rng(seed), jitter_px=1.5, miss_rate=miss_rate, low_score=low
    )
    ref = BYTETracker(SimpleNamespace(**SETTINGS, track_buffer=int(FPS), fuse_score=True))
    ours = ByteTracker(FPS, **SETTINGS, track_buffer_s=1.0, fuse_score=True)
    pairs: dict[int, set[int]] = {}
    total = both = 0
    for t in range(len(boxes)):
        r = {int(row[7]): int(row[4]) for row in ref.update(_Boxes(boxes[t], scores[t]))}
        o = {tr.det_index: tr.track_id for tr in ours.update(boxes[t], scores[t], t)}
        for d in set(r) | set(o):
            total += 1
            if d in r and d in o:
                both += 1
                pairs.setdefault(r[d], set()).add(o[d])
    ours_ids = {i for v in pairs.values() for i in v}
    return {
        "seed": seed,
        "miss_rate": miss_rate,
        "low_score_windows": low_windows,
        "people": len(people),
        "outputs_total": total,
        "outputs_by_both": both,
        "ids_reference": len(pairs),
        "ids_ours": len(ours_ids),
        "id_mapping_one_to_one": all(len(v) == 1 for v in pairs.values()) and len(ours_ids) == len(pairs),
    }


def main() -> None:
    try:
        import lap  # noqa: F401
    except ImportError as e:
        raise SystemExit("this check needs `lap` (uv pip install lap); see the module docstring") from e
    import ultralytics

    rows = [compare(s, m, lw) for s in range(5) for m in (0.0, 0.1) for lw in (False, True)]
    out = OUTPUT_DIR / "segmentation_checks" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    summary = {
        "scenarios": len(rows),
        "outputs_total": sum(r["outputs_total"] for r in rows),
        "outputs_by_both": sum(r["outputs_by_both"] for r in rows),
        "all_id_mappings_one_to_one": all(r["id_mapping_one_to_one"] for r in rows),
        "scenarios_with_more_ids_than_people": sum(r["ids_reference"] > r["people"] for r in rows),
        "ultralytics": ultralytics.__version__,
        "git": git_revision(),
        "note": "synthetic detections; method check, not research results",
    }
    (out / "bytetrack_vs_ultralytics.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1)
    )
    print(json.dumps(summary, indent=1))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
