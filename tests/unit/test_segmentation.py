"""triage.segmentation: MOG2 gate, ByteTrack, entry zone, clipper and the M9 gate scenario.

Everything runs on tiny synthetic scenes (120 × 160 px, 10 fps). The detector is either scripted
from the scene's truth (so tracking is tested independently of detection quality) or the
pipeline-test ``motion_blobs`` detector (real MOG2 end to end).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from triage.capture import ArraySource
from triage.core.paths import DATA_DIR
from triage.data.video_io import read_frames, video_info
from triage.pose.base import Detection
from triage.pose.select import select_subject
from triage.segmentation import (
    ByteTracker,
    EntryZone,
    MotionGate,
    Segmenter,
    SourceLocationError,
    check_output_location,
    interpolate_boxes,
    iou_matrix,
    linear_assignment,
    load_clip_boxes,
    read_segments,
)
from triage.segmentation.detectors import ScriptedDetector
from triage.segmentation.kalman import KalmanBoxFilter, xyah_to_xyxy, xyxy_to_xyah
from triage.segmentation.synthetic_scene import Scene, ScenePerson, make_entrance_scene, truth_detections

FPS = 10.0
DOOR = [[0, 0], [0.25, 0], [0.25, 1], [0, 1]]  # left quarter of the frame is the entrance


def _cfg(**over):
    cfg = {
        "camera": "entry",
        "stride": 1,
        "buffer_s": 3.0,
        "motion": {"warmup_frames": 10, "hold_s": 1.0},
        "detector": {"name": "scripted"},
        "tracker": {"name": "bytetrack", "track_buffer_s": 1.0},
        "entry": {"polygon": DOOR, "min_track_frames": 3},
        "clip": {"length_s": 5.0, "pre_roll_s": 1.0, "format": "mp4"},
    }
    for k, v in over.items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return cfg


def _ids_per_person(scene: Scene, boxes, scores, tracker: ByteTracker) -> list[set[int]]:
    """Run the tracker; map every matched detection back to the person it came from (by IoU with truth)."""
    ids: list[set[int]] = [set() for _ in scene.truth_boxes]
    for t in range(len(scene.frames)):
        out = tracker.update(boxes[t], scores[t], t)
        for tr in out:
            box = boxes[t][tr.det_index]
            ious = [
                iou_matrix(box[None], tb[t][None])[0, 0] if np.isfinite(tb[t]).all() else 0
                for tb in scene.truth_boxes
            ]
            ids[int(np.argmax(ious))].add(tr.track_id)
    return ids


@pytest.fixture(scope="module")
def gate_scene() -> Scene:
    """The M9 gate fixture: known entries, a person already inside, a crossing and a lights change.

    A: walks in through the door (left) at frame 20  → arrival
    B: appears inside the room (x = 110) at frame 30, walks left, crosses A → not an arrival
    C: walks in through the door at frame 95          → arrival
    lights switch on at frame 150 (no person involved)
    """
    people = [
        ScenePerson(20, -14, 100, 1.6),
        ScenePerson(30, 110, 96, -1.2, colour=(20, 90, 30), leave_frame=120),
        ScenePerson(95, -14, 104, 2.0, colour=(120, 30, 30)),
    ]
    return make_entrance_scene(200, people, fps=FPS, light_change_frame=150, seed=3)


# ---------------------------------------------------------------------------------------------- matching
def test_iou_and_cost_limited_assignment():
    a = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
    assert iou_matrix(a, a) == pytest.approx(np.eye(2))
    assert iou_matrix(a, np.array([[5, 0, 15, 10]]))[0, 0] == pytest.approx(1 / 3)
    cost = np.array([[0.1, 0.9], [0.2, 0.95]])
    m, ur, uc = linear_assignment(cost, 0.8)
    assert m == [(0, 0)] and ur == [1] and uc == [1]  # 0.9 and 0.95 exceed the limit: never matched
    m, _, _ = linear_assignment(np.array([[0.3, 0.4], [0.35, 0.9]]), 0.8)
    assert sorted(m) == [(0, 1), (1, 0)]  # global optimum (0.75), not greedy (0.3 + 0.9)
    assert linear_assignment(np.zeros((0, 3)), 0.8) == ([], [], [0, 1, 2])


def test_kalman_learns_constant_velocity():
    kf = KalmanBoxFilter()
    box = np.array([10.0, 20, 24, 60])
    mean, cov = kf.initiate(xyxy_to_xyah(box))
    for _ in range(15):
        box = box + [3, 0, 3, 0]
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, xyxy_to_xyah(box))
    pred, _ = kf.predict(mean, cov)
    assert np.allclose(xyah_to_xyxy(pred), box + [3, 0, 3, 0], atol=0.5)
    assert np.allclose(xyah_to_xyxy(xyxy_to_xyah(box)), box)


# ---------------------------------------------------------------------------------------------- tracker
def test_ids_stable_through_crossing_with_noise_and_misses(gate_scene, rng):
    a, b = gate_scene.truth_boxes[0], gate_scene.truth_boxes[1]
    both = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    overlap = max(iou_matrix(a[t][None], b[t][None])[0, 0] for t in np.flatnonzero(both))
    assert overlap > 0.6  # the fixture really has A and B overlapping (a crossing), else this test is void
    boxes, scores = truth_detections(gate_scene, rng, jitter_px=1.0, miss_rate=0.1)
    ids = _ids_per_person(gate_scene, boxes, scores, ByteTracker(FPS, track_buffer_s=1.0))
    assert [len(s) for s in ids] == [1, 1, 1], ids  # one ID per person: no switch at the crossing
    assert len(set().union(*ids)) == 3


def test_low_score_second_stage_keeps_occluded_person(rng):
    """While partly hidden the person is detected with score 0.3 for 8 frames. With ByteTrack's second
    association step (low threshold 0.1) the ID survives a short lost-track buffer; when low-score
    boxes are ignored, the track is lost for longer than the buffer and the person gets a new ID."""
    scene = make_entrance_scene(80, [ScenePerson(0, 30, 100, 1.5)], fps=FPS)
    boxes, scores = truth_detections(scene, rng, jitter_px=0.5, low_score={0: (30, 38)})
    with_low = _ids_per_person(scene, boxes, scores, ByteTracker(FPS, track_buffer_s=0.3))
    without = _ids_per_person(
        scene, boxes, scores, ByteTracker(FPS, track_low_thresh=0.35, track_buffer_s=0.3)
    )
    assert len(with_low[0]) == 1 and len(without[0]) == 2


def test_false_positive_gets_no_id_and_ids_are_consecutive():
    tr = ByteTracker(FPS)
    person = np.array([[10, 10, 30, 60]], float)
    tr.update(person, [0.9], 0)  # first frame: confirmed at once (reference behaviour)
    tr.update(np.r_[person + 1, [[80, 10, 100, 60]]], [0.9, 0.9], 1)  # one-frame false positive
    tr.update(person + 2, [0.9], 2)
    tr.update(np.r_[person + 3, [[80, 70, 100, 110]]], [0.9, 0.9], 3)  # a real second person...
    out = tr.update(np.r_[person + 4, [[81, 70, 101, 110]]], [0.9, 0.9], 4)  # ...confirmed here
    assert sorted(t.track_id for t in out) == [1, 2]


def test_lost_track_refound_within_buffer_only():
    def run(gap: int) -> set[int]:
        tr, ids = ByteTracker(FPS, track_buffer_s=1.0), set()
        for t in range(30):
            if 10 <= t < 10 + gap:
                tr.update(np.zeros((0, 4)), np.zeros(0), t)
                continue
            box = np.array([[10 + t, 10, 30 + t, 60]], float)
            ids |= {o.track_id for o in tr.update(box, [0.9], t)}
        return ids

    assert run(gap=5) == {1}  # 0.5 s hidden < 1 s buffer: same ID, re-found from the Kalman prediction
    assert run(gap=15) == {1, 2}  # 1.5 s hidden > buffer: new ID


# ---------------------------------------------------------------------------------------------- motion gate
def test_motion_gate_states(gate_scene):
    gate = MotionGate(FPS, warmup_frames=10, hold_s=1.0, open_frames=2)
    reasons = [gate.update(gate_scene.frames[t]).reason for t in range(60)]
    assert set(reasons[:10]) == {"warmup"}
    assert set(reasons[10:20]) == {"closed"}  # static background with sensor noise: closed
    first_motion = reasons.index("motion")
    assert 20 <= first_motion <= 23  # A appears at frame 20; opens after open_frames frames
    # still scene, but a track is active: the gate stays open
    still = make_entrance_scene(40, [], fps=FPS)
    g2 = MotionGate(FPS, warmup_frames=5, hold_s=0.5)
    r2 = [g2.update(f, keep_open=t >= 30).reason for t, f in enumerate(still.frames)]
    assert set(r2[10:30]) == {"closed"} and set(r2[30:]) == {"tracks"}


def test_motion_gate_counts_lighting_change(gate_scene):
    gate = MotionGate(FPS, warmup_frames=10)
    decisions = [gate.update(f) for f in gate_scene.frames]
    assert decisions[150].open and decisions[150].fg_frac > 0.5
    assert gate.counts["global_change"] >= 1


# ---------------------------------------------------------------------------------------------- entry zone
def test_entry_zone():
    z = EntryZone(DOOR)
    hw = (100, 200)
    assert z.contains(np.array([0, 10, 20, 90]), hw)  # feet at x = 10 px = 0.05
    assert not z.contains(np.array([100, 10, 120, 90]), hw)
    assert z.contains(np.array([40, 10, 60, 90]), hw)  # feet exactly on the zone edge (x = 0.25)
    tri = EntryZone([[0, 0], [1, 1], [0, 1]], anchor="center")
    assert tri.contains(np.array([0, 60, 20, 100]), hw) and not tri.contains(np.array([180, 0, 200, 20]), hw)
    with pytest.raises(ValueError):
        EntryZone([[0, 0], [2, 0], [0, 1]])
    with pytest.raises(ValueError):
        EntryZone(anchor="head")


def test_interpolate_boxes():
    b = np.full((6, 4), np.nan)
    b[0], b[2], b[5] = [0, 0, 10, 10], [2, 0, 12, 10], [8, 0, 18, 10]
    out = interpolate_boxes(b, max_gap=1)
    assert out[1] == pytest.approx([1, 0, 11, 10])
    assert np.isnan(out[3:5]).all()  # gap of 2 > max_gap stays unknown
    assert np.isfinite(interpolate_boxes(b, max_gap=2)).all()


# ---------------------------------------------------------------------------------------------- M9 gate
def test_gate_fixture_entries_clips_and_stable_ids(gate_scene, rng, tmp_path):
    """M9 gate: on a fixture with known entries, entries are detected, 5 s clips are cut at the right
    place, and each clip follows one person (track ID stable through the crossing)."""
    boxes, scores = truth_detections(gate_scene, rng, jitter_px=1.0, miss_rate=0.05)
    seg = Segmenter(_cfg(), detector=ScriptedDetector(boxes, scores))
    res = seg.run(
        ArraySource(gate_scene.frames, FPS, start_time="2026-12-04T09:00:00+05:45"),
        tmp_path,
        "synthetic",
        run_tag="fixture",
    )
    c = res.summary["counts"]
    assert c["arrivals"] == 2 and c["not_arrivals"] == 1 and c["clips"] == 2  # B (inside) is no arrival
    for seg_, person in zip(sorted(res.segments, key=lambda s: s.entry_frame), (0, 2), strict=True):
        truth_arrival = gate_scene.arrival_frame(person)
        assert truth_arrival is not None and 0 <= seg_.entry_frame - truth_arrival <= 2
        assert seg_.frame_start == seg_.entry_frame - 10  # 1 s pre-roll
        assert seg_.num_frames == 50 and seg_.t_end - seg_.t_start == pytest.approx(5.0)
        n, fps = video_info(seg_.video_path)
        assert (n, fps) == (50, FPS)
        b, hw, idx = load_clip_boxes(seg_.boxes_path)
        assert hw == (120, 160) and list(idx) == list(range(seg_.frame_start, seg_.frame_end))
        truth = gate_scene.truth_boxes[person][idx]
        known = np.isfinite(b).all(1)
        ious = np.array([iou_matrix(b[i][None], truth[i][None])[0, 0] for i in np.flatnonzero(known)])
        assert ious.min() > 0.5  # every box in the clip belongs to this person (no ID switch)
        assert seg_.track_coverage >= 0.75 and not seg_.flags
        assert seg_.wall_start.startswith("2026-12-04T09:0")
    # first clip contains person C's crossing period? no; but A's clip contains B: two people in view
    frames = read_frames(res.segments[0].video_path, [20])
    assert frames.shape == (1, 120, 160, 3)
    # outputs: csv round trip and provenance
    assert read_segments(tmp_path / "segments.csv") == res.segments
    prov = json.loads((tmp_path / "segmentation.json").read_text())
    assert prov["source"] == "synthetic" and prov["pipeline_test"] and prov["detector"]["name"] == "scripted"
    assert prov["gate"]["global_change"] >= 1  # the lights change was seen and caused no arrival


def test_stride_keeps_every_frame_and_interpolates(gate_scene, rng, tmp_path):
    boxes, scores = truth_detections(gate_scene, rng, jitter_px=0.5)
    seg = Segmenter(_cfg(stride=2, clip={"interp_max_gap": 1}), detector=ScriptedDetector(boxes, scores))
    res = seg.run(ArraySource(gate_scene.frames, FPS), tmp_path, "synthetic", run_tag="s2")
    assert res.summary["counts"]["arrivals"] == 2 and res.summary["counts"]["processed"] == 100
    for s in res.segments:
        assert s.num_frames == 50
        b, _, idx = load_clip_boxes(s.boxes_path)
        after_entry = np.isfinite(b[idx >= s.entry_frame]).all(1)
        assert after_entry[
            :-1
        ].all()  # odd frames filled by interpolation; the very last has no right neighbour
        assert s.track_coverage == pytest.approx(np.isfinite(b).all(1).mean())  # pre-roll has no box: max 0.8


def test_truncated_clip_and_buffer_check(rng, tmp_path):
    scene = make_entrance_scene(40, [ScenePerson(15, -14, 100, 2.0)], fps=FPS)
    boxes, scores = truth_detections(scene, rng)
    res = Segmenter(_cfg(), detector=ScriptedDetector(boxes, scores)).run(
        ArraySource(scene.frames, FPS), tmp_path, "synthetic", run_tag="tr"
    )
    (s,) = res.segments
    assert "truncated" in s.flags and s.frame_end == 40
    with pytest.raises(ValueError, match="buffer_s too short"):
        Segmenter(_cfg(buffer_s=1.0), detector=ScriptedDetector(boxes, scores)).run(
            ArraySource(scene.frames, FPS), tmp_path / "b", "synthetic"
        )


def test_gate_skips_detector_on_empty_scene(rng, tmp_path):
    scene = make_entrance_scene(200, [ScenePerson(120, -14, 100, 3.0)], fps=FPS)
    boxes, scores = truth_detections(scene, rng)
    res = Segmenter(_cfg(), detector=ScriptedDetector(boxes, scores)).run(
        ArraySource(scene.frames, FPS), tmp_path, "synthetic", run_tag="e"
    )
    assert res.summary["counts"]["arrivals"] == 1
    assert res.summary["detector_call_share"] < 0.6  # most of the empty doorway is skipped


def test_output_location_guard(tmp_path):
    with pytest.raises(SourceLocationError):
        check_output_location(DATA_DIR / "pahs" / "processed" / "clips", "synthetic")
    check_output_location(DATA_DIR / "synthetic" / "segments", "synthetic")
    (tmp_path / "segmentation.json").write_text(json.dumps({"source": "mock_ed"}))
    with pytest.raises(SourceLocationError):
        check_output_location(tmp_path, "synthetic")


def test_end_to_end_with_real_mog2_blob_detector(tmp_path):
    """Whole path with real background subtraction (motion_blobs, pipeline test only), mp4 in and out."""
    from triage.capture import FileSource
    from triage.data.video_io import write_video

    scene = make_entrance_scene(
        170, [ScenePerson(20, -14, 100, 2.0), ScenePerson(90, -14, 110, 2.5, colour=(20, 90, 30))], fps=FPS
    )
    write_video(tmp_path / "entrance.mp4", scene.frames, FPS)
    cfg = _cfg(detector={"name": "motion_blobs", "min_area_frac": 0.004})
    res = Segmenter(cfg).run(
        FileSource(tmp_path / "entrance.mp4"), tmp_path / "out", "synthetic", run_tag="e2e"
    )
    assert res.summary["counts"]["arrivals"] == 2
    for s, person in zip(sorted(res.segments, key=lambda s: s.entry_frame), (0, 1), strict=True):
        assert 0 <= s.entry_frame - scene.arrival_frame(person) <= 6  # blobs need some area first
        assert video_info(s.video_path)[0] == 50


def test_clip_boxes_select_the_tracked_person_for_pose(gate_scene, rng, tmp_path):
    """Hand-over to pose (ADR-018 target_box): with two people in view, the sidecar boxes pick the
    tracked one."""
    boxes, scores = truth_detections(gate_scene, rng, jitter_px=0.5)
    res = Segmenter(_cfg(), detector=ScriptedDetector(boxes, scores)).run(
        ArraySource(gate_scene.frames, FPS), tmp_path, "synthetic", run_tag="p"
    )
    first = min(res.segments, key=lambda s: s.entry_frame)  # person A; B is also in view
    b, hw, idx = load_clip_boxes(first.boxes_path)
    kp = np.zeros((17, 3), np.float32)
    dets = [
        [Detection(tb[t], 0.9, kp) for tb in gate_scene.truth_boxes[::-1] if np.isfinite(tb[t]).all()]
        for t in idx
    ]
    pose = select_subject(dets, hw, "target_box", target_box=b)
    chosen = pose.boxes[pose.detected]
    truth_a = gate_scene.truth_boxes[0][idx][pose.detected]
    assert pose.detected.mean() > 0.7 and np.allclose(chosen, truth_a)


def test_packages_do_not_import_torch():
    code = "import sys, triage.segmentation, triage.capture; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "yolov8n-pose.pt"


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="weights/yolov8n-pose.pt not downloaded")
def test_yolo_detector_keeps_low_score_boxes():
    import os

    import cv2
    import ultralytics

    from triage.segmentation import build_detector

    img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))[
        ..., ::-1
    ].copy()
    det = build_detector(
        {
            "name": "yolo_pose",
            "conf": 0.1,
            "backend": {"name": "yolo", "weights": str(WEIGHTS), "device": "cpu"},
        }
    )
    boxes, scores = det(img, 0)
    assert boxes.shape[1] == 4 and len(boxes) >= 4 and scores.min() >= 0.1
    assert det.describe()["backend"]["conf"] == 0.1


def test_rescore_clips_every_interval_with_callback(rng, tmp_path):
    """M10: an arrived track still in view gets a re-score clip every ``rescore.every_s`` (no pre-roll),
    and each finished clip is handed to ``on_segment`` while the stream is still running."""
    scene = make_entrance_scene(200, [ScenePerson(10, -14, 100, 2.0, stop_frame=40)], fps=FPS)
    boxes, scores = truth_detections(scene, rng)
    seen: list[tuple[str, int]] = []
    seg = Segmenter(
        _cfg(clip={"length_s": 2.0}, rescore={"every_s": 3.0}), detector=ScriptedDetector(boxes, scores)
    )
    res = seg.run(ArraySource(scene.frames, FPS), tmp_path, "synthetic", run_tag="r",
                  on_segment=lambda s: seen.append((s.clip_id, len(seen))))  # fmt: skip
    entry, *rescores = sorted(res.segments, key=lambda s: s.frame_start)
    assert (
        entry.reason == "entry"
        and len(rescores) >= 5
        and res.summary["counts"]["rescore_clips"] == len(rescores)
    )
    starts = [entry.frame_start] + [s.frame_start for s in rescores]
    assert all(b - a == 30 for a, b in zip(starts, starts[1:], strict=False))
    for s in rescores:
        assert s.reason == "rescore" and s.track_id == entry.track_id and s.entry_frame == entry.entry_frame
        assert s.num_frames == 20 or "truncated" in s.flags  # the stream may end inside the last clip
        assert "short_pre_roll" not in s.flags and s.track_coverage == 1.0
    assert [c for c, _ in seen] == [s.clip_id for s in res.segments]  # every clip, in completion order
    with pytest.raises(ValueError, match="at least the clip length"):
        Segmenter(_cfg(rescore={"every_s": 1.0}), detector=ScriptedDetector(boxes, scores)).run(
            ArraySource(scene.frames, FPS), tmp_path / "x", "synthetic"
        )
