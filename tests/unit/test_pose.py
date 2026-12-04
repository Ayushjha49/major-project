import json

import numpy as np
import pandas as pd
import pytest

from triage.core.types import PoseSequence
from triage.pose.base import POSE_BACKENDS, Detection
from triage.pose.cache import cache_tag, extract_manifest, load_pose_sequence
from triage.pose.features import (
    CLIP_FEATURE_NAMES,
    FLIP_PERMUTATION,
    body_normalize,
    clip_features,
    fill_gaps,
    flatten,
    flip_horizontal,
    sequence_features,
    to_pixels,
)
from triage.pose.select import iou, link_tracks, select_subject


def person(x, y, h=100.0, score=0.9, conf=0.9):
    """Upright stick person with hips at (x, y), height ~h px."""
    kp = np.zeros((17, 3), np.float32)
    t = 0.3 * h
    pts = {
        0: (0, -t - 0.15 * h),
        1: (-3, -t - 0.17 * h),
        2: (3, -t - 0.17 * h),
        3: (-6, -t - 0.15 * h),
        4: (6, -t - 0.15 * h),
        5: (-10, -t),
        6: (10, -t),
        7: (-12, -t + 15),
        8: (12, -t + 15),
        9: (-12, -t + 30),
        10: (12, -t + 30),
        11: (-6, 0),
        12: (6, 0),
        13: (-6, 0.25 * h),
        14: (6, 0.25 * h),
        15: (-6, 0.5 * h),
        16: (6, 0.5 * h),
    }
    for k, (dx, dy) in pts.items():
        kp[k] = (x + dx, y + dy, conf)
    box = (x - 15, y - t - 0.2 * h, x + 15, y + 0.5 * h)
    return Detection(box, score, kp)


# ------------------------------------------------------------------ contract
def test_pose_sequence_validation():
    with pytest.raises(ValueError):
        PoseSequence(np.zeros((3, 33, 3)), np.zeros((3, 4)), np.zeros(3), (10, 10))
    s = PoseSequence(np.zeros((2, 17, 3)), np.array([[0, 0, 1, 1], [np.nan] * 4]), np.zeros(2), (10, 20))
    assert s.detected.tolist() == [True, False] and len(s) == 2


def test_detection_validation():
    with pytest.raises(ValueError):
        Detection((0, 0, 1, 1), 0.9, np.zeros((33, 3)))
    assert Detection((0, 0, 2, 3), 0.9, np.zeros((17, 3))).area == 6


# ------------------------------------------------------------------ selection
def test_iou():
    a = np.array([0, 0, 10, 10])
    assert iou(a, a) == 1.0 and iou(a, np.array([20, 20, 30, 30])) == 0.0
    assert iou(a, np.array([5, 0, 15, 10])) == pytest.approx(50 / 150)


def test_iou_track_keeps_dominant_person_through_gap():
    # patient walks left->right in all frames except a 2-frame miss; a nurse appears briefly, larger
    dets = []
    for t in range(12):
        frame = [] if t in (5, 6) else [person(100 + 10 * t, 300)]
        if 3 <= t <= 5:
            frame.append(person(600, 300, h=200))  # larger, but present only 3 frames
        dets.append(frame)
    seq = select_subject(dets, (480, 800), "iou_track", max_gap=3)
    assert seq.detected.sum() == 10 and not seq.detected[5] and not seq.detected[6]
    hip_x = (seq.keypoints[seq.detected, 11, 0] + seq.keypoints[seq.detected, 12, 0]) / 2 * 800
    assert np.all(np.diff(hip_x) > 0)  # never jumped to the nurse
    assert len(link_tracks(dets, max_gap=3)) == 2
    # without motion prediction this 2-frame miss (person moved 30 px, box 30 px wide) broke the track


def test_iou_track_does_not_bridge_long_gaps():
    dets = [[person(100, 300)] if t < 3 or t > 10 else [] for t in range(14)]
    assert len(link_tracks(dets, max_gap=3)) == 2


def test_largest_strategy_switches_people_and_target_box_does_not():
    dets = [[person(100, 300), person(600, 300, h=200)] for _ in range(4)]
    largest = select_subject(dets, (480, 800), "largest")
    assert (largest.boxes[:, 0] > 500).all()
    tb = select_subject(dets, (480, 800), "target_box", target_box=dets[0][0].box)
    assert (tb.boxes[:, 0] < 200).all()
    miss = select_subject(dets, (480, 800), "target_box", target_box=np.array([0, 0, 5, 5]))
    assert not miss.detected.any()
    with pytest.raises(ValueError):
        select_subject(dets, (480, 800), "target_box")
    with pytest.raises(ValueError):
        select_subject(dets, (480, 800), "nearest")


def test_selection_output_is_frame_normalised():
    seq = select_subject([[person(400, 240)]], (480, 800), "most_confident")
    assert seq.keypoints[0, 11, 0] == pytest.approx(394 / 800) and seq.keypoints[0, 11, 1] == pytest.approx(
        0.5
    )
    assert np.allclose(seq.keypoints_px()[0, 11, :2], [394, 240])
    empty = select_subject([[], []], (480, 800))
    assert not empty.detected.any() and (empty.keypoints == 0).all()


# ------------------------------------------------------------------ features
def _clip(T=10, x0=200.0, dx=5.0, y=300.0, h=100.0):
    return np.stack([person(x0 + dx * t, y, h).keypoints for t in range(T)])


def test_body_normalize_translation_and_scale_invariant():
    a, _ = body_normalize(_clip())
    b, _ = body_normalize(_clip(x0=900, y=50))
    assert np.allclose(a, b, atol=1e-5)
    small = _clip(h=50)
    small[..., :2] = (small[..., :2] - [200, 300]) * 2.5 + [400, 700]
    c, info = body_normalize(small)
    big = _clip(h=50)
    d, _ = body_normalize(big)
    assert np.allclose(c, d, atol=1e-5)
    assert info["scale_source"] == "torso"
    assert np.allclose(a[:, 11, :2] + a[:, 12, :2], 0, atol=1e-6)  # hips centred


def test_pixels_before_geometry_matters():
    kp = _clip(T=3)
    norm_img = kp.copy()
    norm_img[..., 0] /= 1920
    norm_img[..., 1] /= 1080
    good = clip_features(to_pixels(norm_img, (1080, 1920)), fps=15)
    assert good["trunk_angle_mean"] == pytest.approx(0.0, abs=1e-3)
    # computing angles in frame-normalised units would distort them; to_pixels restores geometry
    assert np.allclose(to_pixels(norm_img, (1080, 1920)), kp, atol=1e-3)
    # a true 45° lean: shoulders shifted sideways by the hip→shoulder height
    lean = kp.copy()
    hip_y = lean[:, [11, 12], 1].mean(1, keepdims=True)
    sho_y = lean[:, [5, 6], 1].mean(1, keepdims=True)
    lean[:, [5, 6], 0] += hip_y - sho_y
    lean_norm = lean.copy()
    lean_norm[..., 0] /= 1920
    lean_norm[..., 1] /= 1080
    right = clip_features(to_pixels(lean_norm, (1080, 1920)), fps=15)["trunk_angle_mean"]
    wrong = clip_features(lean_norm, fps=15)["trunk_angle_mean"]  # angles in normalised units
    assert right == pytest.approx(45.0, abs=0.5)
    assert wrong == pytest.approx(np.degrees(np.arctan(1080 / 1920)), abs=0.5)  # ≈29.4°


def test_missing_keypoints_zeroed_and_fallbacks():
    kp = _clip(T=4)
    kp[1, [11, 12], 2] = 0.0  # hips missing in frame 1 -> shoulder centre
    kp[2, :, 2] = 0.0  # nothing visible in frame 2
    out, info = body_normalize(kp)
    assert (out[2] == 0).all()
    assert (out[1, [11, 12]] == 0).all()
    assert info["centre_source_counts"] == {"hips": 2, "shoulders": 1, "mean": 0, "none": 1}
    assert flatten(out).shape == (4, 51)


def test_fill_gaps():
    kp = _clip(T=8)
    kp[2:4, 9, 2] = 0.0  # 2-frame gap
    kp[5:8, 10, 2] = 0.0  # gap at the end: no right neighbour
    f, mask = fill_gaps(kp, max_gap=3)
    assert mask[2:4, 9].all() and np.allclose(f[2:4, 9, :2], kp[2:4, 9, :2], atol=1e-4)
    assert (f[2:4, 9, 2] == 0.3).all()
    assert not mask[5:8, 10].any()
    _, m2 = fill_gaps(kp, max_gap=1)
    assert not m2[2:4, 9].any()


def test_flip():
    kp, _ = body_normalize(_clip(T=2))
    kp[0, 9, 0] += 0.5  # asymmetry: left wrist out
    f = flip_horizontal(kp)
    assert f[0, 10, 0] == pytest.approx(-kp[0, 9, 0])  # left wrist became the right wrist, mirrored
    assert np.allclose(flip_horizontal(f), kp)
    img = np.zeros((1, 17, 3), np.float32)
    img[0, 5] = (0.2, 0.5, 0.9)
    assert flip_horizontal(img, "image")[0, 6, 0] == pytest.approx(0.8)
    assert sorted(FLIP_PERMUTATION.tolist()) == list(range(17))
    with pytest.raises(ValueError):
        flip_horizontal(img, "screen")


def test_clip_features_upright_and_lying():
    up = clip_features(_clip(T=30, dx=4), fps=15)
    assert set(up) == set(CLIP_FEATURE_NAMES)
    assert up["trunk_angle_mean"] == pytest.approx(0, abs=1e-3) and up["lying_frac"] == 0
    assert up["speed"] == pytest.approx(4 * 15 / 30, rel=1e-3)  # 4 px/frame, torso 30 px
    kp = _clip(T=30, dx=0)
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)  # rotate 90 degrees about the hips: lying
    rel = kp[..., :2] - kp[:, [11], :2]
    kp[..., :2] = kp[:, [11], :2] + rel @ np.array([[c, s], [-s, c]])
    lying = clip_features(kp, fps=15)
    assert lying["trunk_angle_mean"] == pytest.approx(90, abs=1) and lying["lying_frac"] == 1.0


def test_clip_features_detect_collapse():
    kp = _clip(T=30, dx=0)
    for t in range(15, 30):  # falls over between frames 15 and 22
        a = min(1.0, (t - 15) / 7) * np.pi / 2
        rel = kp[t, :, :2] - kp[t, 15, :2]
        kp[t, :, :2] = kp[t, 15, :2] + rel @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    f = clip_features(kp, fps=15)
    assert f["collapse_angle_rise"] > 60


def test_clip_features_all_missing_is_nan():
    f = clip_features(np.zeros((10, 17, 3)), fps=15)
    assert f["detected_frac"] == 0 and np.isnan(f["speed"])
    with pytest.raises(ValueError):
        clip_features(np.zeros((10, 17, 3)), fps=0)


def test_cadence_recovers_synthetic_gait_frequency(rng):
    """The cadence estimator must find the generator's known gait frequency (ground truth)."""
    from triage.data.sources.synthetic import generate_pose_with_truth

    errs = []
    while len(errs) < 40:
        obs, _, p = generate_pose_with_truth(0, 75, 15.0, rng)  # 5 s at 15 fps
        if p["scenario"] != "walking" or p["gait_hz"] < 0.6:
            continue
        f = clip_features(to_pixels(obs, (224, 224)), fps=15)
        errs.append(abs(f["cadence_hz"] - p["gait_hz"]))
    assert np.median(errs) < 0.15


def test_features_follow_synthetic_class_direction(rng):
    """Sanity check of the feature code against the generator's built-in class differences
    (a code check on synthetic data, not a clinical finding)."""
    from triage.data.sources.synthetic import generate_pose_sequence

    feats = {
        c: [
            clip_features(to_pixels(generate_pose_sequence(c, 75, 15.0, rng, 0.3)[0], (224, 224)), 15)
            for _ in range(60)
        ]
        for c in (0, 2)
    }
    med = {
        c: {k: np.nanmedian([f[k] for f in feats[c]]) for k in ("speed", "lying_frac", "sway")} for c in feats
    }
    mean_lying = {c: np.nanmean([f["lying_frac"] for f in feats[c]]) for c in feats}
    assert med[0]["speed"] > med[2]["speed"]
    assert mean_lying[2] > mean_lying[0]
    assert med[2]["sway"] > med[0]["sway"]


def test_sequence_features_bundle():
    seq = select_subject([[person(200 + 5 * t, 300)] for t in range(20)], (480, 800))
    out = sequence_features(seq, fps=15)
    assert out["normalized"].shape == (20, 17, 3) and out["flat"].shape == (20, 51)
    assert out["clip"]["speed"] > 0 and out["filled_frac"] == 0


# ------------------------------------------------------------------ cache (fake backend)
@POSE_BACKENDS.register("fake_walker")
class FakeWalker:
    """Deterministic backend: one person walking right + a static bystander. Counts calls."""

    name = "fake_walker"

    def __init__(self, batch: int = 4) -> None:
        self.batch = batch
        self.calls = 0
        self.frames_seen = 0

    def detect(self, frames):
        self.calls += 1
        self.frames_seen += len(frames)
        H, W = frames.shape[1:3]
        out = []
        for f in frames:
            x = 20 + float(f[0, 0, 0])  # frame brightness encodes the time step (see fixture)
            out.append([person(x, H * 0.6, h=H * 0.5), person(W - 30, H * 0.6, h=H * 0.3)])
        return out

    def describe(self):
        return {"backend": self.name, "weights_sha256": "none"}


@pytest.fixture
def clip_manifest(tmp_path):
    from triage.data.schema import normalise_manifest
    from triage.data.video_io import write_video

    rows = []
    for c in range(3):
        frames = np.zeros((30, 120, 200, 3), np.uint8)
        for t in range(30):
            frames[t] = t * 4  # brightness = time step (for the fake backend)
        write_video(tmp_path / f"clips/c{c}.npy", frames, 30)
        rows.append(
            {
                "clip_id": f"c{c}",
                "patient_id": f"p{c}",
                "source": "mock_ed",
                "video_path": f"clips/c{c}.npy",
                "label": "GREEN",
                "fps": 30.0,
            }
        )
    return normalise_manifest(pd.DataFrame(rows)), tmp_path


def test_extract_manifest_caches_with_provenance(clip_manifest):
    from triage.data.datasets import ClipDataset
    from triage.preprocess.temporal import FixedRateSampler

    df, root = clip_manifest
    backend = FakeWalker(batch=4)
    sel = {"strategy": "iou_track", "iou_thr": 0.3, "max_gap": 5}
    sdesc = {"name": "fixed_rate", "target_fps": 15}
    out, summary = extract_manifest(
        df, root, backend, sampler=FixedRateSampler(15), sampler_desc=sdesc, selection=sel
    )
    assert summary["extracted"] == 3 and summary["failed"] == []
    assert backend.frames_seen == 3 * 15 and backend.calls == 3 * 4  # 15 frames each, batches of 4
    assert out.pose_path.str.startswith("pose_cache/fake_walker-").all()
    meta = json.loads((root / out.pose_path[0]).parent.joinpath("extraction.json").read_text())
    assert meta["selection"] == sel and meta["sampler"] == sdesc
    seq, idx, fps = load_pose_sequence(root / out.pose_path[0])
    assert idx.tolist() == list(range(0, 30, 2)) and fps == 30.0 and seq.frame_hw == (120, 200)
    assert seq.detected.all() and (seq.boxes[:, 0] < 150).all()  # walker, not the bystander
    # dataset reads the cached npz
    s = ClipDataset(out, root, load_video=False)[0]
    assert s.pose.shape == (15, 17, 3)
    # second run reuses the cache
    out2, s2 = extract_manifest(
        out, root, backend, sampler=FixedRateSampler(15), sampler_desc=sdesc, selection=sel
    )
    assert s2["reused"] == 3 and s2["extracted"] == 0 and backend.frames_seen == 45


def test_cache_tag_changes_with_settings():
    a = cache_tag(
        {"backend": "yolo", "conf": 0.25, "device": "cpu"}, {"strategy": "iou_track"}, {"target_fps": 15}
    )
    b = cache_tag(
        {"backend": "yolo", "conf": 0.25, "device": "mps"}, {"strategy": "iou_track"}, {"target_fps": 15}
    )
    c = cache_tag(
        {"backend": "yolo", "conf": 0.5, "device": "cpu"}, {"strategy": "iou_track"}, {"target_fps": 15}
    )
    assert a == b and a != c  # device does not change the tag; thresholds do


def test_extract_handles_repeated_sampler_indices(clip_manifest):
    from triage.pose.cache import extract_clip

    df, root = clip_manifest
    seq, idx, _ = extract_clip(
        root / df.video_path[0],
        FakeWalker(),
        lambda n, fps: np.array([0, 0, 5, 5, 29, 40]),
        {"strategy": "largest"},
    )
    assert len(seq) == 6 and seq.detected.tolist() == [True] * 5 + [False]  # index 40 is past the end
    assert np.allclose(seq.keypoints[0], seq.keypoints[1])


def test_feature_table_uses_keypoint_rate_of_cached_pose(tmp_path):
    """Regression (ADR-043): the pose cache stores the video fps (30) with keypoints sampled at 15 Hz.
    Features must use 15 Hz, so speed matches the full-rate sequence instead of doubling."""
    from triage.pose.cache import save_pose
    from triage.pose.features import feature_table, keypoint_rate

    T, H, W = 60, 200, 300
    kp = np.zeros((T, 17, 3), np.float32)
    for t in range(T):  # walks right at 30 px/s, as fractions of the frame
        kp[t] = person(50 + t, 150, h=100).keypoints / np.array([W, H, 1.0], np.float32)
    boxes = np.full((T, 4), np.nan, np.float32)
    full = PoseSequence(kp, boxes, np.zeros(T, np.float32), (H, W))
    half = PoseSequence(kp[::2], boxes[::2], np.zeros(T // 2, np.float32), (H, W))
    save_pose(tmp_path / "full.npz", full, np.arange(T), 30.0)
    save_pose(tmp_path / "half.npz", half, np.arange(0, T, 2), 30.0)
    man = pd.DataFrame({"pose_path": ["full.npz", "half.npz"]})
    f = feature_table(man, tmp_path)
    assert f["speed"].iloc[1] == pytest.approx(f["speed"].iloc[0], rel=1e-3)
    assert keypoint_rate(30.0, np.arange(0, 60, 2)) == 15.0 and keypoint_rate(None, None) is None
