import numpy as np
import pytest
from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR
from triage.preprocess import SAMPLERS, build_sampler, build_video_preprocessor
from triage.preprocess.normalize import NORM_PRESETS, from_model_input, resolve_stats, to_model_input
from triage.preprocess.pipeline import PreprocessConfig, VideoPreprocessor
from triage.preprocess.privacy import (
    anonymize_frames,
    fill_missing_boxes,
    head_boxes_from_pose,
    obscure_region,
)
from triage.preprocess.spatial import (
    center_crop,
    letterbox,
    person_crop,
    resize_frames,
    square_crop_window,
    squash,
    union_box,
)
from triage.preprocess.temporal import (
    FixedRateSampler,
    RandomSegmentSampler,
    UniformSampler,
    uniform_indices,
)

HD = (1080, 1920)


def hd_frames(t=2, value=120):
    return np.full((t, *HD, 3), value, np.uint8)


# ------------------------------------------------------------------ temporal
def test_registry_names():
    assert SAMPLERS.names() == ["fixed_rate", "random_segment", "uniform"]
    s = build_sampler({"name": "uniform", "num_frames": 4})
    assert isinstance(s, UniformSampler) and len(s(100)) == 4


def test_uniform_indices_known_values_and_short_clips():
    assert uniform_indices(80, 8).tolist() == [5, 15, 25, 35, 45, 55, 65, 75]
    assert uniform_indices(150, 8).tolist() == [9, 28, 46, 65, 84, 103, 121, 140]
    short = uniform_indices(3, 8)
    assert len(short) == 8 and short.max() == 2 and np.all(np.diff(short) >= 0)
    with pytest.raises(ValueError):
        uniform_indices(0, 8)


def test_uniform_sampler_is_deterministic():
    s = UniformSampler(8)
    assert np.array_equal(s(150), s(150, fps=30))


def test_random_segment_stays_in_segments_and_is_seeded():
    n, k = 150, 8
    edges = np.linspace(0, n, k + 1)
    a = RandomSegmentSampler(k, seed=1)
    draws = np.stack([a(n) for _ in range(200)])
    assert (draws >= np.floor(edges[:-1])).all() and (draws < np.ceil(edges[1:])).all()
    assert len({tuple(d) for d in draws}) > 50  # it actually jitters
    b = RandomSegmentSampler(k, seed=1)
    assert np.array_equal(RandomSegmentSampler(k, seed=1)(n), b(n))
    assert len(RandomSegmentSampler(k, seed=0)(5)) == k  # shorter clip than k


def test_fixed_rate_sampler():
    s = FixedRateSampler(target_fps=15)
    idx = s(150, fps=30)
    assert len(idx) == 75 and set(np.diff(idx)) == {2}
    assert len(s(75, fps=15)) == 75  # already at target
    assert len(s(50, fps=10)) == 50  # below target: keep all
    assert len(FixedRateSampler(15, default_fps=30)(150)) == 75
    with pytest.raises(ValueError, match="fps"):
        s(150)
    assert len(FixedRateSampler(15, max_frames=32)(150, fps=30)) == 32


@pytest.mark.parametrize(
    "bad", [{"name": "uniform", "num_frames": 0}, {"name": "fixed_rate", "target_fps": 0}]
)
def test_sampler_bad_params(bad):
    with pytest.raises(ValueError):
        build_sampler(bad)


# ------------------------------------------------------------------ spatial
def test_letterbox_preserves_aspect_and_pads():
    out = letterbox(hd_frames(value=200), 224, pad_value=0)
    assert out.shape == (2, 224, 224, 3)
    rows = np.flatnonzero(out[0, :, 112, 0] == 200)
    assert len(rows) == 126  # 1080 * 224/1920
    assert out[0, 0].max() == 0 and out[0, -1].max() == 0  # padding top and bottom
    assert (out[0, :, 0, 0] == 200).sum() == 126  # full width used


def test_center_crop_and_squash_shapes():
    assert center_crop(hd_frames(), 224).shape == (2, 224, 224, 3)
    assert squash(hd_frames(), 224).shape == (2, 224, 224, 3)


def _frame_with_patient_at(x1, x2):
    f = hd_frames(1, 0)
    f[0, 400:1000, x1:x2] = 255
    return f


def test_center_crop_cuts_off_patient_at_edge_but_letterbox_keeps_it():
    f = _frame_with_patient_at(1750, 1850)  # patient near the right edge of the camera view
    assert center_crop(f, 224).max() == 0  # lost (why letterbox is the default, ADR-012)
    assert letterbox(f, 224).max() == 255


def test_square_crop_window_contains_box_and_stays_in_frame():
    for box in [(1750, 400, 1850, 1000), (0, 0, 50, 80), (900, 300, 1000, 900)]:
        x0, y0, side = square_crop_window(box, HD, margin=0.1)
        assert x0 >= 0 and y0 >= 0 and x0 + side <= HD[1] and y0 + side <= HD[0]
        assert x0 <= box[0] and y0 <= box[1] and x0 + side >= box[2] and y0 + side >= box[3]
    with pytest.raises(ValueError):
        square_crop_window((10, 10, 5, 20), HD)


def test_person_crop_fills_frame_with_patient():
    f = _frame_with_patient_at(1750, 1850)
    out = person_crop(f, 224, (1750, 400, 1850, 1000), margin=0.05)
    assert out.shape == (1, 224, 224, 3)
    assert (out > 128).mean() > 0.12  # patient occupies a real share of the 224 px (letterbox: ~1 %)
    assert (letterbox(f, 224) > 128).mean() < 0.02


def test_resize_dispatch_and_fallback():
    f = hd_frames()
    assert resize_frames(f, 64, "person_crop").shape == (2, 64, 64, 3)  # no box -> letterbox
    with pytest.raises(ValueError, match="needs a box"):
        resize_frames(f, 64, "person_crop", fallback="person_crop")
    with pytest.raises(ValueError, match="unknown resize mode"):
        resize_frames(f, 64, "stretch")
    with pytest.raises(ValueError, match="uint8"):
        letterbox(f.astype(np.float32), 64)


def test_union_box():
    b = np.array([[10, 20, 30, 40], [np.nan] * 4, [5, 25, 35, 38]])
    assert union_box(b).tolist() == [5, 20, 35, 40]
    with pytest.raises(ValueError):
        union_box(np.full((2, 4), np.nan))


# ------------------------------------------------------------------ normalize
def test_unit_normalisation_matches_proposal(rng):
    f = rng.integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
    m, s = resolve_stats("unit")
    x = to_model_input(f, m, s)
    assert x.shape == (3, 3, 8, 8) and x.dtype == np.float32
    assert x.min() >= 0 and x.max() <= 1
    assert np.allclose(x[1, 2], f[1, :, :, 2] / 255.0)


def test_mean_std_normalisation_and_roundtrip(rng):
    f = rng.integers(0, 256, (2, 8, 8, 3), dtype=np.uint8)
    m, s = resolve_stats("imagenet")
    x = to_model_input(f, m, s)
    assert np.allclose(x[0, 0], (f[0, :, :, 0] / 255.0 - 0.485) / 0.229, atol=1e-6)
    assert np.array_equal(from_model_input(x, m, s), f)


def test_resolve_stats_rules():
    m, s = resolve_stats("kinetics", mean=[0.5] * 3, std=[0.5] * 3)  # explicit wins
    assert m.tolist() == [0.5] * 3
    assert set(NORM_PRESETS) == {"unit", "imagenet", "kinetics"}
    for bad in [dict(preset="nope"), dict(mean=[0.5] * 3), dict(mean=[0.5] * 3, std=[0, 1, 1])]:
        with pytest.raises(ValueError):
            resolve_stats(**bad)


# ------------------------------------------------------------------ privacy
def _pose_with_head(t=4, conf=0.9):
    pose = np.zeros((t, 17, 3), np.float32)
    pose[:, 0] = [0.5, 0.3, conf]  # nose
    pose[:, 1] = [0.49, 0.29, conf]
    pose[:, 2] = [0.51, 0.29, conf]
    pose[:, 5] = [0.45, 0.4, conf]  # shoulders
    pose[:, 6] = [0.55, 0.4, conf]
    return pose


def test_head_boxes_from_pose():
    boxes = head_boxes_from_pose(_pose_with_head(), HD)
    cx, cy = (boxes[0, 0] + boxes[0, 2]) / 2, (boxes[0, 1] + boxes[0, 3]) / 2
    assert cx == pytest.approx(0.5 * 1920, abs=15) and cy == pytest.approx(0.2933 * 1080, abs=15)
    assert boxes[0, 2] - boxes[0, 0] >= 0.6 * 0.1 * 1920 - 1  # at least 0.6 x shoulder width
    low = head_boxes_from_pose(_pose_with_head(conf=0.1), HD)
    assert np.isnan(low).all()
    with pytest.raises(ValueError):
        head_boxes_from_pose(np.zeros((4, 33, 3)), HD)


def test_head_boxes_on_synthetic_skeleton(rng):
    from triage.data.sources.synthetic import generate_pose_sequence

    pose, _ = generate_pose_sequence(0, 20, 10, rng)
    boxes = head_boxes_from_pose(pose, (224, 224))
    nose = pose[:, 0, :2] * 224
    ok = np.isfinite(boxes).all(1) & (pose[:, 0, 2] > 0.3)
    assert ok.sum() > 10
    inside = (boxes[ok, 0] <= nose[ok, 0] + 5) & (nose[ok, 0] - 5 <= boxes[ok, 2])
    assert inside.all()


def test_head_box_covers_rendered_head(rng):
    """Regression test: every pixel of the rendered head must lie inside the head box.

    The first version sized boxes from the face-keypoint spread only and left the head's rim
    visible. The renderer draws the head as a disk of radius 0.06*|shoulder-hip| + 4 px at the
    true nose position; boxes are computed from the noisy, partly occluded observed keypoints.
    """
    from triage.data.sources.synthetic import LHIP, LSHO, NOSE, generate_pose_with_truth

    for cls in (0, 1, 2):
        for _ in range(30):
            H, W = 360, 640
            observed, true, _ = generate_pose_with_truth(cls, 12, 10, rng)
            boxes = head_boxes_from_pose(observed, (H, W))  # what the system sees
            px = true[..., :2] * [W, H]  # where the head is actually drawn
            for t in range(len(observed)):
                if not np.isfinite(boxes[t]).all():
                    continue
                r = max(3, int(0.06 * np.linalg.norm(px[t, LSHO] - px[t, LHIP]) + 4))
                cx, cy = px[t, NOSE]
                x1, y1, x2, y2 = boxes[t]
                assert x1 <= cx - r and cx + r <= x2 and y1 <= cy - r and cy + r <= y2


def test_fill_missing_boxes():
    b = np.array([[0, 0, 10, 10], [np.nan] * 4, [np.nan] * 4, [np.nan] * 4, [5, 5, 15, 15]], float)
    f = fill_missing_boxes(b, max_gap=1)
    assert f[1].tolist() == [0, 0, 10, 10] and f[3].tolist() == [5, 5, 15, 15]
    assert np.isnan(f[2]).all()  # 2 frames from either valid box
    assert np.isnan(fill_missing_boxes(np.full((3, 4), np.nan))).all()


@pytest.mark.parametrize("method", ["gaussian", "pixelate", "solid"])
def test_obscure_region_only_changes_box(rng, method):
    img = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    out = obscure_region(img, (40, 30, 100, 90), method)
    mask = np.zeros(img.shape[:2], bool)
    mask[30:90, 40:100] = True
    assert np.array_equal(out[~mask], img[~mask])
    assert out[mask].std() < 0.5 * img[mask].std()  # detail destroyed
    if method == "solid":
        assert out[mask].max() == 0
    assert np.array_equal(obscure_region(img, (500, 500, 600, 600)), img)  # box outside: no-op


def test_anonymize_frames_policies(rng):
    frames = rng.integers(0, 256, (3, 60, 80, 3), dtype=np.uint8)
    boxes = np.array([[10, 10, 30, 30], [np.nan] * 4, [np.nan] * 4])
    out, st = anonymize_frames(frames, boxes, max_gap=1)
    assert st == {"frames": 3, "blurred_box": 2, "blurred_full_frame": 1, "kept_unblurred": 0}
    assert out[2].std() < 0.5 * frames[2].std()  # unresolved frame fully obscured (safe default)
    out, st = anonymize_frames(frames, None, on_missing="keep")
    assert st["kept_unblurred"] == 3 and np.array_equal(out, frames)
    with pytest.raises(ValueError):
        anonymize_frames(frames, np.zeros((2, 4)))


# ------------------------------------------------------------------ pipeline
def test_default_preprocessor_output():
    x = VideoPreprocessor()(hd_frames(8))
    assert x.shape == (8, 3, 224, 224) and x.dtype == np.float32
    assert x.min() >= 0 and x.max() <= 1


def test_preprocessor_person_crop_and_face_blur():
    f = _frame_with_patient_at(1750, 1850)
    pp = VideoPreprocessor(PreprocessConfig(size=112, resize_mode="person_crop", face_blur=True))
    with pytest.raises(ValueError, match="pose"):
        pp(f, box=(1750, 400, 1850, 1000))
    x = pp(f, box=(1750, 400, 1850, 1000), pose=_pose_with_head(1))
    assert x.shape == (1, 3, 112, 112)
    assert pp.to_uint8(x).shape == (1, 112, 112, 3)


def test_preprocess_config_validation():
    with pytest.raises(ValueError):
        PreprocessConfig(resize_mode="stretch")
    with pytest.raises(ValueError):
        PreprocessConfig(size=8)


def test_build_from_repo_config():
    cfg = OmegaConf.load(CONFIG_DIR / "preprocess" / "default.yaml")
    pp = build_video_preprocessor(cfg.video.transform)
    assert pp.cfg.resize_mode == "letterbox" and pp.cfg.face_blur is False
    assert len(build_sampler(cfg.video.sampler)(150)) == 8
    assert isinstance(build_sampler(cfg.video.train_sampler), RandomSegmentSampler)
    assert len(build_sampler(cfg.pose.sampler)(150, 30)) == 75
    with pytest.raises(TypeError):
        build_video_preprocessor({"size": 224, "bogus": 1})


def test_dataset_integration(tmp_path):
    from triage.data.datasets import ClipDataset
    from triage.data.sources.synthetic import SyntheticConfig, generate

    df = generate(
        SyntheticConfig(num_patients=4, duration_s=2, fps=15, frame_size=(90, 160), seed=3), tmp_path
    )
    cfg = OmegaConf.load(CONFIG_DIR / "preprocess" / "default.yaml")
    ds = ClipDataset(
        df, tmp_path,
        frame_sampler=build_sampler(cfg.video.sampler),
        video_transform=build_video_preprocessor(cfg.video.transform),
        pose_transform=lambda p: p[build_sampler(cfg.pose.sampler)(len(p), 15.0)],
    )  # fmt: skip
    s = ds[0]
    assert s.video.shape == (8, 3, 224, 224) and s.video.dtype == np.float32
    assert s.pose.shape == (30, 17, 3)  # 2 s at 15 fps already = target rate


@pytest.mark.parametrize("mode", ["letterbox", "center_crop", "squash", "person_crop"])
def test_resize_geometry_maps_points_like_resize_frames(mode):
    """A bright 3×3 dot in the camera frame lands where resize_geometry predicts (ADR-038 hand-over)."""
    from triage.preprocess.spatial import resize_frames, resize_geometry

    H, W, size, (x, y) = 90, 160, 64, (100, 40)
    frames = np.zeros((1, H, W, 3), np.uint8)
    frames[0, y - 1 : y + 2, x - 1 : x + 2] = 255
    box = (80, 20, 130, 80)
    out = resize_frames(frames, size, mode, box=box if mode == "person_crop" else None)[0, ..., 0]
    g = resize_geometry((H, W), size, mode, box=box if mode == "person_crop" else None)
    yy, xx = np.unravel_index(np.argmax(out), out.shape)
    assert (
        abs(xx - (x * g["scale_x"] + g["offset_x"])) <= 1.5
        and abs(yy - (y * g["scale_y"] + g["offset_y"])) <= 1.5
    )
    assert resize_geometry((H, W), size, "person_crop")["mode"] == "letterbox"  # fallback reported
