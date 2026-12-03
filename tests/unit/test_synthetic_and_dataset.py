import numpy as np
import pytest

from triage.data.datasets import ClipDataset, uniform_indices
from triage.data.schema import validate_manifest
from triage.data.sources import SOURCES
from triage.data.sources.synthetic import SyntheticConfig, generate, generate_pose_sequence
from triage.data.splits import stratified_group_split
from triage.data.video_io import read_frames, video_info, write_video


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    cfg = SyntheticConfig(num_patients=40, clips_per_patient=2, class_prior=(0.4, 0.3, 0.3),
                          duration_s=2.0, fps=10, frame_size=(64, 64), seed=1)  # fmt: skip
    return root, generate(cfg, root)


def test_pose_sequence_shape_and_range(rng):
    pose, params = generate_pose_sequence(2, 30, 15.0, rng)
    assert pose.shape == (30, 17, 3) and pose.dtype == np.float32
    assert np.all((pose[..., 2] >= 0) & (pose[..., 2] <= 1))
    assert params["scenario"] in {"walking", "assisted", "lying", "collapsed"}


def test_classes_differ_in_expected_direction():
    rng = np.random.default_rng(0)
    speeds = {c: np.mean([generate_pose_sequence(c, 10, 10, rng, 0.3)[1]["speed"] for _ in range(200)])
              for c in range(3)}  # fmt: skip
    assert speeds[0] > speeds[1] > speeds[2]


def test_synthetic_manifest_is_valid(synth):
    root, df = synth
    assert validate_manifest(df, require_labels=True).ok
    assert len(df) == 80 and df.patient_id.nunique() == 40
    assert set(df.source) == {"synthetic"}
    assert (root / df.video_path.iloc[0]).is_file() and (root / df.pose_path.iloc[0]).is_file()


def test_generation_is_reproducible(tmp_path):
    cfg = SyntheticConfig(num_patients=5, render_video=False, duration_s=1, fps=5, seed=9)
    a = generate(cfg, tmp_path / "a")
    b = generate(cfg, tmp_path / "b")
    assert a.drop(columns=[]).equals(b)
    assert np.array_equal(np.load(tmp_path / "a" / a.pose_path[0]), np.load(tmp_path / "b" / b.pose_path[0]))


def test_registry_build_manifest_caches(tmp_path):
    kw = {"num_patients": 4, "render_video": False, "duration_s": 1, "fps": 5}
    df1 = SOURCES.build({"name": "synthetic", "root": str(tmp_path), **kw})
    assert (tmp_path / "manifest.csv").is_file()
    df2 = SOURCES.build({"name": "synthetic", "root": str(tmp_path), **kw})
    assert df1.clip_id.tolist() == df2.clip_id.tolist()


def test_uniform_indices():
    assert uniform_indices(80, 8).tolist() == [5, 15, 25, 35, 45, 55, 65, 75]
    assert len(uniform_indices(3, 8)) == 8 and uniform_indices(3, 8).max() == 2
    with pytest.raises(ValueError):
        uniform_indices(0, 8)


def test_clip_dataset(synth):
    root, df = synth
    df = stratified_group_split(df)
    ds = ClipDataset(df, root, split="train", frame_sampler=lambda n: uniform_indices(n, 4))
    s = ds[0]
    assert s.video.shape == (4, 64, 64, 3) and s.video.dtype == np.uint8
    assert s.pose.shape == (20, 17, 3)
    assert s.label in (0, 1, 2) and s.meta["source"] == "synthetic"
    assert ds.class_counts().sum() == len(ds)
    pose_only = ClipDataset(df, root, load_video=False, pose_transform=lambda p: p[:, :, :2])
    assert pose_only[0].video is None and pose_only[0].pose.shape[-1] == 2


@pytest.mark.parametrize("ext", ["npy", "mp4"])
def test_video_io_roundtrip(tmp_path, ext, rng):
    frames = rng.integers(0, 255, (12, 32, 48, 3), dtype=np.uint8)
    path = tmp_path / f"v.{ext}"
    write_video(path, frames, fps=10)
    n, _ = video_info(path)
    assert n == 12
    sub = read_frames(path, [0, 5, 11, 11])
    assert sub.shape == (4, 32, 48, 3)
    if ext == "npy":
        assert np.array_equal(sub[1], frames[5])
    assert read_frames(path).shape[0] == 12


def test_video_io_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_frames(tmp_path / "nope.mp4")
