"""Real YOLOv8-pose on real photos (bundled with ultralytics). Skipped if weights are absent."""

import os

import cv2
import numpy as np
import pytest

from triage.core.paths import PROJECT_ROOT

WEIGHTS = PROJECT_ROOT / "weights" / "yolov8n-pose.pt"
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not WEIGHTS.is_file(), reason="weights/yolov8n-pose.pt not downloaded"),
]


@pytest.fixture(scope="module")
def backend():
    from triage.pose import build_backend

    return build_backend({"name": "yolo", "weights": str(WEIGHTS), "device": "cpu", "batch": 4})


def _asset(name):
    import ultralytics

    img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", name))
    return img[..., ::-1].copy()  # RGB


def test_real_detection_shapes_and_rgb_handling(backend):
    rgb = _asset("bus.jpg")
    dets = backend.detect(rgb[None])[0]
    assert len(dets) >= 3
    for d in dets:
        assert d.keypoints.shape == (17, 3)
        assert d.box[2] <= rgb.shape[1] + 1 and d.box[3] <= rgb.shape[0] + 1
    # the backend converts RGB->BGR itself: feeding it a channel-swapped image gives different scores
    swapped = backend.detect(rgb[None, ..., ::-1].copy())[0]
    assert [round(d.score, 4) for d in dets] != [round(d.score, 4) for d in swapped]


def test_real_extraction_from_video_file(backend, tmp_path):
    from triage.data.video_io import write_video
    from triage.pose.cache import extract_clip
    from triage.pose.features import sequence_features
    from triage.preprocess.temporal import FixedRateSampler

    frames = np.repeat(_asset("zidane.jpg")[None], 6, axis=0)
    write_video(tmp_path / "v.mp4", frames, fps=30)
    seq, idx, fps = extract_clip(tmp_path / "v.mp4", backend, FixedRateSampler(15), {"strategy": "iou_track"})
    assert seq.keypoints.shape == (3, 17, 3) and seq.detected.all() and fps == pytest.approx(30)
    out = sequence_features(seq, fps=15)
    assert out["flat"].shape == (3, 51) and np.isfinite(out["flat"]).all()


def test_describe_records_weights_hash(backend):
    d = backend.describe()
    assert d["weights_sha256"] == "c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212"
    assert d["device"] == "cpu"


def test_missing_weights_fail_loudly(tmp_path):
    from triage.pose import build_backend

    with pytest.raises(FileNotFoundError, match="allow_download"):
        build_backend({"name": "yolo", "weights": str(tmp_path / "none.pt")})
