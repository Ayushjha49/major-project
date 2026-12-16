from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pipeline_viewer import WEB_DIR
from pipeline_viewer.observe import RecordingDetector, replay_tracks
from pipeline_viewer.sources import discover
from pipeline_viewer.zones import (
    WHOLE_FRAME,
    auto_zone,
    load_zone_file,
    pixels_to_normalized,
    save_zone_file,
)
from triage.inference.engine import WATERMARK

METRIC_WORDS = re.compile(
    r"\b(auroc|auc|accuracy|sensitivity|specificity|f1|ece|brier|kappa|ppv|npv)\b", re.I
)


def _doc(viewer_out: dict[str, Any], clip_id: str) -> dict[str, Any]:
    return json.loads((viewer_out["out"] / clip_id / "stages.json").read_text())


def _blocks(doc: dict[str, Any], stage: int, kind: str) -> list[dict[str, Any]]:
    return [b for b in doc["stages"][stage - 1]["blocks"] if b["type"] == kind]


def test_all_clips_processed_with_ten_stages(viewer_out):
    assert all(e["ok"] for e in viewer_out["entries"]), viewer_out["entries"]
    for cid in viewer_out["ids"]:
        doc = _doc(viewer_out, cid)
        assert [s["id"] for s in doc["stages"]] == list(range(1, 11))
        for s in doc["stages"]:
            assert s["title"] and s["caption"] and s["blocks"]


def test_watermark_on_every_screen(viewer_out):
    index = json.loads((viewer_out["out"] / "index.json").read_text())
    assert WATERMARK in index["watermark"] and "demo" in index["watermark"]
    for cid in viewer_out["ids"]:
        assert WATERMARK in _doc(viewer_out, cid)["watermark"]
    html = (WEB_DIR / "index.html").read_text()
    assert "PIPELINE TEST — NOT RESEARCH RESULTS / demo" in html


def test_replay_matches_real_segmenter(viewer_out):
    doc = _doc(viewer_out, "synthetic_3_two_people")
    c = doc["checks"]
    assert c["replay_matches_segmenter"] and c["detector_calls_identical_in_both_passes"]
    assert c["replay_arrival_frame"] is not None
    assert c["replay_arrival_frame"] == c["segmenter_entry_frame"]
    rows = _blocks(doc, 4, "table")[0]["rows"]  # one person already inside, one arrival
    assert sorted(r[3] for r in rows) == ["no", "yes"]


def test_model_input_shapes(viewer_out):
    doc = _doc(viewer_out, "synthetic_3_two_people")
    shapes = [t["shape"] for t in _blocks(doc, 10, "tensors")[0]["items"]]
    assert shapes[0] == [8, 3, 224, 224]
    assert shapes[1] == [75, 17, 3]
    assert shapes[2] == [1, 2]
    probs = _blocks(doc, 10, "probs")[0]
    assert probs["suggested"] in ("GREEN", "YELLOW", "RED")
    assert abs(sum(probs["values"]) - 1) < 1e-6
    assert len(_blocks(doc, 7, "images")[0]["items"]) == 8


def test_no_performance_metrics_anywhere(viewer_out):
    for p in viewer_out["out"].rglob("*.json"):
        text = p.read_text()
        assert not METRIC_WORDS.search(text), (p, METRIC_WORDS.search(text))


def test_images_exist_and_no_unblurred_video_left(viewer_out):
    out: Path = viewer_out["out"]
    for cid in viewer_out["ids"]:
        doc = _doc(viewer_out, cid)
        assert doc["faces_blurred"] is True and doc["blur_stats"]["frames"] > 0
        for s in doc["stages"]:
            for b in s["blocks"]:
                for it in b.get("items", []) if b["type"] == "images" else []:
                    assert (out / cid / it["src"]).is_file(), it["src"]
    assert not list(out.rglob("*.mp4")), "cut clips (model input, unblurred) must be deleted"
    assert not list(out.rglob("_pass1")), "pass-1 scratch folder must be deleted"


def test_empty_scene_says_no_clip(viewer_out):
    doc = _doc(viewer_out, "t_empty")
    for sid in range(5, 11):
        texts = _blocks(doc, sid, "text")
        assert texts and texts[0]["tone"] == "warn"


def test_no_arrival_uses_labelled_fallback(viewer_out):
    doc = _doc(viewer_out, "t_inside")
    texts = [b["text"] for b in _blocks(doc, 5, "text")]
    assert any("would NOT have cut a clip" in t for t in texts)
    assert _blocks(doc, 10, "tensors")  # later stages still shown, from the fallback clip


def test_discover_falls_back_to_synthetic(tmp_path):
    clips, synthetic = discover(tmp_path)
    assert synthetic and len(clips) == 3 and {c.source for c in clips} == {"synthetic"}
    (tmp_path / "01_walk.mp4").write_bytes(b"")  # a sample clip present → no fallback
    clips, synthetic = discover(tmp_path)
    assert not synthetic and clips[0].source == "mock_ed" and clips[0].zone is None


# --- zones -------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("box", "edge"),
    [
        ((0, 40, 10, 100), "left"),
        ((150, 40, 160, 100), "right"),
        ((70, 60, 90, 119), "bottom"),
        ((70, 0, 90, 5), "top"),
    ],
)
def test_auto_zone_picks_nearest_edge_and_contains_anchor(box, edge):
    from triage.segmentation.entry import EntryZone

    z = auto_zone(np.array(box, float), (120, 160), band=0.3)
    assert z["edge"] == edge
    assert EntryZone(polygon=z["polygon"]).contains(np.array(box, float), (120, 160))


def test_auto_zone_widens_when_anchor_is_far_from_edges():
    z = auto_zone(np.array([60, 20, 100, 60], float), (120, 160), band=0.3)
    assert z["width"] > 0.3


def test_zone_file_roundtrip(tmp_path):
    pts = pixels_to_normalized([(0, 0), (64, 0), (64, 120), (-5, 130)], 160, 120)
    assert pts[3] == [0.0, 1.0]  # clipped to the frame
    p = tmp_path / "clip.yaml"
    save_zone_file(p, pts, "clip.mp4")
    assert load_zone_file(p) == [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0]]
    assert load_zone_file(tmp_path / "missing.yaml") is None


def test_invalid_zone_rejected(tmp_path):
    with pytest.raises(ValueError):
        save_zone_file(tmp_path / "bad.yaml", [[0, 0], [1, 1]], "x.mp4")
    (tmp_path / "bad2.yaml").write_text("entry_polygon: [[0, 0], [2, 0], [2, 1]]\n")
    with pytest.raises(ValueError):
        load_zone_file(tmp_path / "bad2.yaml")


# --- observe -----------------------------------------------------------------------------------
def test_replay_equals_segmenter_on_scripted_truth(tmp_path, rng):
    """The replay of recorded detections gives the same arrival as the real Segmenter."""
    from triage.capture.sources import ArraySource
    from triage.core.config import load_group_config
    from triage.segmentation.detectors import ScriptedDetector
    from triage.segmentation.pipeline import Segmenter
    from triage.segmentation.synthetic_scene import ScenePerson, make_entrance_scene, truth_detections

    cfg = load_group_config("segmentation", "synthetic")
    scene = make_entrance_scene(60, [ScenePerson(12, -14, 100, 2.0)], seed=7)
    boxes, scores = truth_detections(scene, rng, jitter_px=0.5)
    det = RecordingDetector(ScriptedDetector(boxes, scores))
    res = Segmenter(cfg, detector=det).run(
        ArraySource(scene.frames, scene.fps), tmp_path, data_source="synthetic"
    )
    rep = replay_tracks(det.calls, 60, scene.fps, cfg, (120, 160), cfg["entry"]["polygon"])
    assert len(res.segments) == 1
    assert [r.start_frame for r in rep.arrivals()] == [res.segments[0].entry_frame]
    whole = replay_tracks(det.calls, 60, scene.fps, cfg, (120, 160), WHOLE_FRAME)
    assert len(whole.arrivals()) == 1
