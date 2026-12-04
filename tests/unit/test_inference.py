"""triage.inference: engine (train/serve parity, target-box hand-over), re-scoring, alerts, live loop, and
the M10 gate scenario.

Everything runs on tiny synthetic clips (120 × 160 px, 10 fps). The pose backend is the pipeline-test
``blob_skeleton`` and the model the synthetic posture ``pose_logreg`` (``triage.inference.synthetic``),
except in the parity test (tiny random TimeSformer fusion model) and the optional real-YOLO test.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from triage.calibration import fit_calibration
from triage.capture import ArraySource
from triage.core.types import CLASS_NAMES, AlertStatus, ClipSegment, Prediction, TriageEvent
from triage.data.video_io import write_video
from triage.evaluation.metrics import predict_labels
from triage.inference import (
    AlertConfig,
    AlertManager,
    AlertStateError,
    DeploymentError,
    EngineConfig,
    InferenceEngine,
    LiveTriage,
    ModelBundle,
    Rescorer,
    check_deployment,
    load_bundle,
)
from triage.inference.engine import suggested_class
from triage.inference.latency import summarise
from triage.inference.synthetic import (
    BlobSkeletonBackend,
    make_deterioration_scene,
    posture_box_wh,
    posture_bundle,
    skeleton_from_box,
)
from triage.segmentation.detectors import ScriptedDetector
from triage.segmentation.synthetic_scene import truth_detections

FPS = 10.0
HW = (120, 160)
DOOR = [[0, 0], [0.25, 0], [0.25, 1], [0, 1]]


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    return posture_bundle(seed=0)


def _seg_cfg(**over):
    cfg = {
        "camera": "entry",
        "stride": 1,
        "buffer_s": 3.0,
        "motion": {"warmup_frames": 10, "hold_s": 1.0},
        "detector": {"name": "scripted"},
        "tracker": {"name": "bytetrack", "track_buffer_s": 1.0},
        "entry": {"polygon": DOOR, "min_track_frames": 3},
        "clip": {"length_s": 2.0, "pre_roll_s": 1.0, "format": "mp4"},
    }
    cfg.update(over)
    return cfg


def _pred(t, p_red, tau=0.9, camera="entry", track=1, clip=None, reason="rescore"):
    p = np.array([(1 - p_red) / 2, (1 - p_red) / 2, p_red])
    return Prediction(clip or f"c{t:g}", p, p, bool(p_red >= tau), tau, latency_ms=1.0, track_id=track,
                      meta={"camera": camera, "t_start": t - 2, "t_end": t, "reason": reason,
                       "suggested": "RED" if p_red >= 0.5 else "GREEN", "pipeline_test": True})  # fmt: skip


def _clip(tmp_path: Path, name: str, lyings: list[float], cxs: list[float], n: int = 20, box_of: int = 0):
    """Write a clip with people at fixed postures (+ sidecar boxes of person ``box_of``)."""
    frames = np.full((n, *HW, 3), 120, np.uint8)
    boxes = np.full((n, 4), np.nan, np.float32)
    for k, (f, cx) in enumerate(zip(lyings, cxs, strict=True)):
        w, h = posture_box_wh(f)
        xa, ya, xb, yb = int(cx - w / 2), int(100 - h), int(cx + w / 2), 100
        frames[:, ya:yb, xa:xb] = (40, 40, 150)
        if k == box_of:
            boxes[:] = [xa, ya, xb, yb]
    video = tmp_path / f"{name}.mp4"
    write_video(video, frames, FPS)
    sidecar = tmp_path / f"{name}.boxes.npz"
    np.savez_compressed(sidecar, boxes=boxes, frame_indices=np.arange(n), frame_hw=np.asarray(HW),
                        track_id=np.asarray(7), fps=np.asarray(FPS))  # fmt: skip
    return ClipSegment(name, 7, "entry", "synthetic", str(video), str(sidecar), 0, n, FPS, 0.0, n / FPS, 0)


# --- engine ----------------------------------------------------------------------------------------
def test_blob_skeleton_trunk_angle_follows_posture():
    from triage.pose.features import clip_features

    for f, lo, hi in ((0.0, 0, 5), (0.5, 35, 55), (1.0, 85, 90)):
        w, h = posture_box_wh(f)
        kp = skeleton_from_box(np.array([50, 100 - h, 50 + w, 100]))
        angle = clip_features(np.repeat(kp[None], 5, 0), fps=10)["trunk_angle_mean"]
        assert lo <= angle <= hi


def test_engine_prediction_fields_and_target_box_handover(bundle, tmp_path):
    """Two people in view: a lying patient and an upright bystander. The clip's tracked box decides
    whose pose is scored (ADR-018), and the decision rule is the evaluation's p_RED >= τ."""
    engine = InferenceEngine(bundle, EngineConfig(), pose_backend=BlobSkeletonBackend())
    on_patient = engine.predict(_clip(tmp_path, "a", [1.0, 0.0], [60, 120], box_of=0))
    on_bystander = engine.predict(_clip(tmp_path, "b", [1.0, 0.0], [60, 120], box_of=1))
    assert on_patient.p_red > 0.9 > 0.1 > on_bystander.p_red
    for p in (on_patient, on_bystander):
        assert p.alert == (p.p_red >= bundle.calibration.tau) and p.tau == bundle.calibration.tau
        assert np.isclose(p.calibrated_probs.sum(), 1) and np.isclose(p.probs.sum(), 1)
        assert p.track_id == 7 and p.meta["camera"] == "entry" and p.meta["pipeline_test"]
        assert p.meta["watermark"] == "PIPELINE TEST — NOT RESEARCH RESULTS"
        assert {"decode", "pose_detect", "pose_select", "pose_features", "model", "total"} <= set(
            p.meta["stage_ms"]
        )
        assert (
            p.latency_ms == pytest.approx(p.meta["stage_ms"]["total"], abs=1e-3)
            and p.meta["pose_detected_frac"] == 1.0
        )
        assert p.meta["pose_rate_hz"] == pytest.approx(10.0) and p.meta["flags"] == []
        assert p.meta["suggested"] == suggested_class(p.calibrated_probs, p.tau)
    assert on_patient.meta["suggested"] == "RED" and on_bystander.meta["suggested"] != "RED"


def test_suggested_class_is_the_evaluation_rule_not_the_argmax():
    """ADR-051: the class a nurse sees is the validated operating point. Each case is one where the argmax
    and the rule disagree; the rule must match ``evaluation.predict_labels`` exactly."""
    cases = [
        ([0.10, 0.20, 0.70], 0.80, "YELLOW"),  # argmax RED, but p_RED < τ: not flagged, so not shown as RED
        ([0.50, 0.20, 0.30], 0.25, "RED"),  # argmax GREEN, but p_RED ≥ τ: flagged, so shown as RED
    ]
    for probs, tau, want in cases:
        p = np.array(probs)
        assert suggested_class(p, tau) == want
        assert want == CLASS_NAMES[int(predict_labels(p[None], tau)[0])]
        assert CLASS_NAMES[int(np.argmax(p))] != want


def test_engine_without_tracked_box_falls_back_and_flags(bundle, tmp_path):
    seg = _clip(tmp_path, "c", [1.0], [80])
    Path(seg.boxes_path).unlink()
    p = InferenceEngine(bundle, pose_backend=BlobSkeletonBackend()).predict(seg)
    assert "no_target_box" in p.meta["flags"] and p.p_red > 0.9  # one person: iou_track finds them
    empty = _clip(tmp_path, "d", [], [])  # nobody in view: the score is kept, but flagged
    q = InferenceEngine(bundle, pose_backend=BlobSkeletonBackend()).predict(empty)
    assert {"no_target_box", "low_pose_coverage"} <= set(q.meta["flags"]) and q.meta[
        "pose_detected_frac"
    ] == 0


def test_engine_matches_training_data_path(tmp_path, rng):
    """Train/serve parity (ADR-045): for the same clip, the engine's model input equals what training
    builds from the pose cache (extract_clip + ClipDataset), video and pose."""
    import pandas as pd
    import torch

    from triage.models import build_model
    from triage.pose.cache import extract_clip, save_pose
    from triage.preprocess.temporal import build_sampler
    from triage.training.data import build_dataset

    model_cfg = {
        "name": "fusion_net",
        "backbone": {"name": "timesformer", "pretrained": None,
                     "config": {"image_size": 32, "patch_size": 16, "num_frames": 4, "hidden_size": 32,
                                "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 64}},
        "pose_encoder": {"hidden_dim": 16, "out_dim": 8},
        "pose_input": {"num_frames": 12},
    }  # fmt: skip
    torch.manual_seed(0)
    model = build_model(model_cfg).eval()
    cal = fit_calibration(
        rng.normal(size=(30, 3)), np.arange(30) % 3, ["val"] * 30, sources=["synthetic"] * 30
    )
    b = ModelBundle("tiny_fusion", model, cal, False, model_cfg)
    seg = _clip(tmp_path, "p", [0.6, 0.0], [60, 120], n=25, box_of=0)
    backend = BlobSkeletonBackend(batch=4)
    sampler_cfg = {"name": "fixed_rate", "target_fps": 15}
    engine = InferenceEngine(b, EngineConfig(device="cpu", pose_sampler=sampler_cfg), pose_backend=backend)
    prep = engine.prepare(seg)

    from triage.segmentation.clipper import load_clip_boxes

    boxes, _, _ = load_clip_boxes(seg.boxes_path)
    selection = {"strategy": "target_box", "target_box": boxes, "iou_thr": 0.3}
    seq, idx, fps = extract_clip(Path(seg.video_path), backend, build_sampler(sampler_cfg), selection, FPS)
    save_pose(tmp_path / "pose" / "p.npz", seq, idx, fps)
    man = pd.DataFrame([{"clip_id": "p", "patient_id": "x", "video_path": "p.mp4", "pose_path": "pose/p.npz",
                         "fps": FPS, "label": "RED", "split": "val"}])  # fmt: skip
    ds = build_dataset(man, tmp_path, "val", model, model_cfg=model_cfg)
    ref = ds[0]
    assert prep.sample is not None
    assert np.array_equal(prep.sample.video, ref.video)
    assert np.allclose(prep.sample.pose, ref.pose)
    pred = engine.predict(seg)
    assert np.isfinite(pred.meta["logits"]).all() and len(pred.meta["video_frame_indices"]) == 4
    g = pred.meta["video_geometry"]
    assert g["mode"] == "letterbox" and g["scale_x"] == pytest.approx(32 / 160)


def test_feature_parity_classical(bundle, tmp_path):
    """Classical models: the engine's features equal feature_table on the cached pose (same rate fix)."""
    import pandas as pd

    from triage.pose.cache import extract_clip, save_pose
    from triage.pose.features import CLIP_FEATURE_NAMES, feature_table
    from triage.preprocess.temporal import build_sampler

    seg = _clip(tmp_path, "f", [0.5], [80], n=30)
    backend = BlobSkeletonBackend()
    engine = InferenceEngine(bundle, EngineConfig(pose_sampler={"name": "fixed_rate", "target_fps": 5}),
                             pose_backend=backend)  # fmt: skip
    prep = engine.prepare(seg)
    rate5 = build_sampler({"name": "fixed_rate", "target_fps": 5})
    seq, idx, fps = extract_clip(Path(seg.video_path), backend, rate5, {"strategy": "iou_track"}, FPS)
    save_pose(tmp_path / "pose" / "f.npz", seq, idx, fps)
    ref = feature_table(pd.DataFrame([{"pose_path": "pose/f.npz", "fps": FPS}]), tmp_path)
    pd.testing.assert_frame_equal(prep.features[list(CLIP_FEATURE_NAMES)], ref.reset_index(drop=True))
    assert prep.meta["pose_rate_hz"] == pytest.approx(5.0)


def test_load_bundle_round_trip_and_deployment_guard(bundle, tmp_path):
    import joblib
    import pandas as pd
    from omegaconf import OmegaConf

    run = tmp_path / "run"
    run.mkdir()
    joblib.dump(bundle.model, run / "model.joblib")
    bundle.calibration.save(run / "calibration.json")
    OmegaConf.save(
        OmegaConf.create({"model": bundle.model_cfg, "data": {"source": "synthetic"}}), run / "config.yaml"
    )
    loaded = load_bundle(run)
    X = pd.DataFrame([{"trunk_angle_mean": 80.0, "lying_frac": 1.0}])
    assert np.allclose(loaded.model.predict_proba(X), bundle.model.predict_proba(X))
    assert loaded.calibration.tau == bundle.calibration.tau and loaded.classical and loaded.pipeline_test
    check_deployment(loaded, "synthetic")
    check_deployment(loaded, "mock_ed")
    with pytest.raises(DeploymentError):
        check_deployment(loaded, "pahs")
    loaded.calibration.sources = ["pahs"]
    check_deployment(loaded, "pahs")
    assert not loaded.pipeline_test


# --- re-scoring -----------------------------------------------------------------------------------
def test_rescorer_trend_window_overdue_and_bounds():
    r = Rescorer(interval_s=300, window_s=1800, overdue_factor=1.5, max_points=4, max_tracks=2)
    st = None
    for t, p in ((0, 0.6), (300, 0.2), (600, 0.3), (900, 0.5)):
        st = r.update(_pred(t, p))
    assert st is not None and len(st.points) == 4
    tr = r.trend(st)
    assert tr.baseline == pytest.approx(0.2) and tr.rise == pytest.approx(0.3) and tr.n == 4  # min, not first
    st = r.update(
        _pred(2900, 0.5)
    )  # 0.2 and 0.3 are now outside the 30 min window; only 0.5 at 900 s… out too
    assert r.trend(st).n == 1 and r.trend(st).rise == 0
    assert len(st.points) == 4  # bounded
    assert r.overdue(2900 + 449) == [] and [s.key for s in r.overdue(2900 + 451)] == ["entry:1"]
    assert r.overdue(9999) == []  # reported once
    r.update(_pred(3500, 0.1))
    assert not r.tracks["entry:1"].overdue
    with pytest.raises(ValueError, match="older"):
        r.update(_pred(10, 0.1))
    r.update(_pred(1, 0.1, track=2))
    r.update(_pred(1, 0.1, track=3))  # third track evicts the least recently scored
    assert list(r.tracks) == ["entry:2", "entry:3"] and r.evicted == 1
    assert r.queue()[0]["key"] in {"entry:2", "entry:3"}


# --- alerts ---------------------------------------------------------------------------------------
def _feed(r: Rescorer, am: AlertManager, t, p, track=1):
    pred = _pred(t, p, track=track)
    st = r.update(pred)
    return am.evaluate(st, r.trend(st), pred)


def test_alert_lifecycle_needs_a_named_nurse():
    events: list[TriageEvent] = []
    r, am = Rescorer(), AlertManager(AlertConfig(trend_delta=0.15), on_event=events.append)
    assert _feed(r, am, 0, 0.10).action == "none"
    d = _feed(r, am, 300, 0.40)  # rise 0.30 below τ → trend prompt
    assert d.action == "created" and d.rule == "rising_trend" and d.alert.status is AlertStatus.PENDING
    first_id = d.alert.alert_id
    d = _feed(r, am, 600, 0.95)  # crosses τ → same card escalates
    assert d.action == "escalated" and d.alert.alert_id == first_id and d.alert.kind == "red_threshold"
    d = _feed(r, am, 900, 0.05)  # improves: the alert stays pending; only a nurse resolves it
    assert d.action == "updated" and am.pending()[0].alert_id == first_id and len(am.alerts) == 1
    with pytest.raises(ValueError, match="named nurse"):
        am.acknowledge(first_id, "  ", "confirm")
    with pytest.raises(ValueError):
        am.acknowledge(first_id, "N17", "ignore")
    a = am.acknowledge(first_id, "N17", "confirm", note="seen", nurse_category="red")
    assert a.status is AlertStatus.CONFIRMED and a.nurse_id == "N17" and a.nurse_category == "RED"
    assert a.decided_t == 900 and am.pending() == []
    with pytest.raises(AlertStateError, match="already confirmed"):
        am.acknowledge(first_id, "N18", "dismiss")
    d = _feed(r, am, 1200, 0.97)  # confirmed patient: equal rule is suppressed, with the reason logged
    assert d.action == "suppressed" and "already confirmed" in d.reason
    kinds = [e.kind for e in events]
    assert kinds == [
        "alert_created",
        "alert_escalated",
        "alert_updated",
        "alert_confirmed",
        "alert_suppressed",
    ]
    assert all(e.track_id == 1 and e.camera == "entry" for e in events)


def test_dismissal_cooldown_and_clear_worsening():
    cfg = AlertConfig(trend_delta=0.15, dismiss_cooldown_s=1800, escalation_margin=0.10)
    r, am = Rescorer(window_s=7200), AlertManager(cfg)
    _feed(r, am, 0, 0.10)
    a = _feed(r, am, 300, 0.40).alert
    am.acknowledge(a.alert_id, "N1", "dismiss")
    assert _feed(r, am, 600, 0.45).action == "suppressed"  # same rule, within cooldown, not clearly worse
    d = _feed(r, am, 900, 0.52)  # ≥ 0.40 + 0.10: clearly worse → alerts despite the cooldown
    assert d.action == "created" and d.rule == "rising_trend"
    am.acknowledge(d.alert.alert_id, "N1", "dismiss")
    assert _feed(r, am, 1200, 0.55).action == "suppressed"
    assert _feed(r, am, 1500, 0.95).action == "created"  # stronger rule (RED) is never held back
    r2, am2 = Rescorer(window_s=7200), AlertManager(cfg)
    _feed(r2, am2, 0, 0.10)
    am2.acknowledge(_feed(r2, am2, 300, 0.40).alert.alert_id, "N2", "dismiss")
    assert _feed(r2, am2, 300 + 1801, 0.42).action == "created"  # cooldown over


def test_unknown_alert_and_config_validation():
    with pytest.raises(AlertStateError):
        AlertManager().acknowledge("nope", "N1", "confirm")
    with pytest.raises(ValueError):
        AlertConfig(trend_delta=0)
    with pytest.raises(ValueError):
        Rescorer(interval_s=0)


def test_latency_summary():
    s = summarise([{"total": float(v), "model": 1.0} for v in range(1, 101)])
    assert s["total"]["n"] == 100 and s["total"]["p50"] == pytest.approx(50.5)
    assert s["total"]["p95"] == pytest.approx(95.05) and s["total"]["max"] == 100 and s["model"]["mean"] == 1


# --- live loop and the M10 gate -------------------------------------------------------------------
def _live(bundle, tmp_path, scene, rng, *, threaded):
    boxes, scores = truth_detections(scene, rng, jitter_px=0.5)
    cfg = {"engine": {"device": "cpu", "pose_backend": {"name": "blob_skeleton"}},
           "rescore": {"interval_s": 3.0, "window_s": 60.0},
           "live": {"threaded": threaded, "queue_size": 2}}  # fmt: skip
    live = LiveTriage.from_config(bundle, cfg, out_dir=tmp_path)
    res = live.run(ArraySource(scene.frames, FPS, start_time="2026-12-04T09:00:00+05:45"), _seg_cfg(),
                   "synthetic", detector=ScriptedDetector(boxes, scores))  # fmt: skip
    return live, res


def test_gate_deteriorating_track_triggers_rescore_alert_that_waits_for_a_nurse(bundle, tmp_path, rng):
    """M10 gate: a person walks in, stands, then slowly slumps to lying. Re-score clips of the same
    track are scored as they are cut; the rise raises one alert, which escalates to RED and stays
    pending, through the end of the stream, until a named nurse confirms it."""
    scene = make_deterioration_scene(330, fps=FPS, slump=(100, 220))
    live, res = _live(bundle, tmp_path, scene, rng, threaded=True)
    seg_counts = res.summary["segmentation"]["counts"]
    preds = sorted(res.predictions, key=lambda p: p.meta["t_end"])
    assert seg_counts["arrivals"] == 1 and seg_counts["rescore_clips"] >= 8
    assert len(preds) == seg_counts["clips"] == res.summary["clips_scored"]  # threaded: no clip dropped
    assert {p.track_id for p in preds} == {1} and preds[0].meta["reason"] == "entry"
    assert all(p.meta["reason"] == "rescore" for p in preds[1:])
    p_red = np.array([p.p_red for p in preds])
    tau = bundle.calibration.tau
    assert p_red[:3].max() < 0.05 and p_red[-1] >= tau  # upright at first, lying at the end
    first_red = int(np.argmax(p_red >= tau))
    assert (p_red[:first_red] < tau).all()

    (alert,) = res.alerts  # one card for this patient
    assert alert.status is AlertStatus.PENDING and alert.kind == "red_threshold" and alert.nurse_id is None
    assert alert.created_t <= preds[first_red].meta["t_end"]  # raised no later than the first RED clip
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    kinds = [e["kind"] for e in events]
    assert kinds.count("prediction") == len(preds) and kinds.count("alert_created") == 1
    assert "alert_confirmed" not in kinds and "alert_dismissed" not in kinds  # nothing auto-resolved
    with pytest.raises(ValueError):
        live.acknowledge(alert.alert_id, "", "confirm")
    live.acknowledge(alert.alert_id, "N07", "confirm")
    assert alert.status is AlertStatus.CONFIRMED
    last = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-1])
    assert last["kind"] == "alert_confirmed" and last["detail"]["nurse_id"] == "N07"

    # latency measured for every clip, written with the predictions
    lat = res.summary["latency_ms"]
    assert lat["total"]["n"] == len(preds) and lat["clip_ready_to_prediction"]["p95"] > 0
    rows = (tmp_path / "predictions.csv").read_text().splitlines()
    assert len(rows) == len(preds) + 1 and rows[0].startswith("clip_id,camera,track_id")
    saved = json.loads((tmp_path / "live.json").read_text())
    assert saved["watermark"] == "PIPELINE TEST — NOT RESEARCH RESULTS" and saved["pending_alerts"] == 1


def test_stable_track_is_rescored_without_alerts(bundle, tmp_path, rng):
    """Control: the same scene without the slump gives re-score clips and no alert."""
    scene = make_deterioration_scene(200, fps=FPS, slump=None)
    _, res = _live(bundle, tmp_path, scene, rng, threaded=False)
    assert res.summary["segmentation"]["counts"]["rescore_clips"] >= 4
    assert res.alerts == [] and max(p.p_red for p in res.predictions) < 0.05


def test_live_refuses_pipeline_test_model_on_pahs_stream(bundle, tmp_path):
    live = LiveTriage.from_config(bundle, {"engine": {"pose_backend": {"name": "blob_skeleton"}}},
                                  out_dir=tmp_path)  # fmt: skip
    scene = make_deterioration_scene(30, slump=None)
    with pytest.raises(DeploymentError):
        live.run(ArraySource(scene.frames, FPS), _seg_cfg(), "pahs", detector=ScriptedDetector([], []))
    assert not (tmp_path / "segments").exists()  # refused before anything was written


def test_rescore_overdue_when_the_track_leaves_view(bundle, tmp_path, rng):
    scene = make_deterioration_scene(260, fps=FPS, slump=None)
    scene.frames[90:] = scene.frames[5]  # the person disappears at frame 90 (empty room afterwards)
    scene.truth_boxes[0][90:] = np.nan
    live, res = _live(bundle, tmp_path, scene, rng, threaded=False)
    kinds = [json.loads(x)["kind"] for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert kinds.count("rescore_overdue") == 1 and res.summary["tracks"][0]["overdue"]


def test_classical_inference_does_not_import_torch():
    code = (
        "import sys; from triage.inference import InferenceEngine, EngineConfig; "
        "from triage.inference.synthetic import posture_bundle, BlobSkeletonBackend; "
        "InferenceEngine(posture_bundle(n_per_class=5), EngineConfig(), BlobSkeletonBackend()); "
        "assert 'torch' not in sys.modules, 'torch imported'"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]


WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "yolov8n-pose.pt"


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="weights/yolov8n-pose.pt not downloaded")
def test_engine_with_real_yolo_backend(bundle, tmp_path):
    """Plumbing with the real detector (it finds no person in painted boxes: the clip is flagged)."""
    cfg = EngineConfig.from_cfg({"pose_config": "yolov8n", "device": "cpu"})
    cfg.pose_backend = {**(cfg.pose_backend or {}), "device": "cpu", "batch": 4}
    p = InferenceEngine(bundle, cfg).predict(_clip(tmp_path, "y", [0.0], [80], n=12))
    assert p.meta["stage_ms"]["pose_detect"] > 0 and "low_pose_coverage" in p.meta["flags"]
