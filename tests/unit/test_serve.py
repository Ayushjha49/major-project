"""triage.serve: audit store (append-only, hash chain, one source per file), stream clock, WebSocket hub,
the overdue timer (M10 open item), nurse acknowledgement over HTTP, restart with pending alerts, and the
M11 gate scenario.

Everything runs on tiny synthetic clips (120 × 160 px, 10 fps) with the pipeline-test posture model and
blob-skeleton pose backend from ``triage.inference.synthetic``.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from triage.capture import ArraySource
from triage.core.types import Prediction, TriageEvent
from triage.inference import DeploymentError, LiveTriage, ModelBundle
from triage.inference.synthetic import make_deterioration_scene, posture_bundle
from triage.segmentation.detectors import ScriptedDetector
from triage.segmentation.synthetic_scene import truth_detections
from triage.serve import AuditSourceError, AuditStore, ClockedSource, Hub, StreamClock, TriageService
from triage.serve.app import create_app
from triage.serve.hub import Client

FPS = 10.0
DOOR = [[0, 0], [0.25, 0], [0.25, 1], [0, 1]]
WATERMARK = "PIPELINE TEST — NOT RESEARCH RESULTS"
CONTRACT = Path(__file__).resolve().parents[2] / "dashboard" / "src" / "api" / "contract.json"
SEG_CFG = {
    "camera": "entry", "stride": 1, "buffer_s": 3.0, "motion": {"warmup_frames": 10, "hold_s": 1.0},
    "detector": {"name": "scripted"}, "tracker": {"name": "bytetrack", "track_buffer_s": 1.0},
    "entry": {"polygon": DOOR, "min_track_frames": 3},
    "clip": {"length_s": 2.0, "pre_roll_s": 1.0, "format": "mp4"},
}  # fmt: skip


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    return posture_bundle(seed=0)


def _live(bundle, out: Path, threaded: bool = False) -> LiveTriage:
    cfg = {"engine": {"device": "cpu", "pose_backend": {"name": "blob_skeleton"}},
           "rescore": {"interval_s": 3.0, "window_s": 60.0},
           "live": {"threaded": threaded, "queue_size": 2}}  # fmt: skip
    return LiveTriage.from_config(bundle, cfg, out_dir=out)


def _pred(t: float, p_red: float, tau: float = 0.9, track: int = 1) -> Prediction:
    p = np.array([(1 - p_red) / 2, (1 - p_red) / 2, p_red])
    return Prediction(f"c{track}-{t:g}", p, p, bool(p_red >= tau), tau, latency_ms=1.0, track_id=track,
                      meta={"camera": "entry", "t_start": t - 2, "t_end": t, "reason": "rescore",
                            "suggested": "RED" if p_red >= 0.5 else "GREEN",
                            "pipeline_test": True})  # fmt: skip


def _score(live: LiveTriage, t: float, p_red: float, track: int = 1) -> None:
    """Feed a controlled score through re-scoring and alerts (what ``LiveTriage.process`` does after
    the engine), so alert paths can be tested without decoding clips."""
    pred = _pred(t, p_red, track=track)
    with live._lock:
        st = live.rescorer.update(pred)
        live._record(TriageEvent("prediction", t, "w", "entry", track, pred.clip_id, None, {"p_red": p_red}))
        live.alerts.evaluate(st, live.rescorer.trend(st), pred)


def _ev(i: int) -> TriageEvent:
    return TriageEvent("prediction", float(i), "2026-12-04T09:00:00+05:45", "entry", 1, f"c{i}", None,
                       {"p_red": 0.1 * i, "flags": ["a"], "nested": {"x": i}})  # fmt: skip


def _wait(cond, timeout: float = 10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


# --- audit store ----------------------------------------------------------------------------------
def test_store_is_append_only_and_hash_chained(tmp_path):
    store = AuditStore(tmp_path / "audit.sqlite", "synthetic")
    store.start_session("s1", "2026-12-04T09:00", True, WATERMARK, {"model": "x"})
    seqs = [store.append("s1", _ev(i)) for i in range(5)]
    assert seqs == [1, 2, 3, 4, 5] and store.last_seq() == 5
    assert [e["seq"] for e in store.events(after=2, limit=2)] == [3, 4]
    assert store.events(after=0, limit=1)[0]["detail"] == {"p_red": 0.0, "flags": ["a"], "nested": {"x": 0}}
    v = store.verify_chain()
    assert v["ok"] and v["checked"] == 5
    store.close()

    raw = sqlite3.connect(tmp_path / "audit.sqlite")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        raw.execute("UPDATE events SET detail='{}' WHERE seq=3")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        raw.execute("DELETE FROM events WHERE seq=5")
    # someone with file access drops the guard and edits a row: the chain shows where
    raw.execute("DROP TRIGGER events_no_update")
    raw.execute("""UPDATE events SET detail='{"p_red": 0.0}' WHERE seq=3""")
    raw.commit()
    raw.close()
    store = AuditStore(tmp_path / "audit.sqlite", "synthetic")
    v = store.verify_chain()
    assert not v["ok"] and v["first_bad_seq"] == 3
    store.append("s1", _ev(9))  # reopening continues the chain from the stored last hash
    assert store.last_seq() == 6
    store.close()


def test_store_refuses_to_mix_data_sources(tmp_path):
    AuditStore(tmp_path / "a.sqlite", "synthetic").close()
    with pytest.raises(AuditSourceError):
        AuditStore(tmp_path / "a.sqlite", "mock_ed")
    AuditStore(tmp_path / "a.sqlite", "synthetic").close()  # same source is fine


# --- clock and hub --------------------------------------------------------------------------------
def test_stream_clock_keeps_running_when_frames_stop():
    now = [100.0]
    clock = StreamClock(monotonic=lambda: now[0])
    assert clock.now() is None
    clock.tick(12.0)
    now[0] += 5.0  # no frame for 5 s (stalled camera): stream time still advances
    assert clock.now() == pytest.approx(17.0)
    clock.tick(13.0)
    assert clock.now() == pytest.approx(13.0)


def test_clocked_source_ticks_paces_and_stops():
    frames = np.zeros((10, 8, 8, 3), np.uint8)
    clock = StreamClock()
    t0 = time.monotonic()
    got = [f.index for f in ClockedSource(ArraySource(frames, 50.0), clock, realtime=True)]
    assert got == list(range(10)) and time.monotonic() - t0 >= 0.17  # 10 frames at 50 fps: t of last = 0.18
    assert clock.now() is not None and clock.now() >= 0.18
    stop = threading.Event()
    src = ClockedSource(ArraySource(frames, 50.0), StreamClock(), stop)
    out = []
    for f in src:
        out.append(f.index)
        if f.index == 3:
            stop.set()
    assert out == [0, 1, 2, 3]


def test_hub_slow_client_gets_a_gap_not_unbounded_memory():
    async def run() -> tuple[list[dict], int]:
        hub = Hub(max_queue=3)
        hub.bind(asyncio.get_running_loop())
        c = hub.connect(last_seq=0)
        for seq in range(1, 11):
            hub.publish({"type": "event", "seq": seq})
        await asyncio.sleep(0.05)
        msgs = []
        while not c.queue.empty():
            msgs.append(c.queue.get_nowait())
        return msgs, c.queue.maxsize

    msgs, maxsize = asyncio.run(run())
    assert len(msgs) <= maxsize and msgs[0]["type"] == "gap"
    after = msgs[0]["after_seq"]
    assert after >= 1 and all(m["seq"] > after for m in msgs[1:])  # resume over REST from after_seq


# --- service: overdue timer, acknowledgement, restart --------------------------------------------
def test_overdue_timer_reports_a_quiet_track_once(bundle, tmp_path):
    """M10 open item: with no clip arriving, the timer alone reports the overdue re-score, once."""
    now = [0.0]
    clock = StreamClock(monotonic=lambda: now[0])
    svc = TriageService(_live(bundle, tmp_path), "synthetic", overdue_check_s=0.02, clock=clock)
    _score(svc.live, 2.0, 0.01)
    clock.tick(2.0)
    svc.start()
    time.sleep(0.1)
    assert svc.store.count("rescore_overdue") == 0  # 0 s since the score: not overdue
    now[0] = 10.0  # 10 s with no frame and no clip (limit 1.5 × 3 s = 4.5 s)
    assert _wait(lambda: svc.store.count("rescore_overdue") == 1)
    checks = svc.overdue_checks
    assert _wait(lambda: svc.overdue_checks >= checks + 3)
    assert svc.store.count("rescore_overdue") == 1  # reported once, not at every tick
    ev = svc.store.events(kind="rescore_overdue")[0]
    assert ev["t"] == pytest.approx(12.0) and ev["detail"]["last_t"] == 2.0
    assert svc.queue()[0]["overdue"] is True
    svc.stop()
    assert svc.timer_error is None


def test_ack_over_http_needs_a_named_nurse_and_is_audited(bundle, tmp_path):
    svc = TriageService(_live(bundle, tmp_path), "synthetic", overdue_check_s=60)
    with TestClient(create_app(svc)) as client:
        _score(svc.live, 2.0, 0.95)  # ≥ τ 0.9: one red_threshold card
        _score(svc.live, 5.0, 0.30)  # the score falls: the card stays pending
        items = client.get("/alerts", params={"status": "pending"}).json()["items"]
        assert len(items) == 1 and items[0]["kind"] == "red_threshold" and items[0]["status"] == "pending"
        aid = items[0]["alert_id"]
        url = f"/alerts/{aid}/ack"
        assert client.post(url, json={"nurse_id": "", "decision": "confirm"}).status_code == 422
        assert client.post(url, json={"nurse_id": "  ", "decision": "confirm"}).status_code == 422
        assert client.post(url, json={"nurse_id": "N07", "decision": "maybe"}).status_code == 422
        assert (
            client.post("/alerts/nope/ack", json={"nurse_id": "N07", "decision": "confirm"}).status_code
            == 404
        )
        r = client.post(url, json={"nurse_id": "N07", "decision": "confirm", "nurse_category": "RED",
                                   "note": "seen"})  # fmt: skip
        assert r.status_code == 200
        body = r.json()
        assert body["watermark"] == WATERMARK and body["alert"]["status"] == "confirmed"
        assert body["alert"]["nurse_id"] == "N07" and body["alert"]["nurse_category"] == "RED"
        again = client.post(url, json={"nurse_id": "N08", "decision": "dismiss"})
        assert again.status_code == 409

        card = client.get(f"/alerts/{aid}").json()
        kinds = [e["kind"] for e in card["events"]]
        assert kinds == ["alert_created", "alert_updated", "alert_confirmed"]
        assert card["events"][-1]["detail"]["nurse_id"] == "N07"
        assert client.get("/alerts", params={"status": "pending"}).json()["items"] == []
        health = client.get("/health").json()
        assert health["watermark"] == WATERMARK and health["pending_alerts"] == 0
        assert health["model"]["tau"] == bundle.calibration.tau
        assert client.get("/audit/verify").json()["ok"] is True
        assert client.get("/events", params={"limit": 501}).status_code == 422  # bounded pages


def test_pending_alert_survives_a_restart_and_waits_for_a_nurse(bundle, tmp_path):
    svc1 = TriageService(_live(bundle, tmp_path), "synthetic", overdue_check_s=60)
    _score(svc1.live, 2.0, 0.97)
    first = svc1.session_id
    svc1.stop()  # server stops (or crashes) while the alert is pending

    time.sleep(1.1)  # distinct session id timestamp
    svc2 = TriageService(_live(bundle, tmp_path), "synthetic", overdue_check_s=60)
    with TestClient(create_app(svc2)) as client:
        (card,) = client.get("/alerts", params={"status": "pending"}).json()["items"]
        assert card["session_id"] == first != svc2.session_id
        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello" and [a["alert_id"] for a in hello["pending_alerts"]] == [
                card["alert_id"]
            ]
        r = client.post(f"/alerts/{card['alert_id']}/ack", json={"nurse_id": "N02", "decision": "dismiss"})
        assert r.status_code == 200 and r.json()["session_id"] == first
        ev = client.get("/events", params={"kind": "alert_dismissed"}).json()["items"][0]
        assert ev["session_id"] == svc2.session_id and ev["detail"]["previous_session"] == first
        assert client.post(f"/alerts/{card['alert_id']}/ack",
                           json={"nurse_id": "N02", "decision": "dismiss"}).status_code == 409  # fmt: skip
        assert len(client.get("/sessions").json()["items"]) == 2
        assert client.get("/audit/verify").json()["ok"] is True


def test_service_refuses_pipeline_test_model_on_pahs(bundle, tmp_path):
    with pytest.raises(DeploymentError):
        TriageService(_live(bundle, tmp_path), "pahs")
    assert not (tmp_path / "audit.sqlite").exists()  # refused before anything was written


# --- M12 dashboard -------------------------------------------------------------------------------
def _has(obj: dict, shape: str, contract: dict) -> None:
    missing = [k for k in contract[shape] if k not in obj]
    assert not missing, f"{shape}: the dashboard reads {missing}, which the server no longer sends"


def test_dashboard_contract_matches_the_server(bundle, tmp_path):
    """Every field the M12 dashboard reads (dashboard/src/api/contract.json, also checked in the browser)
    is in what the server sends: REST, acknowledgement and WebSocket messages. Queue rows carry the
    suggested class at τ (ADR-051) and the calibrated probabilities."""
    c = json.loads(CONTRACT.read_text())
    svc = TriageService(_live(bundle, tmp_path), "synthetic", overdue_check_s=60)
    with TestClient(create_app(svc)) as client:
        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            _score(svc.live, 2.0, 0.95)  # one red_threshold card
            msgs = [ws.receive_json() for _ in range(2)]  # prediction, alert_created
        _has(hello, "ws_hello", c)
        for m in msgs:
            _has(m, "ws_event", c)
            _has(m["event"], "ws_event.event", c)
        created = next(m for m in msgs if m["event"]["kind"] == "alert_created")
        _has(created["alert"], "alert", c)

        health = client.get("/health").json()
        for shape, obj in [("health", health), ("health.model", health["model"]),
                           ("health.pipeline", health["pipeline"]),
                           ("health.overdue_timer", health["overdue_timer"])]:  # fmt: skip
            _has(obj, shape, c)
        queue = client.get("/queue").json()
        _has(queue, "list", c)
        (row,) = queue["items"]
        _has(row, "queue_item", c)
        assert row["suggested"] == "RED" and row["flag"] is True
        assert row["probs"]["RED"] == pytest.approx(0.95) and sum(row["probs"].values()) == pytest.approx(1)
        (card,) = client.get("/alerts", params={"status": "pending"}).json()["items"]
        _has(card, "alert", c)
        _has(card, "alert_item", c)
        _has(client.get(f"/alerts/{card['alert_id']}").json(), "ack_response", c)
        r = client.post(f"/alerts/{card['alert_id']}/ack", json={"nurse_id": "N07", "decision": "dismiss"})
        _has(r.json(), "ack_response", c)
    svc.stop()

    async def overflow() -> dict:  # the hub's own gap message, from a client that fell behind
        slow = Client(max_queue=2)
        for seq in (1, 2, 3):
            slow.offer({"type": "event", "seq": seq})
        return slow.queue.get_nowait()

    gap = asyncio.run(overflow())
    assert gap["type"] == "gap"
    _has(gap, "ws_gap", c)


def test_dashboard_is_served_from_the_same_origin(bundle, tmp_path):
    """The built dashboard is served at /ui/ by the API server (no CORS, same bind address, ADR-050);
    / redirects there. Without a build the server refuses to start with a clear message."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>dash</title>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    svc = TriageService(_live(bundle, tmp_path / "live"), "synthetic", overdue_check_s=60)
    with pytest.raises(FileNotFoundError, match="dashboard-build"):
        create_app(svc, dashboard_dir=tmp_path / "missing")
    with TestClient(create_app(svc, dashboard_dir=dist)) as client:
        assert "dash" in client.get("/ui/").text
        assert client.get("/ui/assets/app.js").status_code == 200
        r = client.get("/", follow_redirects=False)
        assert r.status_code in (302, 307) and r.headers["location"] == "/ui/"
        assert client.get("/health").json()["watermark"] == WATERMARK  # the API is unchanged


# --- M11 gate -------------------------------------------------------------------------------------
def test_gate_live_scene_over_websocket_rest_and_audit_log(bundle, tmp_path, rng):
    """M11 gate: the M10 deterioration scene runs behind the server. A dashboard on the WebSocket sees
    every prediction and the alert as they happen; the alert stays pending until a nurse confirms it over
    REST; that decision reaches the WebSocket too; after the stream ends the timer reports the patient
    as not re-assessed; and the audit log holds exactly the live loop's events, with an intact chain."""
    scene = make_deterioration_scene(330, fps=FPS, slump=(100, 220))
    boxes, scores = truth_detections(scene, rng, jitter_px=0.5)
    scene_end_s = len(scene.frames) / FPS
    svc = TriageService(_live(bundle, tmp_path, threaded=True), "synthetic", overdue_check_s=0.1)
    with TestClient(create_app(svc)) as client, client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["watermark"] == WATERMARK and hello["last_seq"] == 0
        svc.run_pipeline(ArraySource(scene.frames, FPS), SEG_CFG, detector=ScriptedDetector(boxes, scores))
        assert svc.pipeline_done.wait(120) and svc.pipeline_error is None

        msgs: list[dict] = []
        while not any(m["event"]["kind"] == "alert_created" for m in msgs):
            msgs.append(ws.receive_json())
        alert = next(m["alert"] for m in msgs if m["event"]["kind"] == "alert_created")
        assert alert["status"] == "pending" and alert["kind"] == "red_threshold"
        assert client.get("/health").json()["pending_alerts"] == 1

        r = client.post(f"/alerts/{alert['alert_id']}/ack", json={"nurse_id": "N07", "decision": "confirm"})
        assert r.status_code == 200
        while not any(m["event"]["kind"] == "alert_confirmed" for m in msgs):
            msgs.append(ws.receive_json())
        while not any(m["event"]["kind"] == "rescore_overdue" for m in msgs):  # stream over: timer reports
            msgs.append(ws.receive_json())

        seqs = [m["seq"] for m in msgs]
        assert seqs == sorted(seqs) and seqs[0] == 1 and len(set(seqs)) == len(seqs)
        assert all(m["watermark"] == WATERMARK for m in msgs)
        preds = client.get("/predictions", params={"limit": 100}).json()["items"]
        n_scored = svc.live.n_scored
        assert len(preds) == n_scored >= 9 and preds[0]["p_red"] >= bundle.calibration.tau
        assert [m["event"]["kind"] for m in msgs].count("prediction") == n_scored
        queue = client.get("/queue").json()["items"]
        assert len(queue) == 1 and queue[0]["overdue"] is True
        # one overdue report, after the stream ended: clips waiting in the scoring queue never count
        # as a missed re-score (LiveTriage caps "now" at the oldest unscored clip)
        (overdue,) = client.get("/events", params={"kind": "rescore_overdue"}).json()["items"]
        last_t_end = max(p["t_end"] for p in preds)
        assert overdue["detail"]["last_t"] == pytest.approx(last_t_end) and overdue["t"] > scene_end_s
        verify = client.get("/audit/verify").json()
        assert verify["ok"] and verify["checked"] == svc.store.last_seq()
        stored = client.get("/events", params={"limit": 500}).json()["items"]
        assert sum(svc.live.event_counts.values()) == len(stored)  # every live event is in the log, once
        assert [e["seq"] for e in stored][: len(seqs)] == seqs
    assert not svc.hub.clients
