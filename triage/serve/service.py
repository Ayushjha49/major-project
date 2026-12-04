"""The serving core, without HTTP: ties the live loop to the audit log, the WebSocket hub and timers.

    LiveTriage ──on_event(TriageEvent)──► TriageService._on_event ─► AuditStore.append (seq, hash chain)
         ▲                                                         └► Hub.publish (WebSocket, seq)
         │ check_overdue(clock.now())   ◄── overdue timer thread, every overdue_check_s
         │ process(clip)                ◄── pipeline thread: LiveTriage.run(ClockedSource(source))
         │ acknowledge(...)             ◄── POST /alerts/{id}/ack (HTTP thread)

* **Store first, then publish.** An event reaches dashboards only after it is on disk. If the audit
  write fails, the exception stops the inference worker: nothing happens off the record.
* **Overdue timer (M10 open item).** ``LiveTriage`` checked for overdue re-scores only when a clip
  arrived, so a quiet camera (the case that matters) reported nothing. A timer thread now calls
  ``check_overdue`` with the stream clock every ``overdue_check_s`` (default 30 s, a tenth of the
  5 min interval). ``Rescorer.overdue`` reports each track once until it is scored again, so the
  timer adds no repeated events.
* **Alerts from an earlier session** stay pending in the store after a restart (or crash). They are
  served with their ``session_id`` and can be acknowledged like any other alert; the decision event
  records ``previous_session``. Nothing closes them automatically.
* **Who decides.** The nurse id comes from the request. M11 has **no authentication**: the server
  binds to localhost by default, and real deployment needs the hospital's login (ADR-049).
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from triage.core.logging import get_logger
from triage.core.paths import git_revision
from triage.core.types import Alert, AlertStatus, DataSource, Prediction, TriageEvent
from triage.inference import AlertManager, LiveTriage, check_deployment
from triage.inference.engine import WATERMARK
from triage.inference.latency import peak_rss_mb
from triage.segmentation.pipeline import check_output_location
from triage.serve.clock import ClockedSource, StreamClock
from triage.serve.hub import Hub
from triage.serve.store import AuditStore, alert_to_dict

log = get_logger(__name__)


class UnknownAlertError(LookupError):
    pass


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def prediction_dict(p: Prediction) -> dict[str, Any]:
    m, c = p.meta, p.calibrated_probs
    return {
        "clip_id": p.clip_id, "camera": m.get("camera"), "track_id": p.track_id, "reason": m.get("reason"),
        "t_start": m.get("t_start"), "t_end": m.get("t_end"), "wall_start": m.get("wall_start"),
        "probs": {"GREEN": float(c[0]), "YELLOW": float(c[1]), "RED": float(c[2])},
        "p_red": p.p_red, "flag": bool(p.alert), "tau": float(p.tau), "suggested": m.get("suggested"),
        "flags": list(m.get("flags", [])), "latency_ms": p.latency_ms, "queue_ms": m.get("queue_ms"),
        "pipeline_test": bool(m.get("pipeline_test", True)),
    }  # fmt: skip


class TriageService:
    def __init__(
        self,
        live: LiveTriage,
        data_source: str,
        *,
        db_name: str = "audit.sqlite",
        overdue_check_s: float = 30.0,
        ws_queue: int = 256,
        clock: StreamClock | None = None,
        info: dict[str, Any] | None = None,
    ) -> None:
        if live.out_dir is None:
            raise ValueError("the service needs a LiveTriage with out_dir (audit log, predictions, clips)")
        if overdue_check_s <= 0:
            raise ValueError("overdue_check_s must be positive")
        self.data_source = DataSource(data_source).value
        bundle = live.engine.bundle
        check_deployment(bundle, self.data_source)  # refuse before anything is written
        check_output_location(live.out_dir, self.data_source)
        self.live = live
        self.out_dir: Path = live.out_dir
        self.pipeline_test = bundle.pipeline_test or not DataSource(self.data_source).is_research
        self.watermark = WATERMARK if self.pipeline_test else None
        self.overdue_check_s = float(overdue_check_s)
        self.clock = clock or StreamClock()
        self.hub = Hub(ws_queue)
        self.store = AuditStore(self.out_dir / db_name, self.data_source)
        self.started = datetime.now().astimezone().isoformat(timespec="seconds")
        self.session_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.store.start_session(self.session_id, self.started, self.pipeline_test, self.watermark,
                                 {"model": bundle.describe(), "git": git_revision(),
                                  "rescore_interval_s": live.rescorer.interval_s,
                                  "overdue_check_s": self.overdue_check_s,
                                  "alerts_config": asdict(live.alerts.cfg)} | (info or {}))  # fmt: skip
        live.on_event = self._on_event
        self._stop = threading.Event()
        self._ack_lock = threading.Lock()
        self._timer: threading.Thread | None = None
        self._pipeline: threading.Thread | None = None
        self.pipeline_done = threading.Event()
        self.pipeline_error: str | None = None
        self.timer_error: str | None = None
        self.overdue_checks = 0
        self._closed = False

    # --- events ---------------------------------------------------------------------------------
    def _on_event(self, ev: TriageEvent, alert: Alert | None = None) -> None:
        if alert is None and ev.alert_id is not None:
            alert = self.live.alerts.alerts.get(ev.alert_id)
        seq = self.store.append(self.session_id, ev, alert)
        self.hub.publish(_jsonable({
            "type": "event", "seq": seq, "session_id": self.session_id, "event": asdict(ev),
            "alert": alert_to_dict(alert) if alert is not None else None, "watermark": self.watermark,
        }))  # fmt: skip

    # --- lifecycle ------------------------------------------------------------------------------
    def start(self) -> None:
        """Start the overdue timer (idempotent)."""
        if self._timer is None:
            self._timer = threading.Thread(target=self._tick, name="triage-overdue-timer", daemon=True)
            self._timer.start()

    def _tick(self) -> None:
        while not self._stop.wait(self.overdue_check_s):
            self.check_overdue()

    def check_overdue(self) -> None:
        now = self.clock.now()
        if now is None:  # no frame yet: nothing can be overdue
            return
        try:
            self.live.check_overdue(now)
            self.overdue_checks += 1
        except Exception as e:  # noqa: BLE001 - reported by /health; the timer keeps running
            log.exception("overdue check failed")
            self.timer_error = repr(e)

    def run_pipeline(self, source: Any, seg_cfg: dict[str, Any], *, camera: str | None = None,
                     detector: Any = None, realtime: bool = False) -> threading.Thread:  # fmt: skip
        """Segment and score ``source`` on a background thread (frames tick the stream clock)."""
        if self._pipeline is not None:
            raise RuntimeError("the pipeline is already running")
        src = ClockedSource(source, self.clock, self._stop, realtime=realtime)

        def target() -> None:
            try:
                self.live.run(src, seg_cfg, self.data_source, camera=camera, detector=detector)
            except BaseException as e:  # noqa: BLE001 - reported by /health
                log.exception("pipeline failed")
                self.pipeline_error = repr(e)
            finally:
                self.pipeline_done.set()

        self._pipeline = threading.Thread(target=target, name="triage-pipeline", daemon=True)
        self._pipeline.start()
        return self._pipeline

    def stop(self, timeout: float = 30.0) -> None:
        """Stop the stream (its clips are flushed and scored), the timer and the store."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._pipeline is not None:
            self._pipeline.join(timeout)
        else:
            try:
                self.live.close()
            except RuntimeError:
                log.exception("inference worker failed")
        if self._timer is not None:
            self._timer.join(timeout)
        self.hub.bind(None)
        self.store.close()

    # --- nurse decisions ------------------------------------------------------------------------
    def acknowledge(self, alert_id: str, nurse_id: str, decision: str, *, note: str | None = None,
                    nurse_category: str | None = None) -> tuple[Alert, str]:  # fmt: skip
        """A named nurse confirms or dismisses an alert. Returns (alert, session_id it belongs to).
        Raises ``ValueError`` (no nurse id, bad decision or category), ``UnknownAlertError``, or
        ``AlertStateError`` (already decided)."""
        with self._ack_lock:
            if alert_id in self.live.alerts.alerts:
                a = self.live.acknowledge(alert_id, nurse_id, decision, note=note,
                                          nurse_category=nurse_category, t=self.clock.now())  # fmt: skip
                return a, self.session_id
            found = self.store.alert(alert_id)
            if found is None:
                raise UnknownAlertError(alert_id)
            a, session = found  # an alert from an earlier session (server restarted while it was pending)

            def record(ev: TriageEvent) -> None:
                ev.detail["previous_session"] = session
                self._on_event(ev, a)

            mgr = AlertManager(self.live.alerts.cfg, on_event=record)
            mgr.alerts[a.alert_id] = a
            last_t = float(a.updates[-1]["t"]) if a.updates else a.created_t  # that session's stream time
            mgr.acknowledge(alert_id, nurse_id, decision, note=note, nurse_category=nurse_category, t=last_t)
            return a, session

    # --- views ----------------------------------------------------------------------------------
    def queue(self) -> list[dict[str, Any]]:
        with self.live._lock:
            return self.live.rescorer.queue()

    def predictions(self, limit: int) -> list[dict[str, Any]]:
        with self.live._lock:
            recent = list(self.live.predictions[-limit:]) if limit > 0 else []
        return [prediction_dict(p) for p in reversed(recent)]

    def status(self) -> dict[str, Any]:
        b = self.live.engine.bundle
        running = self._pipeline is not None and not self.pipeline_done.is_set()
        with self.live._lock:
            scored, events = self.live.n_scored, dict(self.live.event_counts)
        return {
            "watermark": self.watermark,
            "decision_support": "every alert needs a named nurse to confirm or dismiss it",
            "session_id": self.session_id,
            "started": self.started,
            "data_source": self.data_source,
            "pipeline_test": self.pipeline_test,
            "model": b.describe(),
            "pipeline": {
                "started": self._pipeline is not None,
                "running": running,
                "error": self.pipeline_error,
            },  # fmt: skip
            "stream_t": self.clock.now(),
            "clips_scored": scored,
            "session_events": events,
            "pending_alerts": len(self.store.alerts(AlertStatus.PENDING.value, limit=10_000)),
            "last_seq": self.store.last_seq(),
            "overdue_timer": {
                "every_s": self.overdue_check_s,
                "checks": self.overdue_checks,
                "error": self.timer_error,
            },  # fmt: skip
            "rescore_interval_s": self.live.rescorer.interval_s,
            "ws_clients": len(self.hub.clients),
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }


__all__ = ["TriageService", "UnknownAlertError", "prediction_dict"]
