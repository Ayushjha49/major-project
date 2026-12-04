"""The live loop: frames → segmentation → engine → re-scoring → alerts, with an audit trail.

    FrameSource ─► Segmenter (arrival clip, then a re-score clip every interval_s per visible track)
                      │ on_segment(ClipSegment)
                      ▼
                   LiveTriage.submit ──(optional worker thread, bounded queue)──► process(segment)
                      engine.predict ─► Prediction ─► Rescorer.update ─► AlertManager.evaluate
                      every step ─► TriageEvent ─► events.jsonl (+ on_event, e.g. the M11 server)

Outputs in ``out_dir``: ``predictions.csv`` (one row per scored clip, appended as it happens),
``events.jsonl`` (append-only audit trail) and ``live.json`` (provenance, counts, latency summary).

Threads: with ``threaded=True`` clips are scored on one worker thread, so capture and segmentation
continue while a clip is scored. The queue is bounded and ``submit`` **blocks** when it is full:
a clip is never dropped silently. The wait shows up as ``queue_ms`` in each prediction's latency.
Errors on the worker are re-raised by ``close``.
"""

from __future__ import annotations

import csv
import json
import queue
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from triage.core.logging import get_logger
from triage.core.paths import git_revision
from triage.core.types import Alert, ClipSegment, Prediction, TriageEvent
from triage.inference.alerts import AlertConfig, AlertManager
from triage.inference.bundle import ModelBundle, check_deployment
from triage.inference.engine import WATERMARK, EngineConfig, InferenceEngine
from triage.inference.latency import peak_rss_mb, summarise
from triage.inference.rescoring import Rescorer

log = get_logger(__name__)

PRED_COLUMNS = [
    "clip_id", "camera", "track_id", "reason", "t_start", "t_end", "wall_start", "p_green", "p_yellow",
    "p_red", "flag", "tau", "suggested", "latency_ms", "queue_ms", "flags", "pipeline_test",
]  # fmt: skip


@dataclass
class LiveResult:
    out_dir: Path
    summary: dict[str, Any]
    predictions: list[Prediction]
    alerts: list[Alert]


class LiveTriage:
    def __init__(
        self,
        engine: InferenceEngine,
        rescorer: Rescorer,
        alerts: AlertManager,
        *,
        out_dir: Path | str | None = None,
        threaded: bool = False,
        queue_size: int = 4,
        keep_predictions: int = 1000,
        on_event: Any = None,
    ) -> None:
        self.engine, self.rescorer, self.alerts = engine, rescorer, alerts
        self.alerts.on_event = self._record
        self.on_event = on_event
        self.out_dir = Path(out_dir) if out_dir is not None else None
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.keep_predictions = int(keep_predictions)
        self.predictions: list[Prediction] = []
        self.stage_ms: list[dict[str, float]] = []
        self.event_counts: dict[str, int] = {}
        self.n_scored = 0
        self._lock = threading.RLock()  # alert state is shared with acknowledgements from other threads
        self._error: BaseException | None = None
        self._in_flight: dict[str, float] = {}  # clip id → t_end of clips cut but not yet scored
        self._queue: queue.Queue[tuple[ClipSegment, float] | None] | None = None
        self._thread: threading.Thread | None = None
        if threaded:
            self._queue = queue.Queue(maxsize=max(1, int(queue_size)))
            self._thread = threading.Thread(target=self._work, name="triage-inference", daemon=True)
            self._thread.start()

    @classmethod
    def from_config(
        cls, bundle: ModelBundle, cfg: Any, *, pose_backend: Any = None, out_dir: Path | str | None = None
    ) -> LiveTriage:
        """From an inference config (``configs/inference/*.yaml``: engine, rescore, alerts, live)."""
        from omegaconf import OmegaConf

        raw: Any = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
        engine = InferenceEngine(bundle, EngineConfig.from_cfg(raw.get("engine") or {}), pose_backend)
        rescorer = Rescorer(**(raw.get("rescore") or {}))
        alerts = AlertManager(AlertConfig(**(raw.get("alerts") or {})))
        return cls(engine, rescorer, alerts, out_dir=out_dir, **(raw.get("live") or {}))

    # --- clips in -------------------------------------------------------------------------------
    def submit(self, seg: ClipSegment) -> None:
        """Segmenter callback. Threaded: enqueue (blocks while the queue is full). Else: score now."""
        if self._error is not None:
            raise RuntimeError("the inference worker failed") from self._error
        with self._lock:
            self._in_flight[seg.clip_id] = float(seg.t_end)
        if self._queue is None:
            self.process(seg)
        else:
            self._queue.put((seg, time.perf_counter()))

    def _work(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if self._error is None:  # after a failure, drain without scoring
                    self.process(item[0], queued_at=item[1])
            except BaseException as e:  # noqa: BLE001 - re-raised by close()
                log.exception("inference worker failed on %s", item[0].clip_id if item else "?")
                self._error = e
            finally:
                self._queue.task_done()

    def close(self) -> None:
        """Wait for queued clips to be scored; stop the worker; re-raise a worker error."""
        if self._thread is not None and self._queue is not None:
            self._queue.put(None)
            self._thread.join()
            self._thread = None
        if self._error is not None:
            raise RuntimeError("the inference worker failed") from self._error

    # --- one clip -------------------------------------------------------------------------------
    def process(self, seg: ClipSegment, queued_at: float | None = None) -> Prediction:
        # time the clip waited in the queue before scoring began (0 when scored synchronously)
        queue_ms = 0.0 if queued_at is None else 1000 * (time.perf_counter() - queued_at)
        try:
            pred = self.engine.predict(seg)
        except BaseException:
            with self._lock:
                self._in_flight.pop(seg.clip_id, None)
            raise
        pred.meta["queue_ms"] = round(queue_ms, 3)
        with self._lock:
            self.n_scored += 1
            ready = queue_ms + (pred.latency_ms or 0.0)  # clip cut → prediction available
            self.stage_ms.append(
                {**pred.meta["stage_ms"], "queue": queue_ms, "clip_ready_to_prediction": ready}
            )
            self.predictions.append(pred)
            if len(self.predictions) > self.keep_predictions:
                self.predictions.pop(0)
            self._in_flight.pop(seg.clip_id, None)
            st = self.rescorer.update(pred)
            self._record(TriageEvent("prediction", st.last_t, _wall(), st.camera, st.track_id, pred.clip_id,
                                     None, {"p_red": pred.p_red, "flag": pred.alert, "tau": pred.tau,
                                            "reason": seg.reason, "flags": pred.meta.get("flags", []),
                                            "latency_ms": pred.latency_ms}))  # fmt: skip
            self._write_prediction(pred)
            self.alerts.evaluate(st, self.rescorer.trend(st), pred)
            self.check_overdue(st.last_t)
        return pred

    def check_overdue(self, now_t: float) -> None:
        """Report tracks whose re-score is overdue (the M11 server calls this on a timer).

        Clips already cut but still waiting to be scored count as re-assessment in progress: ``now_t`` is
        capped at the oldest such clip's end, so a scoring backlog never makes a track look overdue."""
        with self._lock:
            if self._in_flight:
                now_t = min(now_t, min(self._in_flight.values()))
            for st in self.rescorer.overdue(now_t):
                pid = self.alerts.pending_by_track.get(st.key)
                detail = {"last_t": st.last_t, "last_p_red": st.latest.p_red}
                ev = TriageEvent(
                    "rescore_overdue", now_t, _wall(), st.camera, st.track_id, st.latest.clip_id, pid, detail
                )
                self._record(ev)

    def acknowledge(self, alert_id: str, nurse_id: str, decision: str, **kw: Any) -> Alert:
        with self._lock:
            return self.alerts.acknowledge(alert_id, nurse_id, decision, **kw)

    # --- whole stream ---------------------------------------------------------------------------
    def run(
        self,
        source: Any,
        seg_cfg: dict[str, Any],
        data_source: str,
        *,
        camera: str | None = None,
        detector: Any = None,
    ) -> LiveResult:
        """Segment ``source`` and score every clip as it is cut. Re-score clips are cut every
        ``rescorer.interval_s`` (one setting for both, so the overdue check matches the cutting)."""
        from triage.segmentation import Segmenter

        if self.out_dir is None:
            raise ValueError("run() needs out_dir")
        check_deployment(self.engine.bundle, data_source)
        cfg = dict(seg_cfg) | {"rescore": {"every_s": self.rescorer.interval_s}}
        t0 = time.perf_counter()
        try:
            res = Segmenter(cfg, detector=detector).run(
                source, self.out_dir / "segments", data_source, camera=camera, on_segment=self.submit
            )
        finally:
            self.close()
        end_t = res.summary["counts"]["frames"] / float(res.summary["fps"])
        self.check_overdue(end_t)
        summary = self.summary(time.perf_counter() - t0, res.summary)
        (self.out_dir / "live.json").write_text(json.dumps(summary, indent=2, default=str))
        return LiveResult(self.out_dir, summary, list(self.predictions), list(self.alerts.alerts.values()))

    def summary(self, elapsed_s: float | None = None, segmentation: dict[str, Any] | None = None) -> dict:
        b = self.engine.bundle
        pipeline_test = any(p.meta.get("pipeline_test", True) for p in self.predictions) or b.pipeline_test
        return {
            "created": _wall(),
            "git": git_revision(),
            "watermark": WATERMARK if pipeline_test else None,
            "engine": self.engine.describe(),
            "rescore": {
                "interval_s": self.rescorer.interval_s,
                "window_s": self.rescorer.window_s,
                "overdue_factor": self.rescorer.overdue_factor,
            },  # fmt: skip
            "alerts_config": asdict(self.alerts.cfg),
            "clips_scored": self.n_scored,
            "alerts": dict(self.alerts.counts),
            "pending_alerts": len(self.alerts.pending_by_track),
            "events": dict(self.event_counts),
            "tracks": self.rescorer.queue(),
            "latency_ms": summarise(self.stage_ms),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "elapsed_s": None if elapsed_s is None else round(elapsed_s, 3),
            "segmentation": None
            if segmentation is None
            else {
                "counts": segmentation.get("counts"),
                "source": segmentation.get("source"),
                "camera": segmentation.get("camera"),
                "fps": segmentation.get("fps"),
            },  # fmt: skip
        }

    # --- outputs --------------------------------------------------------------------------------
    def _record(self, ev: TriageEvent) -> None:
        with self._lock:
            self.event_counts[ev.kind] = self.event_counts.get(ev.kind, 0) + 1
            if self.out_dir is not None:
                with open(self.out_dir / "events.jsonl", "a") as fh:
                    fh.write(json.dumps(asdict(ev), default=str) + "\n")
            if self.on_event is not None:
                self.on_event(ev)

    def _write_prediction(self, p: Prediction) -> None:
        if self.out_dir is None:
            return
        path = self.out_dir / "predictions.csv"
        new = not path.is_file()
        m, c = p.meta, p.calibrated_probs
        row = {k: m.get(k) for k in ("camera", "reason", "t_start", "t_end", "wall_start", "suggested",
                                     "queue_ms", "pipeline_test")}  # fmt: skip
        row |= {
            "clip_id": p.clip_id, "track_id": p.track_id, "flag": p.alert, "tau": p.tau,
            "p_green": round(float(c[0]), 6), "p_yellow": round(float(c[1]), 6),
            "p_red": round(float(c[2]), 6), "latency_ms": round(p.latency_ms or 0.0, 3),
            "flags": ";".join(m.get("flags", [])),
        }  # fmt: skip
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, PRED_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)


def _wall() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


__all__ = ["PRED_COLUMNS", "LiveResult", "LiveTriage"]
