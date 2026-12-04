"""Per-track re-scoring: the score history of every tracked arrival, its trend, and overdue re-scores.

The proposal re-scores each waiting patient every 5 minutes. Segmentation cuts the clips (an arrival
clip, then a ``rescore`` clip every ``every_s`` while the person stays in view, ADR-044); this module
keeps what the engine said about each of them:

* **history**: per track (camera, track id) the last ``max_points`` scores (bounded, so a long
  shift cannot grow memory without limit);
* **trend**: within the last ``window_s`` seconds, how far the newest calibrated p_RED is above the
  lowest earlier one (``rise``). The lowest, not the first: a patient who improved and then got
  worse should still show the worsening;
* **overdue**: a track whose last score is older than ``overdue_factor × interval_s`` has not been
  re-scored, usually because the person left the camera's view or the tracker lost them (a new ID
  is not linked to the old one; cross-camera re-identification is future work). Overdue tracks are
  reported once, so the dashboard can show "not re-assessed since …" instead of a stale score that
  looks current.

Time is stream time (seconds since the first frame), which is reproducible in tests and replays.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from triage.core.types import RED, Prediction


@dataclass(frozen=True)
class ScorePoint:
    t: float  # stream seconds at the end of the clip
    p_red: float  # calibrated
    probs: tuple[float, float, float]  # calibrated, GREEN, YELLOW, RED
    flag: bool  # p_RED >= τ
    clip_id: str
    reason: str  # "entry" | "rescore"
    flags: tuple[str, ...] = ()
    suggested: str = ""  # the engine's class at τ (evaluation rule, ADR-051); shown, never acted on


@dataclass
class Trend:
    rise: float  # newest p_RED − lowest earlier p_RED in the window (0 with one point)
    baseline: float  # that lowest earlier p_RED
    latest: float
    n: int  # scores in the window, including the newest
    window_s: float


@dataclass
class TrackState:
    camera: str
    track_id: int
    first_t: float
    points: deque[ScorePoint] = field(default_factory=deque)
    overdue: bool = False

    @property
    def key(self) -> str:
        return f"{self.camera}:{self.track_id}"

    @property
    def latest(self) -> ScorePoint:
        return self.points[-1]

    @property
    def last_t(self) -> float:
        return self.points[-1].t

    def summary(self) -> dict[str, Any]:
        p = self.latest
        return {
            "key": self.key,
            "camera": self.camera,
            "track_id": self.track_id,
            "first_t": self.first_t,
            "last_t": p.t,
            "scores": len(self.points),
            "p_red": p.p_red,
            "flag": p.flag,
            "suggested": p.suggested,
            "probs": {"GREEN": p.probs[0], "YELLOW": p.probs[1], "RED": p.probs[2]},
            "clip_id": p.clip_id,
            "reason": p.reason,
            "quality_flags": list(p.flags),
            "overdue": self.overdue,
        }


class Rescorer:
    def __init__(
        self,
        interval_s: float | None = 300.0,
        window_s: float = 1800.0,
        overdue_factor: float = 1.5,
        max_points: int = 48,
        max_tracks: int = 1000,
    ) -> None:
        if interval_s is not None and interval_s <= 0:
            raise ValueError("interval_s must be positive (or None to disable overdue checks)")
        if window_s <= 0 or overdue_factor < 1 or max_points < 2 or max_tracks < 1:
            raise ValueError("need window_s > 0, overdue_factor >= 1, max_points >= 2, max_tracks >= 1")
        self.interval_s, self.window_s, self.overdue_factor = (
            interval_s,
            float(window_s),
            float(overdue_factor),
        )
        self.max_points, self.max_tracks = int(max_points), int(max_tracks)
        self.tracks: OrderedDict[str, TrackState] = OrderedDict()  # least recently scored first
        self.evicted = 0

    def update(self, pred: Prediction) -> TrackState:
        m = pred.meta
        camera, tid = str(m.get("camera", "?")), int(pred.track_id if pred.track_id is not None else -1)
        t = float(m["t_end"])
        key = f"{camera}:{tid}"
        st = self.tracks.get(key)
        if st is not None and st.points and t < st.last_t:
            raise ValueError(f"track {key}: score at t={t} is older than the last one ({st.last_t})")
        if st is None:
            st = TrackState(camera, tid, float(m.get("t_start", t)), deque(maxlen=self.max_points))
        else:
            del self.tracks[key]
        c = pred.calibrated_probs
        st.points.append(
            ScorePoint(
                t,
                float(c[RED]),
                (float(c[0]), float(c[1]), float(c[2])),
                bool(pred.alert),
                pred.clip_id,
                str(m.get("reason", "entry")),
                tuple(m.get("flags", ())),
                str(m.get("suggested", "")),
            )  # fmt: skip
        )
        st.overdue = False
        self.tracks[key] = st  # move to the most-recent end
        while len(self.tracks) > self.max_tracks:
            self.tracks.popitem(last=False)
            self.evicted += 1
        return st

    def trend(self, st: TrackState) -> Trend:
        latest = st.latest
        earlier = [p.p_red for p in list(st.points)[:-1] if p.t >= latest.t - self.window_s]
        base = min(earlier) if earlier else latest.p_red
        return Trend(latest.p_red - base, base, latest.p_red, len(earlier) + 1, self.window_s)

    def overdue(self, now_t: float) -> list[TrackState]:
        """Tracks that became overdue at ``now_t`` (each reported once until scored again)."""
        if self.interval_s is None:
            return []
        limit = self.overdue_factor * self.interval_s
        out = []
        for st in self.tracks.values():
            if not st.overdue and now_t - st.last_t > limit:
                st.overdue = True
                out.append(st)
        return out

    def queue(self) -> list[dict[str, Any]]:
        """Current tracks, highest latest p_RED first (the dashboard's patient queue)."""
        return sorted((s.summary() for s in self.tracks.values()), key=lambda d: -d["p_red"])


__all__ = ["Rescorer", "ScorePoint", "TrackState", "Trend"]
