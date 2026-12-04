"""Alerts for nurses: rules, one card per patient, cooldown, and acknowledgement. Decision support only.

Rules, checked after every score of a track (``evaluate``):

* ``red_threshold``: calibrated p_RED ≥ τ. This is the operating point chosen on validation for the
  target RED sensitivity (ADR-033); its clip-level performance is what the evaluation reports.
* ``rising_trend``: p_RED rose by ≥ ``trend_delta`` within the rescorer's window (needs ≥
  ``trend_min_points`` scores). A **prompt to look again**, below τ. It has no labelled serial
  data behind it: its sensitivity and false-alarm rate are **not yet measured**.

Life of an alert (``AlertStatus``)::

    (rule fires) ─► PENDING ──nurse confirms──► CONFIRMED
                      │  └────nurse dismisses─► DISMISSED
                      └─ later scores update it; a stronger rule escalates it in place

* Nothing leaves PENDING without a named nurse (``acknowledge`` needs ``nurse_id``). A pending alert
  stays pending when p_RED falls again or the track leaves view: the system does not decide that a
  patient is fine.
* One card per track: while one is pending, new scores are added to it (``alert_updated``), and a
  stronger rule (trend → RED) escalates it (``alert_escalated``) instead of opening a second card.
* After a **dismissal**, the same or a weaker rule is suppressed for ``dismiss_cooldown_s``, unless
  the patient is clearly worse: a stronger rule, or p_RED ≥ the dismissed value +
  ``escalation_margin``. After a **confirmation**, only a stronger rule alerts again (the nurse is
  already acting on this patient).
* Every decision, including each suppression and its reason, is emitted as a ``TriageEvent``
  (append-only audit trail; M11 stores it).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from triage.core.types import Alert, AlertStatus, Prediction, TriageClass, TriageEvent
from triage.inference.rescoring import TrackState, Trend

PRIORITY = {"rising_trend": 1, "red_threshold": 2}


class AlertStateError(RuntimeError):
    """An acknowledgement that the alert's state does not allow (already decided, unknown id)."""


@dataclass
class AlertConfig:
    trend_delta: float = 0.15  # rise in calibrated p_RED that counts as deterioration
    trend_min_points: int = 2
    dismiss_cooldown_s: float = 1800.0  # after a dismissal, weaker/equal alerts wait this long
    escalation_margin: float = 0.10  # ... unless p_RED is this much above the dismissed value
    trend_alerts: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.trend_delta < 1 or self.trend_min_points < 2:
            raise ValueError("need 0 < trend_delta < 1 and trend_min_points >= 2")
        if self.dismiss_cooldown_s < 0 or not 0 <= self.escalation_margin < 1:
            raise ValueError("need dismiss_cooldown_s >= 0 and 0 <= escalation_margin < 1")


@dataclass
class AlertDecision:
    action: str  # "created" | "updated" | "escalated" | "suppressed" | "none"
    rule: str | None
    reason: str
    alert: Alert | None = None


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class AlertManager:
    def __init__(
        self,
        cfg: AlertConfig | None = None,
        on_event: Callable[[TriageEvent], None] | None = None,
        wall_clock: Callable[[], str] = _now,
    ) -> None:
        self.cfg = cfg or AlertConfig()
        self.on_event = on_event
        self.wall_clock = wall_clock
        self.alerts: dict[str, Alert] = {}  # every alert of this session by id
        self.pending_by_track: dict[str, str] = {}
        self.last_decided: dict[str, Alert] = {}  # track key → its most recently decided alert
        self.now_t = 0.0
        self.counts = {
            "created": 0,
            "updated": 0,
            "escalated": 0,
            "suppressed": 0,
            "confirmed": 0,
            "dismissed": 0,
        }

    # --- rules ------------------------------------------------------------------------------------
    def _rule(self, pred: Prediction, trend: Trend) -> tuple[str | None, str]:
        if pred.alert:
            return "red_threshold", f"p_RED {pred.p_red:.2f} ≥ τ {pred.tau:.2f}"
        c = self.cfg
        if c.trend_alerts and trend.n >= c.trend_min_points and trend.rise >= c.trend_delta:
            return "rising_trend", (
                f"p_RED rose {trend.rise:+.2f} (from {trend.baseline:.2f} to {trend.latest:.2f}) "
                f"within {trend.window_s / 60:.0f} min; below τ {pred.tau:.2f}"
            )
        return None, "no rule fired"

    def evaluate(self, st: TrackState, trend: Trend, pred: Prediction) -> AlertDecision:
        """Apply the rules to the newest score of track ``st``; create, update, escalate or suppress."""
        t = st.last_t
        self.now_t = max(self.now_t, t)
        rule, reason = self._rule(pred, trend)
        pending_id = self.pending_by_track.get(st.key)
        if pending_id is not None:
            a = self.alerts[pending_id]
            a.updates.append({"t": t, "clip_id": pred.clip_id, "p_red": pred.p_red, "rule": rule})
            a.p_red = pred.p_red
            if rule is not None and PRIORITY[rule] > PRIORITY[a.kind]:
                a.kind, a.reason = rule, reason
                a.suggested = str(pred.meta.get("suggested", a.suggested))
                return self._emit(AlertDecision("escalated", rule, reason, a), st, pred)
            note = reason if rule else f"still pending; latest p_RED {pred.p_red:.2f}"
            return self._emit(AlertDecision("updated", rule, note, a), st, pred)
        if rule is None:
            return AlertDecision("none", None, reason)
        last = self.last_decided.get(st.key)
        if last is not None:
            stronger = PRIORITY[rule] > PRIORITY[last.kind]
            if last.status is AlertStatus.CONFIRMED and not stronger:
                why = f"{reason}; suppressed: nurse {last.nurse_id} already confirmed alert {last.alert_id}"
                return self._emit(AlertDecision("suppressed", rule, why), st, pred)
            if last.status is AlertStatus.DISMISSED and not stronger:
                since = t - float(last.decided_t or 0.0)
                worse = pred.p_red >= last.p_red + self.cfg.escalation_margin
                if since < self.cfg.dismiss_cooldown_s and not worse:
                    why = (f"{reason}; suppressed: dismissed by {last.nurse_id} {since / 60:.0f} min ago "
                           f"at p_RED {last.p_red:.2f}")  # fmt: skip
                    return self._emit(AlertDecision("suppressed", rule, why), st, pred)
        a = Alert(
            alert_id=uuid.uuid4().hex[:12],
            camera=st.camera,
            track_id=st.track_id,
            kind=rule,
            status=AlertStatus.PENDING,
            created_t=t,
            clip_id=pred.clip_id,
            p_red=pred.p_red,
            tau=pred.tau,
            suggested=str(pred.meta.get("suggested", "")),
            reason=reason,
            created_wall=self.wall_clock(),
            pipeline_test=bool(pred.meta.get("pipeline_test", True)),
        )
        self.alerts[a.alert_id] = a
        self.pending_by_track[st.key] = a.alert_id
        return self._emit(AlertDecision("created", rule, reason, a), st, pred)

    # --- nurse acknowledgement -------------------------------------------------------------------
    def acknowledge(
        self,
        alert_id: str,
        nurse_id: str,
        decision: str,
        *,
        note: str | None = None,
        nurse_category: str | None = None,
        t: float | None = None,
    ) -> Alert:
        """Record a nurse's decision ("confirm" or "dismiss"). ``nurse_category``: the nurse's own
        triage class for the patient (optional). ``t``: stream time of the decision (default: the
        newest stream time seen)."""
        if not nurse_id or not str(nurse_id).strip():
            raise ValueError("an alert can only be acknowledged by a named nurse (nurse_id)")
        if decision not in ("confirm", "dismiss"):
            raise ValueError("decision must be 'confirm' or 'dismiss'")
        a = self.alerts.get(alert_id)
        if a is None:
            raise AlertStateError(f"unknown alert {alert_id}")
        if a.status is not AlertStatus.PENDING:
            raise AlertStateError(f"alert {alert_id} was already {a.status.value} by {a.nurse_id}")
        if nurse_category is not None:
            nurse_category = TriageClass.from_name(nurse_category).name
        a.status = AlertStatus.CONFIRMED if decision == "confirm" else AlertStatus.DISMISSED
        a.nurse_id, a.note, a.nurse_category = str(nurse_id).strip(), note, nurse_category
        a.decided_t = self.now_t if t is None else float(t)
        a.decided_wall = self.wall_clock()
        self.pending_by_track.pop(a.track_key, None)
        self.last_decided[a.track_key] = a
        kind = "alert_confirmed" if decision == "confirm" else "alert_dismissed"
        self.counts["confirmed" if decision == "confirm" else "dismissed"] += 1
        self._send(TriageEvent(kind, a.decided_t, a.decided_wall, a.camera, a.track_id, a.clip_id, a.alert_id,
                               {"nurse_id": a.nurse_id, "note": note, "nurse_category": nurse_category,
                                "alert_kind": a.kind, "p_red": a.p_red}))  # fmt: skip
        return a

    def pending(self) -> list[Alert]:
        return sorted((self.alerts[i] for i in self.pending_by_track.values()), key=lambda a: -a.p_red)

    # --- events -----------------------------------------------------------------------------------
    def _emit(self, d: AlertDecision, st: TrackState, pred: Prediction) -> AlertDecision:
        self.counts[d.action] += 1
        detail: dict[str, Any] = {"rule": d.rule, "reason": d.reason, "p_red": pred.p_red, "tau": pred.tau}
        if d.alert is not None:
            detail["alert_kind"] = d.alert.kind
        self._send(TriageEvent(f"alert_{d.action}", st.last_t, self.wall_clock(), st.camera, st.track_id,
                               pred.clip_id, d.alert.alert_id if d.alert else None, detail))  # fmt: skip
        return d

    def _send(self, ev: TriageEvent) -> None:
        if self.on_event is not None:
            self.on_event(ev)


__all__ = ["PRIORITY", "AlertConfig", "AlertDecision", "AlertManager", "AlertStateError"]
