import type { AckBody, Alert, QueueItem } from "../api/types";
import { ALERT_KIND, fmtP, fmtWall } from "../lib/format";
import { AlertCard } from "./AlertCard";
import { CategoryChip } from "./CategoryChip";

interface Props {
  pending: Alert[];
  queue?: QueueItem[];
  nurseId: string;
  sessionId: string | null;
  onDecide: (alertId: string, body: AckBody) => Promise<unknown>;
}

/** Pending alerts, highest p_RED first (a RED-threshold alert before a rising trend at equal score). */
export function sortPending(alerts: Alert[]): Alert[] {
  const rank = (a: Alert) => (a.kind === "red_threshold" ? 1 : 0);
  return [...alerts].sort((x, y) => y.p_red - x.p_red || rank(y) - rank(x));
}

export function AlertsPanel({ pending, queue = [], nurseId, sessionId, onDecide }: Props) {
  const arrived = new Map(queue.map((q) => [q.key, q.first_t]));
  return (
    <section className={pending.length ? "panel alerts has-alerts" : "panel alerts"} aria-labelledby="alerts-h">
      <h2 id="alerts-h">
        Pending alerts <span className="count">{pending.length}</span>
        {pending.length > 0 && <span className="h-note">Needs a nurse to confirm or dismiss</span>}
      </h2>
      {pending.length === 0 ? (
        <p className="empty">No alerts are waiting for a decision.</p>
      ) : (
        <div className="alert-grid">
          {sortPending(pending).map((a) => (
            <AlertCard key={a.alert_id} alert={a} nurseId={nurseId} currentSession={sessionId}
              arrivedT={arrived.get(`${a.camera}:${a.track_id}`) ?? null} onDecide={onDecide} />
          ))}
        </div>
      )}
    </section>
  );
}

export function DecisionsPanel({ decided }: { decided: Alert[] }) {
  if (!decided.length) return null;
  return (
    <section className="panel" aria-labelledby="dec-h">
      <h2 id="dec-h">Recent decisions</h2>
      <ul className="list decisions">
        {decided.map((a) => (
          <li key={a.alert_id}>
            <div className="list-main">
              <span className="pid">Patient #{a.track_id}</span>
              <span className={`decision decision-${a.status}`}>{a.status}</span>
              <span className="muted">by</span>
              <span className="nurse-id">{a.nurse_id ?? "—"}</span>
              {a.nurse_category ? <CategoryChip category={a.nurse_category} size="sm" />
                : <span className="muted small">no category given</span>}
            </div>
            <div className="list-sub muted" title={`p_RED ${fmtP(a.p_red)} at alert`}>
              {fmtWall(a.decided_wall)} · {ALERT_KIND[a.kind] ?? a.kind} · {a.camera} camera
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
