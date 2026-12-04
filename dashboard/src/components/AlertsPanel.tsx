import type { AckBody, Alert } from "../api/types";
import { ALERT_KIND, fmtP, fmtWall } from "../lib/format";
import { AlertCard } from "./AlertCard";
import { CategoryChip } from "./CategoryChip";

interface Props {
  pending: Alert[];
  nurseId: string;
  sessionId: string | null;
  onDecide: (alertId: string, body: AckBody) => Promise<unknown>;
}

/** Pending alerts, highest p_RED first (a RED-threshold alert before a rising trend at equal score). */
export function sortPending(alerts: Alert[]): Alert[] {
  const rank = (a: Alert) => (a.kind === "red_threshold" ? 1 : 0);
  return [...alerts].sort((x, y) => y.p_red - x.p_red || rank(y) - rank(x));
}

export function AlertsPanel({ pending, nurseId, sessionId, onDecide }: Props) {
  return (
    <section className="panel" aria-labelledby="alerts-h">
      <h2 id="alerts-h">
        Pending alerts <span className="count">{pending.length}</span>
      </h2>
      {pending.length === 0 ? (
        <p className="empty">No alerts are waiting for a decision.</p>
      ) : (
        sortPending(pending).map((a) => (
          <AlertCard key={a.alert_id} alert={a} nurseId={nurseId} currentSession={sessionId} onDecide={onDecide} />
        ))
      )}
    </section>
  );
}

export function DecisionsPanel({ decided }: { decided: Alert[] }) {
  if (!decided.length) return null;
  return (
    <section className="panel" aria-labelledby="dec-h">
      <h2 id="dec-h">Recent decisions</h2>
      <table className="decisions">
        <thead>
          <tr><th>Time</th><th>Patient</th><th>Alert</th><th>Decision</th><th>Nurse</th><th>Nurse category</th></tr>
        </thead>
        <tbody>
          {decided.map((a) => (
            <tr key={a.alert_id}>
              <td>{fmtWall(a.decided_wall)}</td>
              <td>{a.camera} · #{a.track_id}</td>
              <td>{ALERT_KIND[a.kind] ?? a.kind}, p<sub>RED</sub> {fmtP(a.p_red)}</td>
              <td className={`decision-${a.status}`}>{a.status}</td>
              <td>{a.nurse_id ?? "—"}</td>
              <td><CategoryChip category={a.nurse_category} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
