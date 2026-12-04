import type { Alert, QueueItem } from "../api/types";
import { fmtAgo, fmtDuration, fmtP, fmtStream } from "../lib/format";
import { CategoryChip } from "./CategoryChip";

interface Props {
  queue: QueueItem[];
  pending: Alert[];
  streamT: number | null;
  tau: number | null;
}

/** Tracked patients in the server's order (highest latest p_RED first). */
export function QueueTable({ queue, pending, streamT, tau }: Props) {
  const alerted = new Set(pending.map((a) => `${a.camera}:${a.track_id}`));
  return (
    <section className="panel" aria-labelledby="queue-h">
      <h2 id="queue-h">
        Patient queue <span className="count">{queue.length}</span>
      </h2>
      <p className="caption">
        Model suggestion at the validated threshold{tau !== null ? ` (RED if p_RED ≥ ${fmtP(tau)})` : ""}. The triage
        category is the nurse's decision.
      </p>
      {queue.length === 0 ? (
        <p className="empty">No patients tracked yet.</p>
      ) : (
        <table className="queue">
          <thead>
            <tr><th>Patient</th><th>Model suggestion</th><th>p<sub>RED</sub></th><th>Last scored</th><th>Scores</th><th>Status</th></tr>
          </thead>
          <tbody>
            {queue.map((q) => (
              <tr key={q.key} className={q.overdue ? "row-overdue" : undefined} data-key={q.key}>
                <td>{q.camera} · #{q.track_id}<br /><small>arrived {fmtStream(q.first_t)}</small></td>
                <td><CategoryChip category={q.suggested} /></td>
                <td title={`GREEN ${fmtP(q.probs.GREEN)} · YELLOW ${fmtP(q.probs.YELLOW)} · RED ${fmtP(q.probs.RED)}`}>
                  {fmtP(q.p_red)}
                </td>
                <td>{streamT !== null ? fmtAgo(streamT - q.last_t) : fmtStream(q.last_t)}</td>
                <td>{q.scores}</td>
                <td>
                  {alerted.has(q.key) && <span className="tag tag-alert">alert pending</span>}
                  {q.overdue && <span className="tag tag-overdue">not re-assessed</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

/** Patients whose re-score is overdue: usually they left the camera's view or the tracker lost them.
 *  Their last score is old and must not be read as current. */
export function OverduePanel({ queue, streamT, interval }: { queue: QueueItem[]; streamT: number | null; interval: number | null }) {
  const overdue = queue.filter((q) => q.overdue);
  return (
    <section className="panel" aria-labelledby="overdue-h">
      <h2 id="overdue-h">
        Not re-assessed <span className="count">{overdue.length}</span>
      </h2>
      {overdue.length === 0 ? (
        <p className="empty">Every tracked patient has a recent score.</p>
      ) : (
        <>
          <p className="caption">
            No new score for longer than expected{interval ? ` (every ${fmtDuration(interval)})` : ""}. Please check on the
            patient in person: the last score below is out of date.
          </p>
          <ul className="overdue">
            {overdue.map((q) => (
              <li key={q.key}>
                <strong>{q.camera} · #{q.track_id}</strong> — last scored {streamT !== null ? fmtAgo(streamT - q.last_t) : fmtStream(q.last_t)}
                , then <CategoryChip category={q.suggested} /> p<sub>RED</sub> {fmtP(q.p_red)}
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
