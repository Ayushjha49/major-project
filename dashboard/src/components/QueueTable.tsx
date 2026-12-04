import type { Alert, QueueItem } from "../api/types";
import { fmtAgo, fmtDuration, fmtP, fmtStream, riskTip } from "../lib/format";
import { CategoryChip } from "./CategoryChip";

interface Props {
  queue: QueueItem[];
  pending: Alert[];
  streamT: number | null;
  tau: number | null;
}

const lastScored = (q: QueueItem, streamT: number | null) => (streamT !== null ? fmtAgo(streamT - q.last_t) : fmtStream(q.last_t));

/** Tracked patients in the server's order (highest latest p_RED first). */
export function QueueTable({ queue, pending, streamT, tau }: Props) {
  const alerted = new Set(pending.map((a) => `${a.camera}:${a.track_id}`));
  return (
    <section className="panel queue-panel" aria-labelledby="queue-h">
      <h2 id="queue-h">
        Patient queue <span className="count">{queue.length}</span>
      </h2>
      <p className="caption">
        Highest RED risk first.{tau !== null ? ` RED is suggested when RED risk is ${fmtP(tau)} or more.` : ""} Colours are
        model suggestions; the triage category is the nurse's decision.
      </p>
      {queue.length === 0 ? (
        <p className="empty">No patients tracked yet.</p>
      ) : (
        <div className="table-wrap">
          <table className="queue">
            <thead>
              <tr>
                <th>Patient</th>
                <th>Arrived</th>
                <th>Model suggestion</th>
                <th className="num" title={riskTip(tau)}>RED risk</th>
                <th>Last scored</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {queue.map((q) => (
                <tr key={q.key} data-key={q.key}
                  className={[`cat-${(q.suggested || "none").toLowerCase()}`, q.overdue ? "row-overdue" : ""].join(" ").trim()}>
                  <td>
                    <span className="pid">Patient #{q.track_id}</span> <span className="muted small">{q.camera}</span>
                  </td>
                  <td className="num">{fmtStream(q.first_t)}</td>
                  <td><CategoryChip category={q.suggested} /></td>
                  <td className="num risk"
                    title={`p_RED ${fmtP(q.p_red)} · GREEN ${fmtP(q.probs.GREEN)} · YELLOW ${fmtP(q.probs.YELLOW)} · RED ${fmtP(q.probs.RED)}`}>
                    {fmtP(q.p_red)}
                  </td>
                  <td title={`${q.scores} score${q.scores === 1 ? "" : "s"} so far`}>{lastScored(q, streamT)}</td>
                  <td className="tags">
                    {alerted.has(q.key) && <span className="tag tag-alert">alert pending</span>}
                    {q.overdue && <span className="tag tag-overdue">not re-assessed</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/** Patients whose re-score is overdue: usually they left the camera's view or the tracker lost them.
 *  Their last score is old and must not be read as current. */
export function OverduePanel({ queue, streamT, interval }: { queue: QueueItem[]; streamT: number | null; interval: number | null }) {
  const overdue = queue.filter((q) => q.overdue);
  return (
    <section className={overdue.length ? "panel overdue-panel has-overdue" : "panel overdue-panel"} aria-labelledby="overdue-h">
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
          <ul className="list overdue">
            {overdue.map((q) => (
              <li key={q.key}>
                <div className="list-main">
                  <strong className="pid">Patient #{q.track_id}</strong>
                  <span className="muted small">{q.camera}</span>
                  <span className="muted">last scored {lastScored(q, streamT)}</span>
                </div>
                <div className="list-sub muted">
                  Last suggestion <CategoryChip category={q.suggested} size="sm" />{" "}
                  <span title={riskTip(null)}>RED risk {fmtP(q.p_red)}</span>
                </div>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
