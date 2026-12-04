import type { State } from "../state/store";
import { fmtP, fmtStream } from "../lib/format";

const CONN: Record<State["conn"], string> = { open: "Live", connecting: "Connecting…", closed: "Disconnected" };

export function StatusBar({ state }: { state: State }) {
  const h = state.health;
  const m = h?.model;
  return (
    <header className="statusbar">
      <div className="title">
        <h1>ED arrival triage — decision support</h1>
        <p className="subtitle">Model suggestions only. Every alert needs a nurse to confirm or dismiss it.</p>
      </div>
      <dl className="facts">
        <div>
          <dt>Server</dt>
          <dd className={`conn conn-${state.conn}`}>{CONN[state.conn]}</dd>
        </div>
        <div>
          <dt>Stream time</dt>
          <dd>{fmtStream(state.streamT)}</dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd>
            {m ? `${m.name}, τ ${fmtP(m.tau)}` : "—"}
            {m && !m.tau_stable && <span className="warn-inline" title="Too few RED validation cases to fix τ reliably"> (τ unstable)</span>}
          </dd>
        </div>
        <div>
          <dt>Data</dt>
          <dd>{h ? h.data_source : "—"}</dd>
        </div>
        <div>
          <dt>Camera pipeline</dt>
          <dd>{h ? (h.pipeline.error ? "FAILED" : h.pipeline.running ? "running" : h.pipeline.started ? "stream ended" : "not started") : "—"}</dd>
        </div>
      </dl>
    </header>
  );
}

/** Problems that make the screen unreliable, in plain words, above everything else. */
export function Problems({ state, now }: { state: State; now: number }) {
  const h = state.health;
  const items: string[] = [];
  if (state.conn !== "open") {
    const since = state.lastSync !== null ? ` Last update ${Math.round((now - state.lastSync) / 1000)} s ago.` : "";
    items.push(`Not connected to the triage server: this screen may be out of date.${since} Reconnecting…`);
  }
  if (state.error) items.push(state.error);
  if (h?.pipeline.error) items.push(`The camera pipeline stopped with an error: no new patients are being scored (${h.pipeline.error}).`);
  if (h?.overdue_timer.error) items.push(`The re-assessment timer failed: overdue patients may not be reported (${h.overdue_timer.error}).`);
  if (!items.length) return null;
  return (
    <div className="problems" role="alert">
      {items.map((t) => (
        <p key={t}>{t}</p>
      ))}
    </div>
  );
}
