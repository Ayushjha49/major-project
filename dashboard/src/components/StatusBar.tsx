import type { State } from "../state/store";
import { fmtP, fmtStream } from "../lib/format";

const CONN: Record<State["conn"], string> = { open: "Live", connecting: "Connecting…", closed: "Disconnected" };

function pipelineState(h: State["health"]): { text: string; tone: "ok" | "warn" | "bad" | "idle" } {
  if (!h) return { text: "—", tone: "idle" };
  if (h.pipeline.error) return { text: "FAILED", tone: "bad" };
  if (h.pipeline.running) return { text: "running", tone: "ok" };
  return { text: h.pipeline.started ? "stream ended" : "not started", tone: "warn" };
}

export function StatusBar({ state }: { state: State }) {
  const h = state.health;
  const m = h?.model;
  const cam = pipelineState(h);
  return (
    <header className="topbar">
      <div className="brand">
        <h1>ED arrival triage</h1>
        <p className="subtitle">Decision support: model suggestions only. Every alert needs a nurse to confirm or dismiss it.</p>
      </div>
      <div className="status">
        <span className={`pill tone-${state.conn === "open" ? "ok" : state.conn === "connecting" ? "warn" : "bad"}`}>
          <span className="dot" aria-hidden="true" />
          <span className="pill-label">Server</span> <span className={`conn conn-${state.conn}`}>{CONN[state.conn]}</span>
        </span>
        <span className={`pill tone-${cam.tone}`}>
          <span className="pill-label">Camera</span> {cam.text}
        </span>
        <span className="pill">
          <span className="pill-label">Stream</span> <span className="num">{fmtStream(state.streamT)}</span>
        </span>
        <span className="pill">
          <span className="pill-label">Data</span> {h ? h.data_source : "—"}
        </span>
        {m && !m.tau_stable && (
          <span className="pill tone-warn" title="Too few RED validation cases to fix τ (the RED alert level) reliably">
            RED alert level unreliable (τ unstable)
          </span>
        )}
        <details className="tech">
          <summary>Model details</summary>
          <div className="tech-panel">
            <dl className="kv">
              <dt>Model</dt>
              <dd>{m ? m.name : "—"}</dd>
              <dt>RED alert level (τ)</dt>
              <dd className="num">{m ? `${fmtP(m.tau)}${m.tau_stable ? "" : " (unstable)"}` : "—"}</dd>
              <dt>Temperature (T)</dt>
              <dd className="num">{m ? fmtP(m.temperature) : "—"}</dd>
              <dt>Server session</dt>
              <dd>{h ? h.session_id : "—"}</dd>
            </dl>
            <p className="hint small">RED is suggested when the calibrated p<sub>RED</sub> ≥ τ (ADR-051).</p>
          </div>
        </details>
      </div>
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
