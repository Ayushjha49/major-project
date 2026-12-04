import { useEffect, useState } from "react";
import type { AckBody } from "./api/types";
import { AlertsPanel, DecisionsPanel } from "./components/AlertsPanel";
import { OverduePanel, QueueTable } from "./components/QueueTable";
import { Problems, StatusBar } from "./components/StatusBar";
import { Watermark } from "./components/Watermark";
import type { State } from "./state/store";
import { useTriage } from "./state/useTriage";

interface Props {
  state: State;
  onDecide: (alertId: string, body: AckBody) => Promise<unknown>;
  now: number;
}

/** The whole screen as a function of the state (tested without a server). */
export function Dashboard({ state, onDecide, now }: Props) {
  // Kept in memory only: a shared workstation must not remember the previous nurse after a reload.
  // Self-declared, not verified (no login yet, ADR-049).
  const [nurseId, setNurseId] = useState("");
  return (
    <div className={state.watermark ? "app has-watermark" : "app"}>
      <Watermark text={state.watermark} />
      <StatusBar state={state} />
      <div className="page">
        <Problems state={state} now={now} />
        <div className="nurse">
          <label className={nurseId.trim() ? "staff" : "staff staff-empty"}>
            <span>Your staff ID</span>
            <input value={nurseId} maxLength={64} onChange={(e) => setNurseId(e.target.value)} placeholder="e.g. N07" />
          </label>
          <span className="hint">Recorded with every decision. Not verified yet: no login (deployment blocker).</span>
        </div>
        <main className="main">
          <AlertsPanel pending={state.pending} queue={state.queue} nurseId={nurseId} sessionId={state.sessionId}
            onDecide={onDecide} />
          <div className="grid">
            <QueueTable queue={state.queue} pending={state.pending} streamT={state.streamT} tau={state.health?.model.tau ?? null} />
            <aside className="col">
              <OverduePanel queue={state.queue} streamT={state.streamT} interval={state.health?.rescore_interval_s ?? null} />
              <DecisionsPanel decided={state.decided} />
            </aside>
          </div>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  const { state, acknowledge } = useTriage();
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  return <Dashboard state={state} onDecide={acknowledge} now={now} />;
}
