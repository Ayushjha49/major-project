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
      <Problems state={state} now={now} />
      <div className="nurse">
        <label>
          Your staff ID <input value={nurseId} maxLength={64} onChange={(e) => setNurseId(e.target.value)} placeholder="e.g. N07" />
        </label>
        <span className="hint">Recorded with every decision. Not verified yet: no login (deployment blocker).</span>
      </div>
      <main className="grid">
        <div className="col">
          <AlertsPanel pending={state.pending} nurseId={nurseId} sessionId={state.sessionId} onDecide={onDecide} />
          <OverduePanel queue={state.queue} streamT={state.streamT} interval={state.health?.rescore_interval_s ?? null} />
        </div>
        <div className="col">
          <QueueTable queue={state.queue} pending={state.pending} streamT={state.streamT} tau={state.health?.model.tau ?? null} />
          <DecisionsPanel decided={state.decided} />
        </div>
      </main>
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
