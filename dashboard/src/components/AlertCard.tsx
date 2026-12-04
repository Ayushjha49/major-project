import { useState } from "react";
import { ApiError } from "../api/client";
import { CATEGORIES, type AckBody, type Alert, type Category, type Decision } from "../api/types";
import { ALERT_KIND, fmtP, fmtStream, fmtWall } from "../lib/format";
import { CategoryChip } from "./CategoryChip";

interface Props {
  alert: Alert;
  nurseId: string;
  currentSession: string | null;
  onDecide: (alertId: string, body: AckBody) => Promise<unknown>;
}

const LABEL: Record<Decision, string> = {
  confirm: "Confirm: patient needs urgent review",
  dismiss: "Dismiss: alert not warranted",
};

/** One pending alert. Recording a decision takes two steps (choose, then record as <nurse id>), so a
 *  stray click cannot close an alert. */
export function AlertCard({ alert: a, nurseId, currentSession, onDecide }: Props) {
  const [choice, setChoice] = useState<Decision | null>(null);
  const [category, setCategory] = useState<Category | "">("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const nurse = nurseId.trim();
  const earlier = a.session_id !== undefined && currentSession !== null && a.session_id !== currentSession;

  async function record() {
    if (!choice || !nurse) return;
    setBusy(true);
    setError(null);
    try {
      await onDecide(a.alert_id, { nurse_id: nurse, decision: choice, ...(category ? { nurse_category: category } : {}),
        ...(note.trim() ? { note: note.trim() } : {}) });
    } catch (e) {
      setError(e instanceof ApiError && e.status === 409 ? `Already decided by someone else: ${e.message}`
        : `Not recorded: ${e instanceof Error ? e.message : String(e)}`);
      setBusy(false);
    }
  }

  return (
    <article className={`alert-card kind-${a.kind}`} aria-label={`alert ${a.camera} patient ${a.track_id}`}>
      <header>
        <h3>
          {ALERT_KIND[a.kind] ?? a.kind} — {a.camera} · patient #{a.track_id}
        </h3>
        <span className="since">raised {fmtWall(a.created_wall)} (stream {fmtStream(a.created_t)})</span>
      </header>
      {earlier && <p className="earlier">From an earlier server session ({a.session_id}). Still awaiting a decision.</p>}
      <p className="reason">
        Model: <CategoryChip category={a.suggested} /> {a.reason}
        {a.updates.length > 0 && ` · ${a.updates.length} later score${a.updates.length > 1 ? "s" : ""}, latest p_RED ${fmtP(a.updates[a.updates.length - 1]?.p_red)}`}
      </p>

      {!choice && (
        <div className="actions">
          <button type="button" className="btn-confirm" onClick={() => setChoice("confirm")}>{LABEL.confirm}</button>
          <button type="button" className="btn-dismiss" onClick={() => setChoice("dismiss")}>{LABEL.dismiss}</button>
        </div>
      )}
      {choice && (
        <div className="decide">
          <p><strong>{LABEL[choice]}</strong></p>
          <label>
            Your triage category (optional){" "}
            <select value={category} onChange={(e) => setCategory(e.target.value as Category | "")}>
              <option value="">— not given —</option>
              {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </label>
          <label>
            Note (optional) <input value={note} maxLength={2000} onChange={(e) => setNote(e.target.value)} />
          </label>
          {!nurse && <p className="hint">Enter your staff ID at the top to record a decision.</p>}
          <div className="actions">
            <button type="button" className={choice === "confirm" ? "btn-confirm" : "btn-dismiss"} disabled={!nurse || busy} onClick={record}>
              {busy ? "Recording…" : `Record as ${nurse || "…"}`}
            </button>
            <button type="button" disabled={busy} onClick={() => { setChoice(null); setError(null); }}>Cancel</button>
          </div>
        </div>
      )}
      {error && <p className="error" role="alert">{error}</p>}
    </article>
  );
}
