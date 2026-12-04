import { useState } from "react";
import { ApiError } from "../api/client";
import { CATEGORIES, type AckBody, type Alert, type Category, type Decision } from "../api/types";
import { ALERT_KIND, fmtP, fmtStream, fmtWall, riskTip } from "../lib/format";
import { CategoryChip } from "./CategoryChip";

interface Props {
  alert: Alert;
  nurseId: string;
  currentSession: string | null;
  /** Stream time the patient was first seen (from the queue), if the queue still has them. */
  arrivedT?: number | null;
  onDecide: (alertId: string, body: AckBody) => Promise<unknown>;
}

const LABEL: Record<Decision, string> = {
  confirm: "Confirm: patient needs urgent review",
  dismiss: "Dismiss: alert not warranted",
};

/** One pending alert, readable at a glance: badge, patient, arrival and one plain line. The model's
 *  numbers are in the collapsed details. Recording a decision takes two steps (choose, then record as
 *  <nurse id>), so a stray click cannot close an alert. */
export function AlertCard({ alert: a, nurseId, currentSession, arrivedT, onDecide }: Props) {
  const [choice, setChoice] = useState<Decision | null>(null);
  const [category, setCategory] = useState<Category | "">("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const nurse = nurseId.trim();
  const earlier = a.session_id !== undefined && currentSession !== null && a.session_id !== currentSession;
  const latest = a.updates[a.updates.length - 1];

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
    <article className={`alert-card kind-${a.kind} cat-${(a.suggested || "none").toLowerCase()}`}
      aria-label={`alert ${a.camera} patient ${a.track_id}`}>
      <header className="alert-head">
        <CategoryChip category={a.suggested} size="lg" />
        <h3>
          Patient #{a.track_id} <span className="sep" aria-hidden="true">·</span>{" "}
          {arrivedT !== null && arrivedT !== undefined ? `arrived ${fmtStream(arrivedT)}` : `alert at ${fmtStream(a.created_t)}`}
        </h3>
        <p className="alert-line">
          <strong>{ALERT_KIND[a.kind] ?? a.kind}</strong>
          <span className="muted"> · raised {fmtWall(a.created_wall)} · {a.camera} camera</span>
        </p>
      </header>
      {earlier && <p className="earlier">From an earlier server session ({a.session_id}). Still awaiting a decision.</p>}

      {choice && (
        <div className="decide">
          <p className="decide-title">{LABEL[choice]}</p>
          <div className="decide-fields">
            <label>
              <span>Your triage category (optional)</span>
              <select value={category} onChange={(e) => setCategory(e.target.value as Category | "")}>
                <option value="">— not given —</option>
                {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label className="grow">
              <span>Note (optional)</span>
              <input value={note} maxLength={2000} onChange={(e) => setNote(e.target.value)} />
            </label>
          </div>
          {!nurse && <p className="hint warn">Enter your staff ID at the top to record a decision.</p>}
          <div className="actions">
            <button type="button" className={`btn ${choice === "confirm" ? "btn-confirm" : "btn-dark"}`} disabled={!nurse || busy}
              onClick={record}>
              {busy ? "Recording…" : `Record as ${nurse || "…"}`}
            </button>
            <button type="button" className="btn btn-ghost" disabled={busy} onClick={() => { setChoice(null); setError(null); }}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {error && <p className="error" role="alert">{error}</p>}

      <div className="card-foot">
        {!choice && (
          <div className="actions">
            <button type="button" className="btn btn-confirm" onClick={() => setChoice("confirm")}>{LABEL.confirm}</button>
            <button type="button" className="btn btn-dismiss" onClick={() => setChoice("dismiss")}>{LABEL.dismiss}</button>
          </div>
        )}
        <details className="more">
          <summary>Details</summary>
          <dl className="kv">
            <dt title={riskTip(a.tau)}>RED risk at alert (p<sub>RED</sub>)</dt>
            <dd className="num">{fmtP(a.p_red)}</dd>
            <dt>RED alert level (τ)</dt>
            <dd className="num">{fmtP(a.tau)}</dd>
            <dt>Model's reason</dt>
            <dd>{a.reason}</dd>
            {latest && (
              <>
                <dt>Later scores</dt>
                <dd>{a.updates.length}, latest p<sub>RED</sub> {fmtP(latest.p_red)} at {fmtStream(latest.t)}</dd>
              </>
            )}
            <dt>Raised</dt>
            <dd>{fmtWall(a.created_wall)} (stream {fmtStream(a.created_t)})</dd>
            <dt>Camera · track</dt>
            <dd>{a.camera} · #{a.track_id}</dd>
          </dl>
        </details>
      </div>
    </article>
  );
}
