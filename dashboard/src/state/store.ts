// Dashboard state as a pure reducer, so every rule below is unit-tested without a browser or server.
//
// Rules (ADR-052):
// * The server is the source of truth. The dashboard never decides anything about a patient. It shows
//   what the server stored and sends a named nurse's decision.
// * WebSocket events are de-duplicated by `seq` (the server can send one twice around connect time).
//   A skipped `seq`, a `gap` message or a reconnect marks the view for a REST re-read (`needsResync`).
// * An alert never moves back from decided to pending. A stale REST snapshot cannot undo a decision
//   that already arrived on the WebSocket.
// * Memory is bounded: pending cards (at most the server's page), the last DECIDED_KEEP decisions and the
//   queue (the server's bounded track table). No event log is kept in the browser; the audit log is on
//   the server.
import type { Alert, Health, QueueItem, WsMessage } from "../api/types";

export const DECIDED_KEEP = 20;
export const WATERMARK = "PIPELINE TEST — NOT RESEARCH RESULTS";

export type Connection = "connecting" | "open" | "closed";

export interface State {
  health: Health | null;
  sessionId: string | null;
  watermark: string | null;
  pipelineTest: boolean; // until the server says otherwise, assume pipeline test (safe default)
  queue: QueueItem[];
  pending: Alert[]; // newest first
  decided: Alert[]; // newest first, at most DECIDED_KEEP
  lastSeq: number;
  streamT: number | null;
  conn: Connection;
  needsResync: boolean;
  queueStale: boolean;
  error: string | null;
  lastSync: number | null; // Date.now() of the last successful REST snapshot or WebSocket message
}

export const initialState: State = {
  health: null,
  sessionId: null,
  watermark: null,
  pipelineTest: true,
  queue: [],
  pending: [],
  decided: [],
  lastSeq: 0,
  streamT: null,
  conn: "connecting",
  needsResync: true,
  queueStale: false,
  error: null,
  lastSync: null,
};

export type Action =
  | { type: "conn"; conn: Connection }
  | { type: "health"; health: Health; now: number }
  | { type: "queue"; items: QueueItem[]; watermark: string | null; now: number }
  | { type: "snapshot"; health: Health; queue: QueueItem[]; pending: Alert[]; decided: Alert[]; now: number }
  | { type: "ws"; msg: WsMessage; now: number }
  | { type: "alert"; alert: Alert; sessionId: string }
  | { type: "error"; error: string | null };

const decided = (a: Alert) => a.status !== "pending";

/** Which of two copies of one alert is newer: a decision beats pending; then more updates. */
function newer(a: Alert, b: Alert): Alert {
  if (decided(a) !== decided(b)) return decided(a) ? a : b;
  return b.updates.length >= a.updates.length ? b : a;
}

function upsert(state: State, incoming: Alert, sessionId?: string): State {
  const known = state.pending.find((x) => x.alert_id === incoming.alert_id) ??
    state.decided.find((x) => x.alert_id === incoming.alert_id);
  let a = known ? newer(known, incoming) : incoming;
  if (a.session_id === undefined) a = { ...a, session_id: known?.session_id ?? sessionId };
  const pending = state.pending.filter((x) => x.alert_id !== a.alert_id);
  const rest = state.decided.filter((x) => x.alert_id !== a.alert_id);
  if (decided(a)) return { ...state, pending, decided: [a, ...rest].slice(0, DECIDED_KEEP) };
  return { ...state, pending: [a, ...pending], decided: rest };
}

function setWatermark(state: State, watermark: string | null, pipelineTest?: boolean): State {
  const pt = pipelineTest ?? (watermark !== null ? true : state.pipelineTest);
  return { ...state, watermark: watermark ?? (pt ? WATERMARK : null), pipelineTest: pt };
}

export function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "conn":
      return {
        ...state,
        conn: action.conn,
        needsResync: state.needsResync || action.conn === "open", // re-read whatever happened while away
      };
    case "error":
      return { ...state, error: action.error };
    case "health": {
      const h = action.health;
      const s = setWatermark(state, h.watermark, h.pipeline_test);
      return {
        ...s,
        health: h,
        sessionId: h.session_id,
        streamT: h.stream_t ?? state.streamT,
        lastSync: action.now,
      };
    }
    case "queue":
      return { ...setWatermark(state, action.watermark), queue: action.items, queueStale: false, lastSync: action.now };
    case "snapshot": {
      // REST adds and updates cards; it never silently drops a card that is shown as pending (an alert
      // created after the REST read may already have arrived on the WebSocket). The hook re-reads such
      // cards one by one (`orphans`).
      let s: State = reducer(state, { type: "health", health: action.health, now: action.now });
      for (const a of [...action.decided].reverse()) s = upsert(s, a);
      for (const a of [...action.pending].reverse()) s = upsert(s, a);
      return {
        ...s,
        queue: action.queue,
        lastSeq: Math.max(state.lastSeq, action.health.last_seq),
        needsResync: false,
        queueStale: false,
      };
    }
    case "alert":
      return upsert(state, action.alert, action.sessionId);
    case "ws": {
      const m = action.msg;
      if (m.type === "gap") return { ...state, needsResync: true, lastSync: action.now };
      if (m.type === "hello") {
        let s = setWatermark({ ...state, sessionId: m.session_id, lastSync: action.now }, m.watermark);
        for (const a of [...m.pending_alerts].reverse()) s = upsert(s, a);
        // events up to last_seq are in the server's log; anything we have not seen is re-read over REST
        return { ...s, lastSeq: Math.max(state.lastSeq, m.last_seq), needsResync: s.needsResync || m.last_seq > state.lastSeq };
      }
      if (m.seq <= state.lastSeq) return state; // duplicate
      const skipped = state.lastSeq > 0 && m.seq > state.lastSeq + 1;
      let s = setWatermark({ ...state, lastSeq: m.seq, lastSync: action.now }, m.watermark);
      s = { ...s, streamT: Math.max(s.streamT ?? m.event.t, m.event.t), needsResync: s.needsResync || skipped };
      if (m.alert) s = upsert(s, m.alert, m.session_id);
      if (m.event.kind === "prediction" || m.event.kind === "rescore_overdue") s = { ...s, queueStale: true };
      return s;
    }
  }
}

/** Cards shown as pending that a REST snapshot did not list as pending: re-read each one. */
export function orphans(shown: Alert[], restPending: Alert[]): string[] {
  const ids = new Set(restPending.map((a) => a.alert_id));
  return shown.filter((a) => !ids.has(a.alert_id)).map((a) => a.alert_id);
}

/** Pending alert for a queue row (same camera and track), if any. */
export function pendingFor(state: Pick<State, "pending">, q: Pick<QueueItem, "camera" | "track_id">): Alert | undefined {
  return state.pending.find((a) => a.camera === q.camera && a.track_id === q.track_id);
}
