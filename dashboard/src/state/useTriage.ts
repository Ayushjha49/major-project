// Connects the reducer to the M11 server: one WebSocket (reconnects with back-off), REST snapshots when
// the view may have missed something, a throttled queue re-read after scores, and a slow health poll.
import { useCallback, useEffect, useReducer, useRef } from "react";
import * as api from "../api/client";
import { ContractError, checkWs } from "../api/contract";
import type { AckBody, Alert } from "../api/types";
import { initialState, orphans, reducer, type State } from "./store";

export const HEALTH_POLL_MS = 5000;
export const QUEUE_THROTTLE_MS = 500;
const BACKOFF_MS = [1000, 2000, 5000, 10000];

export interface Triage {
  state: State;
  acknowledge: (alertId: string, body: AckBody) => Promise<Alert>;
  resync: () => void;
}

function describe(e: unknown): string {
  if (e instanceof ContractError) return `Dashboard and server disagree: ${e.message}. Do not rely on this screen.`;
  return e instanceof Error ? e.message : String(e);
}

export function useTriage(wsUrl: string = api.wsUrl()): Triage {
  const [state, dispatch] = useReducer(reducer, initialState);
  const ref = useRef(state);
  ref.current = state;
  const syncing = useRef(false);

  const resync = useCallback(async () => {
    if (syncing.current) return;
    syncing.current = true;
    try {
      const [health, queue, pending, decided] = await Promise.all([
        api.getHealth(), api.getQueue(), api.getAlerts("pending", 500), api.getAlerts(undefined, 40),
      ]);
      const lost = orphans(ref.current.pending, pending.items);
      dispatch({ type: "snapshot", health, queue: queue.items, pending: pending.items,
        decided: decided.items.filter((a) => a.status !== "pending"), now: Date.now() });
      for (const id of lost) dispatch({ type: "alert", alert: await api.getAlert(id), sessionId: health.session_id });
      dispatch({ type: "error", error: null });
    } catch (e) {
      dispatch({ type: "error", error: describe(e) });
    } finally {
      syncing.current = false;
    }
  }, []);

  // WebSocket with reconnect
  useEffect(() => {
    let ws: WebSocket | null = null;
    let attempt = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let closed = false;
    const connect = () => {
      dispatch({ type: "conn", conn: "connecting" });
      ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        attempt = 0;
        dispatch({ type: "conn", conn: "open" });
      };
      ws.onmessage = (e: MessageEvent<string>) => {
        try {
          dispatch({ type: "ws", msg: checkWs(JSON.parse(e.data)), now: Date.now() });
        } catch (err) {
          dispatch({ type: "error", error: describe(err) });
        }
      };
      ws.onclose = () => {
        if (closed) return;
        dispatch({ type: "conn", conn: "closed" });
        timer = setTimeout(connect, BACKOFF_MS[Math.min(attempt++, BACKOFF_MS.length - 1)]);
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(timer);
      ws?.close();
    };
  }, [wsUrl]);

  // re-read over REST whenever the view may be incomplete (start, reconnect, gap, skipped seq)
  useEffect(() => {
    if (state.needsResync && state.conn === "open") void resync();
  }, [state.needsResync, state.conn, resync]);

  // queue re-read after new scores / overdue reports, at most every QUEUE_THROTTLE_MS
  useEffect(() => {
    if (!state.queueStale) return;
    const t = setTimeout(() => {
      api.getQueue()
        .then((q) => dispatch({ type: "queue", items: q.items, watermark: q.watermark, now: Date.now() }))
        .catch((e: unknown) => dispatch({ type: "error", error: describe(e) }));
    }, QUEUE_THROTTLE_MS);
    return () => clearTimeout(t);
  }, [state.queueStale]);

  // health (stream clock, pipeline state) every HEALTH_POLL_MS
  useEffect(() => {
    const poll = () =>
      api.getHealth()
        .then((health) => dispatch({ type: "health", health, now: Date.now() }))
        .catch((e: unknown) => dispatch({ type: "error", error: describe(e) }));
    void poll();
    const t = setInterval(poll, HEALTH_POLL_MS);
    return () => clearInterval(t);
  }, []);

  const acknowledge = useCallback(async (alertId: string, body: AckBody) => {
    try {
      const r = await api.acknowledge(alertId, body);
      dispatch({ type: "alert", alert: { ...r.alert, session_id: r.session_id }, sessionId: r.session_id });
      return r.alert;
    } catch (e) {
      if (e instanceof api.ApiError && e.status === 409) void resync(); // someone else decided: show it
      throw e;
    }
  }, [resync]);

  return { state, acknowledge, resync: () => void resync() };
}
