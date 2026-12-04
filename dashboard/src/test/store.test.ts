import { describe, expect, it } from "vitest";
import type { Alert, WsEvent, WsMessage } from "../api/types";
import { DECIDED_KEEP, WATERMARK, initialState, orphans, pendingFor, reducer, type State } from "../state/store";
import { session } from "./fixtures";

const replay = (msgs: WsMessage[], s: State = initialState) =>
  msgs.reduce((acc, msg) => reducer(acc, { type: "ws", msg, now: 1 }), s);
const events = session.messages.filter((m): m is WsEvent => m.type === "event");
const createdAt = session.messages.findIndex((m) => m.type === "event" && m.event.kind === "alert_created");
const pendingAlert = (session.messages[createdAt] as WsEvent).alert!;

describe("replaying the recorded demo session", () => {
  it("shows the alert as pending until the nurse's confirmation arrives", () => {
    const s = replay(session.messages.slice(0, createdAt + 1));
    expect(s.pending.map((a) => a.alert_id)).toEqual([pendingAlert.alert_id]);
    expect(s.pending[0]!.status).toBe("pending");
    expect(s.pending[0]!.session_id).toBe(session.rest.health_end.session_id);
  });

  it("ends with the alert confirmed by N07, nothing pending, every seq applied once", () => {
    const s = replay(session.messages);
    expect(s.pending).toEqual([]);
    expect(s.decided).toHaveLength(1);
    expect(s.decided[0]).toMatchObject({ status: "confirmed", nurse_id: "N07", nurse_category: "RED" });
    expect(s.lastSeq).toBe(events[events.length - 1]!.seq);
    expect(s.watermark).toBe(WATERMARK);
    expect(s.queueStale).toBe(true); // the last event (rescore_overdue) asks for a queue re-read
    expect(s.streamT).toBe(Math.max(...events.map((e) => e.event.t)));
  });

  it("ignores duplicates (the server may send one twice around connect time)", () => {
    const once = replay(session.messages);
    const twice = replay([...session.messages, ...events.slice(-3)], initialState);
    expect(twice).toEqual(once);
  });
});

describe("staying in step with the server", () => {
  it("re-reads over REST after a skipped seq, a gap, or a reconnect", () => {
    const base = replay(session.messages.slice(0, 3));
    const synced = { ...base, needsResync: false };
    const last = events[events.length - 1]!;
    expect(reducer(synced, { type: "ws", msg: { ...last, seq: synced.lastSeq + 2 }, now: 1 }).needsResync).toBe(true);
    expect(reducer(synced, { type: "ws", msg: { ...last, seq: synced.lastSeq + 1 }, now: 1 }).needsResync).toBe(false);
    expect(reducer(synced, { type: "ws", msg: { type: "gap", after_seq: 3 }, now: 1 }).needsResync).toBe(true);
    expect(reducer(synced, { type: "conn", conn: "open" }).needsResync).toBe(true);
  });

  it("never moves a decided alert back to pending (a stale REST snapshot cannot undo a decision)", () => {
    const decided = replay(session.messages);
    const stale = reducer(decided, {
      type: "snapshot", health: session.rest.health_at_alert, queue: session.rest.queue_at_alert.items,
      pending: session.rest.pending_before_ack.items, decided: [], now: 2,
    });
    expect(stale.pending).toEqual([]);
    expect(stale.decided[0]!.status).toBe("confirmed");
    expect(stale.needsResync).toBe(false);
  });

  it("keeps a pending card that the REST snapshot missed, and lists it for a re-read", () => {
    const s = replay(session.messages.slice(0, createdAt + 1));
    const snap = reducer(s, {
      type: "snapshot", health: session.rest.health_at_alert, queue: [], pending: [], decided: [], now: 2,
    });
    expect(snap.pending.map((a) => a.alert_id)).toEqual([pendingAlert.alert_id]);
    expect(orphans(s.pending, [])).toEqual([pendingAlert.alert_id]);
    expect(orphans(s.pending, s.pending)).toEqual([]);
  });

  it("links a pending alert to its queue row", () => {
    const s = replay(session.messages.slice(0, createdAt + 1));
    const row = session.rest.queue_at_alert.items[0]!;
    expect(pendingFor(s, row)?.alert_id).toBe(pendingAlert.alert_id);
    expect(pendingFor(s, { camera: row.camera, track_id: row.track_id + 1 })).toBeUndefined();
  });
});

describe("bounded memory and safe defaults", () => {
  it("keeps only the last DECIDED_KEEP decisions", () => {
    let s = initialState;
    for (let i = 0; i < DECIDED_KEEP + 15; i++) {
      const a: Alert = { ...pendingAlert, alert_id: `a${i}`, status: "dismissed", nurse_id: "N01" };
      s = reducer(s, { type: "alert", alert: a, sessionId: "x" });
    }
    expect(s.decided).toHaveLength(DECIDED_KEEP);
    expect(s.decided[0]!.alert_id).toBe(`a${DECIDED_KEEP + 14}`); // newest first
  });

  it("shows the watermark until the server says the data is research data", () => {
    expect(initialState.pipelineTest).toBe(true);
    expect(reducer(initialState, { type: "health", health: session.rest.health_end, now: 1 }).watermark).toBe(WATERMARK);
    const pahs = { ...session.rest.health_end, watermark: null, pipeline_test: false };
    expect(reducer(initialState, { type: "health", health: pahs, now: 1 }).watermark).toBeNull();
    // a server that marks data as pipeline test but sends no text still gets the watermark
    const noText = { ...session.rest.health_end, watermark: null, pipeline_test: true };
    expect(reducer(initialState, { type: "health", health: noText, now: 1 }).watermark).toBe(WATERMARK);
  });
});
