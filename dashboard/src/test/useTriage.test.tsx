// The hook against a fake server: the WebSocket replays the recorded session; REST answers come from the
// same recording. Checks the wiring: re-read on connect, live events applied, decision sent.
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useTriage } from "../state/useTriage";
import { session } from "./fixtures";

class FakeSocket {
  static last: FakeSocket | null = null;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  constructor(readonly url: string) {
    FakeSocket.last = this;
  }
  close() {}
  emit(msg: unknown) {
    this.onmessage?.({ data: JSON.stringify(msg) });
  }
}

const calls: string[] = [];
function fakeFetch(url: string, init?: RequestInit) {
  calls.push(`${init?.method ?? "GET"} ${url}`);
  const r = session.rest;
  const body = url.startsWith("/health") ? r.health_at_alert
    : url.startsWith("/queue") ? r.queue_at_alert
    : url.includes("/ack") ? r.ack.body
    : url.includes("status=pending") ? r.pending_before_ack
    : { watermark: r.health_end.watermark, items: [] };
  return Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
}

beforeEach(() => {
  calls.length = 0;
  vi.stubGlobal("WebSocket", FakeSocket);
  vi.stubGlobal("fetch", vi.fn(fakeFetch));
});
afterEach(() => vi.unstubAllGlobals());

describe("useTriage", () => {
  it("re-reads the server on connect, applies live events, and records a decision", async () => {
    const { result } = renderHook(() => useTriage("ws://test/ws"));
    expect(result.current.state.conn).toBe("connecting");
    const ws = FakeSocket.last!;
    act(() => ws.onopen?.());
    await waitFor(() => expect(result.current.state.needsResync).toBe(false));
    expect(calls).toEqual(expect.arrayContaining(["GET /health", "GET /queue", "GET /alerts?limit=500&status=pending"]));
    expect(result.current.state.pending).toHaveLength(1);

    const createdAt = session.messages.findIndex((m) => m.type === "event" && m.event.kind === "alert_created");
    act(() => session.messages.slice(createdAt + 1, createdAt + 3).forEach((m) => ws.emit(m)));
    expect(result.current.state.error).toBeNull();

    const id = result.current.state.pending[0]!.alert_id;
    await act(async () => {
      await result.current.acknowledge(id, { nurse_id: "N07", decision: "confirm" });
    });
    expect(calls).toContain(`POST /alerts/${id}/ack`);
    expect(result.current.state.pending).toEqual([]);
    expect(result.current.state.decided[0]).toMatchObject({ alert_id: id, status: "confirmed", nurse_id: "N07" });
  });

  it("shows a contract error instead of applying a malformed message", async () => {
    const { result } = renderHook(() => useTriage("ws://test/ws"));
    act(() => FakeSocket.last!.emit({ type: "event", seq: 99 }));
    expect(result.current.state.error).toMatch(/Dashboard and server disagree/);
    expect(result.current.state.lastSeq).toBe(0);
  });
});
