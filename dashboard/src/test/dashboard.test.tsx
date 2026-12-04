import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
import type { WsEvent } from "../api/types";
import { Dashboard } from "../App";
import { initialState, reducer, WATERMARK, type State } from "../state/store";
import { session } from "./fixtures";

afterEach(cleanup);

const createdAt = session.messages.findIndex((m) => m.type === "event" && m.event.kind === "alert_created");
function stateAt(n: number, extra: Partial<State> = {}): State {
  let s = reducer(initialState, { type: "conn", conn: "open" });
  s = reducer(s, { type: "health", health: session.rest.health_at_alert, now: 1 });
  for (const msg of session.messages.slice(0, n)) s = reducer(s, { type: "ws", msg, now: 1 });
  return { ...s, queue: session.rest.queue_at_alert.items, ...extra };
}
const withAlert = () => stateAt(createdAt + 1);

describe("Dashboard", () => {
  it("shows the PIPELINE TEST watermark for synthetic data, and none for research data", () => {
    render(<Dashboard state={withAlert()} onDecide={vi.fn()} now={0} />);
    expect(screen.getByRole("note", { name: "watermark" }).textContent).toContain(WATERMARK);
    cleanup();
    render(<Dashboard state={{ ...withAlert(), watermark: null, pipelineTest: false }} onDecide={vi.fn()} now={0} />);
    expect(screen.queryByRole("note", { name: "watermark" })).toBeNull();
  });

  it("shows each patient's category as text, its p_RED and the pending alert in the queue", () => {
    render(<Dashboard state={withAlert()} onDecide={vi.fn()} now={0} />);
    const row = document.querySelector('tr[data-key="entry:1"]') as HTMLElement;
    const q = session.rest.queue_at_alert.items[0]!;
    expect(within(row).getByText(q.suggested)).toBeTruthy();
    expect(within(row).getByText(q.p_red.toFixed(2))).toBeTruthy();
    expect(within(row).getByText("alert pending")).toBeTruthy();
  });

  it("needs a named nurse and two steps before it sends a decision", async () => {
    const onDecide = vi.fn().mockResolvedValue({});
    render(<Dashboard state={withAlert()} onDecide={onDecide} now={0} />);
    fireEvent.click(screen.getByRole("button", { name: /^Confirm/ }));
    expect(onDecide).not.toHaveBeenCalled(); // first click only opens the form
    const record = screen.getByRole("button", { name: /^Record as/ }) as HTMLButtonElement;
    expect(record.disabled).toBe(true); // no staff id yet
    expect(screen.getByText(/Enter your staff ID/)).toBeTruthy();

    fireEvent.change(screen.getByPlaceholderText("e.g. N07"), { target: { value: " N07 " } });
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "RED" } });
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Record as N07" })));
    const alertId = (session.messages[createdAt] as WsEvent).alert!.alert_id;
    expect(onDecide).toHaveBeenCalledWith(alertId, { nurse_id: "N07", decision: "confirm", nurse_category: "RED" });
  });

  it("tells the nurse when someone else already decided (409)", async () => {
    const onDecide = vi.fn().mockRejectedValue(new ApiError(409, session.rest.ack_again.body.detail));
    render(<Dashboard state={withAlert()} onDecide={onDecide} now={0} />);
    fireEvent.change(screen.getByPlaceholderText("e.g. N07"), { target: { value: "N08" } });
    fireEvent.click(screen.getByRole("button", { name: /^Dismiss/ }));
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Record as N08" })));
    expect(screen.getByRole("alert").textContent).toMatch(/Already decided by someone else: .*confirmed by N07/);
  });

  it("lists patients who were not re-assessed, and the recorded decision", () => {
    const s = stateAt(session.messages.length, { queue: session.rest.queue_end.items, health: session.rest.health_end,
      streamT: session.rest.health_end.stream_t });
    render(<Dashboard state={s} onDecide={vi.fn()} now={0} />);
    const overdue = screen.getByRole("region", { name: /Not re-assessed/ });
    expect(within(overdue).getByText(/entry · #1/)).toBeTruthy();
    expect(within(overdue).getByText(/check on the patient in person/)).toBeTruthy();
    const decisions = screen.getByRole("region", { name: "Recent decisions" });
    expect(within(decisions).getByText("confirmed")).toBeTruthy();
    expect(within(decisions).getByText("N07")).toBeTruthy();
    expect(screen.getByText("No alerts are waiting for a decision.")).toBeTruthy();
  });

  it("says plainly when the screen may be out of date or the server shape changed", () => {
    render(<Dashboard state={{ ...withAlert(), conn: "closed", lastSync: 0, error: "Dashboard and server disagree: x" }}
      onDecide={vi.fn()} now={12_000} />);
    const banner = screen.getByRole("alert");
    expect(banner.textContent).toContain("Not connected to the triage server: this screen may be out of date. Last update 12 s ago.");
    expect(banner.textContent).toContain("Dashboard and server disagree");
  });

  it("marks an alert left pending by an earlier server session", () => {
    const s = withAlert();
    const old = { ...s.pending[0]!, session_id: "20261201-000000-abcdef" };
    render(<Dashboard state={{ ...s, pending: [old] }} onDecide={vi.fn()} now={0} />);
    expect(screen.getByText(/From an earlier server session \(20261201-000000-abcdef\)/)).toBeTruthy();
  });
});
