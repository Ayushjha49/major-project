import { describe, expect, it } from "vitest";
import { ContractError, check, checkHealth, checkWs, missingKeys } from "../api/contract";
import { session } from "./fixtures";

describe("contract.json against real server output", () => {
  it("accepts every recorded message and response", () => {
    for (const m of session.messages) expect(() => checkWs(m)).not.toThrow();
    expect(() => checkHealth(session.rest.health_end)).not.toThrow();
    for (const q of session.rest.queue_end.items) expect(missingKeys(q, "queue_item")).toEqual([]);
    for (const a of session.rest.alerts_end.items) expect(missingKeys(a, "alert")).toEqual([]);
    expect(missingKeys(session.rest.ack.body, "ack_response")).toEqual([]);
  });

  it("refuses a changed shape instead of showing a wrong value", () => {
    const { p_red: _dropped, ...row } = session.rest.queue_end.items[0]!;
    expect(() => check(row, "queue_item")).toThrow(ContractError);
    expect(() => check(row, "queue_item")).toThrow(/p_red/);
    expect(() => checkWs({ type: "surprise" })).toThrow(ContractError);
    expect(() => checkWs(null)).toThrow(ContractError);
  });
});
