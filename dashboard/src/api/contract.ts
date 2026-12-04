// Runtime check of server messages against contract.json. A server that changed shape must produce a
// visible error, not a silently wrong queue (a missing p_red would otherwise read as 0, i.e. "GREEN").
import contract from "./contract.json";

export type Shape = Exclude<keyof typeof contract, "_comment">;

export class ContractError extends Error {}

export function missingKeys(obj: unknown, shape: Shape): string[] {
  if (obj === null || typeof obj !== "object") return [...contract[shape]];
  return contract[shape].filter((k) => !(k in (obj as Record<string, unknown>)));
}

export function check<T>(obj: unknown, ...shapes: Shape[]): T {
  for (const s of shapes) {
    const missing = missingKeys(obj, s);
    if (missing.length) throw new ContractError(`server response (${s}) is missing: ${missing.join(", ")}`);
  }
  return obj as T;
}

export const checkAlert = (a: unknown) => check<import("./types").Alert>(a, "alert");

export function checkHealth(h: unknown) {
  const v = check<import("./types").Health>(h, "health");
  check(v.model, "health.model");
  check(v.pipeline, "health.pipeline");
  check(v.overdue_timer, "health.overdue_timer");
  return v;
}

export function checkWs(m: unknown): import("./types").WsMessage {
  const t = (m as { type?: unknown } | null)?.type;
  if (t === "hello") {
    const v = check<import("./types").WsHello>(m, "ws_hello");
    v.pending_alerts.forEach((a) => check(a, "alert", "alert_item"));
    return v;
  }
  if (t === "event") {
    const v = check<import("./types").WsEvent>(m, "ws_event");
    check(v.event, "ws_event.event");
    if (v.alert !== null) checkAlert(v.alert);
    return v;
  }
  if (t === "gap") return check<import("./types").WsGap>(m, "ws_gap");
  throw new ContractError(`unknown WebSocket message type: ${String(t)}`);
}
