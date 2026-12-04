// REST calls to the M11 server (same origin; see vite.config.ts for the dev proxy).
import { check, checkAlert, checkHealth } from "./contract";
import type { AckBody, AckResponse, Alert, AlertStatus, Health, Page, QueueItem } from "./types";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request(path: string, init?: RequestInit): Promise<unknown> {
  const r = await fetch(path, { ...init, headers: { "content-type": "application/json", ...init?.headers } });
  const body: unknown = await r.json().catch(() => null);
  if (!r.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail;
    const msg = typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : r.statusText;
    throw new ApiError(r.status, msg);
  }
  return body;
}

export async function getHealth(): Promise<Health> {
  return checkHealth(await request("/health"));
}

export async function getQueue(): Promise<Page<QueueItem>> {
  const p = check<Page<QueueItem>>(await request("/queue"), "list");
  p.items.forEach((q) => check(q, "queue_item"));
  return p;
}

export async function getAlerts(status?: AlertStatus, limit = 200): Promise<Page<Alert>> {
  const q = new URLSearchParams({ limit: String(limit), ...(status ? { status } : {}) });
  const p = check<Page<Alert>>(await request(`/alerts?${q}`), "list");
  p.items.forEach((a) => check(a, "alert", "alert_item"));
  return p;
}

export async function acknowledge(alertId: string, body: AckBody): Promise<AckResponse> {
  const r = check<AckResponse>(
    await request(`/alerts/${encodeURIComponent(alertId)}/ack`, { method: "POST", body: JSON.stringify(body) }),
    "ack_response",
  );
  checkAlert(r.alert);
  return r;
}

export function wsUrl(loc: Location = window.location): string {
  return `${loc.protocol === "https:" ? "wss" : "ws"}://${loc.host}/ws`;
}

export async function getAlert(alertId: string): Promise<Alert> {
  const r = check<{ alert: Alert; session_id: string }>(await request(`/alerts/${encodeURIComponent(alertId)}`), "ack_response");
  return { ...checkAlert(r.alert), session_id: r.session_id };
}
