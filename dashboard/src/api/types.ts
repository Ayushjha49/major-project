// Shapes of the M11 server's responses that the dashboard reads (triage/core/types.py, triage/serve).
// The required keys are listed once in contract.json and checked on both sides.

export type Category = "GREEN" | "YELLOW" | "RED";
export const CATEGORIES: readonly Category[] = ["GREEN", "YELLOW", "RED"]; // class indices 0, 1, 2 (ADR-001)

export type AlertStatus = "pending" | "confirmed" | "dismissed";
export type Decision = "confirm" | "dismiss";

export interface Health {
  watermark: string | null;
  session_id: string;
  data_source: string;
  pipeline_test: boolean;
  model: { name: string; tau: number; tau_stable: boolean; temperature: number; pipeline_test: boolean };
  pipeline: { started: boolean; running: boolean; error: string | null };
  stream_t: number | null;
  pending_alerts: number;
  last_seq: number;
  overdue_timer: { every_s: number; error: string | null };
  rescore_interval_s: number | null;
}

export interface Page<T> {
  watermark: string | null;
  items: T[];
}

/** One tracked patient (Rescorer.queue): latest calibrated score; times are stream seconds. */
export interface QueueItem {
  key: string;
  camera: string;
  track_id: number;
  first_t: number;
  last_t: number;
  scores: number;
  p_red: number;
  flag: boolean; // calibrated p_RED >= τ
  suggested: Category | ""; // evaluation rule at τ (ADR-051)
  probs: Record<Category, number>;
  overdue: boolean;
}

export interface Alert {
  alert_id: string;
  camera: string;
  track_id: number;
  kind: "red_threshold" | "rising_trend" | string;
  status: AlertStatus;
  created_t: number;
  created_wall: string | null;
  p_red: number;
  tau: number;
  suggested: Category | "";
  reason: string;
  updates: { t: number; clip_id: string; p_red: number; kind: string }[];
  nurse_id: string | null;
  decided_wall: string | null;
  note: string | null;
  nurse_category: Category | null;
  pipeline_test: boolean;
  session_id?: string; // REST lists; WebSocket alerts belong to the message's session
}

export interface TriageEvent {
  kind: string;
  t: number;
  wall: string;
  camera: string;
  track_id: number;
  clip_id: string | null;
  alert_id: string | null;
  detail: Record<string, unknown>;
}

export interface WsHello {
  type: "hello";
  session_id: string;
  last_seq: number;
  pending_alerts: Alert[];
  watermark: string | null;
}
export interface WsEvent {
  type: "event";
  seq: number;
  session_id: string;
  event: TriageEvent;
  alert: Alert | null;
  watermark: string | null;
}
export interface WsGap {
  type: "gap";
  after_seq: number;
}
export type WsMessage = WsHello | WsEvent | WsGap;

export interface AckBody {
  nurse_id: string;
  decision: Decision;
  note?: string;
  nurse_category?: Category;
}
export interface AckResponse {
  watermark: string | null;
  alert: Alert;
  session_id: string;
}
