// A real session recorded from `scripts/serve.py --demo` (synthetic scene, pipeline-test model): every
// WebSocket message, REST snapshots, one confirmation by N07 and the refused second decision (409).
// Pipeline test data, not results. Re-record with the steps in docs/modules/dashboard.md.
import raw from "./fixtures/demo_session.json";
import type { Alert, Health, Page, QueueItem, WsMessage } from "../api/types";

export const session = raw as unknown as {
  messages: WsMessage[];
  rest: {
    pending_before_ack: Page<Alert>;
    queue_at_alert: Page<QueueItem>;
    health_at_alert: Health;
    ack: { status: number; body: { alert: Alert; session_id: string } };
    ack_again: { status: number; body: { detail: string } };
    health_end: Health;
    queue_end: Page<QueueItem>;
    alerts_end: Page<Alert>;
  };
};
