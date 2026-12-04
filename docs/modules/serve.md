# Module: `triage.serve`

The serving layer puts the live loop (M10) behind an HTTP server for the dashboard (M12). It writes
every event to a SQLite audit log and pushes it to dashboards over a WebSocket. It also runs the
**re-score-overdue check on a timer** (the M10 open item). The server records and relays alerts.
**Only a named nurse closes an alert**; nothing in this module decides anything about a patient.

```
 FrameSource ─► ClockedSource (ticks StreamClock; stop; optional real-time replay)
                   │  pipeline thread: LiveTriage.run(...)  (segmentation → engine → re-scoring → alerts)
                   ▼
 LiveTriage ──on_event(TriageEvent)──► TriageService._on_event
                                          ├─► AuditStore.append   (SQLite: seq, hash chain, alert state)  ① store
                                          └─► Hub.publish         (WebSocket fan-out, bounded queues)     ② then publish
 overdue timer thread ──every overdue_check_s──► LiveTriage.check_overdue(StreamClock.now())
 POST /alerts/{id}/ack ──► TriageService.acknowledge ──► AlertManager.acknowledge (named nurse) ──► event
```

| File | Responsibility |
|---|---|
| `store.py` | `AuditStore`: `events` (append-only by trigger, hash-chained), `sessions`, `alerts` (latest card state), `meta` (one data source per file); `verify_chain` |
| `clock.py` | `StreamClock` (stream time that keeps running when frames stop); `ClockedSource` (ticks the clock, stops cleanly, paces replays) |
| `hub.py` | `Hub`: thread-safe publish into the event loop; bounded queue per client; `gap` message when a client falls behind |
| `service.py` | `TriageService`: wiring, overdue timer, pipeline thread, acknowledgements (including alerts from an earlier session), status |
| `app.py` | `create_app(service)`: FastAPI endpoints and the WebSocket |

Config: `configs/serve/default.yaml` (localhost, port 8000, `overdue_check_s: 30`, `ws_queue: 256`,
`max_page: 500`) and `synthetic.yaml` (demo: 1 s timer, real-time replay). The live loop is still
configured by `configs/inference/`, and the model, T and τ still come from the run folder.

```bash
uv run python scripts/serve.py --demo           # synthetic scene, no weights (pipeline test)
uv run python scripts/serve.py --run outputs/runs/<exp>/<ts> --input rec.mp4 --source mock_ed --out outputs/live/cam1
# then http://127.0.0.1:8000/docs, /health, /alerts, ws://127.0.0.1:8000/ws
curl -X POST localhost:8000/alerts/<id>/ack -H 'content-type: application/json' \
     -d '{"nurse_id": "N07", "decision": "confirm", "nurse_category": "RED"}'
```

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | session, model (τ, T, τ stable, train sources), pipeline and timer state, pending count, last `seq`, peak RSS |
| GET | `/queue` | tracked patients, highest latest p_RED first, with `overdue`, `suggested` (class at τ, ADR-051) and calibrated `probs` |
| GET | `/alerts?status=pending\|confirmed\|dismissed` | alert cards from **all sessions** with their `session_id` |
| GET | `/alerts/{id}` | one card and all its events |
| POST | `/alerts/{id}/ack` | body `{nurse_id, decision: confirm\|dismiss, note?, nurse_category?}` → 200; 404 unknown; **409 already decided**; 422 no nurse id / invalid |
| GET | `/predictions?limit=` | the latest clip scores of this session (calibrated probabilities, flag, τ, quality flags, latency) |
| GET | `/events?after=&limit=&kind=&alert_id=` | the audit trail in `seq` order (resume point for WebSocket gaps) |
| GET | `/sessions` | each server start: model, git revision, settings, watermark |
| GET | `/audit/verify` | `{ok, checked, first_bad_seq, last_hash}` |
| WS | `/ws` | `hello` (`last_seq`, pending cards), then `{"type": "event", seq, event, alert, watermark}` per event; `{"type": "gap", after_seq}` if the client fell behind |
| GET | `/ui/` | the built M12 dashboard (`dashboard_dir` in the serve config); `/` redirects there (ADR-050, `docs/modules/dashboard.md`) |

Lists are `{"watermark", "items"}`. Objects carry `watermark`. For non-PAHS data the watermark is
`PIPELINE TEST — NOT RESEARCH RESULTS`, as everywhere else (ADR-004). The OpenAPI schema at `/docs` is
what the M12 dashboard reads, but responses are untyped dictionaries, so the fields the dashboard
reads are listed in `dashboard/src/api/contract.json` and checked on both sides (ADR-050).

## Design

**Store first, then publish (ADR-048).** An event is committed to SQLite (`synchronous=FULL`) before it
is published. If the write fails, the exception stops the inference worker: no alert is shown to a
nurse without a record. Dashboards and audits use the same `seq`.

**Append-only and hash-chained (ADR-048).** SQLite triggers abort every UPDATE and DELETE on `events`.
Each row stores `sha256(previous hash + canonical row)`. If someone with file access drops the triggers
and edits a row, `verify_chain` reports the first broken row (tested). This makes edits *evident*,
not impossible. Whoever can write the file can rebuild the whole chain, so the last hash would need
to be anchored outside the server (for example a daily printout). That is **not yet done**.

**One data source per database (ADR-048).** The first open fixes the file's source (`meta`). Opening it
for another source raises `AuditSourceError`. The database lives in the live output folder, which
segmentation already checks against the data folders (`check_output_location`).

**Pending alerts survive a restart (ADR-049).** The `alerts` table holds each card's latest state. After
a restart or crash, cards that were pending are still listed (with their old `session_id`) and in the
WebSocket `hello`. A nurse acknowledges them in the same way. The decision event carries
`previous_session`. Nothing closes them automatically: a crash must not decide that a patient is fine.

**Overdue timer (ADR-047).** In M10, `check_overdue` ran only when a clip arrived. When a camera goes
quiet, because the patient left view or the stream stalled, no clip arrives, which is exactly when
the check matters. A timer thread now calls it every `overdue_check_s` (30 s, a tenth of the 5 min
interval). "Now" comes from the `StreamClock`: the newest frame's stream time plus the wall time since
that frame, so a stalled camera does not freeze the clock. The `Rescorer` reports each track once until
it is scored again, so the timer adds no repeated events (tested).

**A backlog is not a missed re-score (ADR-047).** The M11 gate found this. When a recording is
replayed quickly, frames run ahead of scoring, and the timer reported a track overdue while its next
re-score clip was waiting in the inference queue. `LiveTriage` now tracks clips that have been cut but
not yet scored. `check_overdue` caps "now" at the oldest such clip's end time, so only a track with
no clip in progress can be overdue. The gate asserts exactly one overdue report, after the stream
ends, and fails without the fix.

**Bounded memory.** WebSocket clients have their own bounded queue (`ws_queue`). A client that falls
behind loses its backlog and receives a single `gap` with the last `seq` it got. It then reads
`/events?after=` (nothing is lost, because everything is in the log first). Pages are capped at
`max_page`. `verify_chain` streams rows in batches. Recent predictions in memory stay bounded by
`LiveTriage.keep_predictions`. The demo server peaked at **244.7 MB RSS** (synthetic scene and posture
model, Mac M2, `outputs/serve_demo/20261204-142513/`). That is not a deployment measurement: real
models add their own memory (M10 latency table).

**No authentication yet (ADR-049).** The nurse id is whatever the request says. The server binds to
`127.0.0.1`. Before any use on a hospital network, it needs the hospital's login (or at least per-nurse
tokens) and TLS. This is recorded as an open item.

**Threads and locks.** Writers: the inference worker, the overdue timer and HTTP acknowledgements, all
under `LiveTriage`'s lock, which then takes the store's lock. Readers take the store's lock, or the live
lock for the queue, never both in the other order (no lock-order inversion). FastAPI runs synchronous
endpoints in its thread pool. The WebSocket handler runs a sender task and a receiver task, so a
closed client is noticed even when no event arrives.

## Tests (`tests/unit/test_serve.py`, 12: 10 from M11, 2 dashboard tests from M12)

**M11 gate** (`test_gate_live_scene_over_websocket_rest_and_audit_log`). The M10 deterioration scene runs
behind the server on the pipeline thread, with threaded scoring and a 0.1 s overdue timer. A WebSocket
client:

* receives every prediction and the `red_threshold` alert as it is created (pending);
* the alert is confirmed by `N07` over REST, and the confirmation arrives on the WebSocket;
* after the stream ends, the timer reports the patient as not re-assessed, **exactly once**;
* `seq`s are ordered and unique, and every message carries the watermark;
* the audit log holds exactly the live loop's events, and its chain verifies.

Other tests:
* the store refuses UPDATE and DELETE; a row edited after dropping the triggers is found by
  `verify_chain`; reopening continues the chain;
* the store refuses a second data source;
* the stream clock keeps running when frames stop; `ClockedSource` paces and stops;
* a slow WebSocket client gets a `gap` and its queue stays within its bound;
* the overdue timer reports a quiet track once (controlled clock), with no repeats over later ticks;
* acknowledgement over HTTP: empty or blank nurse id 422, bad decision 422, unknown 404, second
  decision 409; the card's events are `created → updated → confirmed`; oversized pages are refused;
* a pending alert survives a restart, is acknowledged in the new session (`previous_session` recorded),
  and a second decision is refused;
* the service refuses a pipeline-test model on a PAHS stream before writing anything.

Run on the Mac M2 with 120 × 160 px clips: the serve tests took 9.0 s wall time, including start-up.

## Limitations

* No authentication or TLS (localhost only). The nurse id is self-declared.
* The hash chain is not anchored outside the server.
* One camera and one pipeline per server process. Several entrance cameras need one process each, or
  a later change to run several pipelines in one service.
* `/predictions` and `/queue` show the current session only (in memory). Earlier sessions are in the
  audit log (`/events?kind=prediction`).
* Clock: on a recording replayed faster than real time without `--realtime`, the stream clock runs
  slightly ahead between frames (tests only; live cameras are paced by the camera).
* Alert settings and the trend rule are still unvalidated (ADR-046). Serving them does not change that.
