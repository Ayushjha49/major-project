# Module: `dashboard/` (React + TypeScript)

The nurse-facing screen for the M11 server. It shows four things and nothing more:

1. **Pending alerts.** A named nurse confirms or dismisses each one.
2. **Patient queue.** Every tracked arrival with the model's GREEN / YELLOW / RED suggestion and its RED
   risk (p_RED).
3. **Not re-assessed.** Patients whose 5-minute re-score is overdue.
4. **Recent decisions.** The last 20 confirmations or dismissals.

Above them: the **PIPELINE TEST banner** whenever the data or model is not PAHS, the connection
and pipeline state, and any problem that makes the screen unreliable.

The dashboard decides nothing. It shows what the server stored and sends a nurse's decision. Every
colour is a model *suggestion*. The triage category is the nurse's decision.

```
 browser ──GET /ui/──────────────► FastAPI (same origin, 127.0.0.1)         dashboard/dist (built)
    │  ◄─ WS /ws: hello, event{seq}, gap ── Hub ◄── AuditStore (stored first, ADR-048)
    │  ── GET /health /queue /alerts ──► snapshots (on connect, gap, skipped seq; queue after scores)
    │  ── POST /alerts/{id}/ack {nurse_id, decision, nurse_category?, note?} ──► TriageService
    ▼
 useTriage (WebSocket + REST) ─► reducer (pure, tested) ─► Dashboard (components)
                                      ▲
                     contract.json ── checked on every response (and by a Python test on the server)
```

| File | Responsibility |
|---|---|
| `src/api/contract.json` | the fields the dashboard reads, per message type. **One list for both sides**: `tests/unit/test_serve.py::test_dashboard_contract_matches_the_server` checks the server against it, `src/api/contract.ts` checks every response in the browser |
| `src/api/types.ts` | TypeScript shapes of the server's responses (`Alert`, `QueueItem`, `Health`, WebSocket messages) |
| `src/api/client.ts` | REST calls; HTTP errors become `ApiError(status, detail)` |
| `src/state/store.ts` | the pure reducer: de-duplication by `seq`, re-read triggers, alert merge rule, bounded lists, watermark default |
| `src/state/useTriage.ts` | one WebSocket with reconnect back-off (1, 2, 5, 10 s), REST snapshots, throttled queue re-read (0.5 s), health poll (5 s) |
| `src/components/*` | `StatusBar` (status pills, *Model details*) + `Problems`, `Watermark` (banner), `AlertCard` / `AlertsPanel` / `DecisionsPanel`, `QueueTable` / `OverduePanel`, `CategoryChip` (badge, three sizes) |
| `src/styles.css` | the whole look: colour tokens, 4-px spacing scale, local font stack; no framework |
| `src/App.tsx` | `Dashboard` (the screen as a function of the state, tested) and `App` (wires the hook) |

Dependencies: `react` and `react-dom` at run time. Build and test only: `vite`, `typescript` (strict),
`vitest`, `happy-dom`, `@testing-library/react`. There is no UI kit, state library or chart library.
Versions are pinned in `dashboard/package.json` and `package-lock.json`.

## Running it

```bash
make dashboard-install            # npm ci (Node 22+)
make dashboard-build              # → dashboard/dist
uv run python scripts/serve.py --demo   # synthetic scene; prints "dashboard: http://127.0.0.1:8000/ui/"
make dashboard-check              # tsc --noEmit (strict) + vitest, one worker
cd dashboard && npm run dev       # development: Vite on 127.0.0.1:5173/ui/, proxying the API to :8000
```

`configs/serve/default.yaml: dashboard_dir` points to `dashboard/dist`. If it is not built, the server
starts with the API only and says so.

## Design

**Same origin, no CORS (ADR-050).** FastAPI serves the built files at `/ui/`, and `/` redirects there.
The browser talks to the API on the same host and port, so the server needs no CORS settings. It also
keeps listening only on `127.0.0.1`. It is not yet safe on a hospital network: there is no login or TLS
(ADR-049).

**Colour follows the validated rule (ADR-051).** The queue and the alert cards show the server's
`suggested` class. Since M12 the engine computes it with the evaluation's decision rule (`predict_labels`):
RED if calibrated p_RED ≥ τ, otherwise the larger of GREEN and YELLOW. Before, it was the argmax, which
can disagree with τ in both directions (tested). Queue rows now also carry `suggested` and the calibrated
`probs`, which are shown on hover.

**The server is the source of truth (ADR-052).**
* WebSocket events are applied in `seq` order. A duplicate (`seq` ≤ last) is ignored.
* A skipped `seq`, a `gap` message, a `hello` that is ahead of us, or a (re)connect triggers a REST re-read.
* A decision is never undone. A copy of an alert that says *pending* never replaces one that says
  *confirmed* or *dismissed*, so a REST answer that was already stale cannot re-open a closed alert.
* A REST snapshot never silently drops a pending card. The card may have been created after the
  REST read. Cards shown as pending but missing from the snapshot are re-read one by one (`orphans`).
* After a decision the dashboard shows the server's returned card. On **409** it says "Already decided by
  someone else: … confirmed by N07" and re-reads.

**Fail visibly, never quietly.** The red `Problems` banner names anything that makes the screen
unreliable:
* the server is not connected, with the time since the last update;
* the camera pipeline failed;
* the overdue timer failed;
* the server's response no longer matches `contract.json` ("Dashboard and server disagree … Do not rely
  on this screen").

A missing field is reported. It is never replaced by a default: a missing `p_red` must not show as 0,
i.e. as a GREEN-looking patient.

**Watermark by default.** The state starts as `pipelineTest: true`. The watermark is a banner fixed to the
top of the window, so it cannot scroll away. It goes away only when the server reports
`pipeline_test: false` and no watermark text. Until the redesign, a faint diagonal text was also repeated
over the whole screen. It was removed because it lowered the contrast of every label (ADR-060).
Screenshots for the report must therefore show the whole window, banner included. If the server marks data as a pipeline test without
sending the text, the standard text is shown.

**Decisions need a name and two steps.** Every action stays inside one alert card:
* *Confirm: patient needs urgent review* or *Dismiss: alert not warranted* opens a small form, with the
  nurse's own category and a note, both optional;
* *Record as N07* sends it;
* the button is disabled until the staff ID at the top is filled in.

The staff ID is kept in memory only. A reload or another nurse at a shared workstation starts empty.
It is self-declared, not verified (ADR-049).

**Clinical display rules.**
* A category is always written as text as well as coloured.
* Pending alerts are sorted by p_RED, highest first. At equal score a RED-threshold alert comes before
  a rising trend.
* The queue keeps the server's order (highest latest p_RED first) and marks rows with *alert pending*
  and *not re-assessed*.
* The "Not re-assessed" panel says that the last score is out of date and asks for a check in person.
* Alerts left pending by an earlier server session are marked as such.
* τ is written in plain words: the queue says "RED is suggested when RED risk is 0.96 or more", and
  *Model details* in the header gives τ, the model name, the temperature and the session. If the run
  flagged τ unstable (too few RED validation cases), a visible warning says "RED alert level unreliable
  (τ unstable)".

**Layout for a two-second read (ADR-060).** The design changes only how things look. Behaviour, the
API contract and the tests are unchanged.
* Order, top to bottom:
  * the pipeline-test banner;
  * the header with status pills (server, camera, stream time, data);
  * the problems banner;
  * the staff ID (amber while empty);
  * the **pending alerts across the full width**;
  * the queue, with "Not re-assessed" and "Recent decisions" beside it. Below 1100 px they stack.
* Category badges are solid colour **with the word** (`RED`, `YELLOW`, `GREEN`), in three sizes. Colour
  is never the only signal.
* An alert card is compact. The badge is followed by "Patient #1 · arrived 00:01" and one plain line
  ("Above the RED alert level" or "RED risk rising"), with the time it was raised and the camera. The two
  decision buttons share a row with a collapsed **Details**, which holds the technical values: p_RED and
  τ at the alert, the server's reason, later scores, camera and times. On a 1440×900 screen, with two
  alerts pending, the six-row queue fits without scrolling.
* Patients are named "Patient #N" everywhere (alerts, queue, Not re-assessed, decisions). The camera
  name is shown beside it in small text.
* On-screen labels are plain: "RED risk" for p_RED, "RED alert level" for τ. The technical names are in
  tooltips (the column header, each risk value with all three probabilities) and in *Model details*.
* Queue cells do not wrap. Each row has a colour stripe matching its badge. Times and scores use tabular
  figures and are right-aligned.
* Fonts are local only: Inter if installed, else Segoe UI, SF Pro or Roboto. Nothing is downloaded.

**Bounded memory.** The browser keeps:
* the pending cards (at most the server's page of 500);
* the last 20 decisions;
* the server's queue (bounded by `Rescorer.max_tracks`).

It keeps no event log: the audit log is on the server. Each re-read replaces lists instead of
appending to them. One WebSocket per tab; the queue is re-read at most twice a second, the health every
5 s. The built bundle is 241.1 kB of JavaScript (75.3 kB gzip) and 10.7 kB of CSS (2.9 kB gzip), measured
after the redesign (ADR-060).

## Tests

**Frontend (`dashboard/src/test/`, 20 vitest tests, `make dashboard-check`).** They replay a **real
recorded session** (`src/test/fixtures/demo_session.json`). It was recorded from `scripts/serve.py --demo`
(synthetic scene, pipeline-test model; also kept with the run in
`outputs/serve_demo/20261204-144232/dashboard_recording.json`) and contains:
* all 16 WebSocket messages, from `hello` to `rescore_overdue`;
* REST snapshots;
* N07's confirmation (200) and a second nurse's refused dismissal (409).

| File | Checks |
|---|---|
| `store.test.ts` (9) | Replay: the alert is pending until the confirmation arrives; then it is confirmed by N07 with nothing pending and every `seq` applied once. Duplicates are ignored. Re-read after a skipped `seq`, a `gap` or a reconnect. A stale snapshot cannot re-open a decided alert. A missed pending card is kept and listed for re-read. Queue row ↔ alert link. Decisions capped at 20. Watermark default and its removal only for research data |
| `contract.test.ts` (2) | Every recorded message and response passes `contract.json`. A row without `p_red` or an unknown message type is refused |
| `dashboard.test.tsx` (7) | Watermark shown for synthetic data and absent for research data. Queue row with category text, p_RED and *alert pending*. A decision needs a staff ID and two clicks, and sends the right body. A 409 is explained. Overdue panel and decisions list. Disconnected / contract-error banner. Earlier-session marker |
| `useTriage.test.tsx` (2) | With a fake WebSocket and fetch: re-read on connect, live events applied, decision posted and shown. A malformed message raises the contract error and is not applied |

**Server side (`tests/unit/test_serve.py`, `test_inference.py`, 3 new).**
* `test_dashboard_contract_matches_the_server`: REST, acknowledgement, WebSocket `hello`/`event` and the
  hub's real `gap` message all contain every field in `contract.json`. Queue rows carry `suggested` and
  `probs`.
* `test_dashboard_is_served_from_the_same_origin`: `/ui/` and its assets are served, and `/` redirects
  there. A missing build raises a clear error.
* `test_suggested_class_is_the_evaluation_rule_not_the_argmax`: the cases where the two disagree.

**Live check under uvicorn, synthetic demo (pipeline test).**
* `outputs/serve_demo/20261204-144232/`: the recording above, then `dashboard_end.png`. The patient is
  RED at τ 0.96 and *not re-assessed*; the decision is confirmed by N07.
* `outputs/serve_demo/20261204-144339/dashboard_pending.png`: the alert card while pending, at stream
  time 00:21.

* Redesign (ADR-060), same synthetic demo: `outputs/serve_demo/20261204-155206/`.
  * `dashboard_redesign_end.png`: after N07's confirmation, with the patient not re-assessed.
  * `dashboard_redesign_connecting.png`: taken before the WebSocket connected, so it shows the
    "Not connected" banner.

Headless Chrome screenshots were inspected visually. Before the redesign, two layout issues were fixed
(an uppercased `p_RED` header and a repeated p_RED/τ text on the card). The demo server's peak RSS was 236.9 MB during
the recording.

Measured on the Mac M2 (largest process, `/usr/bin/time -l`):
* `make dashboard-check`: 1.8 s, 215 MB (after the redesign: 1.4 s, 220 MB);
* `make dashboard-build`: 219 MB (after the redesign: 214 MB).

The browser tab's own memory was **not measured**.

## Limitations

* **No login or TLS** (ADR-049): the staff ID is typed in. Not deployable on a hospital network as is.
* **Not in M12 scope:**
  * the live camera overlay;
  * XAI views (the explanation maps exist offline from M8 but are not served);
  * the per-patient score history chart.

  The architecture diagram lists them for the dashboard; they need a server endpoint for frames and
  explanations, with face blurring first (ADR-038). Deferred (ADR-050).
* One server (one camera pipeline) per dashboard. Several entrance cameras need one tab per camera
  until multi-camera serving is decided (M13).
* Not tested with nurses. Wording, layout and alert burden need review by the clinical supervisors and a
  usability check on mock-ED before any use.
* Tested in headless Chrome and happy-dom only; no other browsers.
