"""FastAPI app: REST for the dashboard and for audits, one WebSocket for live events.

| Method | Path | What |
|---|---|---|
| GET  | `/health` | session, model, τ, pipeline and timer status, watermark |
| GET  | `/queue` | tracked patients, highest latest p_RED first, with `overdue` |
| GET  | `/alerts?status=` | alert cards (all sessions), newest first |
| GET  | `/alerts/{id}` | one card and its events |
| POST | `/alerts/{id}/ack` | a named nurse confirms or dismisses (200; 404, 409 decided, 422) |
| GET  | `/predictions?limit=` | recent clip scores of this session (in memory, bounded) |
| GET  | `/events?after=&limit=&kind=&alert_id=` | the audit trail, paged by `seq` |
| GET  | `/sessions` | server sessions written to this audit log |
| GET  | `/audit/verify` | recompute the hash chain |
| WS   | `/ws` | `hello` (last seq, pending cards), then one `event` per stored event; `gap` if behind |
| GET  | `/ui/` | the built M12 dashboard (``dashboard_dir``, e.g. ``dashboard/dist``); `/` redirects there |

Every list response is ``{"watermark": ..., "items": [...]}``, and every object response has a
``watermark`` field. For non-PAHS data it is ``PIPELINE TEST — NOT RESEARCH RESULTS`` (ADR-004).

WebSocket clients should de-duplicate by ``seq``. A message can arrive twice around connection time,
because the client subscribes before it reads ``last_seq``, so nothing is missed in between.
Synchronous endpoints run in FastAPI's thread pool; the service and store hold their own locks.
The dashboard is served from the same origin as the API, so no CORS is needed and the server still
listens only where its config says (ADR-050).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from triage.core.types import AlertStatus
from triage.inference import AlertStateError
from triage.serve.service import TriageService, UnknownAlertError
from triage.serve.store import alert_to_dict


class AckRequest(BaseModel):
    nurse_id: str = Field(min_length=1, max_length=64, description="the deciding nurse's staff id")
    decision: Literal["confirm", "dismiss"]
    note: str | None = Field(default=None, max_length=2000)
    nurse_category: Literal["GREEN", "YELLOW", "RED"] | None = Field(
        default=None, description="the nurse's own triage category for the patient (optional)"
    )


def create_app(
    service: TriageService,
    *,
    max_page: int = 500,
    on_startup: Callable[[], None] | None = None,
    dashboard_dir: Path | str | None = None,
) -> FastAPI:
    """``on_startup`` runs after the WebSocket hub is bound, e.g. to start the pipeline thread, so no
    early event misses the dashboards. ``service.stop()`` runs at shutdown. ``dashboard_dir`` is a built
    dashboard (``dashboard/dist`` with ``index.html``), served at ``/ui/``."""
    ui: Path | None = None
    if dashboard_dir is not None:
        ui = Path(dashboard_dir)
        if not (ui / "index.html").is_file():
            raise FileNotFoundError(f"no built dashboard in {ui} (run `make dashboard-build`)")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service.hub.bind(asyncio.get_running_loop())
        service.start()
        if on_startup is not None:
            on_startup()
        try:
            yield
        finally:
            await asyncio.to_thread(service.stop)

    app = FastAPI(
        title="Video-based triage — decision support server",
        description="Every alert needs a named nurse to confirm or dismiss it. "
        + (f"**{service.watermark}**" if service.watermark else ""),
        version="0.12.0",
        lifespan=lifespan,
    )
    app.state.service = service
    W = service.watermark

    def page(items: list[Any]) -> dict[str, Any]:
        return {"watermark": W, "items": items}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return service.status()

    @app.get("/queue")
    def queue() -> dict[str, Any]:
        return page(service.queue())

    @app.get("/alerts")
    def alerts(
        status: Literal["pending", "confirmed", "dismissed"] | None = None,
        limit: int = Query(200, ge=1, le=max_page),
    ) -> dict[str, Any]:
        return page(service.store.alerts(status, limit))

    @app.get("/alerts/{alert_id}")
    def alert(alert_id: str) -> dict[str, Any]:
        found = service.store.alert(alert_id)
        if found is None:
            raise HTTPException(404, f"unknown alert {alert_id}")
        a, session = found
        events = service.store.events(alert_id=alert_id, limit=max_page)
        return {"watermark": W, "alert": alert_to_dict(a), "session_id": session, "events": events}

    @app.post("/alerts/{alert_id}/ack")
    def acknowledge(alert_id: str, body: AckRequest) -> dict[str, Any]:
        try:
            a, session = service.acknowledge(alert_id, body.nurse_id, body.decision, note=body.note,
                                             nurse_category=body.nurse_category)  # fmt: skip
        except UnknownAlertError as e:
            raise HTTPException(404, f"unknown alert {alert_id}") from e
        except AlertStateError as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return {"watermark": W, "alert": alert_to_dict(a), "session_id": session}

    @app.get("/predictions")
    def predictions(limit: int = Query(50, ge=1, le=max_page)) -> dict[str, Any]:
        return page(service.predictions(limit))

    @app.get("/events")
    def events(
        after: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=max_page),
        kind: str | None = None,
        alert_id: str | None = None,
    ) -> dict[str, Any]:
        return page(service.store.events(after, limit, kind, alert_id))

    @app.get("/sessions")
    def sessions() -> dict[str, Any]:
        return page(service.store.sessions())

    @app.get("/audit/verify")
    def verify() -> dict[str, Any]:
        return {"watermark": W} | service.store.verify_chain()

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        client = service.hub.connect()  # subscribe first, then read last_seq: no event falls between
        try:
            last = await asyncio.to_thread(service.store.last_seq)
            pending = await asyncio.to_thread(service.store.alerts, AlertStatus.PENDING.value, max_page)
            client.last_seq = max(client.last_seq, last)
            await websocket.send_json({"type": "hello", "session_id": service.session_id, "last_seq": last,
                                       "pending_alerts": pending, "watermark": W})  # fmt: skip

            async def send() -> None:
                while True:
                    await websocket.send_json(await client.queue.get())

            async def receive() -> None:  # returns when the client disconnects
                with contextlib.suppress(WebSocketDisconnect):
                    while True:
                        await websocket.receive_text()

            tasks = {asyncio.create_task(send()), asyncio.create_task(receive())}
            done, rest = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in rest:
                t.cancel()
            for t in done:
                if (e := t.exception()) is not None and not isinstance(e, WebSocketDisconnect):
                    raise e
        except WebSocketDisconnect:
            pass
        finally:
            service.hub.disconnect(client)

    if ui is not None:
        app.mount("/ui", StaticFiles(directory=ui, html=True), name="dashboard")

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/ui/")

    return app


__all__ = ["AckRequest", "create_app"]
