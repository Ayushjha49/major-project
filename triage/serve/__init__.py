"""Serving: FastAPI (REST + WebSocket) over the live loop, with a SQLite audit log.

* ``store``    ``AuditStore``: append-only hash-chained event log; alert card states; one source per file
* ``clock``    ``StreamClock`` (stream time that keeps running when frames stop), ``ClockedSource``
* ``hub``      thread-safe WebSocket fan-out with bounded per-client queues
* ``service``  ``TriageService``: live loop ↔ store ↔ hub; overdue timer; pipeline thread; nurse decisions
* ``app``      ``create_app``: the HTTP and WebSocket endpoints

Decision support only: the server records and relays alerts. Only a named nurse closes one.
FastAPI is imported only by ``app`` (the ``serve`` extra); the other parts use the standard library.
"""

from triage.serve.clock import ClockedSource, StreamClock
from triage.serve.hub import Hub
from triage.serve.service import TriageService, UnknownAlertError
from triage.serve.store import AuditSourceError, AuditStore

__all__ = [
    "AuditSourceError",
    "AuditStore",
    "ClockedSource",
    "Hub",
    "StreamClock",
    "TriageService",
    "UnknownAlertError",
]
