"""WebSocket fan-out: push each stored event to every connected dashboard, with bounded memory.

Events are produced on the inference worker thread and on HTTP threads. ``publish`` is thread-safe:
it hands the message to the server's event loop (``call_soon_threadsafe``), which puts it on each
client's own **bounded** queue.

A client that falls behind (a frozen browser tab, a slow network) must not make the server's memory
grow. So when its queue is full, its backlog is dropped and replaced by one ``gap`` message with the
last ``seq`` it received. The dashboard then fetches ``/events?after=<seq>`` and continues. Nothing is
lost: every event is in the audit log before it is published.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from triage.core.logging import get_logger

log = get_logger(__name__)


class Client:
    def __init__(self, max_queue: int) -> None:
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max(2, int(max_queue)))
        self.last_seq = 0  # seq of the last event put on the queue (before any gap)
        self.gaps = 0

    def offer(self, msg: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(msg)
        except asyncio.QueueFull:
            while not self.queue.empty():  # drop the backlog; the client re-reads it over REST
                self.queue.get_nowait()
            self.gaps += 1
            self.queue.put_nowait({"type": "gap", "after_seq": self.last_seq,
                                   "fetch": f"/events?after={self.last_seq}"})  # fmt: skip
            return
        if "seq" in msg:
            self.last_seq = int(msg["seq"])


class Hub:
    def __init__(self, max_queue: int = 256) -> None:
        self.max_queue = int(max_queue)
        self.clients: set[Client] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.published = 0

    def bind(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._loop = loop

    def connect(self, last_seq: int = 0) -> Client:
        c = Client(self.max_queue)
        c.last_seq = last_seq
        self.clients.add(c)
        return c

    def disconnect(self, c: Client) -> None:
        self.clients.discard(c)

    def publish(self, msg: dict[str, Any]) -> None:
        """Thread-safe. A no-op until the server's loop is bound (no clients can exist before)."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        self.published += 1
        with contextlib.suppress(RuntimeError):  # loop closing during shutdown
            loop.call_soon_threadsafe(self._fanout, msg)

    def _fanout(self, msg: dict[str, Any]) -> None:
        for c in list(self.clients):
            c.offer(msg)


__all__ = ["Client", "Hub"]
