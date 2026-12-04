"""SQLite audit log: every ``TriageEvent`` of every server session, append-only and hash-chained.

Tables (one database file per deployment folder, one data source per file):

* ``meta``      the file's data source, fixed when it is created. Opening the same file for another
                source raises ``AuditSourceError``, because sources are never mixed (PROJECT_RULES.md, ADR-004).
* ``sessions``  one row per server start: model, τ, provenance, watermark.
* ``events``    the audit trail. ``seq`` is the global order, and the WebSocket and ``/events?after=``
                use it too. **Append-only**: triggers abort any UPDATE or DELETE. Each row stores
                ``hash = sha256(prev_hash + canonical row)``, so a row edited later (for example by
                someone who dropped the triggers) breaks the chain and ``verify_chain`` finds it.
* ``alerts``    the latest state of each alert card (a mutable *view*, rebuilt from the events
                when needed). It lets pending alerts from an earlier session survive a restart: the
                system never decides that a patient is fine, not even by crashing.

Tamper-*evident*, not tamper-proof: someone with write access can rebuild the whole chain. Anchoring
the last hash outside the server (for example a daily printout) would close that gap and is **not
yet done** (ADR-048).

Thread safety: one connection guarded by a lock; the inference worker writes, the HTTP thread pool
reads. WAL journal, ``synchronous=FULL``: an event is on disk when ``append`` returns.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from triage.core.types import Alert, AlertStatus, DataSource, TriageEvent

SCHEMA_VERSION = 1
GENESIS = "0" * 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, started TEXT NOT NULL, data_source TEXT NOT NULL,
    pipeline_test INTEGER NOT NULL, watermark TEXT, info TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(session_id),
    kind TEXT NOT NULL, t REAL NOT NULL, wall TEXT NOT NULL, camera TEXT NOT NULL, track_id INTEGER NOT NULL,
    clip_id TEXT, alert_id TEXT, detail TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_alert ON events(alert_id);
CREATE INDEX IF NOT EXISTS events_kind ON events(kind);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
    BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
    BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, status TEXT NOT NULL, kind TEXT NOT NULL,
    camera TEXT NOT NULL, track_id INTEGER NOT NULL, p_red REAL NOT NULL, created_wall TEXT,
    last_seq INTEGER NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS alerts_status ON alerts(status);
"""

_EVENT_COLS = "seq, session_id, kind, t, wall, camera, track_id, clip_id, alert_id, detail, prev_hash, hash"


class AuditSourceError(RuntimeError):
    """The audit database belongs to another data source (sources are never mixed, ADR-004)."""


def _canonical(session_id: str, ev: TriageEvent, prev_hash: str) -> bytes:
    body = [prev_hash, session_id, ev.kind, float(ev.t), ev.wall, ev.camera, int(ev.track_id), ev.clip_id,
            ev.alert_id, ev.detail]  # fmt: skip
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()


def alert_to_dict(a: Alert) -> dict[str, Any]:
    d = asdict(a)
    d["status"] = a.status.value
    return d


def alert_from_dict(d: dict[str, Any]) -> Alert:
    d = dict(d)
    d["status"] = AlertStatus(d["status"])
    return Alert(**d)


class AuditStore:
    def __init__(self, path: Path | str, data_source: str) -> None:
        self.path = Path(path)
        self.data_source = DataSource(data_source).value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript(_SCHEMA)
            row = self._db.execute("SELECT value FROM meta WHERE key='data_source'").fetchone()
            if row is None:
                self._db.execute("INSERT INTO meta VALUES ('data_source', ?), ('schema_version', ?)",
                                 (self.data_source, str(SCHEMA_VERSION)))  # fmt: skip
            elif row["value"] != self.data_source:
                self._db.close()
                raise AuditSourceError(
                    f"{self.path} is the audit log of {row['value']} data; refusing to add {self.data_source}"
                )
            last = self._db.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
            self._last_hash = last["hash"] if last else GENESIS

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # --- writes ---------------------------------------------------------------------------------
    def start_session(self, session_id: str, started: str, pipeline_test: bool, watermark: str | None,
                      info: dict[str, Any]) -> None:  # fmt: skip
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    started,
                    self.data_source,
                    int(pipeline_test),
                    watermark,
                    json.dumps(info, default=str),
                ),  # fmt: skip
            )

    def append(self, session_id: str, ev: TriageEvent, alert: Alert | None = None) -> int:
        """Store one event (and, for alert events, the card's new state). Returns its ``seq``."""
        detail = json.dumps(ev.detail, default=str)
        stored = TriageEvent(ev.kind, float(ev.t), str(ev.wall), str(ev.camera), int(ev.track_id), ev.clip_id,
                             ev.alert_id, json.loads(detail))  # hash exactly what is stored  # fmt: skip
        with self._lock:
            h = hashlib.sha256(_canonical(session_id, stored, self._last_hash)).hexdigest()
            self._db.execute("BEGIN IMMEDIATE")
            try:
                cur = self._db.execute(
                    f"INSERT INTO events ({_EVENT_COLS}) VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        ev.kind,
                        float(ev.t),
                        ev.wall,
                        ev.camera,
                        int(ev.track_id),
                        ev.clip_id,
                        ev.alert_id,
                        detail,
                        self._last_hash,
                        h,
                    ),  # fmt: skip
                )
                seq = int(cur.lastrowid or 0)
                if alert is not None:
                    self._db.execute(
                        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(alert_id) DO "
                        "UPDATE SET status=excluded.status, kind=excluded.kind, p_red=excluded.p_red, "
                        "last_seq=excluded.last_seq, data=excluded.data",
                        (
                            alert.alert_id,
                            session_id,
                            alert.status.value,
                            alert.kind,
                            alert.camera,
                            int(alert.track_id),
                            float(alert.p_red),
                            alert.created_wall,
                            seq,
                            json.dumps(alert_to_dict(alert), default=str),
                        ),  # fmt: skip
                    )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._last_hash = h
            return seq

    # --- reads ----------------------------------------------------------------------------------
    def events(self, after: int = 0, limit: int = 100, kind: str | None = None,
               alert_id: str | None = None) -> list[dict[str, Any]]:  # fmt: skip
        sql = f"SELECT {_EVENT_COLS} FROM events WHERE seq > ?"
        args: list[Any] = [int(after)]
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        if alert_id:
            sql += " AND alert_id = ?"
            args.append(alert_id)
        sql += " ORDER BY seq LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [_event_row(r) for r in rows]

    def last_seq(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT MAX(seq) AS s FROM events").fetchone()
        return int(row["s"] or 0)

    def count(self, kind: str | None = None) -> int:
        with self._lock:
            if kind is None:
                return int(self._db.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            return int(self._db.execute("SELECT COUNT(*) FROM events WHERE kind=?", (kind,)).fetchone()[0])

    def alerts(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        """Alert cards, newest first, each with its ``session_id``."""
        sql, args = "SELECT session_id, data FROM alerts", list[Any]()
        if status:
            sql += " WHERE status = ?"
            args.append(AlertStatus(status).value)
        sql += " ORDER BY last_seq DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [json.loads(r["data"]) | {"session_id": r["session_id"]} for r in rows]

    def alert(self, alert_id: str) -> tuple[Alert, str] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT session_id, data FROM alerts WHERE alert_id=?", (alert_id,)
            ).fetchone()
        return None if row is None else (alert_from_dict(json.loads(row["data"])), row["session_id"])

    def sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM sessions ORDER BY started").fetchall()
        return [dict(r) | {"info": json.loads(r["info"])} for r in rows]

    def verify_chain(self) -> dict[str, Any]:
        """Recompute every hash in order (streamed, constant memory). ``first_bad_seq`` is the first
        row whose content or link does not match."""
        prev, n = GENESIS, 0
        with self._lock:
            cur = self._db.execute(f"SELECT {_EVENT_COLS} FROM events ORDER BY seq")
            for r in _iter(cur):
                ev = TriageEvent(r["kind"], r["t"], r["wall"], r["camera"], r["track_id"], r["clip_id"],
                                 r["alert_id"], json.loads(r["detail"]))  # fmt: skip
                h = hashlib.sha256(_canonical(r["session_id"], ev, prev)).hexdigest()
                if r["prev_hash"] != prev or r["hash"] != h:
                    return {"ok": False, "checked": n, "first_bad_seq": int(r["seq"])}
                prev, n = h, n + 1
        return {"ok": True, "checked": n, "first_bad_seq": None, "last_hash": prev}


def _iter(cur: sqlite3.Cursor, size: int = 500) -> Iterator[sqlite3.Row]:
    while rows := cur.fetchmany(size):
        yield from rows


def _event_row(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["detail"] = json.loads(d["detail"])
    return d


__all__ = ["GENESIS", "AuditSourceError", "AuditStore", "alert_from_dict", "alert_to_dict"]
