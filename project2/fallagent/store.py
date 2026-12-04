"""B19 - Incident log in SQLite (runtime/incidents.db, ignored by git).

Tables (project2/CLAUDE.md B19):
  incidents(id, resident_id, t_fall, t_confirm, outcome, reason, forced_by_guardrail)
  events(incident_id, t, type, payload_json)        every bus event of the incident
  notes(id, resident_id, text, status, created_at, incident_id)    memory notes (B14)

Recorder subscribes to the bus during an incident, so the events published by LiveIO
(visual, speak, heard, call) are logged as well as the agent's own. replay() publishes an
incident's events again for the console.
"""
import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

from . import bus, config

SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY, resident_id TEXT, t_fall REAL, t_confirm REAL,
    outcome TEXT, reason TEXT, forced_by_guardrail INTEGER, started_at REAL, ended_at REAL);
CREATE TABLE IF NOT EXISTS events (
    incident_id TEXT, t REAL, type TEXT, payload_json TEXT);
CREATE INDEX IF NOT EXISTS events_incident ON events(incident_id);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, resident_id TEXT, text TEXT,
    status TEXT CHECK (status IN ('pending', 'approved', 'rejected')),
    created_at REAL, incident_id TEXT);
"""
NOTE_STATUSES = ("pending", "approved", "rejected")


class Store:
    def __init__(self, path: str | Path | None = None):
        """path=":memory:" for tests; default runtime/incidents.db."""
        if path is None:
            config.RUNTIME.mkdir(parents=True, exist_ok=True)
            path = config.RUNTIME / "incidents.db"
        self.path = str(path)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def _exec(self, sql: str, args=()):
        with self._lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    def _rows(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ------------------------------------------------------------------ incidents
    def start_incident(self, incident_id: str, resident_id: str, t_fall: float, t_confirm: float) -> None:
        self._exec("INSERT OR REPLACE INTO incidents (id, resident_id, t_fall, t_confirm, started_at) "
                   "VALUES (?, ?, ?, ?, ?)", (incident_id, resident_id, t_fall, t_confirm, time.time()))

    def finish_incident(self, incident_id: str, outcome) -> None:
        self._exec("UPDATE incidents SET outcome=?, reason=?, forced_by_guardrail=?, ended_at=? WHERE id=?",
                   (outcome.kind, outcome.reason, int(outcome.forced_by_guardrail), time.time(), incident_id))

    def incident(self, incident_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM incidents WHERE id=?", (incident_id,))
        return rows[0] if rows else None

    def incidents(self, resident_id: str | None = None) -> list[dict]:
        if resident_id is None:
            return self._rows("SELECT * FROM incidents ORDER BY started_at")
        return self._rows("SELECT * FROM incidents WHERE resident_id=? ORDER BY started_at", (resident_id,))

    # ------------------------------------------------------------------ events
    def log_event(self, incident_id: str, event: dict) -> None:
        payload = {k: v for k, v in event.items() if k not in ("type", "t")}
        self._exec("INSERT INTO events (incident_id, t, type, payload_json) VALUES (?, ?, ?, ?)",
                   (incident_id, event.get("t", time.time()), event["type"], json.dumps(payload, default=str)))

    def events(self, incident_id: str) -> list[dict]:
        rows = self._rows("SELECT t, type, payload_json FROM events WHERE incident_id=? ORDER BY rowid",
                          (incident_id,))
        return [{"t": r["t"], "type": r["type"], **json.loads(r["payload_json"])} for r in rows]

    def replay(self, incident_id: str) -> int:
        """Publish the incident's events again (console replay). Returns the number of events."""
        n = 0
        for e in self.events(incident_id):
            payload = {k: v for k, v in e.items() if k not in ("type", "t", "ts")}
            if e["type"] != "frame":
                bus.publish(e["type"], {**payload, "replay": True})
                n += 1
        return n

    # ------------------------------------------------------------------ notes (used by agent/memory.py)
    def add_note(self, resident_id: str, text: str, status: str, incident_id: str | None) -> int:
        if status not in NOTE_STATUSES:
            raise ValueError(status)
        cur = self._exec("INSERT INTO notes (resident_id, text, status, created_at, incident_id) "
                         "VALUES (?, ?, ?, ?, ?)", (resident_id, text, status, time.time(), incident_id))
        return int(cur.lastrowid)

    def set_note_status(self, note_id: int, status: str) -> dict | None:
        if status not in NOTE_STATUSES:
            raise ValueError(status)
        self._exec("UPDATE notes SET status=? WHERE id=?", (status, note_id))
        rows = self._rows("SELECT * FROM notes WHERE id=?", (note_id,))
        return rows[0] if rows else None

    def notes(self, resident_id: str, status: str | None = None) -> list[dict]:
        if status is None:
            return self._rows("SELECT * FROM notes WHERE resident_id=? ORDER BY id DESC", (resident_id,))
        return self._rows("SELECT * FROM notes WHERE resident_id=? AND status=? ORDER BY id DESC",
                          (resident_id, status))


class Recorder:
    """Logs every bus event to the store while an incident runs.

        rec = Recorder(store, incident_id); rec.start()  ...  await rec.stop()
    """

    def __init__(self, store: Store, incident_id: str):
        self.store, self.incident_id = store, incident_id
        self.queue: asyncio.Queue | None = None
        self.task: asyncio.Task | None = None

    def start(self) -> "Recorder":
        self.queue = bus.subscribe()
        self.task = asyncio.create_task(self._drain())
        return self

    async def _drain(self):
        while True:
            event = await self.queue.get()
            if event.get("type") != "frame":           # images are never stored
                self.store.log_event(self.incident_id, event)

    async def stop(self) -> None:
        await asyncio.sleep(0)                         # let call_soon_threadsafe deliveries land
        bus.unsubscribe(self.queue)
        while not self.queue.empty():
            event = self.queue.get_nowait()
            if event.get("type") != "frame":
                self.store.log_event(self.incident_id, event)
        if self.task:
            self.task.cancel()
