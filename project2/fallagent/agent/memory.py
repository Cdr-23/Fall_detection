"""B14 - Memory per resident: short notes the operator approves.

recall_notes() returns approved notes only (5 at most, newest first). write_note() creates a
PENDING note (25 words at most); the operator approves or rejects it in the console
(approve / reject below, to be wired to the console buttons).

Notes can change how the agent speaks or what it checks first. They are NEVER read by the
guardrails (agent/guardrails.py does not import this module; tests/test_guardrails.py checks it),
so a note can never allow closing an alert.
"""
from .. import bus
from ..store import Store

MAX_NOTES = 5
MAX_WORDS = 25
DEMO_NOTES = {"margaret": ["Wears a hearing aid: speak slowly."]}


def recall_notes(store: Store, resident_id: str, limit: int = MAX_NOTES) -> list[str]:
    return [n["text"] for n in store.notes(resident_id, "approved")[:limit]]


def write_note(store: Store, resident_id: str, text: str, incident_id: str | None = None) -> dict:
    words = str(text).split()
    if not words:
        return {"error": "empty note"}
    text = " ".join(words[:MAX_WORDS])
    note_id = store.add_note(resident_id, text, "pending", incident_id)
    bus.publish("note", {"note_id": note_id, "resident_id": resident_id, "text": text, "status": "pending"})
    return {"note_id": note_id, "status": "pending", "text": text}


def _set(store: Store, note_id: int, status: str) -> dict | None:
    note = store.set_note_status(int(note_id), status)
    if note:
        bus.publish("note", {"note_id": note["id"], "resident_id": note["resident_id"],
                             "text": note["text"], "status": status})
    return note


def approve(store: Store, note_id: int) -> dict | None:
    return _set(store, note_id, "approved")


def reject(store: Store, note_id: int) -> dict | None:
    return _set(store, note_id, "rejected")


def seed_demo_notes(store: Store) -> None:
    """The demo resident's pre-approved note (CLAUDE.md B14). Idempotent."""
    for resident_id, texts in DEMO_NOTES.items():
        have = {n["text"] for n in store.notes(resident_id)}
        for text in texts:
            if text not in have:
                store.add_note(resident_id, text, "approved", None)
