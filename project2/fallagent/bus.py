"""Tiny asyncio publish/subscribe bus for the events of project2/CLAUDE.md section 4.2.

publish() can be called from any thread (the detection loop runs in a worker thread).
Each subscriber gets its own queue; a slow subscriber drops its oldest events instead of
blocking the others.
"""
import asyncio
import threading
import time

from .contracts import EVENT_TYPES

_loop: asyncio.AbstractEventLoop | None = None
_subs: list[asyncio.Queue] = []
_lock = threading.Lock()
_t0 = time.time()
QUEUE_SIZE = 500


def attach(loop: asyncio.AbstractEventLoop) -> None:
    """Bind the bus to the server's event loop (called once at start-up)."""
    global _loop
    _loop = loop


def subscribe() -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_SIZE)
    with _lock:
        _subs.append(q)
    return q


def unsubscribe(q: asyncio.Queue) -> None:
    with _lock:
        if q in _subs:
            _subs.remove(q)


def _put(q: asyncio.Queue, event: dict) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(event)


def publish(type_: str, payload: dict) -> dict:
    """Send an event to every subscriber; returns the stamped event."""
    if type_ not in EVENT_TYPES:
        raise ValueError(f"unknown event type {type_!r}")
    event = {"type": type_, "ts": round(time.time(), 3), "t": round(time.time() - _t0, 3), **payload}
    with _lock:
        subs = list(_subs)
    for q in subs:
        if _loop is not None and _loop.is_running():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is _loop:
                _put(q, event)
            else:
                _loop.call_soon_threadsafe(_put, q, event)
        else:
            _put(q, event)
    return event
