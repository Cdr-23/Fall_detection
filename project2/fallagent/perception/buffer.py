"""B6 - Frame buffer: the last seconds of JPEG images, in memory only.

Nothing is written to disk outside an incident. During an incident, the 4 images of the alert are
written to project2/runtime/<alert_id>/ (for the console and the journal) and deleted when the
incident closes, unless KEEP_INCIDENT_MEDIA=1 (recorded demo).
Kept 8 s (not 5 s as first planned): the image 1 s before the fall must still be there when the
floor confirmation fires, up to ~4.5 s after the fall (3 s horizon + 3 lying windows).
"""
import shutil
import threading
from collections import deque

from .. import config

SECONDS = 8.0


class FrameBuffer:
    def __init__(self, seconds: float = SECONDS):
        self.seconds = seconds
        self._q: deque = deque()
        self._lock = threading.Lock()

    def add(self, t: float, jpeg: bytes) -> None:
        with self._lock:
            self._q.append((t, jpeg))
            while self._q and t - self._q[0][0] > self.seconds:
                self._q.popleft()

    def latest(self) -> tuple[float, bytes] | None:
        with self._lock:
            return self._q[-1] if self._q else None

    def snapshot(self, times: list[float]) -> list[bytes]:
        """The image closest to each requested time (empty list if the buffer is empty)."""
        with self._lock:
            q = list(self._q)
        if not q:
            return []
        return [min(q, key=lambda x: abs(x[0] - t))[1] for t in times]

    def clear(self) -> None:
        with self._lock:
            self._q.clear()


def incident_dir(alert_id: str):
    return config.RUNTIME / alert_id


def save_incident_media(alert_id: str, frames: list[bytes]) -> list[str]:
    d = incident_dir(alert_id)
    d.mkdir(parents=True, exist_ok=True)
    names = []
    for i, f in enumerate(frames):
        (d / f"frame{i}.jpg").write_bytes(f)
        names.append(f"frame{i}.jpg")
    return names


def delete_incident_media(alert_id: str) -> None:
    if config.KEEP_INCIDENT_MEDIA:
        return
    shutil.rmtree(incident_dir(alert_id), ignore_errors=True)
