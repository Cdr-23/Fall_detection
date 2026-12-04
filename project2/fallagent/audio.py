"""Microphone stream from the iPhone (16 kHz mono int16), shared by the server and the voice bricks.

The phone sends 100 ms PCM packets. MicStream keeps the last 60 s. listen() in voice/stt.py reads
from it with read(seconds): only audio received AFTER the call starts, so the system never hears
its own question (the phone's speaker is also muted for the mic while it plays, see live_io.speak).
"""
import asyncio
import threading
import time

import numpy as np

RATE = 16000


class MicStream:
    def __init__(self, keep_s: float = 60.0):
        self._buf = np.zeros(0, np.int16)
        self._keep = int(keep_s * RATE)
        self._lock = threading.Lock()
        self._total = 0                      # samples received since start
        self.last_packet = 0.0

    def feed(self, pcm: bytes) -> None:
        a = np.frombuffer(pcm, np.int16)
        with self._lock:
            self._buf = np.concatenate([self._buf, a])[-self._keep:]
            self._total += len(a)
        self.last_packet = time.time()

    def position(self) -> int:
        with self._lock:
            return self._total

    def since(self, pos: int) -> np.ndarray:
        """Samples received after position pos (as returned by position())."""
        with self._lock:
            n = self._total - pos
            return self._buf[-n:].copy() if n > 0 else np.zeros(0, np.int16)

    async def read(self, seconds: float, stop_when=None) -> np.ndarray:
        """Wait up to `seconds` and return the audio received meanwhile. stop_when(audio) -> bool
        lets the caller stop early (e.g. 1.2 s of silence after speech, decided by the VAD)."""
        start = self.position()
        t_end = time.time() + seconds
        while time.time() < t_end:
            await asyncio.sleep(0.1)
            if stop_when is not None and stop_when(self.since(start)):
                break
        return self.since(start)

    def alive(self, within_s: float = 2.0) -> bool:
        return time.time() - self.last_packet < within_s
