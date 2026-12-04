"""Live pipeline: images in (iPhone or Replay) -> pose -> streaming detector -> CandidateAlert.

Runs the heavy work in a worker thread; publishes on the bus:
  frame     ~5 per second: a small JPEG (base64) + the skeleton points, for the console
  detector  every window (DetectorTick)
  state     MONITORING / CANDIDATE / CONFIRMED
  alert     once per incident (then the incident runner takes over, see server.py)
"""
import base64
import threading
import time
from collections import deque
from datetime import datetime

import cv2

from . import bus
from .contracts import CandidateAlert, to_payload
from .perception.buffer import FrameBuffer, save_incident_media
from .perception.pose import PoseExtractor, decode_jpeg, encode_jpeg
from .perception.stream import StreamDetector

PREVIEW_EVERY_S = 0.2
PREVIEW_WIDTH = 480


class Pipeline:
    def __init__(self, on_alert=None):
        self.pose = PoseExtractor()
        self.buffer = FrameBuffer()
        self.on_alert = on_alert
        self.lock = threading.Lock()
        self.last_rows: deque = deque(maxlen=90)      # (t, pose row) for ask_gesture / reassess
        self.state = "MONITORING"
        self._last_preview = 0.0
        self.source = "phone"
        self._new_detector()

    def _new_detector(self):
        self.detector = StreamDetector(on_tick=self._tick, on_alert=self._alert)
        self.t0_wall: float | None = None

    def reset(self):
        with self.lock:
            scale = self.detector.fixed_scale
            self._new_detector()
            self.detector.fixed_scale = scale         # keep a calibration across resets
            self.buffer.clear()
            self.last_rows.clear()
        self.set_state("MONITORING")

    def calibrate(self):
        return self.detector.calibrate()

    def set_state(self, s: str):
        if s != self.state:
            self.state = s
            bus.publish("state", {"state": s})

    # ------------------------------------------------------------------ input
    def process(self, t_src: float, jpeg: bytes, img=None):
        """One image with its source timestamp (seconds). Called from a worker thread."""
        with self.lock:
            if self.t0_wall is None:
                self.t0_wall = t_src
            t = t_src - self.t0_wall
            if img is None:
                img = decode_jpeg(jpeg)
            row = self.pose.infer_image(img)
            self.buffer.add(t, jpeg)
            self.last_rows.append((t, row))
            self.detector.push(t, row)
        now = time.time()
        if now - self._last_preview >= PREVIEW_EVERY_S:
            self._last_preview = now
            self._preview(img, row, t)

    def _preview(self, img, row, t):
        h, w = img.shape[:2]
        s = PREVIEW_WIDTH / w
        small = cv2.resize(img, (PREVIEW_WIDTH, int(h * s)))
        pts = [[row.get(f"kp{j}_x", 0) * s, row.get(f"kp{j}_y", 0) * s, row.get(f"kp{j}_c", 0) or 0]
               for j in range(17)] if row.get("person") else []
        bus.publish("frame", {"jpeg": base64.b64encode(encode_jpeg(small, 70)).decode(),
                              "w": small.shape[1], "h": small.shape[0], "kp": pts, "stream_t": round(t, 2)})

    # ------------------------------------------------------------------ detector callbacks
    def _tick(self, tick):
        bus.publish("detector", to_payload(tick))
        if self.state in ("MONITORING", "CANDIDATE"):
            self.set_state("CANDIDATE" if tick.p[1] >= 0.5 else "MONITORING")

    def _alert(self, alert: CandidateAlert):
        alert.alert_id = datetime.now().strftime("inc-%Y%m%d-%H%M%S")
        alert.frames = self.buffer.snapshot([alert.t_fall - 1, alert.t_fall, alert.t_fall + 1, alert.t_confirm])
        names = save_incident_media(alert.alert_id, alert.frames)
        self.set_state("CONFIRMED")
        bus.publish("alert", {**to_payload(alert),
                              "frames": [f"/api/incident/{alert.alert_id}/{n}" for n in names]})
        if self.on_alert:
            self.on_alert(alert)

    def release(self):
        self.detector.release()

    # ------------------------------------------------------------------ helpers for AgentIO
    def recent_rows(self, seconds: float) -> list[tuple[float, dict]]:
        with self.lock:
            if not self.last_rows:
                return []
            t_last = self.last_rows[-1][0]
            return [(t, r) for t, r in self.last_rows if t_last - t <= seconds]

    def latest_frames(self, n: int = 4, span_s: float = 3.0) -> list[bytes]:
        last = self.buffer.latest()
        if last is None:
            return []
        t = last[0]
        return self.buffer.snapshot([t - span_s + k * span_s / (n - 1) for k in range(n)])
