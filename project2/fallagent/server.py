"""Project 2 server (FastAPI): iPhone link, live pipeline, incident runner, console.

Run on the demo Mac:   .venv/bin/python -m fallagent          (from project2/, see __main__.py)
  https://<mac>:8443/phone     on the iPhone (camera, microphone, speaker)
  https://<mac>:8443/console   on the Mac (projected demo view)

Phone WebSocket /ws/phone, binary messages, first byte = type:
  1 JPEG image:  [1][float64 little-endian timestamp, seconds][JPEG bytes]
  2 microphone:  [2][int16 mono 16 kHz PCM]
  server -> phone: [3][WAV bytes] to play; text JSON {"type": "state", ...}
  phone -> server text JSON: {"type": "played"} after each WAV, {"type": "hello"}
"""
import asyncio
import json
import struct
import threading
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from . import bus, config, incident
from .audio import MicStream
from .live_io import LiveIO, _optional, wav_seconds
from .perception.buffer import delete_incident_media, incident_dir
from .perception.pose import encode_jpeg

HERE = Path(__file__).resolve().parent
REPLAY_DIRS = [config.ROOT / "data" / "own", config.ROOT / "data" / "raw"]

app = FastAPI(title="Fall alert agent")


class PhoneLink:
    """The (single) connected iPhone."""

    def __init__(self):
        self.ws: WebSocket | None = None
        self._played: asyncio.Event | None = None

    async def play(self, wav: bytes) -> bool:
        if self.ws is None:
            return False
        self._played = asyncio.Event()
        try:
            await self.ws.send_bytes(b"\x03" + wav)
            await asyncio.wait_for(self._played.wait(), timeout=wav_seconds(wav) + 3)
        except (asyncio.TimeoutError, RuntimeError, WebSocketDisconnect):
            pass
        await asyncio.sleep(0.25)                 # let the room echo die before listening
        return True

    def played(self):
        if self._played is not None:
            self._played.set()


class App:
    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.phone = PhoneLink()
        self.mic = MicStream()
        self.pipeline = None
        self.io = None
        self.incident_task: asyncio.Task | None = None
        self.current_alert = None
        self.replaying = threading.Event()
        self.busy = threading.Lock()              # one image in the pipeline at a time

    def start(self, loop):
        from .pipeline import Pipeline
        self.loop = loop
        self.pipeline = Pipeline(on_alert=self._on_alert)
        Listener = _optional("fallagent.voice.stt", "Listener")
        self.listener = Listener() if Listener else None
        self.io = LiveIO(self.pipeline, self.phone, self.mic, self.listener)

    def _on_alert(self, alert):                   # called from the worker thread
        asyncio.run_coroutine_threadsafe(self._incident(alert), self.loop)

    async def _incident(self, alert):
        if self.incident_task and not self.incident_task.done():
            return
        self.current_alert = alert
        self.incident_task = asyncio.current_task()
        try:
            await incident.run(alert, self.io)
        finally:
            delete_incident_media(alert.alert_id)
            self.pipeline.release()

    async def feed(self, t: float, jpeg: bytes, img=None):
        if not self.busy.acquire(blocking=False):  # drop the image if the previous one is still running
            return
        try:
            await asyncio.to_thread(self.pipeline.process, t, jpeg, img)
        finally:
            self.busy.release()


A = App()


@app.on_event("startup")
async def _startup():
    loop = asyncio.get_running_loop()
    bus.attach(loop)
    await asyncio.to_thread(A.start, loop)
    bus.publish("state", {"state": "MONITORING"})


# ---------------------------------------------------------------------- pages
@app.get("/")
async def root():
    return RedirectResponse("/console")


@app.get("/phone")
async def phone_page():
    return FileResponse(HERE / "phone" / "index.html")


@app.get("/console")
async def console_page():
    return FileResponse(HERE / "console" / "index.html")


@app.get("/health")
async def health():
    return {"ok": True, "phone": A.phone.ws is not None, "mic": A.mic.alive(),
            "state": A.pipeline.state if A.pipeline else None,
            "calibrated_scale": A.pipeline.detector.fixed_scale if A.pipeline else None}


# ---------------------------------------------------------------------- websockets
@app.websocket("/ws/phone")
async def ws_phone(ws: WebSocket):
    await ws.accept()
    A.phone.ws = ws
    bus.publish("state", {"state": A.pipeline.state, "phone": "connected"})
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes"):
                b = msg["bytes"]
                if b[0] == 1 and not A.replaying.is_set():
                    (t,) = struct.unpack("<d", b[1:9])
                    asyncio.create_task(A.feed(t, b[9:]))
                elif b[0] == 2:
                    A.mic.feed(b[1:])
                    if A.listener is not None:
                        A.listener.feed(b[1:])
            elif msg.get("text"):
                d = json.loads(msg["text"])
                if d.get("type") == "played":
                    A.phone.played()
            elif msg.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    finally:
        if A.phone.ws is ws:
            A.phone.ws = None
        bus.publish("state", {"state": A.pipeline.state, "phone": "disconnected"})


@app.websocket("/ws/events")
async def ws_events(ws: WebSocket):
    """Every bus event, as JSON, for the console."""
    await ws.accept()
    q = bus.subscribe()
    await ws.send_text(json.dumps({"type": "state", "state": A.pipeline.state if A.pipeline else "MONITORING",
                                   "ts": time.time(), "t": 0}))
    try:
        while True:
            await ws.send_text(json.dumps(await q.get()))
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(q)


# ---------------------------------------------------------------------- console actions
@app.post("/api/reset")
async def reset():
    if A.incident_task and not A.incident_task.done():
        A.incident_task.cancel()
    A.replaying.clear()
    if A.current_alert:
        delete_incident_media(A.current_alert.alert_id)
    A.current_alert = None
    await asyncio.to_thread(A.pipeline.reset)
    return {"ok": True}


@app.post("/api/calibrate")
async def calibrate():
    s = await asyncio.to_thread(A.pipeline.calibrate)
    if s is None:
        return JSONResponse({"ok": False, "error": "stand in view for a few seconds first"}, 409)
    return {"ok": True, "scale_px": round(s, 1)}


@app.post("/api/answer")
async def answer(text: str):
    """Typed answer of the person (Replay mode, or when the microphone is not usable)."""
    A.io.inject_answer(text)
    return {"ok": True}


@app.get("/api/replay_files")
async def replay_files():
    files = []
    for d in REPLAY_DIRS:
        if d.exists():
            files += sorted(str(p.relative_to(config.ROOT)) for p in d.glob("*")
                            if p.suffix.lower() in (".mp4", ".mov", ".avi"))
    return files


@app.post("/api/replay")
async def replay(file: str, speed: float = 1.0):
    path = (config.ROOT / file).resolve()
    if not any(str(path).startswith(str(d.resolve())) for d in REPLAY_DIRS) or not path.exists():
        raise HTTPException(404, "unknown file")
    await reset()
    A.replaying.set()
    crop_right = path.name.endswith("-cam0.mp4")      # URFD: right half is the RGB image
    asyncio.create_task(_replay(path, speed, crop_right))
    return {"ok": True, "file": file}


async def _replay(path: Path, speed: float, crop_right: bool):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / 15))                    # ~15 images/s, like the phone
    i, t_start = 0, time.time()
    try:
        while A.replaying.is_set():
            ok, img = cap.read()
            if not ok:
                break
            i += 1
            if (i - 1) % step:
                continue
            if crop_right:
                img = img[:, img.shape[1] // 2:]
            t = (i - 1) / fps
            if img.shape[1] > 640:                   # same size as the phone app sends
                img = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])))
            await A.feed(t, encode_jpeg(img, 80), img)
            delay = t / speed - (time.time() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)
        # keep the last image for a while so that the incident can still "look"
        A.replaying.clear()
    finally:
        cap.release()


@app.post("/api/warmup")
async def warmup():
    """Load every model now (pose, multimodal model, voice) so that the demo has no cold start."""
    import numpy as np
    from .perception import visual
    t0 = time.time()
    blank = encode_jpeg(np.full((480, 640, 3), 90, np.uint8))
    await asyncio.to_thread(A.pipeline.pose.infer_jpeg, blank)
    v = await asyncio.to_thread(visual.verify, [blank] * 4)
    for mod in ("fallagent.voice.tts", "fallagent.voice.stt"):
        warm = _optional(mod, "warm_up") or _optional(mod, "warmup")
        if warm:
            await asyncio.to_thread(warm)
    from .live_io import fixed_sentences, synth
    for text in fixed_sentences():
        await asyncio.to_thread(synth, text)
    return {"ok": True, "seconds": round(time.time() - t0, 1), "visual": v.verdict}


@app.post("/api/notes/{note_id}/{action}")
async def note_action(note_id: int, action: str):
    """The operator approves or rejects a memory note proposed by the agent (B14)."""
    memory = _optional("fallagent.agent.memory", action) if action in ("approve", "reject") else None
    Store = _optional("fallagent.store", "Store")
    if memory is None or Store is None:
        raise HTTPException(404, "memory not available")
    note = await asyncio.to_thread(memory, Store(), note_id)
    if not note:
        raise HTTPException(404, "unknown note")
    return {"ok": True, "status": action + "d"}


@app.get("/api/incident/{alert_id}/{name}")
async def incident_frame(alert_id: str, name: str):
    p = (incident_dir(alert_id) / name).resolve()
    if not str(p).startswith(str(config.RUNTIME.resolve())) or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")
