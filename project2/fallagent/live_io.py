"""Real AgentIO (project2/CLAUDE.md 4.3): plugs the agent into the phone, the cameras and the voice.

Bricks of the others are used when present, with safe fallbacks until they land:
  voice.tts.synthesize(text) -> WAV bytes            (Alain, B8)   fallback: macOS `say`
  voice.stt.Listener().feed(pcm) / await .listen(s)  (B9)          fallback: injected text, else no_response
  voice.classifier.classify(text) -> (cls, probs)    (Alain, B10)  fallback: 'confused' (never 'ok')
  voice.call.call_emergency_line(summary) -> dict    (Alain, B24)  fallback: marked SIMULATED on the console
Every fallback errs on the safe side: it can only lead to an escalation, never to a closed alert.
"""
import asyncio
import importlib
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from . import bus
from .audio import MicStream
from .contracts import Heard, VisualVerdict, to_payload
from .perception import visual

GESTURE_PROMPT = "Raise your arm if you can hear me."
_WAV_CACHE: dict[str, bytes] = {}           # fixed sentences are synthesised once (warm-up)


def fixed_sentences() -> list[str]:
    """Sentences the agent always says: synthesised at warm-up so that the first words come at once."""
    out = [GESTURE_PROMPT]
    for mod, names in (("fallagent.agent.harness", ("QUESTION", "CALLING", "HELP_COMING", "CLOSING")),
                       ("fallagent.incident", ("QUESTION",))):
        for n in names:
            v = _optional(mod, n)
            if isinstance(v, str):
                out.append(v)
    return list(dict.fromkeys(out))


def loud(wav: bytes, peak: float = 0.98) -> bytes:
    """Normalise a 16-bit PCM WAV to `peak` of full scale: the phone's speaker must be heard
    across a classroom."""
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav)) as w:
            params, frames = w.getparams(), w.readframes(w.getnframes())
        if params.sampwidth != 2:
            return wav
        a = np.frombuffer(frames, np.int16).astype(np.float32)
        m = float(np.abs(a).max()) if len(a) else 0.0
        if m < 1:
            return wav
        a = np.clip(a * (peak * 32767 / m), -32768, 32767).astype(np.int16)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setparams(params)
            w.writeframes(a.tobytes())
        return out.getvalue()
    except Exception:
        return wav


def synth(text: str) -> bytes:
    if text in _WAV_CACHE:
        return _WAV_CACHE[text]
    tts = _optional("fallagent.voice.tts", "synthesize")
    try:
        wav = tts(text) if tts else say_wav(text)
    except Exception:
        wav = say_wav(text)
    wav = loud(wav)
    if len(_WAV_CACHE) < 64:
        _WAV_CACHE[text] = wav
    return wav


def _optional(module: str, name: str):
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        return None


def say_wav(text: str) -> bytes:
    """Fallback TTS: macOS `say`, 16-bit WAV."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "s.wav"
        subprocess.run(["say", "-o", str(out), "--data-format=LEI16@22050", text], check=True, timeout=20)
        return out.read_bytes()


def play_on_mac(wav: bytes) -> None:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.wav"
        f.write_bytes(wav)
        subprocess.run(["afplay", str(f)], check=False, timeout=60)


def wav_seconds(wav: bytes) -> float:
    import io
    import wave
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / w.getframerate()


class LiveIO:
    def __init__(self, pipeline, phone, mic: MicStream, listener=None):
        self.pipeline, self.phone, self.mic = pipeline, phone, mic
        self.listener = listener                         # voice.stt.Listener, fed by the server
        self.injected: asyncio.Queue = asyncio.Queue()   # typed answers (Replay, tests, demo fallback)

    # ------------------------------------------------------------------ seeing
    async def look_again(self) -> VisualVerdict:
        frames = self.pipeline.latest_frames(4, 3.0)
        r = await asyncio.to_thread(visual.verify, frames)
        bus.publish("visual", to_payload(r))
        return r

    # ------------------------------------------------------------------ speaking and listening
    async def speak(self, text: str) -> None:
        text = " ".join(text.split()[:25])
        bus.publish("speak", {"text": text})
        wav = await asyncio.to_thread(synth, text)
        if not await self.phone.play(wav):
            await asyncio.to_thread(play_on_mac, wav)                        # no phone: Mac speakers

    async def listen(self, seconds: float) -> Heard:
        seconds = float(min(max(seconds, 3), 15))
        t0 = time.time()
        if self.listener is not None and self.mic.alive() and self.injected.empty():
            try:
                h = await self.listener.listen(seconds)
                bus.publish("heard", to_payload(h))
                return h
            except Exception as e:
                bus.publish("guardrail", {"rule": "listen_error", "action": "treated as no answer",
                                          "detail": type(e).__name__})
        try:                                             # typed answer (Replay / no microphone)
            text = await asyncio.wait_for(self.injected.get(), timeout=seconds)
            h = self._classify(text, t0)
        except asyncio.TimeoutError:
            h = Heard(False, "", "no_response", {}, round(time.time() - t0, 2))
        bus.publish("heard", to_payload(h))
        return h

    def _classify(self, text: str, t0: float) -> Heard:
        text = text.strip()
        if not text:
            return Heard(False, "", "no_response", {}, round(time.time() - t0, 2))
        clf = _optional("fallagent.voice.classifier", "classify")
        if clf is None:
            return Heard(True, text, "confused", {}, round(time.time() - t0, 2))
        try:
            cls, probs = clf(text)
        except Exception:                   # classifier not trained yet: never guess "ok"
            cls, probs = "confused", {}
        return Heard(True, text, cls, probs, round(time.time() - t0, 2))

    def inject_answer(self, text: str):
        self.injected.put_nowait(text)

    # ------------------------------------------------------------------ body checks
    async def ask_gesture(self) -> dict:
        await self.speak(GESTURE_PROMPT)
        await asyncio.sleep(5)
        raised = any(_arm_raised(r) for _, r in self.pipeline.recent_rows(5))
        return {"arm_raised": raised}

    async def wait_and_reassess(self, seconds: float) -> dict:
        seconds = float(min(max(seconds, 2), 20))
        await asyncio.sleep(seconds)
        rows = [r for _, r in self.pipeline.recent_rows(seconds) if r.get("person")]
        if not rows:
            return {"person_moving": False, "standing": False, "person_visible": False}
        hips = np.array([[np.nanmean([r["kp11_x"], r["kp12_x"]]), np.nanmean([r["kp11_y"], r["kp12_y"]])]
                         for r in rows], float)
        height = np.nanmedian([r["by2"] - r["by1"] for r in rows]) or 1.0
        moving = bool(np.nanmax(np.nanstd(hips, axis=0)) > 0.03 * height) if len(rows) > 3 else False
        return {"person_moving": moving, "standing": _standing(rows[-1]), "person_visible": True}

    # ------------------------------------------------------------------ outside world
    async def notify_contact(self, name: str, text: str) -> dict:
        bus.publish("call", {"channel": "contact", "status": "simulated", "to": name, "text": text[:200]})
        return {"notified": name, "simulated": True}

    async def call_emergency_line(self, summary: str) -> dict:
        call = _optional("fallagent.voice.call", "call_emergency_line")
        if call is None:
            bus.publish("call", {"channel": "facetime", "status": "SIMULATED (voice/call.py not installed)",
                                 "summary": summary})
            return {"message": "failed", "call": "failed", "simulated": True}
        try:
            return await asyncio.to_thread(call, summary)
        except Exception as e:                       # e.g. no allow-listed number in .env
            bus.publish("call", {"channel": "facetime", "status": f"FAILED: {type(e).__name__}: {e}"[:160],
                                 "summary": summary})
            return {"message": "failed", "call": "failed", "error": type(e).__name__}


def _arm_raised(r: dict, min_conf: float = 0.3) -> bool:
    """A wrist clearly above its shoulder (image y points down), by a quarter of the box height."""
    if not r.get("person"):
        return False
    h = (r.get("by2", 0) - r.get("by1", 0)) or 1.0
    for wrist, shoulder in ((9, 5), (10, 6)):
        if (r.get(f"kp{wrist}_c") or 0) >= min_conf and (r.get(f"kp{shoulder}_c") or 0) >= min_conf:
            if r[f"kp{shoulder}_y"] - r[f"kp{wrist}_y"] > 0.25 * h:
                return True
    return False


def _standing(r: dict) -> bool:
    try:
        hip = np.array([np.nanmean([r["kp11_x"], r["kp12_x"]]), np.nanmean([r["kp11_y"], r["kp12_y"]])])
        sh = np.array([np.nanmean([r["kp5_x"], r["kp6_x"]]), np.nanmean([r["kp5_y"], r["kp6_y"]])])
        dx, dy = sh - hip
        angle = np.degrees(np.arctan2(abs(dx), -dy))
        tall = (r["by2"] - r["by1"]) > 1.2 * (r["bx2"] - r["bx1"])
        return bool(angle < 30 and tall)
    except (KeyError, TypeError, ValueError):
        return False
