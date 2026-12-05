"""B9 - Listen and transcribe (project2/CLAUDE.md section 5.2).

The iPhone streams its microphone as 16-bit mono PCM at 16 kHz (100 ms packets). The server
calls Listener.feed(packet) for each packet; the agent calls `await listener.listen(seconds)`.

Hallucination guard (risk no. 1 of the project): Whisper invents text on silence, so it only
runs when the Silero VAD has heard real speech (at least MIN_SPEECH_MS of voiced audio). No
speech => no transcription at all and cls = "no_response".

Rules (fixed before any test):
- listening stops at `seconds` (clamped to [3, 15]) or 1.2 s after the end of speech;
- faster-whisper base.en, CPU int8, language="en", condition_on_previous_text=False,
  no_speech_threshold=0.6, on the speech segment only;
- empty transcript => "no_response"; fewer than 2 words or avg_logprob < -1.0 => "confused",
  except when the classifier says "needs_help" (a lone "Help!" must escalate at once);
- otherwise the fine-tuned classifier (B10) decides.
- echo guard: the iPhone plays the question and records the answer, and its microphone packets
  reach the Mac a little late, so the end of the question can arrive after listening starts
  (heard on 4/12: "...Can you move?" -> "Move." -> needs_help -> false call). If the FIRST speech
  starts within ECHO_WINDOW_S and its words are a run of words of the last sentence the system
  said (bus event `speak`), it is dropped and listening goes on.

Run alone:  python -m fallagent.voice.stt --mic 8        (speak into the Mac's microphone)
            python -m fallagent.voice.stt --wav some.wav
"""
import asyncio
import os
import threading
import time
from collections import deque

import numpy as np

from .. import bus
from ..contracts import Heard
from . import classifier

SR = 16000
CHUNK = 512                         # Silero VAD frame at 16 kHz (32 ms)
VAD_THRESHOLD = 0.5
MIN_SPEECH_MS = 250                 # voiced audio needed to count as speech (a click is not speech)
END_SILENCE_S = 1.2                 # stop listening this long after the last voiced frame
PAD_S = 0.3                         # audio kept before / after the speech for Whisper
MIN_LISTEN_S, MAX_LISTEN_S = 3.0, 15.0
LOGPROB_MIN = -1.0
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")
BUFFER_S = 30
ECHO_WINDOW_S = 1.0                 # speech starting this early may be the end of our own question
ECHO_MAX_WORDS = 4


def _words(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z0-9']+", text.lower())


def is_echo(transcript: str, prompt: str) -> bool:
    """True if the transcript is a short run of consecutive words of what the system just said."""
    t, p = _words(transcript), _words(prompt)
    if not t or not p or len(t) > ECHO_MAX_WORDS:
        return False
    return any(p[i:i + len(t)] == t for i in range(len(p) - len(t) + 1))

_vad = None
_whisper = None
_load_lock = threading.Lock()


def load_vad():
    global _vad
    with _load_lock:
        if _vad is None:
            from silero_vad import load_silero_vad
            _vad = load_silero_vad()
    return _vad


def load_whisper():
    global _whisper
    with _load_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel
            _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _whisper


def warm_up() -> None:
    """Load VAD, Whisper and the classifier (if trained) once, at server start-up."""
    load_vad()
    load_whisper().transcribe(np.zeros(SR, dtype=np.float32), language="en")
    if classifier.is_available():
        classifier.classify("I am fine")


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


class VadTracker:
    """Frame-by-frame speech tracker over one listening window (512-sample frames)."""

    def __init__(self):
        import torch
        self.torch = torch
        self.model = load_vad()
        self.model.reset_states()
        self.n = 0                    # frames seen
        self.voiced = 0               # voiced frames seen
        self.first_voiced = None      # frame index
        self.last_voiced = None

    def push(self, frame: np.ndarray) -> None:
        with _load_lock:
            p = self.model(self.torch.from_numpy(frame), SR).item()
        if p >= VAD_THRESHOLD:
            self.voiced += 1
            if self.first_voiced is None:
                self.first_voiced = self.n
            self.last_voiced = self.n
        self.n += 1

    @property
    def speech(self) -> bool:
        return self.voiced * CHUNK / SR * 1000 >= MIN_SPEECH_MS

    @property
    def speech_ended(self) -> bool:
        return self.speech and (self.n - 1 - self.last_voiced) * CHUNK / SR >= END_SILENCE_S

    def segment(self) -> tuple[int, int]:
        """Sample range [start, end) of the speech, padded."""
        pad = int(PAD_S * SR)
        start = max(0, self.first_voiced * CHUNK - pad)
        end = min(self.n * CHUNK, (self.last_voiced + 1) * CHUNK + pad)
        return start, end


def transcribe(audio: np.ndarray) -> tuple[str, float]:
    """Speech audio (float32, 16 kHz) -> (transcript, duration-weighted avg_logprob)."""
    segs, _ = load_whisper().transcribe(audio, language="en", condition_on_previous_text=False,
                                        no_speech_threshold=0.6, beam_size=5)
    segs = list(segs)
    text = " ".join(s.text.strip() for s in segs).strip()
    if not segs:
        return "", 0.0
    w = np.array([max(s.end - s.start, 1e-3) for s in segs])
    lp = float(np.average([s.avg_logprob for s in segs], weights=w))
    return text, lp


def decide(transcript: str, avg_logprob: float) -> tuple[str, dict[str, float]]:
    """Transcript -> (class, probs), with the guards of the module docstring."""
    words = classifier.n_words(transcript)
    if not words:
        return "no_response", {}
    try:
        cls, probs = classifier.classify(transcript)
    except Exception:                  # classifier not trained yet or broken: safest is "confused"
        cls, probs = "confused", {}
    if cls != "needs_help" and (words < 2 or avg_logprob < LOGPROB_MIN):
        cls = "confused"
    return cls, probs


def heard_from_speech(audio: np.ndarray, tracker: VadTracker, t0: float) -> Heard:
    if not tracker.speech:
        return Heard(False, "", "no_response", {}, round(time.perf_counter() - t0, 3))
    s, e = tracker.segment()
    transcript, lp = transcribe(audio[s:e])
    cls, probs = decide(transcript, lp)
    return Heard(True, transcript, cls, probs, round(time.perf_counter() - t0, 3))


def heard_from_audio(audio: np.ndarray, sr: int = SR, seconds: float | None = None) -> Heard:
    """Offline version of listen() on a whole recording (tests and evaluations): same VAD, same
    early stop, same guards."""
    t0 = time.perf_counter()
    if sr != SR:
        audio = np.interp(np.linspace(0, len(audio) - 1, int(len(audio) * SR / sr)),
                          np.arange(len(audio)), audio).astype(np.float32)
    if seconds is not None:
        audio = audio[: int(seconds * SR)]
    tr = VadTracker()
    for i in range(0, len(audio) - CHUNK + 1, CHUNK):
        tr.push(audio[i:i + CHUNK])
        if tr.speech_ended:
            break
    return heard_from_speech(audio[: tr.n * CHUNK], tr, t0)


class Listener:
    """Holds the last BUFFER_S seconds of the iPhone microphone and answers listen()."""

    def __init__(self):
        self._chunks: deque[np.ndarray] = deque()
        self._total = 0                 # samples received since start
        self._kept_from = 0             # absolute index of the first kept sample
        self._lock = threading.Lock()
        self._events = bus.subscribe()  # to know the last sentence the system said (echo guard)
        self.last_prompt = ""
        self.echoes_dropped = 0

    def _update_prompt(self) -> str:
        while not self._events.empty():
            ev = self._events.get_nowait()
            if ev.get("type") == "speak" and ev.get("text"):
                self.last_prompt = ev["text"]
        return self.last_prompt

    def feed(self, pcm: bytes) -> None:
        """Called by the server for each microphone packet (16-bit LE mono, 16 kHz)."""
        a = pcm16_to_float(pcm)
        with self._lock:
            self._chunks.append(a)
            self._total += len(a)
            while self._total - self._kept_from - len(self._chunks[0]) >= BUFFER_S * SR:
                self._kept_from += len(self._chunks.popleft())

    @property
    def total_samples(self) -> int:
        return self._total

    def since(self, start: int) -> np.ndarray:
        """Samples from absolute index `start` to now."""
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            buf = np.concatenate(self._chunks)
            return buf[max(0, start - self._kept_from):]

    async def listen(self, seconds: float) -> Heard:
        """Listen from now for up to `seconds` (clamped to [3, 15]); stops 1.2 s after speech ends."""
        seconds = min(max(float(seconds), MIN_LISTEN_S), MAX_LISTEN_S)
        t0 = time.perf_counter()
        start = self._total
        prompt = self._update_prompt()
        base = 0                                    # samples of the window already used (echo dropped)
        echo_checked = False
        tr = await asyncio.to_thread(VadTracker)
        audio = np.zeros(0, dtype=np.float32)
        while True:
            audio = self.since(start)
            while base + (tr.n + 1) * CHUNK <= len(audio):
                i = base + tr.n * CHUNK
                tr.push(audio[i:i + CHUNK])
            timed_out = time.perf_counter() - t0 >= seconds
            if tr.speech_ended or timed_out:
                first_start_s = (base + (tr.first_voiced or 0) * CHUNK) / SR
                if tr.speech and not echo_checked and prompt and first_start_s < ECHO_WINDOW_S:
                    echo_checked = True
                    seg = audio[base: base + tr.n * CHUNK]
                    s, e = tr.segment()
                    text, lp = await asyncio.to_thread(transcribe, seg[s:e])
                    if is_echo(text, prompt):
                        self.echoes_dropped += 1
                        base += tr.n * CHUNK
                        tr = await asyncio.to_thread(VadTracker)
                        if not timed_out:
                            continue
                        return Heard(False, "", "no_response", {}, round(time.perf_counter() - t0, 3))
                    cls, probs = decide(text, lp)
                    return Heard(True, text, cls, probs, round(time.perf_counter() - t0, 3))
                break
            await asyncio.sleep(0.05)
        return await asyncio.to_thread(heard_from_speech, audio[base: base + tr.n * CHUNK], tr, t0)


def main(argv=None):
    import argparse
    from dataclasses import asdict
    ap = argparse.ArgumentParser(description="Listen once and print what was heard (B9).")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--mic", type=float, default=None, help="record this many seconds from the Mac's microphone")
    g.add_argument("--wav", default=None, help="a WAV file instead of the microphone")
    a = ap.parse_args(argv)

    t0 = time.perf_counter()
    warm_up()
    print(f"models loaded in {time.perf_counter() - t0:.1f} s (classifier: {classifier.is_available()})")
    if a.wav:
        import soundfile as sf
        audio, sr = sf.read(a.wav, dtype="float32", always_2d=True)
        h = heard_from_audio(audio.mean(axis=1), sr)
    else:
        import sounddevice as sd
        secs = a.mic or 8.0
        print(f"listening for up to {secs:.0f} s... speak now")
        listener = Listener()

        def cb(indata, frames, t, status):
            listener.feed((indata[:, 0] * 32767).astype("<i2").tobytes())

        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=1600, callback=cb):
            h = asyncio.run(listener.listen(secs))
    print(asdict(h))


if __name__ == "__main__":
    main()
