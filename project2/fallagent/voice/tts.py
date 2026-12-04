"""B8 - Local text-to-speech (project2/CLAUDE.md section 5.2).

synthesize(text) -> WAV bytes (mono, 24 kHz, 16-bit). Engines, in order: Kokoro (calm English
female voice, speed 0.9), then Piper if installed, then macOS `say` as a last resort.
play_on_device(wav, device_name) plays a WAV on a named output device (BlackHole 2ch for the
emergency call, B24).

Run alone:  python -m fallagent.voice.tts "Did you fall? Can you hear me?" [--play]
"""
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave

import numpy as np

SAMPLE_RATE = 24000
VOICE = os.environ.get("TTS_VOICE", "af_heart")     # Kokoro American English female voice
SPEED = float(os.environ.get("TTS_SPEED", "0.9"))
PIPER_MODEL = os.environ.get("PIPER_MODEL", "")      # path to a Piper .onnx voice (optional)

_kokoro = None
_kokoro_lock = threading.Lock()
_kokoro_error: str | None = None
last_engine = ""                                     # engine used by the last call (for logs)


def to_wav(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """float32 in [-1, 1] (or int16) mono -> WAV bytes, 16-bit PCM."""
    a = np.asarray(audio)
    if a.dtype != np.int16:
        a = (np.clip(a.astype(np.float32), -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(a.tobytes())
    return buf.getvalue()


def from_wav(wav: bytes) -> tuple[np.ndarray, int]:
    """WAV bytes (16-bit PCM, mono or stereo) -> (float32 mono array, sample rate)."""
    with wave.open(io.BytesIO(wav), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def _resample(a: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(a) == 0:
        return a
    n_out = int(round(len(a) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(a) - 1, n_out), np.arange(len(a)), a).astype(np.float32)


# ---------------------------------------------------------------- Kokoro
def _load_kokoro():
    global _kokoro, _kokoro_error
    with _kokoro_lock:
        if _kokoro is None and _kokoro_error is None:
            try:
                from kokoro import KPipeline
                _kokoro = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
            except Exception as e:                    # missing package, weights or G2P data
                _kokoro_error = f"{type(e).__name__}: {e}"
    return _kokoro


def kokoro_chunks(text: str):
    """Yield float32 audio chunks (24 kHz), one per sentence, as soon as each one is ready."""
    pipe = _load_kokoro()
    if pipe is None:
        raise RuntimeError(f"Kokoro unavailable ({_kokoro_error})")
    # split after each sentence so the first one can play while the next ones are synthesized
    for result in pipe(text, voice=VOICE, speed=SPEED, split_pattern=r"(?<=[.!?])\s+"):
        audio = result[2] if isinstance(result, tuple) else result.audio
        if audio is not None:
            yield np.asarray(audio, dtype=np.float32)


# ---------------------------------------------------------------- fallbacks
def _piper(text: str) -> np.ndarray:
    exe = shutil.which("piper")
    if not exe or not PIPER_MODEL:
        raise RuntimeError("Piper not installed or PIPER_MODEL not set")
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out.wav")
        subprocess.run([exe, "--model", PIPER_MODEL, "--output_file", out], input=text.encode(),
                       check=True, capture_output=True, timeout=30)
        a, sr = from_wav(open(out, "rb").read())
    return _resample(a, sr, SAMPLE_RATE)


def _say(text: str) -> np.ndarray:
    exe = shutil.which("say")
    if not exe:
        raise RuntimeError("macOS `say` not available")
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out.wav")
        subprocess.run([exe, "-r", "160", "-o", out, "--file-format=WAVE",
                        f"--data-format=LEI16@{SAMPLE_RATE}", text],
                       check=True, capture_output=True, timeout=30)
        a, sr = from_wav(open(out, "rb").read())
    return _resample(a, sr, SAMPLE_RATE)


# ---------------------------------------------------------------- public API
def synthesize(text: str) -> bytes:
    """Text -> WAV bytes (mono, 24 kHz). Never raises unless every engine fails."""
    global last_engine
    text = " ".join(text.split())
    if not text:
        return to_wav(np.zeros(0, dtype=np.float32))
    errors = []
    try:
        audio = np.concatenate(list(kokoro_chunks(text)))
        last_engine = "kokoro"
        return to_wav(audio)
    except Exception as e:
        errors.append(f"kokoro: {e}")
    for name, fn in (("piper", _piper), ("say", _say)):
        try:
            audio = fn(text)
            last_engine = name
            return to_wav(audio)
        except Exception as e:
            errors.append(f"{name}: {e}")
    raise RuntimeError("no TTS engine worked: " + " | ".join(errors))


def synthesize_stream(text: str):
    """Yield one WAV (mono, 24 kHz) per sentence, the first one ~0.4 s after the call on an M1:
    send each to the iPhone as soon as it is ready. Falls back to one whole WAV if Kokoro fails."""
    sent = 0
    try:
        for chunk in kokoro_chunks(" ".join(text.split())):
            sent += 1
            yield to_wav(chunk)
    except Exception:
        if sent == 0:
            yield synthesize(text)
        else:
            raise


def warm_up() -> str:
    """Load the voice model once (called at server start-up). Returns the engine that answered."""
    synthesize("Hello.")
    return last_engine


def _find_output_device(device_name: str) -> int:
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if device_name.lower() in d["name"].lower() and d["max_output_channels"] > 0:
            return i
    names = [d["name"] for d in sd.query_devices() if d["max_output_channels"] > 0]
    raise RuntimeError(f"output device {device_name!r} not found; available: {names}")


def play_on_device(wav: bytes, device_name: str | None = None) -> None:
    """Play WAV bytes on an output device whose name contains device_name (default output if
    None), and block until done. Used by B24 to speak into BlackHole 2ch (FaceTime's microphone)."""
    import sounddevice as sd
    audio, sr = from_wav(wav)
    device = _find_output_device(device_name) if device_name else None
    if device is not None:
        dev_sr = int(sd.query_devices(device)["default_samplerate"])
        audio, sr = _resample(audio, sr, dev_sr), dev_sr
    sd.play(audio, sr, device=device, blocking=True)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Speak a sentence with the local TTS (B8).")
    ap.add_argument("text", nargs="?", default="Did you fall? Can you hear me? I am here to help you.")
    ap.add_argument("--play", action="store_true", help="play on the default output")
    ap.add_argument("--device", default=None, help="play on this output device (e.g. 'BlackHole 2ch')")
    ap.add_argument("--out", default=None, help="also save the WAV here")
    a = ap.parse_args(argv)

    t0 = time.perf_counter()
    _load_kokoro()
    print(f"load: {time.perf_counter() - t0:.2f} s ({'kokoro' if _kokoro else 'kokoro FAILED: ' + str(_kokoro_error)})")
    synthesize("Hello.")                      # warm-up, as the server does at start-up
    t0 = time.perf_counter()
    try:
        first = next(kokoro_chunks(a.text))
        print(f"first audio chunk: {time.perf_counter() - t0:.2f} s ({len(first) / SAMPLE_RATE:.1f} s of audio)")
    except Exception as e:
        print(f"kokoro streaming failed: {e}")
    t0 = time.perf_counter()
    wav = synthesize(a.text)
    audio, sr = from_wav(wav)
    print(f"full synthesis: {time.perf_counter() - t0:.2f} s for {len(audio) / sr:.1f} s of audio "
          f"({len(a.text.split())} words, engine={last_engine})")
    if a.out:
        open(a.out, "wb").write(wav)
    if a.play or a.device:
        play_on_device(wav, a.device)


if __name__ == "__main__":
    sys.exit(main())
