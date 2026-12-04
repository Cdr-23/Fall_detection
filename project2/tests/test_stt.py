"""B9: no speech => no transcription at all; the guards on short or doubtful transcripts."""
import asyncio

import numpy as np
import pytest

from fallagent.voice import stt


@pytest.fixture
def no_whisper(monkeypatch):
    def boom(audio):
        raise AssertionError("Whisper must not run when the VAD heard no speech")
    monkeypatch.setattr(stt, "transcribe", boom)


@pytest.mark.parametrize("kind", ["silence", "noise", "loud_noise", "hum"])
def test_silence_and_noise_give_no_response(kind, no_whisper):
    rng = np.random.default_rng(0)
    n = 6 * stt.SR
    audio = {"silence": np.zeros(n),
             "noise": 0.02 * rng.standard_normal(n),
             "loud_noise": 0.2 * rng.standard_normal(n),
             "hum": 0.1 * np.sin(2 * np.pi * 50 * np.arange(n) / stt.SR)}[kind].astype(np.float32)
    h = stt.heard_from_audio(audio)
    assert (h.speech, h.transcript, h.cls, h.probs) == (False, "", "no_response", {})


def test_listen_on_silent_stream(no_whisper):
    async def run():
        listener = stt.Listener()

        async def phone():                       # the iPhone sends 100 ms of silence every 100 ms
            for _ in range(40):
                listener.feed(np.zeros(1600, dtype="<i2").tobytes())
                await asyncio.sleep(0.1)
        task = asyncio.create_task(phone())
        h = await listener.listen(3)
        task.cancel()
        return h
    h = asyncio.run(run())
    assert h.cls == "no_response" and not h.speech and 2.9 <= h.latency_s < 5


def fake_classifier(monkeypatch, cls):
    monkeypatch.setattr(stt.classifier, "classify", lambda t: (cls, {"ok": 0.1, "needs_help": 0.1, "confused": 0.1, cls: 0.8}))


def test_guards(monkeypatch):
    fake_classifier(monkeypatch, "ok")
    assert stt.decide("", 0.0)[0] == "no_response"
    assert stt.decide("...", 0.0)[0] == "no_response"
    assert stt.decide("Yes.", -0.2)[0] == "confused"                    # one word
    assert stt.decide("I'm fine thank you", -1.5)[0] == "confused"      # doubtful transcription
    assert stt.decide("I'm fine thank you", -0.3)[0] == "ok"
    fake_classifier(monkeypatch, "needs_help")
    assert stt.decide("Help!", -0.2)[0] == "needs_help"                 # a lone "Help!" escalates


def test_missing_classifier_is_confused(monkeypatch):
    def broken(t):
        raise FileNotFoundError("no model")
    monkeypatch.setattr(stt.classifier, "classify", broken)
    assert stt.decide("I'm fine thank you", -0.2) == ("confused", {})
