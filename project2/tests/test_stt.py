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


def test_is_echo():
    q = "Margaret, can you hear me clearly? Can you move?"
    assert stt.is_echo("Move.", q) and stt.is_echo("can you move", q) and stt.is_echo("Hear me clearly.", q)
    assert not stt.is_echo("No, I'm not hurt", q)
    assert not stt.is_echo("I can't move", q)                  # not a run of the question's words
    assert not stt.is_echo("can you hear me clearly can you", q)   # too long to be a leftover
    assert not stt.is_echo("Move.", "")


class EnergyTracker(stt.VadTracker):
    """Silero replaced by an energy threshold, to script the audio in tests."""
    def __init__(self):
        self.n, self.voiced, self.first_voiced, self.last_voiced = 0, 0, None, None

    def push(self, frame):
        if float(np.abs(frame).mean()) > 0.05:
            self.voiced += 1
            if self.first_voiced is None:
                self.first_voiced = self.n
            self.last_voiced = self.n
        self.n += 1


def test_listen_drops_the_echo_of_our_question_and_keeps_the_answer(monkeypatch):
    from fallagent import bus
    monkeypatch.setattr(stt, "VadTracker", EnergyTracker)
    said = iter(["Move.", "No, I'm not hurt"])
    monkeypatch.setattr(stt, "transcribe", lambda audio: (next(said), -0.2))
    fake_classifier(monkeypatch, "ok")

    async def run():
        listener = stt.Listener()
        bus.publish("speak", {"text": "Margaret, can you hear me clearly? Can you move?"})
        loud, quiet = np.full(1600, 12000, "<i2").tobytes(), np.zeros(1600, "<i2").tobytes()
        script = [loud] * 4 + [quiet] * 15 + [loud] * 8 + [quiet] * 20   # echo, pause, answer, pause

        async def phone():
            for pkt in script:
                listener.feed(pkt)
                await asyncio.sleep(0.1)
        task = asyncio.create_task(phone())
        h = await listener.listen(8)
        task.cancel()
        return h, listener.echoes_dropped
    h, dropped = asyncio.run(run())
    assert dropped == 1 and h.transcript == "No, I'm not hurt" and h.cls == "ok"
