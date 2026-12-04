"""The fallback incident chain obeys the guardrails: it closes only with the two proofs."""
import asyncio

from fallagent import bus, incident
from fallagent.contracts import CandidateAlert, Heard, VisualVerdict


class FakeIO:
    def __init__(self, answers, verdict, conf="high"):
        self.answers, self.verdict, self.conf, self.called, self.said = list(answers), verdict, conf, False, []

    async def look_again(self):
        await asyncio.sleep(0.05)
        return VisualVerdict(self.verdict, self.conf, "x", "raw", 0.05)

    async def speak(self, text):
        self.said.append(text)

    async def listen(self, seconds):
        a = self.answers.pop(0) if self.answers else None
        return Heard(a is not None, a or "", "no_response" if a is None else a, {}, 0.0)

    async def call_emergency_line(self, summary):
        self.called = True
        return {"message": "sent", "call": "placed"}


def run(io):
    async def go():
        bus.attach(asyncio.get_running_loop())
        return await incident.fixed_chain(CandidateAlert("inc-t", 1.0, 2.0), io)
    return asyncio.run(go())


def test_closes_only_with_both_proofs():
    assert run(FakeIO(["ok"], "not_fall")).kind == "closed_false_alarm"
    for io in (FakeIO(["ok"], "fall"), FakeIO(["ok"], "uncertain"), FakeIO(["ok"], "not_fall", "low"),
               FakeIO(["needs_help"], "not_fall"), FakeIO([None, None], "not_fall"),
               FakeIO(["confused", "confused"], "not_fall")):
        out = run(io)
        assert out.kind == "emergency_called" and io.called


def test_typed_answer_without_trained_classifier_is_confused(monkeypatch):
    import fallagent.live_io as L

    def boom(text):
        raise FileNotFoundError("no model")
    monkeypatch.setattr(L, "_optional", lambda m, n: boom if n == "classify" else None)
    io = L.LiveIO(pipeline=None, phone=None, mic=None)
    assert io._classify("I can't get up", 0.0).cls == "confused"
