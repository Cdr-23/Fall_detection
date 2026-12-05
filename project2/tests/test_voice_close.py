"""Option VOICE_CLOSE=1: one clear spoken 'ok' to the first question closes the alert (family told)."""
import asyncio

from agent_fakes import FakeIO, ScriptLLM, alert, mem_store
from fallagent import bus
from fallagent.agent import harness


def _run(io, llm):
    async def go():
        bus.attach(asyncio.get_running_loop())
        out = await harness.run_incident(alert(), io, llm=llm, store=mem_store(), resident_id="margaret",
                                         clock=io.clock)
        await harness.drain_background()
        return out
    return asyncio.run(go())


def test_one_ok_answer_closes_and_tells_the_family(monkeypatch):
    monkeypatch.setattr(harness, "VOICE_CLOSE", True)
    io, llm = FakeIO(answers=[("ok", "No, I'm fine, I was just lying down")], visuals=[("fall", "high")]), ScriptLLM()
    out = _run(io, llm)
    assert out.kind == "closed_false_alarm" and "VOICE_CLOSE" in out.reason
    assert not io.calls and llm.calls <= 1      # no call; the only LLM turn is the memory note after closing
    assert io.contacts and io.contacts[0][0] == "Anne" and "closed" in io.contacts[0][1]


def test_needs_help_still_calls_at_once(monkeypatch):
    monkeypatch.setattr(harness, "VOICE_CLOSE", True)
    io = FakeIO(answers=[("needs_help", "I can't get up")], visuals=[("fall", "high")])
    out = _run(io, ScriptLLM())
    assert out.kind == "emergency_called" and io.calls


def test_off_by_default_an_ok_answer_does_not_close(monkeypatch):
    monkeypatch.setattr(harness, "VOICE_CLOSE", False)
    io = FakeIO(answers=[("ok", "I'm fine")], visuals=[("fall", "high")])
    out = _run(io, ScriptLLM())
    assert out.kind == "emergency_called"                        # rule 1 needs the image too


class CountingIO(FakeIO):
    def __init__(self, moving, **kw):
        super().__init__(**kw)
        self.reassess_result = {"person_moving": moving, "standing": False}
        self.waits, self.first_question_after = 0, None

    async def wait_and_reassess(self, seconds):
        self.waits += 1
        return await super().wait_and_reassess(seconds)

    async def speak(self, text):
        if self.first_question_after is None:
            self.first_question_after = self.waits
        await super().speak(text)


def test_first_question_waits_until_the_person_is_still(monkeypatch):
    monkeypatch.setattr(harness, "SETTLE_MAX_S", 6.0)
    still = CountingIO(False, answers=[("needs_help", "I can't get up")], visuals=[("fall", "high")])
    _run(still, ScriptLLM())
    assert still.first_question_after == 1                     # still at the first check: ask after 2 s
    moving = CountingIO(True, answers=[("needs_help", "I can't get up")], visuals=[("fall", "high")])
    out = _run(moving, ScriptLLM())
    assert moving.first_question_after == 3 and out.kind == "emergency_called"   # at most 6 s


def test_no_wait_by_default():
    io = CountingIO(True, answers=[("needs_help", "I can't get up")], visuals=[("fall", "high")])
    _run(io, ScriptLLM())
    assert io.first_question_after == 0
