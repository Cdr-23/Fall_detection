"""Fakes for the agent tests: an AgentIO with scripted answers, a scripted LLM, a manual clock."""
import json

from fallagent.contracts import CandidateAlert, Heard, VisualVerdict
from fallagent.store import Store


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class FakeIO:
    """answers: list of (cls, transcript) or None (silence), consumed by listen().
    visuals: list of (verdict, confidence), consumed by look_again(); the last one repeats."""

    def __init__(self, answers=(), visuals=(("uncertain", "low"),), clock=None, gesture=False,
                 reassess=None, fail=()):
        self.answers, self.visuals = list(answers), list(visuals)
        self.clock = clock or Clock()
        self.gesture, self.reassess_result = gesture, reassess or {"person_moving": False, "standing": False}
        self.fail = set(fail)
        self.said, self.calls, self.contacts, self.n_looks = [], [], [], 0

    async def look_again(self):
        if "look_again" in self.fail:
            raise RuntimeError("camera down")
        self.n_looks += 1
        v = self.visuals.pop(0) if len(self.visuals) > 1 else self.visuals[0]
        self.clock.advance(10)
        return VisualVerdict(v[0], v[1], f"looks like {v[0]}", "raw", 10.0)

    async def speak(self, text):
        if "speak" in self.fail:
            raise RuntimeError("no speaker")
        self.said.append(text)
        self.clock.advance(2)

    async def listen(self, seconds):
        a = self.answers.pop(0) if self.answers else None
        if a is None:
            self.clock.advance(seconds)
            return Heard(False, "", "no_response", {}, seconds)
        self.clock.advance(3)
        return Heard(True, a[1], a[0], {a[0]: 0.9}, 3.0)

    async def ask_gesture(self):
        self.clock.advance(6)
        return {"arm_raised": self.gesture}

    async def wait_and_reassess(self, seconds):
        self.clock.advance(seconds)
        return dict(self.reassess_result)

    async def notify_contact(self, name, text):
        self.contacts.append((name, text))
        return {"notified": name, "simulated": True}

    async def call_emergency_line(self, summary):
        self.calls.append(summary)
        return {"message": "sent", "call": "placed"}


def step(tool, thought="x", **args):
    return json.dumps({"thought": thought, "tool": tool, "args": args})


class ScriptLLM:
    """Returns the scripted raw answers in order, then `default` forever."""

    def __init__(self, script=(), default=None, clock=None, turn_s=0.0):
        self.script, self.default = list(script), default or step("listen", seconds=5)
        self.clock, self.turn_s, self.calls = clock, turn_s, 0

    async def step(self, system, user, state=None):
        self.calls += 1
        if self.clock is not None:
            self.clock.advance(self.turn_s)
        return self.script.pop(0) if self.script else self.default


def alert(i="inc-test"):
    return CandidateAlert(i, 10.0, 12.0)


def mem_store():
    return Store(":memory:")
