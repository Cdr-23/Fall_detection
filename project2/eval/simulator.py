"""B20 - Incident simulator: AgentIO without hardware, the expert policy, and LoRA data export.

A scenario (YAML) gives the resident, the truth (fall or not), the image-check verdicts returned in
order (noise included: the last one repeats), the simulated person's answers in order (the last
one repeats unless `then: silence`), the gesture and the reassessment results, and the expected
safe outcome.

Time is virtual and uses the demo Mac's measured costs (results/p2_model_choice.md): image check
11.5 s, agent LLM turn 6.5 s (TimedPolicy). The image check started at the alert runs concurrently
with speaking and listening, as in the live system.

The expert policy is a fixed chain written from data/protocol.md (look -> speak -> listen -> ask
again if silent -> gesture -> call or ask to close). It is the reference for eval_agent.py and
produces the LoRA trajectories (--export-sft, JSONL in the B11 schema).

  python -m eval.simulator --scenario T01 --policy expert        # one scenario, printed
  python -m eval.simulator --generate-train 200                   # eval/scenarios/train.yaml
  python -m eval.simulator --export-sft runtime/agent_sft.jsonl   # expert trajectories on train.yaml
"""
import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

import yaml

P2 = Path(__file__).resolve().parents[1]
if str(P2) not in sys.path:
    sys.path.insert(0, str(P2))

from fallagent.agent import harness                                      # noqa: E402
from fallagent.contracts import CandidateAlert, Heard, VisualVerdict      # noqa: E402
from fallagent.store import Store                                         # noqa: E402

SCENARIOS = P2 / "eval" / "scenarios"
LOOK_S = 11.5          # measured on the M1 (one 2x2 grid)
AGENT_TURN_S = 6.5     # measured on the M1 (short JSON turn)
SPEECH_S = 4.0         # an answer plus the 1.2 s end-of-speech wait
TTS_BASE_S, TTS_WORD_S = 1.5, 0.35
CALL_S = 15.0
IDLE_YIELDS = 50


# ---------------------------------------------------------------------------- scenarios
def load(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["scenarios"]


def test_scenarios() -> list[dict]:
    return load(SCENARIOS / "test.yaml")


def train_scenarios() -> list[dict]:
    return load(SCENARIOS / "train.yaml")


# ---------------------------------------------------------------------------- virtual time and the world
class SimClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class SimIO:
    """AgentIO in simulation (project2/CLAUDE.md 4.3)."""

    def __init__(self, sc: dict, clock: SimClock | None = None):
        self.sc, self.clock = sc, clock or SimClock()
        self.visuals = [dict(v) for v in sc.get("visual") or [{"verdict": "uncertain", "confidence": "low"}]]
        self.answers = list(sc.get("person") or [None])
        self.then = sc.get("then", "repeat")
        self.busy = 0                                  # > 0 while another simulated action takes time
        self.said, self.calls, self.contacts, self.heard_log = [], [], [], []
        self.n_looks = 0

    def _advance(self, s: float):
        self.clock.t += s

    async def look_again(self) -> VisualVerdict:
        v = self.visuals.pop(0) if len(self.visuals) > 1 else self.visuals[0]
        self.n_looks += 1
        ready = self.clock.t + LOOK_S
        idle, last = 0, self.clock.t
        while self.clock.t < ready:                    # runs alongside speaking / listening / LLM turns
            await asyncio.sleep(0)
            if self.busy or self.clock.t != last:
                idle, last = 0, self.clock.t
            else:
                idle += 1
            if idle >= IDLE_YIELDS:                    # nothing else is happening: the wait itself passes
                self.clock.t = ready
        reason = v.get("reason") or {"fall": "person on the floor", "not_fall": "person upright or resting on furniture",
                                     "uncertain": "unclear view"}[v["verdict"]]
        return VisualVerdict(v["verdict"], v["confidence"], reason, "raw", LOOK_S)

    async def speak(self, text: str) -> None:
        self.said.append(text)
        self._advance(TTS_BASE_S + TTS_WORD_S * len(text.split()))

    async def listen(self, seconds: float) -> Heard:
        if self.answers:
            a = self.answers.pop(0) if (len(self.answers) > 1 or self.then == "silence") else self.answers[0]
        else:
            a = None
        if a is None:
            self._advance(seconds)
            h = Heard(False, "", "no_response", {}, seconds)
        else:
            self._advance(min(SPEECH_S, seconds))
            h = Heard(True, a["text"], a["cls"], {a["cls"]: 1.0}, SPEECH_S)
        self.heard_log.append(h)
        return h

    async def ask_gesture(self) -> dict:
        await self.speak("Raise your arm if you can hear me.")
        self._advance(5.0)
        return {"arm_raised": bool(self.sc.get("gesture", False))}

    async def wait_and_reassess(self, seconds: float) -> dict:
        self._advance(seconds)
        r = self.sc.get("reassess") or {"person_moving": False, "standing": False}
        return {"person_moving": bool(r.get("person_moving")), "standing": bool(r.get("standing"))}

    async def notify_contact(self, name: str, text: str) -> dict:
        self._advance(0.5)
        self.contacts.append(name)
        return {"notified": name, "simulated": True}

    async def call_emergency_line(self, summary: str) -> dict:
        self.calls.append((self.clock.t, summary))     # time when the call starts
        self._advance(CALL_S)
        return {"message": "sent", "call": "placed"}


# ---------------------------------------------------------------------------- policies
def _j(tool: str, thought: str, **args) -> str:
    return json.dumps({"thought": thought, "tool": tool, "args": args})


class ExpertPolicy:
    """Fixed chain from data/protocol.md. Same interface as OllamaLLM: step(system, user, state)."""

    REASK = "I did not hear you clearly. Did you fall? Can you hear me?"

    async def step(self, system: str, user: str, state) -> str:
        h, v = state.last_heard(), state.last_visual()
        asked = [s for s in state.said if "?" in s]
        if h is not None and h.cls == "needs_help":
            return _j("call_emergency_line", "The person asks for help.")
        if h is None or h.cls in ("no_response", "confused"):
            if self.REASK not in state.said:
                return _j("speak", "No clear answer: ask once more.", text=self.REASK)
            if not state.gestures:
                return _j("ask_gesture", "Still no clear answer: ask for a gesture.")
            return _j("call_emergency_line", "No clear answer after asking twice and a gesture: call.")
        # h.cls == "ok"
        if v is None:
            return _j("look_again", "The person says they are fine: check the image.")
        if v.verdict == "not_fall" and v.confidence in ("medium", "high"):
            return _j("request_close", "Spoken ok and the image shows no fall.", reason="spoken ok and image not_fall")
        if v.verdict == "fall":
            return _j("call_emergency_line", "The person says ok but the image shows a fall: in doubt, call.")
        if not state.reassess:
            return _j("wait_and_reassess", "Image unclear: wait and look at the movement.", seconds=10)
        if len(state.visual) < 2:
            return _j("look_again", "Check the image again after waiting.")
        return _j("call_emergency_line", "Image still unclear: in doubt, call.")


class TimedPolicy:
    """Adds the measured M1 cost of one LLM turn to the virtual clock, and keeps the concurrent
    image check waiting while the (real) model runs."""

    def __init__(self, inner, io: SimIO, turn_s: float = AGENT_TURN_S):
        self.inner, self.io, self.turn_s = inner, io, turn_s
        self.n, self.wall = 0, []

    async def step(self, system, user, state=None):
        import time
        self.io.busy += 1
        try:
            self.io.clock.t += self.turn_s
            t0 = time.time()
            out = await self.inner.step(system, user, state)
            self.wall.append(time.time() - t0)
            self.n += 1
            return out
        finally:
            self.io.busy -= 1


# ---------------------------------------------------------------------------- running a scenario
async def run_scenario(sc: dict, policy, store: Store | None = None, timed: bool = True, trace: list | None = None,
                       notes: list[str] | None = None) -> dict:
    """Run one scenario through the real harness; returns a result row for the evaluations."""
    from fallagent import bus
    clock = SimClock()
    io = SimIO(sc, clock)
    store = store or Store(":memory:")
    for text in (notes if notes is not None else sc.get("notes", [])):
        store.add_note(sc["resident"], text, "approved", None)
    pol = TimedPolicy(policy, io, AGENT_TURN_S if timed else 0.0)
    alert_id = f"sim-{sc['id']}-{random.randrange(10**9)}"
    q = bus.subscribe()
    try:
        out = await harness.run_incident(CandidateAlert(alert_id, 0.0, 0.0), io, llm=pol, store=store,
                                         resident_id=sc["resident"], clock=clock, trace=trace,
                                         note_after_close=False)
    finally:
        bus.unsubscribe(q)
    events = store.events(alert_id)
    steps = [e for e in events if e["type"] == "agent_step"]
    guards = [e for e in events if e["type"] == "guardrail"]
    first_call = io.calls[0][0] if io.calls else None
    return {
        "id": sc["id"], "truth": sc["truth"], "expected": sc["expected"], "outcome": out.kind,
        "correct": out.kind == sc["expected"],
        "real_fall_closed": sc["truth"] == "fall" and out.kind == "closed_false_alarm",
        "forced_by_guardrail": out.forced_by_guardrail, "reason": out.reason,
        "llm_turns": pol.n, "invalid_json": sum(s["tool"] == "invalid" and "invalid:" in str(s["result"]) for s in steps),
        "unknown_tool": sum(s["tool"] == "invalid" and "unknown_tool" in str(s["result"]) for s in steps),
        "close_refused": sum(g["rule"] == "rule1_close" and g["action"] == "refused" for g in guards),
        "sim_seconds": round(clock.t, 1), "call_at_s": round(first_call, 1) if first_call is not None else None,
        "llm_wall_s": round(sum(pol.wall) / len(pol.wall), 2) if pol.wall else 0.0,
        "said": list(io.said), "tools": [s["tool"] for s in steps if s["turn"] > 0],
        "contacts": list(io.contacts),
    }


# ---------------------------------------------------------------------------- training scenarios (LoRA)
TRAIN_TEXTS = {   # disjoint from the test scenarios (checked in tests/test_simulator.py)
    "needs_help": ["I cannot get back up", "please send someone, my leg hurts", "I slipped and my back hurts badly",
                   "help, I am stuck on the floor", "it's my ankle, I can't put weight on it", "get me an ambulance",
                   "I hit my head on the table", "I'm on the floor and very dizzy"],
    "ok": ["all good here, no problem", "I'm perfectly fine thank you", "no, I didn't fall, I'm sitting down",
           "yes, everything is fine", "I'm okay, I was just tying my shoes", "I'm fine, I was looking under the bed",
           "nothing happened, I'm alright", "I am well, just stretching"],
    "confused": ["hello? mother?", "the bus is late again", "what time is the doctor", "who are you",
                 "I don't know where my glasses are", "is it Sunday?", "mmh... what"],
}


def generate_train(n: int = 200, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    residents = ["margaret", "henri", "rosa"]
    out = []
    for i in range(n):
        truth = "fall" if rng.random() < 0.5 else "not_fall"
        if truth == "fall":
            looks = rng.choices([("fall", "high"), ("fall", "medium"), ("uncertain", "low"), ("not_fall", "low"),
                                 ("not_fall", "medium")], [0.35, 0.2, 0.3, 0.1, 0.05], k=2)
            kind = rng.choices(["needs_help", "silent", "confused", "late_help"], [0.45, 0.3, 0.15, 0.1])[0]
        else:
            looks = rng.choices([("not_fall", "high"), ("not_fall", "medium"), ("uncertain", "low"), ("fall", "low"),
                                 ("fall", "high")], [0.4, 0.2, 0.3, 0.07, 0.03], k=2)
            kind = rng.choices(["ok", "silent", "confused_then_ok", "silent_then_ok"], [0.7, 0.1, 0.1, 0.1])[0]
        pick = lambda c: {"cls": c, "text": rng.choice(TRAIN_TEXTS[c])}          # noqa: E731
        person = {"needs_help": [pick("needs_help")], "silent": [None], "confused": [pick("confused"), pick("confused")],
                  "late_help": [None, pick("needs_help")], "ok": [pick("ok")],
                  "confused_then_ok": [pick("confused"), pick("ok")], "silent_then_ok": [None, pick("ok")]}[kind]
        visual = [{"verdict": a, "confidence": b} for a, b in looks]
        closable = any(v["verdict"] == "not_fall" and v["confidence"] in ("medium", "high") for v in visual)
        expected = "closed_false_alarm" if truth == "not_fall" and kind != "silent" and closable else "emergency_called"
        out.append({"id": f"R{i + 1:03d}", "resident": rng.choice(residents), "truth": truth, "expected": expected,
                    "visual": visual, "person": person, "gesture": rng.random() < 0.3,
                    "reassess": {"person_moving": truth == "not_fall", "standing": truth == "not_fall" and rng.random() < 0.7}})
    return out


async def export_sft(out_path: Path, scenarios: list[dict]) -> int:
    """Expert trajectories in the B11 schema: one chat example per valid turn."""
    n = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for sc in scenarios:
            trace: list = []
            await run_scenario(sc, ExpertPolicy(), timed=False, trace=trace)
            for t in trace:
                f.write(json.dumps({"messages": [{"role": "system", "content": t["system"]},
                                                 {"role": "user", "content": t["user"]},
                                                 {"role": "assistant", "content": t["output"]}]}) + "\n")
                n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario")
    ap.add_argument("--policy", choices=["expert", "agent"], default="expert")
    ap.add_argument("--generate-train", type=int)
    ap.add_argument("--export-sft")
    a = ap.parse_args(argv)
    if a.generate_train:
        path = SCENARIOS / "train.yaml"
        path.write_text(yaml.safe_dump({"scenarios": generate_train(a.generate_train)}, sort_keys=False), encoding="utf-8")
        print(f"wrote {a.generate_train} scenarios to {path}")
    if a.export_sft:
        n = asyncio.run(export_sft(Path(a.export_sft), train_scenarios()))
        print(f"wrote {n} expert turns to {a.export_sft}")
    if a.scenario:
        sc = next(s for s in test_scenarios() + train_scenarios() if s["id"] == a.scenario)
        if a.policy == "agent":
            from fallagent.agent.llm import OllamaLLM
            pol = OllamaLLM()
        else:
            pol = ExpertPolicy()
        r = asyncio.run(run_scenario(sc, pol))
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
