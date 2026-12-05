"""B12 - The incident harness: run_incident(alert, io) -> Outcome.

1. At the alert, by code (no LLM turn, results/p2_model_choice.md: a turn costs ~6.5 s on the M1):
   profile and approved notes are loaded, the image check starts in the background, and the first
   question is asked and listened to. A 'needs_help' answer therefore calls at once (rule 2).
2. Then one LLM turn at a time: the state (B13) and notes (B14) are rendered as compact text, the
   LLM returns {thought, tool, args} (B11), the guardrails (B16) are checked BEFORE the action,
   the tool runs (B15), its result is added to the state, and an agent_step is published.
   Invalid JSON: one retry with the error; twice in a row -> guardrail. At most 8 turns and 90 s.
3. Calling: the summary is built by code (guardrails.build_summary), never by the LLM.
Any exception here is caught by incident.run, which escalates (same as project 1).
Option VOICE_CLOSE=1 (.env, decided on 4/12 for the demo, off by default): a clear spoken "ok" to
the first question closes the alert at once, without waiting for the image (which calls every lying
person a fall), and the family contact is told. Weaker than rule 1: a real fall whose answer is
misheard or misclassified as "ok" is closed (2/51 needs_help answers were classified ok in 7.2).
Option FIRST_QUESTION_SETTLE_S (.env, 0 = off): before the first question, wait (2 s at a time, at
most this long) until the person has stopped moving, so that the question does not come while they
are still lying down (seen in the 4/12 rehearsal). The image check runs meanwhile.
"""
import asyncio
import time

from .. import bus, config
from ..contracts import AgentStep, CandidateAlert, Outcome, to_payload
from . import guardrails, memory
from .guardrails import Health
from .llm import parse_step
from .profiles import short_profile
from .prompts import SYSTEM, user_message
from .state import IncidentState
from .tools import ToolBox

QUESTION = "Hello, this is your home safety system. Did you fall? Can you hear me?"
CALLING = "I am calling for help now. Stay where you are."
HELP_COMING = "Help is on the way."
CLOSING = "Thank you. I will not call for help. Take care."
TURN_TIMEOUT_S = 20.0
VOICE_CLOSE = config.env("VOICE_CLOSE", "0") == "1"
SETTLE_MAX_S = float(config.env("FIRST_QUESTION_SETTLE_S", "0"))
NOTE_WORDS = 15
NOTE_REQUEST = ("\nThe alert is now CLOSED as a false alarm. Use write_note to save one short note (at most "
                f"{NOTE_WORDS} words) for the operator about what the person was doing, to help with future alerts.")

_tasks: set = set()


def _background(coro) -> None:
    t = asyncio.create_task(coro)
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)


async def drain_background() -> None:
    """Wait for the post-incident tasks (memory note proposal). Used by tests and the simulator."""
    while True:                     # gather() on finished tasks does not yield (3.12): wait on unfinished ones only
        pending = [t for t in _tasks if not t.done()]
        if not pending:
            break
        await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.sleep(0)


def make_llm(timeout: float = TURN_TIMEOUT_S):
    from .llm import OllamaLLM
    return OllamaLLM(timeout=timeout)


class Incident:
    def __init__(self, alert: CandidateAlert, io, llm, store, resident_id, clock, max_turns, max_seconds,
                 turn_timeout, trace, note_after_close=True):
        self.note_after_close = note_after_close
        self.alert, self.io, self.llm, self.store, self.clock = alert, io, llm, store, clock
        self.max_turns, self.max_seconds, self.turn_timeout = max_turns, max_seconds, turn_timeout
        self.state = IncidentState(alert.alert_id, resident_id, alert.t_confirm, t_start=clock(), t_fall=alert.t_fall)
        self.health = Health()
        self.tools = ToolBox(io, self.state, store, clock, self.health)
        self.trace = trace            # list of {"system", "user", "output"} for valid LLM turns (SFT export)
        self.turn = 0

    # ------------------------------------------------------------------ journal
    def step(self, thought: str, tool: str, args: dict, result: dict, publish: bool = True) -> None:
        """Record a step in the state; publish it unless LiveIO already shows it (speak, heard, visual)."""
        s = AgentStep(self.turn, thought, tool, dict(args or {}), dict(result or {}), round(self.clock() - self.state.t_start, 2))
        self.state.steps.append(s)
        if publish:
            self._publish(s)

    def show(self, thought: str, tool: str, args: dict, result: dict) -> None:
        """Console journal only: not added to the state the model sees."""
        self._publish(AgentStep(self.turn, thought, tool, dict(args or {}), dict(result or {}),
                                round(self.clock() - self.state.t_start, 2)))

    @staticmethod
    def _publish(s: AgentStep) -> None:
        payload = to_payload(s)
        r = payload["result"]
        if isinstance(r.get("heard"), dict):           # flat, so the console prints cls and transcript
            payload["result"] = {**{k: v for k, v in r.items() if k != "heard"}, **r["heard"]}
        bus.publish("agent_step", payload)

    def guardrail(self, rule: str, action: str, **detail) -> None:
        bus.publish("guardrail", {"rule": rule, "action": action, **detail})

    # ------------------------------------------------------------------ outcomes
    async def call(self, why: str, forced: bool) -> Outcome:
        if forced:
            self.guardrail(why, "call the emergency line")
        bus.publish("state", {"state": "CALLING"})
        try:
            await asyncio.wait_for(self.io.speak(CALLING), 30)
        except Exception:
            pass                                       # the call matters more than the sentence
        summary = guardrails.build_summary(self.state, self.clock())
        self.state.called = True
        try:
            r = await self.io.call_emergency_line(summary)
        except Exception as e:                         # B24 reports failures itself; be safe anyway
            r = {"message": "failed", "call": "failed", "error": type(e).__name__}
        self.step("Calling the emergency line." if not forced else f"Guardrail {why}: calling.",
                  "call_emergency_line", {"summary": summary}, r)
        try:
            await asyncio.wait_for(self.io.speak(HELP_COMING), 30)
        except Exception:
            pass
        await self._finish_look()
        reason = f"guardrail {why}" if forced else "agent called the emergency line"
        return Outcome("emergency_called", reason, time.time(), forced)

    async def close(self, reason: str, basis: str = "both proofs (image not_fall + spoken ok)") -> Outcome:
        try:
            await asyncio.wait_for(self.io.speak(CLOSING), 30)
        except Exception:
            pass
        if self.note_after_close and self.store is not None:
            _background(self._note_after_close())          # after the outcome: never delays the decision
        return Outcome("closed_false_alarm", f"{basis}: {reason}"[:200], time.time(), False)

    async def settle(self) -> None:
        """Wait, at most SETTLE_MAX_S, until the person has stopped moving before the first question."""
        waited = 0.0
        while waited + 2 <= SETTLE_MAX_S:
            try:
                r = await asyncio.wait_for(self.io.wait_and_reassess(2), 6)
            except Exception:
                return                                    # never block the incident on this
            waited += 2
            if not r.get("person_moving", False):
                break
        if waited:
            self.show("Waited until she stopped moving before asking.", "wait_and_reassess",
                      {"seconds": waited}, {"person_moving": bool(r.get("person_moving", False))})

    async def voice_close(self) -> Outcome | None:
        """VOICE_CLOSE=1: one clear spoken 'ok' to the first question closes the alert; family told."""
        h = self.state.heard[-1] if self.state.heard else None
        if not (VOICE_CLOSE and h is not None and h.speech and h.cls == "ok" and not self.state.called):
            return None
        self.guardrail("rule1_voice_close", "accepted: clear spoken ok to the first question (VOICE_CLOSE=1)")
        t = self.tools.pending_look
        if t is not None and not t.done():
            t.cancel()                                     # the image would only say 'fall' again
        profile = self.state.profile or {}
        contacts = profile.get("contacts", [])
        if contacts:
            who = profile.get("name", "The resident")
            text = (f"DEMO - {who} may have fallen at home and answered \"{h.transcript}\". "
                    "The alert was closed without calling for help. Please check on her.")
            try:
                r = await asyncio.wait_for(self.io.notify_contact(contacts[0]["name"], text), 10)
            except Exception as e:
                r = {"error": type(e).__name__}
            self.step("Closed on her answer: tell the family.", "notify_contact", {"name": contacts[0]["name"]}, r)
        return await self.close(f"answered {h.transcript!r}", basis="spoken ok to the first question (VOICE_CLOSE)")

    async def _note_after_close(self) -> None:
        """One more LLM turn, after a closed false alarm, to propose a memory note (pending until the
        operator approves it in the console). Any failure: no note."""
        try:
            user = user_message(self.state.render(self.clock()), None, guardrails.key_facts(self.state)) + NOTE_REQUEST
            raw = await asyncio.wait_for(self.llm.step(SYSTEM, user, self.state), self.turn_timeout)
            step, err = parse_step(raw)
            text = " ".join(str((step or {}).get("args", {}).get("text", "")).split()[:NOTE_WORDS])
            if err is None and step["tool"] == "write_note" and text:
                memory.write_note(self.store, self.state.resident_id, text, self.state.alert_id)
        except Exception:
            pass

    async def _finish_look(self) -> None:
        """Complete the early image check for the incident card (after the call, never before it)."""
        t = self.tools.pending_look
        if t is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(t), 30)
        except Exception:
            pass
        if t.done():
            self.tools.take_finished_look()
        else:
            t.cancel()

    # ------------------------------------------------------------------ the run
    async def run(self) -> Outcome:
        # 1. fast path, by code
        # (the state the model sees is the one evaluated in results/p2_agent.md; the console gets a
        #  shorter journal: profile line after the first answer, no duplicate of LiveIO's speak/heard)
        p = await self.tools.t_get_profile()
        self.step("Read the profile at the alert.", "get_profile", {}, p, publish=False)
        n = {"notes": []}
        if self.store is not None:
            n = await self.tools.t_recall_notes()
            self.step("Read the approved notes at the alert.", "recall_notes", {}, n, publish=False)
        self.tools.pending_look = asyncio.create_task(self.io.look_again())
        await self.settle()
        r = await self.tools.t_speak(QUESTION)           # a question: the tool listens for the answer
        self.step("Ask at once, while the images are checked.", "speak", {"text": QUESTION}, r, publish=False)
        self.show("Profile read at the alert.", "get_profile", {},
                  {"profile": short_profile(p, brief=True)} if "error" not in p else p)
        if n.get("notes"):
            self.show("Approved notes read at the alert.", "recall_notes", {}, n)
        closed = await self.voice_close()
        if closed is not None:
            return closed

        # 2. LLM turns under the guardrails
        error = None
        while True:
            v = self.tools.take_finished_look()
            if v is not None:
                self.step("Image check started at the alert finished.", "look_again", {},
                          {k: x for k, x in to_payload(v).items() if k != "variant"}, publish=False)
            rule = guardrails.forced_call(self.state, self.health, self.clock(), self.max_turns, self.max_seconds)
            if rule:
                return await self.call(rule, forced=True)

            self.health.turns += 1
            self.turn = self.health.turns
            user = user_message(self.state.render(self.clock()), error, guardrails.key_facts(self.state))
            remaining = self.max_seconds - (self.clock() - self.state.t_start)
            try:
                raw = await asyncio.wait_for(self.llm.step(SYSTEM, user, self.state),
                                             max(1.0, min(self.turn_timeout, remaining)))
            except Exception as e:
                self.health.brick_errors += 1
                self.guardrail("rule6_llm_error", "count", detail=type(e).__name__)
                continue
            step, error = parse_step(raw)
            if error:
                if error.startswith("unknown_tool"):
                    self.health.unknown_tools += 1
                    self.health.invalid_json_streak = 0
                else:
                    self.health.invalid_json_streak += 1
                self.step("(invalid answer from the model)", "invalid", {}, {"error": error, "raw": str(raw)[:200]})
                continue
            error = None
            self.health.invalid_json_streak = 0
            if self.trace is not None:
                self.trace.append({"system": SYSTEM, "user": user, "output": raw})
            tool, args, thought = step["tool"], step["args"], step["thought"]

            if tool == "request_close":
                ok, missing = guardrails.check_close(self.state)
                if ok:
                    self.guardrail("rule1_close", "accepted: both proofs present")
                    self.step(thought, tool, args, {"accepted": True})
                    return await self.close(str(args.get("reason", "")))
                self.guardrail("rule1_close", "refused", missing=missing)
                self.step(thought, tool, args, {"refused": True, "missing": missing})
                continue
            if tool == "call_emergency_line":
                self.step(thought, "decide_call", args, {"decision": "call"})
                return await self.call("agent", forced=False)

            result = await self.tools.run(tool, args)
            self.step(thought, tool, args, result)


async def run_incident(alert: CandidateAlert, io, *, llm=None, store=None, resident_id: str | None = None,
                       clock=time.monotonic, max_turns: int = guardrails.MAX_TURNS,
                       max_seconds: float = guardrails.MAX_SECONDS, turn_timeout: float = TURN_TIMEOUT_S,
                       trace: list | None = None, note_after_close: bool = True) -> Outcome:
    """Called by incident.run(alert, live_io). Keyword arguments are for the simulator and tests."""
    from .. import config
    from ..store import Recorder, Store
    if llm is None:
        llm = make_llm(turn_timeout)
    if store is None:                                  # live system: the real log, with the demo note
        store = Store()
        memory.seed_demo_notes(store)
    rid = resident_id or config.RESIDENT_ID
    inc = Incident(alert, io, llm, store, rid, clock, max_turns, max_seconds, turn_timeout, trace, note_after_close)
    store.start_incident(alert.alert_id, rid, alert.t_fall, alert.t_confirm)
    rec = Recorder(store, alert.alert_id).start()
    out = None
    try:
        out = await inc.run()
        return out
    finally:
        await rec.stop()
        if out is not None:
            store.finish_incident(alert.alert_id, out)
