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
"""
import asyncio
import time

from .. import bus
from ..contracts import AgentStep, CandidateAlert, Outcome, to_payload
from . import guardrails, memory
from .guardrails import Health
from .llm import parse_step
from .prompts import SYSTEM, user_message
from .state import IncidentState
from .tools import ToolBox

QUESTION = "Hello, this is your home safety system. Did you fall? Can you hear me?"
CALLING = "I am calling for help now. Stay where you are."
HELP_COMING = "Help is on the way."
CLOSING = "Thank you. I will not call for help. Take care."
FIRST_LISTEN_S = 10.0
TURN_TIMEOUT_S = 20.0


class Incident:
    def __init__(self, alert: CandidateAlert, io, llm, store, resident_id, clock, max_turns, max_seconds,
                 turn_timeout, trace):
        self.alert, self.io, self.llm, self.store, self.clock = alert, io, llm, store, clock
        self.max_turns, self.max_seconds, self.turn_timeout = max_turns, max_seconds, turn_timeout
        self.state = IncidentState(alert.alert_id, resident_id, alert.t_confirm, t_start=clock(), t_fall=alert.t_fall)
        self.health = Health()
        self.tools = ToolBox(io, self.state, store, clock, self.health)
        self.trace = trace            # list of {"system", "user", "output"} for valid LLM turns (SFT export)
        self.turn = 0

    # ------------------------------------------------------------------ journal
    def step(self, thought: str, tool: str, args: dict, result: dict) -> None:
        s = AgentStep(self.turn, thought, tool, dict(args or {}), dict(result or {}), round(self.clock() - self.state.t_start, 2))
        self.state.steps.append(s)
        bus.publish("agent_step", to_payload(s))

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

    async def close(self, reason: str) -> Outcome:
        try:
            await asyncio.wait_for(self.io.speak(CLOSING), 30)
        except Exception:
            pass
        return Outcome("closed_false_alarm", f"both proofs (image not_fall + spoken ok): {reason}"[:200],
                       time.time(), False)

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
        p = await self.tools.t_get_profile()
        self.step("Read the profile at the alert.", "get_profile", {}, p)
        if self.store is not None:
            memory.seed_demo_notes(self.store)
            n = await self.tools.t_recall_notes()
            self.step("Read the approved notes at the alert.", "recall_notes", {}, n)
        self.tools.pending_look = asyncio.create_task(self.io.look_again())
        r = await self.tools.t_speak(QUESTION)
        self.step("Ask at once, while the images are checked.", "speak", {"text": QUESTION}, r)
        r = await self.tools.t_listen(FIRST_LISTEN_S)
        self.step("Listen for the answer.", "listen", {"seconds": FIRST_LISTEN_S}, r)

        # 2. LLM turns under the guardrails
        error = None
        while True:
            v = self.tools.take_finished_look()
            if v is not None:
                self.step("Image check started at the alert finished.", "look_again", {},
                          {k: x for k, x in to_payload(v).items() if k != "variant"})
            rule = guardrails.forced_call(self.state, self.health, self.clock(), self.max_turns, self.max_seconds)
            if rule:
                return await self.call(rule, forced=True)

            self.health.turns += 1
            self.turn = self.health.turns
            user = user_message(self.state.render(self.clock()), error)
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
                       trace: list | None = None) -> Outcome:
    """Called by incident.run(alert, live_io). Keyword arguments are for the simulator and tests."""
    from .. import config
    from ..store import Recorder, Store
    if llm is None:
        from .llm import OllamaLLM
        llm = OllamaLLM(timeout=turn_timeout)
    if store is None:
        store = Store()
    rid = resident_id or config.RESIDENT_ID
    inc = Incident(alert, io, llm, store, rid, clock, max_turns, max_seconds, turn_timeout, trace)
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
