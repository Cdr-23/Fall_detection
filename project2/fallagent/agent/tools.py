"""B15 - The agent's tools: name -> call, with argument checks.

A tool result is always a JSON-safe dict, never an exception passed to the LLM. A brick that
fails or times out returns {"error": ...} and counts for guardrail rule 6 (Health.brick_errors).
request_close and call_emergency_line are decided by the harness and the guardrails (harness.py),
not here.
"""
import asyncio

from ..contracts import Heard, VisualVerdict, to_payload
from . import memory
from .profiles import get_profile
from .state import IncidentState

MAX_SPEAK_WORDS = 25
AUTO_LISTEN_S = 10.0          # after a question (text with '?'), the tool listens without an extra LLM turn
TIMEOUTS = {"look_again": 40.0, "speak": 30.0, "ask_gesture": 40.0, "notify_contact": 10.0}


class ToolBox:
    def __init__(self, io, state: IncidentState, store, clock, health):
        self.io, self.state, self.store, self.clock, self.health = io, state, store, clock, health
        self.pending_look: asyncio.Task | None = None     # the image check started at the alert

    # ------------------------------------------------------------------ helpers
    async def _brick(self, name: str, coro, timeout: float):
        try:
            return await asyncio.wait_for(coro, timeout)
        except Exception as e:                          # timeout or error of a brick: rule 6
            self.health.brick_errors += 1
            return {"error": f"{name} failed: {type(e).__name__}"}

    def take_finished_look(self) -> VisualVerdict | None:
        """Record the early image check in the state as soon as it is done (called every turn)."""
        t = self.pending_look
        if t is not None and t.done():
            self.pending_look = None
            if not t.cancelled() and t.exception() is None:
                v = t.result()
                self.state.add_visual(v)
                return v
            self.health.brick_errors += 1
        return None

    # ------------------------------------------------------------------ dispatch
    async def run(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return await fn(**(args or {}))
        except TypeError as e:
            return {"error": f"invalid arguments for {name}: {e}"}

    # ------------------------------------------------------------------ tools
    async def t_look_again(self, **_) -> dict:
        if self.pending_look is not None:              # the early check is still running: wait for it
            task, self.pending_look = self.pending_look, None
            r = await self._brick("look_again", asyncio.shield(task), TIMEOUTS["look_again"])
        else:
            r = await self._brick("look_again", self.io.look_again(), TIMEOUTS["look_again"])
        if isinstance(r, dict):
            return r
        self.state.add_visual(r)
        return {k: v for k, v in to_payload(r).items() if k != "variant"}

    async def t_speak(self, text: str = "", **_) -> dict:
        words = str(text).split()
        if not words:
            return {"error": "speak needs a non-empty text"}
        text = " ".join(words[:MAX_SPEAK_WORDS])
        if self.state.repeats(text):
            return {"refused": True, "reason": "already said, and nothing new happened since"}
        r = await self._brick("speak", self.io.speak(text), TIMEOUTS["speak"])
        if isinstance(r, dict) and "error" in r:
            return r
        self.state.add_said(text, self.clock())
        if "?" not in text:
            return {"said": text}
        heard = await self.t_listen(AUTO_LISTEN_S)       # a question is always followed by listening
        return {"said": text, "heard": heard}

    async def t_listen(self, seconds=10, **_) -> dict:
        try:
            seconds = float(min(max(float(seconds), 3.0), 15.0))
        except (TypeError, ValueError):
            seconds = 10.0
        r = await self._brick("listen", self.io.listen(seconds), seconds + 15.0)
        if isinstance(r, dict):
            return r
        if not isinstance(r, Heard):
            self.health.brick_errors += 1
            return {"error": "listen returned an invalid answer"}
        self.state.add_heard(r)
        return {"speech": r.speech, "transcript": r.transcript, "cls": r.cls}

    async def t_ask_gesture(self, **_) -> dict:
        prompt = "Raise your arm if you can hear me."
        if self.state.repeats(prompt):
            return {"refused": True, "reason": "already asked, and nothing new happened since"}
        r = await self._brick("ask_gesture", self.io.ask_gesture(), TIMEOUTS["ask_gesture"])
        if "error" in r:
            return r
        self.state.add_said(prompt, self.clock())
        self.state.add_gesture(r)
        return {"arm_raised": bool(r.get("arm_raised"))}

    async def t_get_profile(self, **_) -> dict:
        p = get_profile(self.state.resident_id)
        if "error" not in p:
            self.state.profile = p
            self.state.facts += 1
        return p

    async def t_recall_notes(self, **_) -> dict:
        if self.store is None:
            return {"notes": []}
        self.state.notes = memory.recall_notes(self.store, self.state.resident_id)
        return {"notes": list(self.state.notes)}

    async def t_write_note(self, text: str = "", **_) -> dict:
        if self.store is None:
            return {"error": "no note store"}
        return memory.write_note(self.store, self.state.resident_id, text, self.state.alert_id)

    async def t_notify_contact(self, name: str = "", **_) -> dict:
        contacts = {c["name"].lower(): c for c in (self.state.profile or {}).get("contacts", [])}
        c = contacts.get(str(name).strip().lower())
        if c is None:
            return {"error": f"'{name}' is not a contact in the profile", "contacts": [x["name"] for x in contacts.values()]}
        who = (self.state.profile or {}).get("name", "The resident")
        status = "The emergency line has been called." if self.state.called else "The system is checking on them now."
        text = f"DEMO - {who} may have fallen at home. {status}"
        r = await self._brick("notify_contact", self.io.notify_contact(c["name"], text), TIMEOUTS["notify_contact"])
        if "error" in r:
            return r
        self.state.contacts_notified.append(c["name"])
        return {"notified": c["name"], **{k: v for k, v in r.items() if k != "notified"}}

    async def t_wait_and_reassess(self, seconds=10, **_) -> dict:
        try:
            seconds = float(min(max(float(seconds), 2.0), 20.0))
        except (TypeError, ValueError):
            seconds = 10.0
        r = await self._brick("wait_and_reassess", self.io.wait_and_reassess(seconds), seconds + 15.0)
        if "error" in r:
            return r
        self.state.add_reassess(r)
        return dict(r)
