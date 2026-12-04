"""Runs one incident: Aristote's agent when it is installed, else a safe fixed chain.

agent.harness.run_incident(alert, io) -> Outcome is called when present (B12). Until then, and
whenever it raises, the fixed chain below decides. It follows the guardrails of CLAUDE.md section 6
(it can close only with the two proofs) and escalates on any doubt.
"""
import asyncio
import importlib
import time

from . import bus, config
from .contracts import CandidateAlert, Outcome, to_payload

QUESTION = "Hello, this is your home safety system. Did you fall? Can you hear me?"


def _harness():
    try:
        return importlib.import_module("fallagent.agent.harness").run_incident
    except (ImportError, AttributeError):
        return None


def summary_from(alert, visual, heard) -> str:
    said = f'says: "{heard.transcript}"' if heard and heard.speech else "does not answer"
    seen = visual.reason if visual else "no image check"
    return (f"Emergency alert, demo. Resident {config.RESIDENT_ID} has fallen at home and {said}. "
            f"Camera: {seen}")


async def fixed_chain(alert: CandidateAlert, io) -> Outcome:
    """Look and ask in parallel. The image check can only CLOSE an alert, so it is awaited only when
    the person says they are fine; any other answer calls at once (guardrail rules 2-4)."""
    look = asyncio.create_task(io.look_again())
    await io.speak(QUESTION)
    heard = await io.listen(10)
    if heard.cls in ("no_response", "confused"):
        await io.speak("I did not understand. " + QUESTION)
        heard = await io.listen(10)
    visual = None
    if heard.cls == "ok" and heard.speech:
        visual = await look
        if visual.verdict == "not_fall" and visual.confidence in ("medium", "high"):
            await io.speak("Thank you. I will not call for help. Take care.")
            return Outcome("closed_false_alarm", "image not_fall and the person said they are fine", time.time(), True)
    elif look.done() and not look.cancelled():
        visual = look.result()
    await io.speak("I am calling for help now. Stay where you are.")
    await io.call_emergency_line(summary_from(alert, visual, heard))
    await io.speak("Help is on the way.")
    if visual is None:
        visual = await look                      # finish the check for the incident card
    return Outcome("emergency_called", f"heard {heard.cls}, image {visual.verdict}", time.time(), True)


async def run(alert: CandidateAlert, io) -> Outcome:
    bus.publish("state", {"state": "INCIDENT"})
    agent = _harness()
    try:
        out = await agent(alert, io) if agent else await fixed_chain(alert, io)
    except Exception as e:  # the agent failed: same behaviour as project 1, the alert goes out
        bus.publish("guardrail", {"rule": "agent_error", "action": "escalate", "detail": type(e).__name__})
        await io.call_emergency_line(summary_from(alert, None, None))
        out = Outcome("emergency_called", f"agent error: {type(e).__name__}", time.time(), True)
    bus.publish("outcome", {**to_payload(out), "alert_id": alert.alert_id, "runner": "agent" if agent else "fixed_chain"})
    bus.publish("state", {"state": "CLOSED"})
    return out
