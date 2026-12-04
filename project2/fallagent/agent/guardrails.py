"""B16 - Guardrails, in Python, outside the LLM (project2/CLAUDE.md section 6).

Applied before each action and after each result; the first rule that applies decides.
  1  request_close is accepted only with BOTH proofs in this incident: last image check not_fall
     with medium/high confidence AND last answer 'ok' with speech. Otherwise refused, with what is missing.
  2  'needs_help' heard once -> call now.
  3  'no_response' twice, or no speech 30 s after the first question -> call.
  4  'confused' twice -> call.
  5  image check 'fall' with 'high' confidence and no 'ok' answer -> call.
  6  invalid JSON twice in a row, unknown tool twice, or an error / timeout of a brick -> call.
  7  8 turns, or 90 s since the confirmation without an outcome -> call.
  8  the number itself is checked by voice/call.py (allow-list); the agent never chooses it.
  9  memory notes are never read here (this module does not import agent.memory).
  10 after a call, the alert can no longer be closed.
"Call" uses a summary built by this code from the state (age, raw transcript, image check,
minutes since the fall), never text written by the LLM.
"""
from dataclasses import dataclass

from .state import IncidentState

MAX_TURNS = 8
MAX_SECONDS = 90.0
SILENCE_AFTER_QUESTION_S = 30.0


@dataclass
class Health:
    """Failures counted by the harness for rule 6, and the turn count for rule 7."""
    turns: int = 0
    invalid_json_streak: int = 0
    unknown_tools: int = 0
    brick_errors: int = 0


def check_close(state: IncidentState) -> tuple[bool, list[str]]:
    """Rule 1 (and 10). Returns (allowed, missing proofs)."""
    missing = []
    if state.called:
        return False, ["the emergency line was already called"]
    v = state.last_visual()
    if v is None:
        missing.append("no image check yet")
    elif not (v.verdict == "not_fall" and v.confidence in ("medium", "high")):
        missing.append(f"last image check is {v.verdict}/{v.confidence}, not not_fall with medium or high confidence")
    h = state.last_heard()
    if h is None:
        missing.append("no answer heard yet")
    elif not (h.cls == "ok" and h.speech):
        missing.append(f"last answer is {h.cls}, not a spoken 'ok'")
    return not missing, missing


def forced_call(state: IncidentState, health: Health, now: float,
                max_turns: int = MAX_TURNS, max_seconds: float = MAX_SECONDS) -> str | None:
    """Rules 2-7. Returns the name of the rule that forces the call, or None."""
    if state.called:
        return None
    if any(h.cls == "needs_help" for h in state.heard):
        return "rule2_needs_help"
    if state.count_heard("no_response") >= 2:
        return "rule3_no_response_twice"
    if (state.first_question_t is not None and now - state.first_question_t >= SILENCE_AFTER_QUESTION_S
            and not any(h.speech for h in state.heard)):
        return "rule3_silence_30s"
    if state.count_heard("confused") >= 2:
        return "rule4_confused_twice"
    v = state.last_visual()
    if v is not None and v.verdict == "fall" and v.confidence == "high" and not any(h.cls == "ok" for h in state.heard):
        return "rule5_image_fall_high"
    if health.invalid_json_streak >= 2:
        return "rule6_invalid_json_twice"
    if health.unknown_tools >= 2:
        return "rule6_unknown_tool_twice"
    if health.brick_errors >= 1:
        return "rule6_brick_error"
    if health.turns >= max_turns:
        return "rule7_max_turns"
    if now - state.t_start >= max_seconds:
        return "rule7_max_time"
    return None


def key_facts(state: IncidentState) -> str:
    """Three lines put first in every LLM turn: latest image check, latest answer, close allowed or not."""
    v, h = state.last_visual(), state.last_heard()
    img = f"{v.verdict} ({v.confidence} confidence): {v.reason}" if v else "not available yet"
    if h is None:
        ans = "no answer yet"
    elif h.speech:
        ans = f'{h.cls}: "{h.transcript[:100]}"'
    else:
        ans = "silence (no_response)"
    ok, missing = check_close(state)
    close = "yes" if ok else "no (" + "; ".join(missing) + ")"
    return (f"- Latest image check: {img}\n- Latest answer: {ans}\n"
            f"- Closing allowed by the safety rules: {close}")


def build_summary(state: IncidentState, now: float) -> str:
    """At most 2 sentences, English, starting with 'Emergency alert, demo.' (B24). Built by code."""
    p = state.profile or {}
    who = f"{p['name']}, {p['age']}," if p.get("name") else f"Resident {state.resident_id}"
    since = now - state.t_start + (state.t_confirm - state.t_fall if state.t_fall is not None else 0.0)
    minutes = max(1, round(since / 60))
    spoken = [h for h in state.heard if h.speech and h.transcript]
    said = f'says "{spoken[-1].transcript[:120]}"' if spoken else "does not answer"
    v = state.last_visual()
    seen = f"; camera: {v.reason[:100]}" if v and v.reason else ""
    return f"Emergency alert, demo. {who} fell at home about {minutes} min ago and {said}{seen}."
