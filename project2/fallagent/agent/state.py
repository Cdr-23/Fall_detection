"""B13 - Working memory of one incident, and its compact rendering for the LLM (1,200 chars max).

A "fact" is anything learned from the world (image check, answer heard, gesture, reassessment,
profile). The agent may not say the same thing again unless a new fact arrived since it last
said it (no question repeated for nothing): see repeats().
"""
import re
from dataclasses import dataclass, field

from ..contracts import AgentStep, Heard, VisualVerdict

MAX_CHARS = 1200


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


@dataclass
class IncidentState:
    alert_id: str
    resident_id: str
    t_confirm: float                      # stream time of the confirmation (from the alert)
    t_start: float = 0.0                  # clock time when the incident started (harness clock)
    t_fall: float | None = None           # stream time of the fall (from the alert)
    profile: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    visual: list[VisualVerdict] = field(default_factory=list)
    heard: list[Heard] = field(default_factory=list)
    said: list[str] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    gestures: list[dict] = field(default_factory=list)
    reassess: list[dict] = field(default_factory=list)
    contacts_notified: list[str] = field(default_factory=list)
    called: bool = False
    first_question_t: float | None = None
    facts: int = 0                        # increases with each new fact
    _said_at: dict = field(default_factory=dict)   # normalised text -> facts count when said

    # ------------------------------------------------------------------ updates
    def add_visual(self, v: VisualVerdict) -> None:
        self.visual.append(v)
        self.facts += 1

    def add_heard(self, h: Heard) -> None:
        self.heard.append(h)
        self.facts += 1

    def add_gesture(self, g: dict) -> None:
        self.gestures.append(g)
        self.facts += 1

    def add_reassess(self, r: dict) -> None:
        self.reassess.append(r)
        self.facts += 1

    def add_said(self, text: str, now: float) -> None:
        self.said.append(text)
        self._said_at[_norm(text)] = self.facts
        if self.first_question_t is None:
            self.first_question_t = now

    def repeats(self, text: str) -> bool:
        """True if this exact sentence was already said and nothing new was learned since."""
        k = _norm(text)
        return k in self._said_at and self._said_at[k] == self.facts

    # ------------------------------------------------------------------ queries used by the guardrails
    def last_visual(self) -> VisualVerdict | None:
        return self.visual[-1] if self.visual else None

    def last_heard(self) -> Heard | None:
        return self.heard[-1] if self.heard else None

    def count_heard(self, cls: str) -> int:
        return sum(h.cls == cls for h in self.heard)

    # ------------------------------------------------------------------ rendering for the LLM
    def render(self, now: float) -> str:
        """Compact summary, most recent first, at most MAX_CHARS characters."""
        lines = [f"Seconds since the alert: {now - self.t_start:.0f}. Emergency line called: "
                 f"{'yes' if self.called else 'no'}."]
        if self.profile:
            from .profiles import short_profile
            lines.append("Resident: " + short_profile(self.profile))
        if self.notes:
            lines.append("Approved notes: " + " | ".join(self.notes))
        if self.contacts_notified:
            lines.append("Contacts told: " + ", ".join(self.contacts_notified))
        events = []                                    # (order, text); steps already ordered
        for s in self.steps:
            events.append(f"turn {s.turn}: {s.tool}({_args(s.args)}) -> {_result(s.result)}")
        lines.append("Last steps, most recent first:")
        lines.extend("- " + e for e in reversed(events))
        if not events:
            lines.append("- none yet")
        text = "\n".join(lines)
        if len(text) > MAX_CHARS:                      # keep the head and the most recent steps
            text = text[:MAX_CHARS - 3] + "..."
        return text


def _args(a: dict) -> str:
    return ", ".join(f"{k}={str(v)[:60]!r}" for k, v in (a or {}).items())


def _result(r: dict) -> str:
    if not r:
        return "{}"
    keep = {k: v for k, v in r.items() if k not in ("probs", "latency_s", "variant")}
    s = ", ".join(f"{k}={v}" for k, v in keep.items())
    return s[:160]
