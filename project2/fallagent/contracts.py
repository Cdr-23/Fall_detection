"""Shared types and interfaces of project 2 (see project2/CLAUDE.md section 4).

Every module talks to the others only through these types. Changed only by Cosme, after the
three coders agree.
"""
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

Verdict = Literal["fall", "not_fall", "uncertain"]
Confidence = Literal["low", "medium", "high"]
ResponseClass = Literal["ok", "needs_help", "confused", "no_response"]
OutcomeKind = Literal["closed_false_alarm", "emergency_called"]
State = Literal["MONITORING", "CANDIDATE", "CONFIRMED", "INCIDENT", "CALLING", "CLOSED"]

VERDICTS = ("fall", "not_fall", "uncertain")
CONFIDENCES = ("low", "medium", "high")
RESPONSE_CLASSES = ("ok", "needs_help", "confused", "no_response")
STATES = ("MONITORING", "CANDIDATE", "CONFIRMED", "INCIDENT", "CALLING", "CLOSED")
EVENT_TYPES = ("detector", "state", "alert", "visual", "speak", "heard", "agent_step", "guardrail",
               "call", "note", "outcome", "timer", "frame")


@dataclass
class DetectorTick:
    """One per window (every 5 frames, ~6 per second)."""
    t: float                          # seconds since stream start
    end_frame: int
    p: tuple[float, float, float]     # p(not fall), p(fall), p(lying) from the boosting
    person: bool                      # a person detected on the last frame


@dataclass
class CandidateAlert:
    """Emitted once per incident by the floor confirmation (B5)."""
    alert_id: str                     # "inc-YYYYmmdd-HHMMSS"
    t_fall: float                     # end of the first window with p1 >= 0.5 that led to the confirmation
    t_confirm: float
    frames: list[bytes] = field(default_factory=list)   # 4 JPEG: t_fall-1 s, t_fall, t_fall+1 s, t_confirm


@dataclass
class VisualVerdict:
    verdict: Verdict
    confidence: Confidence
    reason: str                       # at most 20 words, English
    variant: str                      # raw | blur | skeleton
    latency_s: float


@dataclass
class Heard:
    speech: bool                      # the VAD detected speech
    transcript: str                   # "" when no speech
    cls: ResponseClass                # "no_response" when speech is False or the transcript is empty
    probs: dict[str, float] = field(default_factory=dict)
    latency_s: float = 0.0


@dataclass
class AgentStep:
    turn: int
    thought: str                      # at most 30 words
    tool: str
    args: dict
    result: dict
    t: float


@dataclass
class Outcome:
    kind: OutcomeKind
    reason: str
    t: float
    forced_by_guardrail: bool         # True when a rule (section 6), not the agent, decided


class AgentIO(Protocol):
    """The only way the agent acts on the world. live_io.py implements it with the real bricks,
    eval/simulator.py in simulation. All methods are async."""

    async def look_again(self) -> VisualVerdict: ...
    async def speak(self, text: str) -> None: ...
    async def listen(self, seconds: float) -> Heard: ...
    async def ask_gesture(self) -> dict: ...                          # {"arm_raised": bool}
    async def wait_and_reassess(self, seconds: float) -> dict: ...    # {"person_moving": bool, "standing": bool}
    async def notify_contact(self, name: str, text: str) -> dict: ...
    async def call_emergency_line(self, summary: str) -> dict: ...    # {"message": "sent|failed", "call": "placed|failed"}


def to_payload(obj) -> dict:
    """JSON-safe dict of a contract object for the bus (images are never included)."""
    d = asdict(obj)
    if "frames" in d:
        d["n_frames"] = len(d.pop("frames"))
    if "p" in d:
        d["p"] = list(d["p"])
    return d
