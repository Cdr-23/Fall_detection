"""B24 - Emergency call to the telecare DEMO line (project2/CLAUDE.md sections 1.2 and 5.2).

call_emergency_line(summary) -> {"message": "sent|failed", "call": "placed|failed"}:
  1. check the number: only the FIRST of EMERGENCY_DEMO_NUMBERS (.env) is ever used, and real
     emergency numbers or short numbers are refused whatever the .env says (exception, nothing sent);
  2. message through the Messages app: "DEMO — FALL ALERT: <summary>";
  3. FaceTime audio call (facetime-audio:// + a click on the Call button through System Events),
     wait 10 s for the pick-up, then read the summary twice into BlackHole 2ch (FaceTime's
     microphone, set by hand), 2 s apart;
  4. publish a `call` event on the bus at each step. A failed call never raises: the message has
     already gone.

Mac only, needs: Messages and FaceTime signed in, Accessibility allowed for the terminal / Python
(System Settings > Privacy & Security > Accessibility), BlackHole 2ch as FaceTime's microphone.
CALL_DRY_RUN=1 in .env runs every step except sending, dialling and playing (for development).
"""
import os
import re
import subprocess
import time

from .. import bus
from ..config import emergency_numbers

FORBIDDEN = {"112", "15", "17", "18", "114", "115", "116117", "911", "999", "000"}
MIN_DIGITS = 7                      # 6 digits or fewer is refused (short codes, emergency services)
PICKUP_WAIT_S = 10
REPEAT_GAP_S = 2
SPEAK_DEVICE = os.environ.get("CALL_AUDIO_DEVICE", "BlackHole 2ch")
MESSAGE_PREFIX = "DEMO — FALL ALERT: "
SPOKEN_PREFIX = "Emergency alert, demo."

# injectable for tests: nothing in the tests may ever reach Messages, FaceTime or the speakers
_run = subprocess.run
_sleep = time.sleep


def _speak_default(text: str) -> None:
    from .tts import play_on_device, synthesize
    play_on_device(synthesize(text), SPEAK_DEVICE)


_speak = _speak_default


class RefusedNumber(ValueError):
    """The number is not an allowed demo number: nothing was sent, nobody was called."""


def normalize(number: str) -> str:
    """'+33 6 12-34.56 78' -> '+33612345678' (keeps a leading +, drops every other non-digit)."""
    s = str(number).strip()
    digits = re.sub(r"\D", "", s)
    return ("+" if s.startswith("+") else "") + digits


def check_number(number: str, allowed: list[str]) -> str:
    """Return the normalized number if it may be called, else raise RefusedNumber."""
    n = normalize(number)
    digits = n.lstrip("+")
    if not digits:
        raise RefusedNumber("empty number")
    if digits in FORBIDDEN or digits.lstrip("0") in FORBIDDEN:
        raise RefusedNumber(f"{number!r} is an emergency number: never called by this system")
    if len(digits) < MIN_DIGITS:
        raise RefusedNumber(f"{number!r} has fewer than {MIN_DIGITS} digits: refused")
    if n not in {normalize(a) for a in allowed}:
        raise RefusedNumber(f"{number!r} is not in EMERGENCY_DEMO_NUMBERS")
    return n


def demo_target(allowed: list[str] | None = None) -> str:
    """The number to call: the first allow-listed one, checked."""
    allowed = emergency_numbers() if allowed is None else allowed
    if not allowed:
        raise RefusedNumber("EMERGENCY_DEMO_NUMBERS is empty in project2/.env")
    return check_number(allowed[0], allowed)


def message_text(summary: str) -> str:
    return MESSAGE_PREFIX + " ".join(summary.split())


def spoken_text(summary: str) -> str:
    s = " ".join(summary.split())
    if not s.lower().startswith(SPOKEN_PREFIX.lower().rstrip(".")):
        s = f"{SPOKEN_PREFIX} {s}"
    return s


def _dry() -> bool:
    return os.environ.get("CALL_DRY_RUN", "0") == "1"


def _osascript(script: str, *args: str, timeout: float = 20) -> str:
    r = _run(["osascript", "-e", script, *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "osascript failed").strip())
    return (r.stdout or "").strip()


SEND_MESSAGE = """
on run argv
    set theNumber to item 1 of argv
    set theText to item 2 of argv
    tell application "Messages"
        try
            set theService to 1st account whose service type = iMessage
            send theText to participant theNumber of theService
        on error
            set theService to 1st account whose service type = SMS
            send theText to participant theNumber of theService
        end try
    end tell
    return "sent"
end run
"""

# FaceTime asks for confirmation after facetime-audio://: click its "Call" button (English or
# French UI), wherever macOS shows it (FaceTime window or a Notification Center banner).
CLICK_CALL = """
on run argv
    set wanted to {"Call", "Appeler", "FaceTime Audio", "Audio FaceTime"}
    repeat 40 times
        delay 0.25
        tell application "System Events"
            repeat with procName in {"FaceTime", "NotificationCenter"}
                if exists process procName then
                    tell process procName
                        repeat with w in windows
                            try
                                repeat with el in (entire contents of w)
                                    if class of el is button and (name of el) is in wanted then
                                        click el
                                        return "clicked"
                                    end if
                                end repeat
                            end try
                        end repeat
                    end tell
                end if
            end repeat
        end tell
    end repeat
    return "not found"
end run
"""


def send_message(number: str, text: str) -> str:
    if _dry():
        return "sent"
    _osascript(SEND_MESSAGE, number, text)
    return "sent"


def place_call(number: str) -> str:
    if _dry():
        return "placed"
    r = _run(["open", f"facetime-audio://{number}"], capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise RuntimeError(f"open facetime-audio failed: {r.stderr.strip()}")
    if _osascript(CLICK_CALL, timeout=30) != "clicked":
        raise RuntimeError("FaceTime Call button not found (Accessibility allowed?)")
    return "placed"


def call_emergency_line(summary: str, allowed: list[str] | None = None) -> dict:
    """Message, then FaceTime audio call reading the summary. Raises RefusedNumber only (nothing sent)."""
    number = demo_target(allowed)          # raises before anything is sent
    result = {"message": "failed", "call": "failed"}
    if _dry():
        result["dry_run"] = True

    bus.publish("call", {"channel": "message", "status": "sending"})
    try:
        result["message"] = send_message(number, message_text(summary))
    except Exception as e:
        result["message_error"] = str(e)[:200]
    bus.publish("call", {"channel": "message", "status": result["message"]})

    bus.publish("call", {"channel": "facetime", "status": "dialing"})
    try:
        result["call"] = place_call(number)
    except Exception as e:
        result["call_error"] = str(e)[:200]
    bus.publish("call", {"channel": "facetime", "status": result["call"]})

    if result["call"] == "placed":
        _sleep(PICKUP_WAIT_S)
        bus.publish("call", {"channel": "facetime", "status": "speaking"})
        try:
            text = spoken_text(summary)
            if not _dry():
                _speak(text)
                _sleep(REPEAT_GAP_S)
                _speak(text)
            bus.publish("call", {"channel": "facetime", "status": "spoken"})
        except Exception as e:
            result["speak_error"] = str(e)[:200]
            bus.publish("call", {"channel": "facetime", "status": "speak_failed"})
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Send the DEMO alert and call the demo line once (B24).")
    ap.add_argument("--summary", default="Margaret, 87, has fallen at home and says she cannot get up.")
    ap.add_argument("--check-only", action="store_true", help="only check the configured number")
    a = ap.parse_args()
    n = demo_target()
    print(f"demo line OK ({n[:3]}…{n[-2:]})")
    if not a.check_only:
        print(call_emergency_line(a.summary))
