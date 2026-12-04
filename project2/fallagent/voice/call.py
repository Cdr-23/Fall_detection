"""B24 - Emergency call to the telecare DEMO line (project2/CLAUDE.md sections 1.2 and 5.2).

call_emergency_line(summary) -> {"message": "sent|failed", "call": "placed|failed"}:
  1. check the number: only the FIRST of EMERGENCY_DEMO_NUMBERS (.env) is ever used, and real
     emergency numbers or short numbers are refused whatever the .env says (exception, nothing sent);
  2. message through the Messages app: "DEMO — FALL ALERT: <summary>";
  3. FaceTime audio call: the Mac's audio input is switched to BlackHole 2ch (SwitchAudioSource),
     `open facetime-audio://<number>` dials (macOS 26+ hands it to the Phone app, which dials at
     once; older macOS ask for a confirmation, clicked through System Events), then after 10 s for
     the pick-up the summary is read CALL_READS times (default 3) into BlackHole, 2 s apart, so that
     a late pick-up still hears it, and the input is restored;
  4. publish a `call` event on the bus at each step. A failed call never raises: the message has
     already gone.

Mac only, needs: Messages and FaceTime signed in to the Apple ID, BlackHole 2ch installed
(`brew install --cask blackhole-2ch`), SwitchAudioSource (`brew install switchaudio-osx`; without
it, set BlackHole as FaceTime's microphone by hand), and on macOS < 26 Accessibility allowed for
the terminal (System Settings > Privacy & Security > Accessibility).
CALL_DRY_RUN=1 in .env runs every step except sending, dialling and playing (for development).
"""
import os
import platform
import re
import shutil
import subprocess
import time

from .. import bus
from ..config import emergency_numbers

FORBIDDEN = {"112", "15", "17", "18", "114", "115", "116117", "911", "999", "000"}
MIN_DIGITS = 7                      # 6 digits or fewer is refused (short codes, emergency services)
PICKUP_WAIT_S = float(os.environ.get("CALL_PICKUP_WAIT_S", "10"))
REPEAT_GAP_S = 2.0
CALL_READS = int(os.environ.get("CALL_READS", "3"))
PEAK = 0.9                          # the summary is normalised to this peak before going into the call
SPEAK_DEVICE = os.environ.get("CALL_AUDIO_DEVICE", "BlackHole 2ch")
MESSAGE_PREFIX = "DEMO — FALL ALERT: "
SPOKEN_PREFIX = "Emergency alert, demo."

# injectable for tests: nothing in the tests may ever reach Messages, FaceTime or the speakers
_run = subprocess.run
_sleep = time.sleep


_wav_cache: dict[str, bytes] = {}


def _prepare_default(text: str) -> None:
    """Synthesise the summary once, before dialling, normalised to PEAK (Kokoro peaks near 0.3)."""
    if text in _wav_cache:
        return
    import numpy as np
    from .tts import from_wav, synthesize, to_wav
    audio, sr = from_wav(synthesize(text))
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak > 0:
        audio = audio * (PEAK / peak)
    _wav_cache.clear()
    _wav_cache[text] = to_wav(audio, sr)


def _speak_default(text: str) -> None:
    from .tts import play_on_device
    _prepare(text)
    play_on_device(_wav_cache[text], SPEAK_DEVICE)


_prepare = _prepare_default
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

# macOS < 26 ask for a confirmation after facetime-audio://: click its "Call" button (English or
# French UI), in the FaceTime window or a Notification Center banner (top-level buttons only: a
# full UI-tree search is too slow).
CLICK_CALL = """
on run argv
    set wanted to {"Call", "Appeler", "FaceTime Audio", "Audio FaceTime"}
    repeat 24 times
        delay 0.25
        tell application "System Events"
            repeat with procName in {"FaceTime", "NotificationCenter"}
                if exists process procName then
                    tell process procName
                        repeat with w in windows
                            try
                                repeat with b in (buttons of w)
                                    if (name of b) is in wanted then
                                        click b
                                        return "clicked"
                                    end if
                                end repeat
                            end try
                            try
                                repeat with g in (groups of w)
                                    repeat with b in (buttons of g)
                                        if (name of b) is in wanted then
                                            click b
                                            return "clicked"
                                        end if
                                    end repeat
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
CALL_APPS = ("Phone", "FaceTime")     # the app that shows the call, by macOS version


def _macos_major() -> int:
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except ValueError:
        return 0


def _app_running(name: str) -> bool:
    return _run(["pgrep", "-x", name], capture_output=True, text=True, timeout=5).returncode == 0


def set_input_device(name: str) -> str | None:
    """Switch the Mac's audio input to `name`; return the previous input (None if not switched)."""
    exe = shutil.which("SwitchAudioSource")
    if not exe:
        return None
    prev = _run([exe, "-t", "input", "-c"], capture_output=True, text=True, timeout=5).stdout.strip()
    r = _run([exe, "-t", "input", "-s", name], capture_output=True, text=True, timeout=5)
    if r.returncode != 0:
        raise RuntimeError(f"cannot switch the audio input to {name!r}: {(r.stderr or r.stdout).strip()}")
    return prev or None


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
    if 0 < _macos_major() < 26 and _osascript(CLICK_CALL, timeout=15) != "clicked":
        raise RuntimeError("FaceTime Call button not found (Accessibility allowed?)")
    for _ in range(20):                    # the call app must come up within ~10 s
        if any(_app_running(a) for a in CALL_APPS):
            return "placed"
        _sleep(0.5)
    raise RuntimeError("no call app (Phone or FaceTime) started")


END_CALL = """
repeat with appName in {"Phone", "FaceTime"}
    if application appName is running then tell application appName to quit
end repeat
"""


def end_call() -> None:
    """Hang up by quitting the call app (after test calls; in the demo the 4th member hangs up)."""
    if not _dry():
        _osascript(END_CALL, timeout=10)


def call_emergency_line(summary: str, allowed: list[str] | None = None, reads: int | None = None,
                        pickup_wait: float | None = None, log=None) -> dict:
    """Message, then FaceTime audio call reading the summary. Raises RefusedNumber only (nothing sent)."""
    number = demo_target(allowed)          # raises before anything is sent
    result = {"message": "failed", "call": "failed"}
    if _dry():
        result["dry_run"] = True

    bus.publish("call", {"channel": "message", "status": "sending"})
    try:
        result["message"] = send_message(number, message_text(summary))
    except Exception as e:
        result["message_error"] = _err(e)
    bus.publish("call", {"channel": "message", "status": result["message"]})
    if not _dry():
        try:                                # ready before dialling: the first reading starts at once
            _prepare(spoken_text(summary))
        except Exception as e:
            result["speak_error"] = _err(e)

    prev_input = None
    if not _dry():                          # the call's microphone must be BlackHole (our voice)
        try:
            prev_input = set_input_device(SPEAK_DEVICE)
        except Exception as e:
            result["input_error"] = _err(e)
    bus.publish("call", {"channel": "facetime", "status": "dialing"})
    try:
        result["call"] = place_call(number)
    except Exception as e:
        result["call_error"] = _err(e)
    bus.publish("call", {"channel": "facetime", "status": result["call"]})

    try:
        if result["call"] == "placed":
            t_placed = time.time()
            _sleep(PICKUP_WAIT_S if pickup_wait is None else pickup_wait)
            bus.publish("call", {"channel": "facetime", "status": "speaking"})
            try:
                text = spoken_text(summary)
                if not _dry():
                    n = CALL_READS if reads is None else reads
                    for i in range(max(1, n)):
                        if log:
                            log(f"reading {i + 1}/{n} at +{time.time() - t_placed:.0f} s after dialing")
                        _speak(text)
                        if i < n - 1:
                            _sleep(REPEAT_GAP_S)
                bus.publish("call", {"channel": "facetime", "status": "spoken"})
            except Exception as e:
                result["speak_error"] = _err(e)
                bus.publish("call", {"channel": "facetime", "status": "speak_failed"})
    finally:
        if prev_input and prev_input != SPEAK_DEVICE:
            try:
                set_input_device(prev_input)
            except Exception as e:
                result["input_error"] = _err(e)
    return result


def _err(e: Exception) -> str:
    if isinstance(e, subprocess.TimeoutExpired):
        return f"{e.cmd[0]} timed out after {e.timeout:.0f} s"
    return f"{type(e).__name__}: {e}"[:200]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Send the DEMO alert and call the demo line once (B24).")
    ap.add_argument("--summary", default="Margaret, 87, has fallen at home and says she cannot get up.")
    ap.add_argument("--check-only", action="store_true", help="only check the configured number")
    ap.add_argument("--reads", type=int, default=None, help=f"times the summary is read (default {CALL_READS})")
    ap.add_argument("--pickup-wait", type=float, default=None, help=f"seconds before the first reading (default {PICKUP_WAIT_S:.0f})")
    ap.add_argument("--hang-up-after", type=float, default=30.0,
                    help="seconds after the summary before hanging up (0 = leave the call open)")
    a = ap.parse_args()
    n = demo_target()
    print(f"demo line OK ({n[:3]}…{n[-2:]}), dry run: {_dry()}")
    if not a.check_only:
        out = call_emergency_line(a.summary, reads=a.reads, pickup_wait=a.pickup_wait, log=print)
        print(out)
        if a.hang_up_after > 0:
            _sleep(a.hang_up_after)
            try:
                end_call()
                print("hung up")
            except Exception as e:
                print(f"hang-up failed: {e}")
