"""Demo emergency-number guard (B24, step 1). Pure Python: no Mac, no network.

The code only ever calls or writes to the FIRST number of EMERGENCY_DEMO_NUMBERS.
A hard deny-list and a minimum length are checked on top of that, so a real emergency
number cannot slip through even if it is pasted into .env by mistake.
"""
import re

FORBIDDEN = {"112", "15", "17", "18", "114", "115", "116117", "911", "999", "000"}
MIN_DIGITS = 7   # anything of 6 digits or fewer is refused (CLAUDE.md §1.2)


class DemoNumberError(ValueError):
    """Raised when no safe demo number can be used. The call or message is then not sent."""


def normalise(number: str) -> str:
    """Keep the leading '+' if any, and digits only. '+33 (0)1-23 45' -> '+330123 45' -> '+33012345'."""
    number = number.strip()
    plus = number.startswith("+")
    digits = re.sub(r"\D", "", number)
    return ("+" if plus else "") + digits


def check_demo_number(allowed: list[str]) -> str:
    """Return the number to use: the first entry of the allow-list, after the safety checks.

    Raises DemoNumberError if the list is empty, the first entry is on the deny-list,
    or it has too few digits. Numbers that are not first in the list are never used.
    """
    if not allowed:
        raise DemoNumberError("EMERGENCY_DEMO_NUMBERS is empty: no demo number to call.")
    number = normalise(allowed[0])
    bare = number.lstrip("+")
    if not bare.isdigit():
        raise DemoNumberError("The demo number contains no digits.")
    if bare in FORBIDDEN or number in FORBIDDEN:
        raise DemoNumberError("Refused: this is a real emergency number.")
    if len(bare) < MIN_DIGITS:
        raise DemoNumberError("Refused: the number is too short to be a demo number.")
    return number
