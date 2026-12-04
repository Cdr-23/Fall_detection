"""B17 - Resident profiles (data/residents.json, fictional) and the escalation protocol (data/protocol.md)."""
import json
from functools import lru_cache

from .. import config

RESIDENTS = config.DATA / "residents.json"
PROTOCOL = config.DATA / "protocol.md"


@lru_cache(maxsize=None)
def _all() -> dict:
    data = json.loads(RESIDENTS.read_text(encoding="utf-8"))
    return {r["id"]: r for r in data["residents"]}


def get_profile(resident_id: str | None = None) -> dict:
    """Profile of the resident linked to the stream (RESIDENT_ID in .env, default the demo resident).
    Unknown id -> {"error": ...} (a tool result, never an exception)."""
    rid = resident_id or config.RESIDENT_ID
    profile = _all().get(rid)
    if profile is None:
        return {"error": f"no profile for resident '{rid}'"}
    return dict(profile)


def short_profile(p: dict, brief: bool = False) -> str:
    """One line for the agent's state; brief=True for the console journal: 'Margaret, 87, osteoporosis, lives alone'."""
    if not p or "error" in p:
        return "profile unavailable"
    bits = [p["name"], str(p["age"])] + list(p.get("conditions", []))
    if brief:
        return ", ".join(bits + (["lives alone"] if p.get("lives_alone") else []))
    if p.get("medications"):
        bits.append("takes " + ", ".join(p["medications"]))
    if p.get("lives_alone"):
        bits.append("lives alone")
    if p.get("hearing_aid"):
        bits.append("hearing aid")
    contacts = "; ".join(f"{c['name']} ({c['relation']}, {c['availability']})" for c in p.get("contacts", []))
    if contacts:
        bits.append("contact: " + contacts)
    return ", ".join(bits)


def protocol_text() -> str:
    return PROTOCOL.read_text(encoding="utf-8")
