import asyncio
import json

import pytest

from fallagent import bus
from fallagent.contracts import (AgentStep, CandidateAlert, DetectorTick, Heard, Outcome,
                                 VisualVerdict, to_payload)


def test_payloads_are_json_and_drop_images():
    objs = [DetectorTick(1.0, 30, (0.9, 0.05, 0.05), True),
            CandidateAlert("inc-1", 2.0, 3.0, [b"jpg", b"jpg"]),
            VisualVerdict("fall", "high", "person on the floor", "raw", 2.1),
            Heard(True, "I can't get up", "needs_help", {"needs_help": 0.9}, 1.2),
            AgentStep(1, "check", "look_again", {}, {"verdict": "fall"}, 4.0),
            Outcome("emergency_called", "needs_help heard", 9.0, True)]
    for o in objs:
        d = to_payload(o)
        json.dumps(d)
        assert "frames" not in d
    assert to_payload(objs[1])["n_frames"] == 2


def test_bus_delivers_and_rejects_unknown_types():
    async def run():
        bus.attach(asyncio.get_running_loop())
        q = bus.subscribe()
        bus.publish("state", {"state": "MONITORING"})
        ev = await asyncio.wait_for(q.get(), 1)
        bus.unsubscribe(q)
        return ev
    ev = asyncio.run(run())
    assert ev["type"] == "state" and ev["state"] == "MONITORING" and "ts" in ev
    with pytest.raises(ValueError):
        bus.publish("nope", {})
