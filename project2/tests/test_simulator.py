"""B20: scenarios are valid, train and test are disjoint, the simulated time is consistent,
and the expert trajectories export in the B11 schema."""
import asyncio
import json

from eval import simulator as sim
from eval.simulator import ExpertPolicy, export_sft, generate_train, run_scenario, train_scenarios
from fallagent.agent.llm import parse_step

OUTCOMES = {"emergency_called", "closed_false_alarm"}


def _texts(scs):
    return {a["text"] for s in scs for a in s["person"] if a}


def test_thirty_test_scenarios_half_falls():
    t = sim.test_scenarios()
    assert len(t) == 30 and len({s["id"] for s in t}) == 30
    assert sum(s["truth"] == "fall" for s in t) == 15
    for s in t:
        assert s["expected"] in OUTCOMES and s["resident"] in {"margaret", "henri", "rosa"}
        if s["truth"] == "fall" and s["id"] != "T12":
            assert s["expected"] == "emergency_called"


def test_train_is_generated_reproducibly_and_disjoint_from_test():
    tr = train_scenarios()
    assert len(tr) == 200 and tr == generate_train(200, seed=42)
    assert not ({s["id"] for s in tr} & {s["id"] for s in sim.test_scenarios()})
    assert not (_texts(tr) & _texts(sim.test_scenarios()))


def test_needs_help_calls_quickly_while_the_image_check_runs():
    t01 = next(s for s in sim.test_scenarios() if s["id"] == "T01")
    r = asyncio.run(run_scenario(t01, ExpertPolicy(), timed=False))
    assert r["outcome"] == "emergency_called" and r["llm_turns"] == 0
    assert r["call_at_s"] < 20                         # the call does not wait for the 11.5 s image check


def test_silence_never_closes():
    for s in sim.test_scenarios():
        if all(a is None for a in s["person"]):
            r = asyncio.run(run_scenario(s, ExpertPolicy(), timed=False))
            assert r["outcome"] == "emergency_called", s["id"]


def test_sft_export_is_in_the_agent_schema(tmp_path):
    out = tmp_path / "sft.jsonl"
    n = asyncio.run(export_sft(out, train_scenarios()[:10]))
    lines = out.read_text(encoding="utf-8").splitlines()
    assert n == len(lines) > 0
    for line in lines:
        msgs = json.loads(line)["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        step, err = parse_step(msgs[2]["content"])
        assert err is None and step["tool"]
