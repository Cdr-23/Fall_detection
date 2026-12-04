"""The agent plugged into Cosme's incident runner (incident.run -> agent.harness.run_incident)."""
import asyncio

import pytest

from agent_fakes import FakeIO, ScriptLLM, alert, mem_store, step
from fallagent import bus, config, incident
from fallagent.agent import harness, memory


def _collect(coro):
    async def go():
        bus.attach(asyncio.get_running_loop())
        q = bus.subscribe()
        try:
            out = await coro()
            await harness.drain_background()
            await asyncio.sleep(0)
        finally:
            bus.unsubscribe(q)
        events = []
        while not q.empty():
            events.append(q.get_nowait())
        return out, events
    return asyncio.run(go())


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNTIME", tmp_path)
    return tmp_path


def test_incident_runner_uses_the_agent_and_logs_the_incident(runtime, monkeypatch):
    monkeypatch.setattr(harness, "make_llm", lambda timeout=20: ScriptLLM())
    io = FakeIO(answers=[("needs_help", "I can't get up")], visuals=[("fall", "high")])
    out, events = _collect(lambda: incident.run(alert("inc-int"), io))
    assert out.kind == "emergency_called" and io.calls
    assert [e for e in events if e["type"] == "outcome"][0]["runner"] == "agent"
    assert (runtime / "incidents.db").exists()


def test_agent_crash_still_calls(runtime, monkeypatch):
    def boom(timeout=20):
        raise RuntimeError("model missing")
    monkeypatch.setattr(harness, "make_llm", boom)
    io = FakeIO(answers=[("ok", "I'm fine")], visuals=[("not_fall", "high")])
    out, _ = _collect(lambda: incident.run(alert("inc-crash"), io))
    assert out.kind == "emergency_called" and io.calls


def test_llm_errors_escalate():
    class Broken:
        async def step(self, *a):
            raise ConnectionError("ollama down")
    io = FakeIO(answers=[("ok", "I'm fine")], visuals=[("not_fall", "high")])
    out, _ = _collect(lambda: harness.run_incident(alert(), io, llm=Broken(), store=mem_store(),
                                                   resident_id="margaret", clock=io.clock))
    assert out.kind == "emergency_called" and "rule6" in out.reason


def test_journal_reads_like_the_demo():
    io = FakeIO(answers=[("needs_help", "I can't get up")], visuals=[("uncertain", "low")])
    _, events = _collect(lambda: harness.run_incident(alert(), io, llm=ScriptLLM(), store=mem_store(),
                                                      resident_id="margaret", clock=io.clock))
    steps = [e for e in events if e["type"] == "agent_step"]
    assert steps[0]["tool"] == "get_profile"
    assert steps[0]["result"] == {"profile": "Margaret, 87, osteoporosis, lives alone"}
    assert "speak" not in [s["tool"] for s in steps]          # LiveIO already shows what is said
    assert steps[-1]["tool"] == "call_emergency_line"


def test_a_note_is_proposed_after_a_closed_false_alarm():
    store = mem_store()
    io = FakeIO(answers=[("ok", "I'm fine, just resting on the sofa")], visuals=[("not_fall", "high")])
    llm = ScriptLLM([step("look_again"), step("request_close", reason="resting"),
                     step("write_note", text="Rests on the sofa after lunch; alerts then are false alarms.")])
    out, events = _collect(lambda: harness.run_incident(alert("inc-note"), io, llm=llm, store=store,
                                                        resident_id="margaret", clock=io.clock))
    assert out.kind == "closed_false_alarm"
    notes = store.notes("margaret", "pending")
    assert notes and notes[0]["text"].startswith("Rests on the sofa after lunch")
    assert memory.recall_notes(store, "margaret") == []        # pending: not used until approved
    assert any(e["type"] == "note" and e["status"] == "pending" for e in events)


def test_no_note_when_the_model_does_something_else():
    store = mem_store()
    io = FakeIO(answers=[("ok", "fine")], visuals=[("not_fall", "high")])
    llm = ScriptLLM([step("look_again"), step("request_close", reason="ok"), step("listen", seconds=5)])
    out, _ = _collect(lambda: harness.run_incident(alert(), io, llm=llm, store=store, resident_id="margaret",
                                                   clock=io.clock))
    assert out.kind == "closed_false_alarm" and store.notes("margaret") == []
