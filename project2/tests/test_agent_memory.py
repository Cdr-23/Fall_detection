"""B13 state, B14 memory notes, B17 profiles, B19 store."""
import asyncio

from agent_fakes import FakeIO, ScriptLLM, alert, mem_store, step
from fallagent import bus
from fallagent.agent import harness, memory
from fallagent.agent.profiles import RESIDENTS, get_profile, short_profile


def RESIDENTS_TEXT():
    return RESIDENTS.read_text(encoding="utf-8")
from fallagent.agent.state import MAX_CHARS, IncidentState
from fallagent.contracts import AgentStep, Heard


def test_render_is_short_and_most_recent_first():
    st = IncidentState("a", "margaret", 0.0, t_start=0.0, profile=get_profile("margaret"))
    for i in range(60):
        st.steps.append(AgentStep(i, "t", "listen", {"seconds": 10}, {"cls": "no_response", "transcript": "x" * 50}, i))
    text = st.render(now=42)
    assert len(text) <= MAX_CHARS
    assert text.index("turn 59") < text.index("turn 58")
    assert "Margaret" in text


def test_same_question_needs_a_new_fact():
    st = IncidentState("a", "margaret", 0.0)
    st.add_said("Did you fall?", 0)
    assert st.repeats("did you fall")
    st.add_heard(Heard(False, "", "no_response"))
    assert not st.repeats("Did you fall?")


def test_agent_cannot_repeat_a_question_without_new_fact():
    io = FakeIO(answers=[("ok", "I'm fine")], visuals=[("uncertain", "low")])
    q = "Please stay still, I am checking."           # a statement: no listening, so no new fact
    llm = ScriptLLM([step("speak", text=q), step("speak", text=q)], default=step("call_emergency_line"))
    asyncio.run(harness.run_incident(alert(), io, llm=llm, store=mem_store(), resident_id="margaret", clock=io.clock))
    assert io.said.count(q) == 1


def test_profiles_are_fictional_and_have_no_phone_number():
    p = get_profile("margaret")
    assert p["age"] == 87 and p["lives_alone"] and "osteoporosis" in p["conditions"]
    assert "87" in short_profile(p)
    assert "error" in get_profile("nobody")
    import re
    text = RESIDENTS_TEXT()
    assert not re.search(r"\d{6,}", text) and "+" not in text      # no phone number in the profiles


def test_notes_pending_until_approved_and_at_most_five():
    s = mem_store()
    n = memory.write_note(s, "margaret", "Rests on the sofa after lunch " + "word " * 40, "inc-1")
    assert n["status"] == "pending" and len(n["text"].split()) == 25
    assert memory.recall_notes(s, "margaret") == []
    memory.approve(s, n["note_id"])
    assert memory.recall_notes(s, "margaret")[0].startswith("Rests on the sofa")
    for i in range(7):
        memory.approve(s, memory.write_note(s, "margaret", f"note {i}")["note_id"])
    assert len(memory.recall_notes(s, "margaret")) == 5
    r = memory.write_note(s, "henri", "Gardens after lunch")
    memory.reject(s, r["note_id"])
    assert memory.recall_notes(s, "henri") == []


def test_demo_note_is_seeded_once():
    s = mem_store()
    memory.seed_demo_notes(s)
    memory.seed_demo_notes(s)
    assert memory.recall_notes(s, "margaret") == ["Wears a hearing aid: speak slowly."]


def test_store_logs_the_incident_and_its_events_and_replays_them():
    s = mem_store()
    io = FakeIO(answers=[("needs_help", "help me")])

    async def go():
        bus.attach(asyncio.get_running_loop())
        return await harness.run_incident(alert("inc-store"), io, llm=ScriptLLM(), store=s,
                                          resident_id="margaret", clock=io.clock)
    out = asyncio.run(go())
    inc = s.incident("inc-store")
    assert inc["outcome"] == out.kind == "emergency_called" and inc["forced_by_guardrail"] == 1
    types = [e["type"] for e in s.events("inc-store")]
    assert "agent_step" in types and "guardrail" in types
    q = bus.subscribe()
    n = s.replay("inc-store")
    assert n == len(types) and q.qsize() == n
    bus.unsubscribe(q)
