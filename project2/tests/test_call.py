"""B24: the emergency call never dials a real emergency number, and never raises once a message is sent."""
import pytest

from fallagent.voice import call

ALLOWED = ["+1 555 010 0199"]      # fictitious number used only in tests


@pytest.fixture(autouse=True)
def no_real_side_effects(monkeypatch):
    """Nothing in these tests may reach Messages, FaceTime or the speakers."""
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)

        class R:
            returncode, stdout, stderr = 0, "clicked", ""
        return R()

    monkeypatch.setattr(call, "_run", fake_run)
    monkeypatch.setattr(call, "_sleep", lambda s: None)
    monkeypatch.setattr(call, "_speak", lambda text: calls.append(["speak", text]))
    monkeypatch.setattr(call, "_prepare", lambda text: None)
    monkeypatch.delenv("CALL_DRY_RUN", raising=False)
    return calls


@pytest.mark.parametrize("n", ["112", "911", "15", "17", "18", "114", "115", "116117", "999", "000",
                               "+112", "0112", "1 1 2", "123456", "+33 6 12"])
def test_emergency_and_short_numbers_refused_even_if_allow_listed(n, no_real_side_effects):
    with pytest.raises(call.RefusedNumber):
        call.check_number(n, [n])
    with pytest.raises(call.RefusedNumber):
        call.call_emergency_line("test", allowed=[n])
    assert no_real_side_effects == []          # nothing sent, nothing dialled


def test_number_not_in_allow_list_refused():
    with pytest.raises(call.RefusedNumber):
        call.check_number("+1 555 010 0100", ALLOWED)
    with pytest.raises(call.RefusedNumber):
        call.demo_target([])


def test_only_first_allowed_number_is_called(no_real_side_effects):
    out = call.call_emergency_line("Margaret, 87, has fallen.", allowed=ALLOWED + ["+1 555 010 0177"])
    assert out == {"message": "sent", "call": "placed"}
    flat = [" ".join(map(str, c)) for c in no_real_side_effects]
    assert any("+15550100199" in c and "DEMO" in c for c in flat)          # message, with DEMO
    assert any(c.startswith("open facetime-audio://+15550100199") for c in flat)
    assert not any("0177" in c for c in flat)
    spoken = [c for c in no_real_side_effects if c[0] == "speak"]
    assert len(spoken) == call.CALL_READS and all(s[1].startswith("Emergency alert, demo.") for s in spoken)


def test_failed_call_does_not_raise(monkeypatch):
    def failing_run(cmd, **kw):
        class R:
            returncode = 0 if "Messages" in " ".join(map(str, cmd)) else 1
            stdout, stderr = "", "no FaceTime"
        return R()
    monkeypatch.setattr(call, "_run", failing_run)
    out = call.call_emergency_line("test", allowed=ALLOWED)
    assert out["message"] == "sent" and out["call"] == "failed"


def test_texts_start_with_demo():
    assert call.message_text("x").startswith("DEMO")
    assert call.spoken_text("Margaret fell.").startswith("Emergency alert, demo.")
    assert call.spoken_text("Emergency alert, demo. Margaret fell.").count("demo") == 1


def test_input_switched_to_blackhole_and_restored(monkeypatch, no_real_side_effects):
    monkeypatch.setattr(call.shutil, "which", lambda name: "/fake/" + name)

    def fake_run(cmd, **kw):
        no_real_side_effects.append(cmd)

        class R:
            returncode, stderr = 0, ""
            stdout = "MacBook Pro Microphone" if cmd[-1] == "-c" else ""
        return R()
    monkeypatch.setattr(call, "_run", fake_run)
    monkeypatch.setattr(call, "_macos_major", lambda: 27)
    out = call.call_emergency_line("test", allowed=ALLOWED)
    assert out["call"] == "placed"
    switches = [c[-1] for c in no_real_side_effects if c[0].endswith("SwitchAudioSource") and "-s" in c]
    assert switches == [call.SPEAK_DEVICE, "MacBook Pro Microphone"]        # BlackHole, then restored
    assert not any("System Events" in " ".join(map(str, c)) for c in no_real_side_effects)  # no click on 26+
