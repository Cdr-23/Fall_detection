"""Tests never depend on the local project2/.env (the demo Mac sets VOICE_CLOSE=1 there)."""
import pytest


@pytest.fixture(autouse=True)
def _demo_options_off(monkeypatch):
    from fallagent.agent import harness
    monkeypatch.setattr(harness, "VOICE_CLOSE", False)
    monkeypatch.setattr(harness, "SETTLE_MAX_S", 0.0)
