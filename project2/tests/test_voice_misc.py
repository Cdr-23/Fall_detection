"""B8 helpers and the B10 decision rule (the trained model itself is checked in eval_classifier.py)."""
import numpy as np
import pytest

from fallagent.voice import classifier, tts


def test_wav_round_trip():
    a = np.sin(np.linspace(0, 100, 24000)).astype(np.float32) * 0.5
    b, sr = tts.from_wav(tts.to_wav(a))
    assert sr == 24000 and len(b) == len(a) and np.abs(a - b).max() < 1e-3


def test_resample_length():
    assert len(tts._resample(np.zeros(24000, np.float32), 24000, 48000)) == 48000


def test_decision_rule_prefers_escalation():
    assert classifier.decide({"ok": 0.65, "needs_help": 0.30, "confused": 0.05}) == "needs_help"
    assert classifier.decide({"ok": 0.70, "needs_help": 0.29, "confused": 0.01}) == "ok"
    assert classifier.decide({"ok": 0.20, "needs_help": 0.10, "confused": 0.70}) == "confused"
    assert classifier.decide({"ok": 0.90, "needs_help": 0.05, "confused": 0.05}, "Yes.") == "confused"
    assert classifier.decide({"ok": 0.60, "needs_help": 0.35, "confused": 0.05}, "Help!") == "needs_help"
    assert classifier.decide({"ok": 0.90, "needs_help": 0.05, "confused": 0.05}, "I'm fine") == "ok"


@pytest.mark.skipif(not classifier.is_available(), reason="classifier not trained on this machine")
def test_trained_classifier_is_fast_and_valid():
    import time
    classifier.classify("warm up")
    t0 = time.perf_counter()
    cls, probs = classifier.classify("I can't get up, my hip hurts")
    assert cls in classifier.LABELS and abs(sum(probs.values()) - 1) < 1e-3
    assert time.perf_counter() - t0 < 0.05


@pytest.mark.skipif(not classifier.is_available(), reason="classifier not trained on this machine")
def test_trained_classifier_on_development_sentences():
    """data/responses_dev.csv: the checks used while building the classifier (not the test set)."""
    import csv
    from fallagent.config import DATA
    rows = list(csv.DictReader(open(DATA / "responses_dev.csv", encoding="utf-8")))
    preds = [classifier.classify(r["text"])[0] for r in rows]
    assert not [r["text"] for r, p in zip(rows, preds) if r["label"] == "needs_help" and p == "ok"]
    assert sum(p == r["label"] for r, p in zip(rows, preds)) >= 0.9 * len(rows)
