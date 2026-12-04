"""B10 - Response classifier, inference side (project2/CLAUDE.md section 5.2).

classify(text) -> (cls, probs) with cls in {"ok", "needs_help", "confused"}; "no_response" is
decided upstream by the VAD (stt.py). Model: all-MiniLM-L6-v2 fully fine-tuned by
training/train_classifier.py, weights in project2/models/response_cls/ (ignored by git).

Decision rule, fixed before any test: "needs_help" as soon as p(needs_help) >= 0.30 (we prefer
to escalate); otherwise an answer of fewer than 2 words is "confused" (a bare "yes" does not say
the person is fine); otherwise the most probable class. The same rule holds for spoken answers
(stt.py) and typed ones (console, Replay).
"""
import json
import threading
from pathlib import Path

import numpy as np

from ..config import MODELS

MODEL_DIR = MODELS / "response_cls"
LABELS = ("ok", "needs_help", "confused")
NEEDS_HELP_THRESHOLD = 0.30
MAX_LEN = 64

_model = None
_tok = None
_lock = threading.Lock()


def n_words(text: str) -> int:
    return sum(1 for w in text.replace("...", " ").split() if any(ch.isalnum() for ch in w))


def decide(probs: dict[str, float], text: str | None = None) -> str:
    """The fixed decision rule, shared by every model we compare (fine-tuned, baselines)."""
    if probs.get("needs_help", 0.0) >= NEEDS_HELP_THRESHOLD:
        return "needs_help"
    if text is not None and n_words(text) < 2:
        return "confused"
    return max(LABELS, key=lambda c: probs.get(c, 0.0))


def is_available(model_dir: Path = MODEL_DIR) -> bool:
    return (Path(model_dir) / "config.json").exists()


def load(model_dir: Path = MODEL_DIR):
    """Load the fine-tuned model once (CPU: < 50 ms per sentence, no need for the GPU)."""
    global _model, _tok
    with _lock:
        if _model is None:
            if not is_available(model_dir):
                raise FileNotFoundError(
                    f"no trained classifier in {model_dir}; run: python project2/training/train_classifier.py")
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            _tok = AutoTokenizer.from_pretrained(model_dir)
            _model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
            labels = tuple(_model.config.id2label[i] for i in range(_model.config.num_labels))
            if labels != LABELS:
                raise ValueError(f"model labels {labels} differ from {LABELS}")
    return _model, _tok


def predict_proba(texts: list[str], model_dir: Path = MODEL_DIR) -> np.ndarray:
    """(N, 3) probabilities in the order of LABELS."""
    import torch
    model, tok = load(model_dir)
    with torch.no_grad():
        enc = tok(list(texts), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        return torch.softmax(model(**enc).logits, dim=-1).numpy()


def classify(text: str) -> tuple[str, dict[str, float]]:
    """One transcript -> (class, probabilities)."""
    p = predict_proba([text])[0]
    probs = {c: round(float(v), 4) for c, v in zip(LABELS, p)}
    return decide(probs, text), probs


if __name__ == "__main__":
    import sys
    import time
    load()
    for t in sys.argv[1:] or ["I'm fine, just resting", "I can't get up", "what? who is this?"]:
        t0 = time.perf_counter()
        c, p = classify(t)
        print(f"{c:10s} {json.dumps(p)}  {1000 * (time.perf_counter() - t0):.0f} ms  <- {t!r}")
