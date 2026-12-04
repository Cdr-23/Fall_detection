"""B7: the visual check never blocks and never answers not_fall on an error."""
import numpy as np

from fallagent.perception import visual
from fallagent.perception.pose import encode_jpeg


class _Boom:
    def chat(self, **kw):
        raise TimeoutError("slow")


class _Bad:
    def chat(self, **kw):
        return {"message": {"content": '{"verdict": "not_a_fall", "confidence": "high", "reason": "x"}'}}


class _Good:
    def chat(self, **kw):
        assert len(kw["messages"][0]["images"]) == 1          # one 2x2 grid
        return {"message": {"content": '{"verdict": "not_fall", "confidence": "medium", "reason": "sitting on a sofa"}'}}


def _frames():
    img = np.full((240, 320, 3), 128, np.uint8)
    return [encode_jpeg(img)] * 4


def test_errors_and_invalid_answers_give_uncertain(monkeypatch):
    for fake in (_Boom(), _Bad()):
        monkeypatch.setattr(visual, "_client", fake)
        r = visual.verify(_frames(), "raw")
        assert r.verdict == "uncertain" and r.confidence == "low"
    assert visual.verify([], "raw").verdict == "uncertain"


def test_valid_answer_and_variants(monkeypatch):
    monkeypatch.setattr(visual, "_client", _Good())
    for v in ("raw", "blur"):
        r = visual.verify(_frames(), v)
        assert r.verdict == "not_fall" and r.variant == v
    rows = [{"person": 0}] * 4
    assert visual.verify(_frames(), "skeleton", pose_rows=rows).verdict == "not_fall"
