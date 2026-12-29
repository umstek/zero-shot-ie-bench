"""Vela, mGLiNERx and GLiClass v4 with the engines stubbed: routing between decisions and
entity spans, and the checks on what comes back."""

from __future__ import annotations

from typing import Any

import pytest

from small_decisions.models import gliclass_v4, mglinerx, predict, vela

TEXT = "Ana lives in Köln."
NER = {"input": {"text": TEXT}, "question": {"type": "ner-labels", "options": ["person", "city"]}}
SPANS = [{"start": 13, "end": 17, "text": "Köln", "label": "city", "score": 0.9},
         {"start": 0, "end": 3, "text": "Ana", "label": "person", "score": 0.8}]


class StubVela:
    def __init__(self, answer: Any):
        self.answer: Any = answer
        self.asked: Any = None

    def system_one(self, state, questions):
        self.asked = (state, questions["q"])
        return {"answers": {"q": self.answer}}


@pytest.mark.parametrize("model_id", vela.MODEL_IDS)
def test_vela_answers_choices_and_spans(monkeypatch, model_id):
    engine = StubVela({"type": "choice", "choice": "b", "probabilities": {"a": 0.1, "b": 0.9}})
    monkeypatch.setitem(vela._ENGINE, model_id, engine)
    question = {"type": "choice", "options": ["a", "b"], "instructions": "Which?",
                "criteria": {"a": "first", "b": "second"}}
    assert predict(model_id, {"input": {"text": TEXT}, "question": question}) == {
        "prediction": "b", "prob": 0.9}
    assert engine.asked == (TEXT, {"type": "choice", "instructions": "Which?",
                                   "criteria": {"a": "first", "b": "second"}})
    engine.answer = {"type": "span", "spans": SPANS}
    assert predict(model_id, NER)["prediction"] == [(0, 3, "person"), (13, 17, "city")]
    assert engine.asked[1]["criteria"] == {"person": None, "city": None}
    engine.answer = {"type": "span", "error": "invalid_question"}
    assert predict(model_id, NER)["prediction"] is None


def test_mglinerx_answers_entities_only(monkeypatch):
    class Stub:
        spans = SPANS

        def predict_entities(self, text, labels):
            assert (text, labels) == (TEXT, ["person", "city"])
            return self.spans

    engine = Stub()
    monkeypatch.setattr(mglinerx, "_ENGINE", [engine])
    assert predict(mglinerx.MODEL_ID, NER)["prediction"] == [(0, 3, "person"), (13, 17, "city")]
    engine.spans = [{**SPANS[0], "end": 16}]
    with pytest.raises(ValueError, match="malformed entity"):
        predict(mglinerx.MODEL_ID, NER)
    with pytest.raises(ValueError, match="entity questions only"):
        predict(mglinerx.MODEL_ID, {"input": TEXT, "question": {"type": "choice", "options": ["a", "b"]}})


def test_gliclass_v4_sees_the_question_and_descriptions(monkeypatch):
    calls = []

    def pipe(text, labels, prompt, threshold):
        calls.append((text, labels, prompt))
        return [[{"label": labels[0], "score": 0.2}, {"label": labels[1], "score": 0.8}]]

    monkeypatch.setattr(gliclass_v4, "_ENGINE", [pipe])
    question = {"type": "choice", "options": ["a", "b"], "instructions": "Which?",
                "criteria": {"a": "first, or best", "b": "second"}}
    item = {"input": {"text": TEXT}, "question": question}
    assert predict(gliclass_v4.MODEL_ID, item) == {"prediction": "b", "prob": 0.8}
    predict(gliclass_v4.MODEL_ID, {**item, "question": {"type": "choice", "options": ["a", "b"]}})
    assert calls[0] == (TEXT, ["first, or best", "second"], "Which?")
    assert calls[1][1] == ["a", "b"]
    with pytest.raises(ValueError, match="choice questions only"):
        predict(gliclass_v4.MODEL_ID, {"input": TEXT, "question": {"type": "noul"}})
