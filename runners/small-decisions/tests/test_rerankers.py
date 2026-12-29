"""The rerankers and JevK5-Lite with the engines stubbed: what each one is asked,
and how its scores become an answer."""

from __future__ import annotations

from typing import Any

import pytest

from small_decisions.models import jevk5_lite, predict, rerankers

QUESTION = {"type": "choice", "options": ["a", "b"], "instructions": "Which?",
            "criteria": {"a": "first", "b": "second"}}
ITEM = {"input": {"text": "Köln."}, "question": QUESTION}
BARE = {"input": {"text": "Köln."}, "question": {"type": "choice", "options": ["a", "b"]}}


@pytest.mark.parametrize("model_id", rerankers.MODEL_IDS)
def test_a_reranker_ranks_described_options_and_answers_with_the_name(monkeypatch, model_id):
    asked: list[Any] = []

    def score(query: str, documents: list[str]) -> list[float]:
        asked.append((query, documents))
        return [-3.0, 0.0]

    monkeypatch.setitem(rerankers._ENGINE, model_id, score)
    out = predict(model_id, ITEM)
    assert out["prediction"] == "b" and out["prob"] == pytest.approx(0.9526, abs=1e-4)
    predict(model_id, BARE)
    assert asked == [("Köln.", ["a: first", "b: second"]), ("Köln.", ["a", "b"])]


@pytest.mark.parametrize("scores", [[1.0], [float("nan"), 1.0]])
def test_unusable_scores_raise(monkeypatch, scores):
    model_id = rerankers.MODEL_IDS[0]
    monkeypatch.setitem(rerankers._ENGINE, model_id, lambda _q, _d: scores)
    with pytest.raises(ValueError, match="unusable scores"):
        predict(model_id, ITEM)


def test_jevk5_lite_gets_the_question_as_its_task(monkeypatch):
    class Stub:
        asked: Any = None

        def classify(self, text, tasks):
            self.asked = (text, tasks)
            (task, labels), = tasks.items()
            return {task: {"labels": [labels[1]], "probabilities": {labels[0]: 0.2, labels[1]: 0.8}}}

    engine = Stub()
    monkeypatch.setattr(jevk5_lite, "_ENGINE", [engine])
    assert predict(jevk5_lite.MODEL_ID, ITEM) == {"prediction": "b", "prob": 0.8}
    assert engine.asked == ("Köln.", {"Which?": ["a: first", "b: second"]})
    assert predict(jevk5_lite.MODEL_ID, BARE)["prediction"] == "b"
