"""The entailment classifier, Indic GLiNER and Otter, with the
weights stubbed: what each model is shown, and how its answer is read."""

from __future__ import annotations

from typing import Any

import pytest

from gliner_runner.models import indic_gliner, nli, otter, predict

TEXT = "Ana lives in Köln 🙂 now."
CHOICE = {
    "type": "choice", "options": ["positive", "negative"], "instructions": "Which one?",
    "criteria": {"positive": "It is good, overall", "negative": "It is bad"},
}


class Recorder:
    """Stands in for a loaded model: records one call, returns a fixed answer."""

    def __init__(self, answer: Any):
        self.answer, self.calls = answer, []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self.answer

    predict_entities = predict = __call__


def ask(model_id: str, question: dict[str, Any]) -> dict[str, Any]:
    return predict(model_id, {"input": {"text": TEXT, "images": []}, "question": question})


def test_nli_keeps_options_with_commas_whole(monkeypatch):
    model = Recorder({"labels": ["positive: It is good, overall", "negative: It is bad"],
                      "scores": [0.7, 0.3]})
    monkeypatch.setitem(nli._LOADED, "minimodels-ai/classify-500m", model)
    assert ask("minimodels-ai/classify-500m", CHOICE)["prediction"] == "positive"
    assert model.calls[0][1]["candidate_labels"] == [
        "positive: It is good, overall", "negative: It is bad"]


@pytest.mark.parametrize(("model_id", "module", "repo"), [
    ("altslate/indic-gliner-base", indic_gliner, "altslate/indic-gliner-base"),
    ("whoisjones/otter-cross-mmbert", otter, "whoisjones/otter-cross-mmbert"),
])
def test_ner_spans_are_checked_against_the_text(monkeypatch, model_id, module, repo):
    ner = {"type": "ner-labels", "options": ["person", "city"]}
    good = [{"start": 13, "end": 17, "text": "Köln", "label": "city", "score": 0.9},
            {"start": 0, "end": 3, "text": "Ana", "label": "person", "score": 0.9}]
    monkeypatch.setitem(module._LOADED, repo, Recorder(good))
    assert ask(model_id, ner)["prediction"] == [(0, 3, "person"), (13, 17, "city")]
    for bad in ({**good[0], "start": 12}, {**good[0], "label": "planet"}):
        monkeypatch.setitem(module._LOADED, repo, Recorder([bad]))
        result = ask(model_id, ner)
        assert result["prediction"] is None and "malformed entity" in result["error"]
