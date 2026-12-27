"""The island with its weights stubbed."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gliner_moe_runner import models
from gliner_moe_runner.server import app

TEXT = "නිමල් මහනුවර ජීවත් වෙයි."
LABELS = ["person", "city"]
CITY = TEXT.index("මහනුවර")


class Stub:
    entities = [{"start": CITY, "end": CITY + 6, "text": "මහනුවර", "label": "city", "score": 0.9}]

    def predict_entities(self, text, labels, threshold):
        assert (text, labels, threshold) == (TEXT, LABELS, 0.2)
        return self.entities


def test_spans_round_trip_through_the_protocol(monkeypatch):
    monkeypatch.setattr(models, "_ENGINE", [Stub()])
    client = TestClient(app)
    assert client.get("/info").json()["models"] == models.MODELS
    body = client.post("/v1/ner", json={"model_id": models.MODEL_ID, "items": [
        {"item_id": "a", "input": {"text": TEXT}, "question": {"type": "ner-labels", "options": LABELS}},
    ]}).json()
    assert body["results"][0]["prediction"] == [[CITY, CITY + 6, "city"]]


def test_bad_offsets_and_other_questions_are_refused(monkeypatch):
    stub = Stub()
    stub.entities = [{**Stub.entities[0], "end": CITY + 5}]
    monkeypatch.setattr(models, "_ENGINE", [stub])
    item = {"input": {"text": TEXT}, "question": {"type": "ner-labels", "options": LABELS}}
    with pytest.raises(ValueError, match="malformed entity"):
        models.predict(models.MODEL_ID, item)
    with pytest.raises(ValueError, match="entity questions only"):
        models.predict(models.MODEL_ID, {**item, "question": {"type": "choice", "options": LABELS}})
