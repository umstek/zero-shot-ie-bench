"""A relation question from a suite reaches each model in the form it needs."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from gliner_runner import models
from gliner_runner.server import app

QUESTION = {"type": "relation-labels", "options": ["employer", "founded by"],
            "criteria": {"employer": "a person works for a company"},
            "entity_labels": ["person", "company"]}


def ask(model_id, question=QUESTION):
    item = {"item_id": "a", "input": {"text": "Ada works for Acme."}, "question": question}
    out = TestClient(app).post("/v1/relation", json={"model_id": model_id, "items": [item]})
    assert out.status_code == 200
    return out.json()["results"][0]


def test_gliner25_gets_the_descriptions_and_returns_rows(monkeypatch):
    seen = {}

    def extract_relations(text, asked):
        seen.update(asked)
        return {"relation_extraction": {"employer": [("Ada", "Acme")], "founded by": []}}

    monkeypatch.setattr(models.fastino, "load",
                        lambda repo: SimpleNamespace(extract_relations=extract_relations))
    row = ask("fastino/gliner2.5-base")
    assert row["error"] is None
    assert row["prediction"] == [{"head": "Ada", "relation": "employer", "tail": "Acme"}]
    assert seen == {"employer": "a person works for a company", "founded by": "founded by"}


@pytest.mark.parametrize("answer", [None, {}, {"relation_extraction": {"other": []}},
                                    {"relation_extraction": {"employer": [("Ada",)]}}])
def test_a_malformed_answer_is_an_error(monkeypatch, answer):
    model = SimpleNamespace(extract_relations=lambda *a: answer)
    monkeypatch.setattr(models.fastino, "load", lambda repo: model)
    row = ask("fastino/gliner2.5-base")
    assert row["prediction"] is None and row["error"]


def test_relex_gets_both_label_lists(monkeypatch):
    def inference(texts, labels, relations, **_):
        assert labels == ["person", "company"] and relations == ["employer", "founded by"]
        return None, [[{"relation": "employer", "score": 0.9,
                        "head": {"text": "Ada", "type": "person"},
                        "tail": {"text": "Acme", "type": "company"}}]]

    monkeypatch.setattr(models.gliner_relex, "load",
                        lambda repo: SimpleNamespace(inference=inference))
    row = ask("knowledgator/gliner-relex")
    assert row["error"] is None and row["prediction"][0]["tail"] == "Acme"


def test_a_model_without_relations_says_so():
    assert "does not find relations" in ask("knowledgator/gliclass-base")["error"]
