"""Shared helpers for the model modules (no model imports here)."""

from __future__ import annotations

from typing import Any


def as_text(value: Any, kind: str) -> str:
    """Coerce a request input to the plain string the encoders want.

    `input` is untyped on the wire (any JSON); every extractor here works
    on raw text, so anything else is a caller bug and gets a clear error.
    """
    if isinstance(value, str):
        return value
    raise ValueError(f"{kind} expects a text string as `input`, got {type(value).__name__}")


def label_keys(question: dict[str, Any]) -> list[str]:
    """The label names a classification call should use.

    The benches pass label DESCRIPTIONS as a dict ({label: description}) and
    the legacy engines scored the bare keys only (bench_spectrum.py builds
    `list(SENTIMENT_LABELS)` — descriptions are never shown to these
    encoders). A plain list passes through unchanged.
    """
    labels = question.get("labels")
    if isinstance(labels, dict):
        return list(labels)
    if isinstance(labels, list) and all(isinstance(label, str) for label in labels):
        return list(labels)
    raise ValueError("`question.labels` must be a list of strings or a {label: description} dict")


def input_text(value: Any, kind: str) -> str:
    """The text of a decision item: a bare string or the suites' {"text": ...}."""
    return as_text(value.get("text") if isinstance(value, dict) else value, kind)


def ner_labels(question: dict[str, Any], kind: str) -> list[str]:
    """The entity types an NER call should look for."""
    labels = question.get("labels")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError(f"{kind} expects `question.labels` as a list of strings")
    return list(labels)


def checked_spans(text: str, labels: list[str], entities: Any) -> list[tuple[int, int, str]]:
    """Sorted, deduped (start, end, label) tuples. An entity whose label was
    not asked for, or whose offsets do not slice out its own text, raises."""
    spans: set[tuple[int, int, str]] = set()
    for e in entities:
        start, end, label = int(e["start"]), int(e["end"]), e["label"]
        if label not in labels or not 0 <= start < end <= len(text) or text[start:end] != e["text"]:
            raise ValueError(f"malformed entity: {e!r}")
        spans.add((start, end, label))
    return sorted(spans)
