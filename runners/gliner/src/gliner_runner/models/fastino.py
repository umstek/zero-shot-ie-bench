"""GLiNER2.5 — Fastino's multi-task extractor line (the gliner2 package).

Serves the four local checkpoints (catalog/models/fastino/gliner2.5-*.yaml,
all `runner: gliner` deployments):
  - gliner2.5-small.local   -> fastino/gliner2.5-small-v1 (74M)
  - gliner2.5-base.local    -> fastino/gliner2.5-base-v1 (194M)
  - gliner2.5-multi.local   -> fastino/gliner2.5-multi-v1 (287M, multilingual)
  - gliner2.5-decide.local  -> fastino/GLiNER2.5-Decide (340M)

Tracks: classify + ner + relation, one call per question at the package's default
thresholds unless params.threshold is supplied.

Answers are validated rather than coerced: a malformed response, or a span
whose offsets do not slice the input to exactly the reported text, raises
and becomes that item's error.
"""

from __future__ import annotations

import os
from typing import Any

from gliner_runner.models._common import as_text, label_keys

# classify_text wants a task name; a fixed neutral one keeps the prompt the
# same for every question.
CLASSIFY_TASK = "label"

# Weights live here after the first load; tests stub entries in this dict
# instead of touching the network. Never populated at import time.
_LOADED: dict[str, Any] = {}


def load(repo: str) -> Any:
    """Load one GLiNER2.5 checkpoint (CPU, or GLINER_DEVICE) from an HF repo id or a local
    directory. A repo id downloads into the HF cache on first use — never at
    import, never in tests without weights."""
    if repo not in _LOADED:
        from gliner2 import AutoExtractor

        _LOADED[repo] = AutoExtractor.from_pretrained(
            repo, map_location=os.environ.get("GLINER_DEVICE", "cpu"))
    return _LOADED[repo]


def _options(params: dict[str, Any]) -> dict[str, float]:
    if "threshold" not in params:
        return {}
    value = params["threshold"]
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("threshold must be a number in [0, 1]")
    return {"threshold": float(value)}


def run_classify(model: Any, input_: Any, question: dict[str, Any],
                 params: dict[str, Any]) -> tuple[str, None]:
    """Single-label classification over the bare label keys (descriptions
    are never shown to the model). The API returns no score."""
    labels = label_keys(question)
    text = as_text(input_, "gliner2 classify")  # validated before any model call
    out = model.classify_text(text, {CLASSIFY_TASK: labels}, **_options(params))
    label = out.get(CLASSIFY_TASK) if isinstance(out, dict) else None
    if not isinstance(label, str) or label not in labels:
        raise ValueError(f"gliner2 classify returned a malformed answer: {out!r}")
    return label, None


def _span(text: str, label: str, entity: Any) -> tuple[int, int, str]:
    """One entity as (start, end, label), its offsets checked against the
    input (Unicode code points, end exclusive)."""
    if not isinstance(entity, dict):
        raise ValueError(f"gliner2 NER returned a malformed entity: {entity!r}")
    start, end = entity.get("start"), entity.get("end")
    # type() rather than isinstance(): bool is an int subclass
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f"gliner2 NER returned invalid offsets: {entity!r}")
    if text[start:end] != entity.get("text"):
        raise ValueError(f"gliner2 NER offsets do not match the entity text: {entity!r}")
    return start, end, label


def run_ner(model: Any, input_: Any, question: dict[str, Any],
            params: dict[str, Any]) -> tuple[list[tuple[int, int, str]], None]:
    """Zero-shot entity spans: sorted, deduped (start, end, label) tuples."""
    labels = question.get("labels")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError("gliner2 NER expects `question.labels` as a list of strings")
    text = as_text(input_, "gliner2 NER")  # validated before any model call
    out = model.extract_entities(text, labels, include_spans=True, **_options(params))
    entities = out.get("entities") if isinstance(out, dict) else None
    if not isinstance(entities, dict):
        raise ValueError(f"gliner2 NER returned a malformed answer: {out!r}")
    spans: set[tuple[int, int, str]] = set()
    for label, found in entities.items():
        if label not in labels or not isinstance(found, list):
            raise ValueError(f"gliner2 NER returned a malformed group: {label!r}: {found!r}")
        spans.update(_span(text, label, entity) for entity in found)
    return sorted(spans), None


def run_relation(model: Any, input_: Any, question: dict[str, Any],
                 params: dict[str, Any]) -> tuple[list[dict[str, str]], None]:
    """Every pair of names for each relation, as {head, relation, tail} rows. The
    descriptions say which name comes first, so they are sent when given."""
    labels = question.get("relation_labels")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError("gliner2 relations expect `question.relation_labels` as a list of strings")
    text = as_text(input_, "gliner2 relations")  # validated before any model call
    told = question.get("descriptions") or {}
    asked = {label: told.get(label, label) for label in labels}
    out = model.extract_relations(text, asked, **_options(params))
    found = out.get("relation_extraction") if isinstance(out, dict) else None
    if not isinstance(found, dict):
        raise ValueError(f"gliner2 relations returned a malformed answer: {out!r}")
    rows = []
    for label, pairs in found.items():
        if label not in labels or not isinstance(pairs, list):
            raise ValueError(f"gliner2 relations returned a malformed group: {label!r}: {pairs!r}")
        for pair in pairs:
            if len(pair) != 2 or not all(isinstance(name, str) and name for name in pair):
                raise ValueError(f"gliner2 relations returned a malformed pair: {pair!r}")
            rows.append({"head": pair[0], "relation": label, "tail": pair[1]})
    return rows, None
