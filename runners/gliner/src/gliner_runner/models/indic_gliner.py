"""Indic GLiNER — AltSlate's GLiNER for 11 Indian languages and English.

Serves indic-gliner-base.local -> altslate/indic-gliner-base (318M). Classic
gliner package, NER only, threshold 0.5 (the package default and the card's).
Its Indic word splitter comes from indic-nlp-library.
"""

from __future__ import annotations

import os
from typing import Any

from gliner_runner.models._common import as_text, checked_spans, ner_labels

THRESHOLD = 0.5

# Weights live here after the first load; tests stub entries in this dict.
_LOADED: dict[str, Any] = {}


def load(repo: str) -> Any:
    """Load the checkpoint (fp32, CPU or GLINER_DEVICE); downloads on first use."""
    if repo not in _LOADED:
        from gliner import GLiNER

        _LOADED[repo] = GLiNER.from_pretrained(repo).to(
            os.environ.get("GLINER_DEVICE", "cpu")).eval()
    return _LOADED[repo]


def run_ner(model: Any, input_: Any, question: dict[str, Any],
            params: dict[str, Any]) -> tuple[list[tuple[int, int, str]], None]:
    """Zero-shot entity spans: sorted, deduped (start, end, label) tuples."""
    labels = ner_labels(question, "indic gliner NER")
    text = as_text(input_, "indic gliner NER")
    found = model.predict_entities(text, labels, threshold=float(params.get("threshold", THRESHOLD)))
    return checked_spans(text, labels, found), None
