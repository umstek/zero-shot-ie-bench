"""Otter — zero-shot span extraction for 100+ languages (mmBERT).

Serves otter-cross-mmbert.local -> whoisjones/otter-cross-mmbert (309M). NER
only, at the threshold the checkpoint was calibrated to (0.5). The model code
ships with the weights, so the revision is pinned to the one we read.
"""

from __future__ import annotations

import os
from typing import Any

from gliner_runner.models._common import as_text, checked_spans, ner_labels

REVISIONS = {"whoisjones/otter-cross-mmbert": "8729188e4f5fc7948d0e9dfd7d7e6d36c2e7270d"}

# Weights live here after the first load; tests stub entries in this dict.
_LOADED: dict[str, Any] = {}


def load(repo: str) -> Any:
    """Load the checkpoint (fp32, CPU or GLINER_DEVICE); downloads on first use."""
    if repo not in _LOADED:
        from transformers import AutoModel

        _LOADED[repo] = AutoModel.from_pretrained(
            repo, revision=REVISIONS[repo], trust_remote_code=True).to(
            os.environ.get("GLINER_DEVICE", "cpu")).eval()
    return _LOADED[repo]


def run_ner(model: Any, input_: Any, question: dict[str, Any],
            params: dict[str, Any]) -> tuple[list[tuple[int, int, str]], None]:
    """Zero-shot entity spans: sorted, deduped (start, end, label) tuples."""
    labels = ner_labels(question, "otter NER")
    text = as_text(input_, "otter NER")
    return checked_spans(text, labels, model.predict(text, labels=labels,
                                                     threshold=params.get("threshold"))), None
