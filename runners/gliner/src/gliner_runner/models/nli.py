"""Zero-shot classification with an entailment model (transformers pipeline).

Serves classify-500m.local -> minimodels-ai/classify-500m (568M, XLM-R).

An entailment model scores "text entails hypothesis" once per option, so it
has no place for a question. The hypothesis is the pipeline's own default
template around the option, written "name: description" when a description
is given. The template is fixed for every question, never tuned.
"""

from __future__ import annotations

import os
from typing import Any

from gliner_runner.models._common import input_text

TEMPLATE = "This example is {}."

# Weights live here after the first load; tests stub entries in this dict.
_LOADED: dict[str, Any] = {}


def load(repo: str) -> Any:
    """Build the pipeline (fp32, CPU or GLINER_DEVICE); downloads on first use."""
    if repo not in _LOADED:
        import torch
        from transformers import pipeline

        _LOADED[repo] = pipeline("zero-shot-classification", model=repo, dtype=torch.float32,
                                 device=os.environ.get("GLINER_DEVICE", "cpu"))
    return _LOADED[repo]


def run_decision(model: Any, input_: Any, question: dict[str, Any],
                 params: dict[str, Any]) -> tuple[str, float]:
    """One choice question -> (option, its share of the entailment softmax)."""
    criteria = question.get("criteria")
    if question.get("type") != "choice" or not isinstance(criteria, dict) or len(criteria) < 2:
        raise ValueError("the entailment classifier needs a choice question with two or more options")
    shown = {f"{name}: {text}" if text else name: name for name, text in criteria.items()}
    # A list keeps the options whole: a string would be split at its commas.
    out = model(input_text(input_, "nli"), candidate_labels=list(shown),
                hypothesis_template=TEMPLATE, multi_label=False)
    return shown[out["labels"][0]], float(out["scores"][0])
