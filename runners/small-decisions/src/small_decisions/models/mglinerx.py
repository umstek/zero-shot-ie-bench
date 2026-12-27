"""mGLiNERx — Patronus Studio's multilingual NER (mmBERT-small, 135M).

Serves mglinerx.local -> patronus-studio/mGLiNERx with all ten specialist
heads on, as the card's quickstart does, at the default threshold of 0.5.
NER only. It subclasses the gliner package but needs transformers 5, which
is why it lives here and not in the gliner island. The code ships with the
weights, so the revision is pinned to the one we read.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from . import _base, _systemone

REPO = "patronus-studio/mGLiNERx"
REVISION = "af3188e387b8eb69c2414e1a16256224b73ae1d6"
MODEL_ID = "patronus-studio/mglinerx"
ENTRY: dict[str, Any] = {
    "model_id": MODEL_ID, "version": "mglinerx@2026-12",
    "runtime": {"engine": "torch", "dtype": "fp32", "quant": None, "device": "cpu"}}

_ENGINE: list[Any] = []
_LOCK = threading.Lock()


def _load() -> Any:
    from transformers import AutoModel  # noqa: PLC0415 — lazy heavy import

    model = AutoModel.from_pretrained(REPO, revision=REVISION, trust_remote_code=True, experts="all")
    return model.to(os.environ.get("MGLINERX_DEVICE", "cpu")).eval()


def predict(payload: dict[str, Any]) -> dict[str, Any]:
    """One NER item: {input, question: {"options": [entity types]}} -> spans."""
    text = _systemone.state_text(payload.get("input"))
    labels = _base.ner_labels(payload.get("question"))
    if not labels:
        raise ValueError("mGLiNERx answers entity questions only")
    with _LOCK:
        if not _ENGINE:
            _ENGINE.append(_load())
        found = _ENGINE[0].predict_entities(text, labels)
    return {"prediction": _base.checked_spans(text, labels, found), "prob": None}
