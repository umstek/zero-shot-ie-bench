"""JevK5-Lite — a 437M DeBERTa-v3 encoder that scores labels in one pass.

Serves jevk5-lite.local. The author's own package answers: the question
sentence is the head's task text, and each option is a label, written
"name: description" when a description is given. The package cuts the text
at 512 tokens, labels first. fp32 on every device; JEVK5_LITE_DEVICE picks it.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from . import _systemone

MODEL_ID = "alibiserikbay/jevk5-lite"
REPO = "alibiserikbay/JevK5-Lite"
REVISION = "315ee211f828a899161477c534cea23e84ba3568"
ENTRY: dict[str, Any] = {
    "model_id": MODEL_ID, "version": "jevk5-lite@unversioned",
    "runtime": {"engine": "torch", "dtype": None, "quant": None, "device": "cpu"}}

_ENGINE: list[Any] = []
_LOCK = threading.Lock()


def _load() -> Any:
    from jevk5 import JevK5Lite  # noqa: PLC0415 — the heavy stack, lazy

    engine: Any = JevK5Lite
    return engine.from_pretrained(REPO, revision=REVISION,
                                  device=os.environ.get("JEVK5_LITE_DEVICE", "cpu"))


def predict(payload: dict[str, Any]) -> dict[str, Any]:
    """One choice question -> {prediction, prob}."""
    question = _systemone.normalize_question(payload.get("question"))
    if question["type"] != "choice":
        raise ValueError(f"{MODEL_ID} answers choice questions only, got {question['type']!r}")
    text = _systemone.state_text(payload.get("input"))
    shown = {f"{n}: {about}" if about else n: n for n, about in question["criteria"].items()}
    task = question["instructions"]
    with _LOCK:
        if not _ENGINE:
            _ENGINE.append(_load())
        head = _ENGINE[0].classify(text, {task: list(shown)})[task]
    label = head["labels"][0]
    return {"prediction": shown[label], "prob": float(head["probabilities"][label])}
