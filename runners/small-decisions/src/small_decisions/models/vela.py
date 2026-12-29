"""Vela 3 — vLLM Semantic Router's encoders for decisions and entity spans.

Serves vela3.1-pico-150m.local (153M, multilingual) and vela3-fast.local
(380M, English). The package's own Vela3Encoder answers both: a choice
question goes to the decision head, an entity question to the span head at
the package's thresholds. The code ships with the weights, so each revision
is pinned to the one we read.

On a GPU (VELA_DEVICE) the package runs decisions under bf16 autocast and
spans in fp32; on the CPU everything is fp32.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

from . import _base, _systemone

REPOS = {
    "vllm-sr/vela3.1-pico-150m": "8d64b784777d2cf7d5527a0edab769bc323c84c1",
    "vllm-sr/vela3-fast": "fa60e3aa41132c60bf05a84cabfdced39cb6d4f7",
}
MODEL_IDS = tuple(REPOS)
ENTRIES: list[dict[str, Any]] = [
    {"model_id": "vllm-sr/vela3.1-pico-150m", "version": "vela3.1-pico-150m@2026-11",
     "runtime": {"engine": "torch", "dtype": "fp32", "quant": None, "device": "cpu"}},
    {"model_id": "vllm-sr/vela3-fast", "version": "vela3-fast@2026-10",
     "runtime": {"engine": "torch", "dtype": "fp32", "quant": None, "device": "cpu"}},
]
NER_QUESTION = "Which spans are named entities of these types?"  # the card's wording

# Both packages ship modules under these names, so one must not shadow the other.
_PACKAGE_MODULES = ("vela3_encoder", "vela3_schema", "ub_d3_common", "render31", "pico_schema")

_ENGINE: dict[str, Any] = {}
_LOCK = threading.Lock()


def _load(model_id: str) -> Any:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 — lazy heavy import

    path = snapshot_download(model_id, revision=REPOS[model_id],
                             ignore_patterns=["onnx/*", "assets/*"])
    for name in _PACKAGE_MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, path)
    try:
        from vela3_encoder import Vela3Encoder  # noqa: PLC0415 # pyrefly: ignore[missing-import]

        return Vela3Encoder.load(path, device=os.environ.get("VELA_DEVICE", "cpu"))
    finally:
        sys.path.remove(path)


def predict(model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """One item: a decision question, or {"options": [entity types]} for spans."""
    if model_id not in REPOS:
        raise KeyError(f"unknown model_id: {model_id!r} (served: {sorted(REPOS)})")
    text = _systemone.state_text(payload.get("input"))
    labels = _base.ner_labels(payload.get("question"))
    question = (
        {"type": "span", "instructions": NER_QUESTION, "criteria": dict.fromkeys(labels)}
        if labels
        else _systemone.normalize_question(payload.get("question"))
    )
    with _LOCK:
        if model_id not in _ENGINE:
            _ENGINE[model_id] = _load(model_id)
        row = _ENGINE[model_id].system_one(text, {"q": question})["answers"]["q"]
    if labels and "error" not in row:
        return {"prediction": _base.checked_spans(text, labels, row["spans"]), "prob": None}
    return _systemone.systemone_result(str(question["type"]), row)
