"""GLiNER-MoE-MultiLingual: zero-shot NER on Nomic's mixture-of-experts encoder.

Loaded the way the model card shows, in the author's gliner fork: build the
model from gliner_config.json, then replace every weight. The encoder's code
comes from Nomic's repositories, so its revisions are pinned to the ones we
read. fp32, NER only, at the card's threshold of 0.2.
"""

from __future__ import annotations

import json
import os
import threading
from functools import partial
from pathlib import Path
from typing import Any

REPO = "Mayank6255/GLiNER-MoE-MultiLingual"
REVISION = "a378b6aa6d57efc77036872176723e73a4a9aab5"
ENCODER_REVISION = "1066b6599d099fbb93dfcb64f9c37a7c9e503e85"  # nomic-ai/nomic-embed-text-v2-moe
ENCODER_CODE_REVISION = "7710840340a098cfb869c4f65e87cf2b1b70caca"  # nomic-ai/nomic-bert-2048
THRESHOLD = 0.2

MODEL_ID = "mayank6255/gliner-moe-multilingual"
MODELS: list[dict[str, Any]] = [{
    "model_id": MODEL_ID, "version": "gliner-moe-multilingual@2025-02",
    "runtime": {"engine": "torch", "dtype": "fp32", "quant": None, "device": "cpu"}}]

_ENGINE: list[Any] = []
_LOCK = threading.Lock()


class _PinnedAutoModel:
    """Stands in for AutoModel inside the fork, which names no revision itself."""

    @staticmethod
    def from_pretrained(name: str, **kwargs: Any) -> Any:
        from transformers import AutoModel

        load: Any = AutoModel
        return load.from_pretrained(name, revision=ENCODER_REVISION,
                                    code_revision=ENCODER_CODE_REVISION, **kwargs)


def _load() -> Any:
    import torch
    from gliner import GLiNER, GLiNERConfig
    from gliner.modeling import encoder
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(REPO, revision=REVISION))
    encoder.AutoModel = _PinnedAutoModel
    model: Any = GLiNER(GLiNERConfig(**json.loads((path / "gliner_config.json").read_text("utf-8"))))
    read = partial(torch.load, map_location="cpu", weights_only=True, mmap=True)
    model.model.load_state_dict(read(path / "pytorch_model.bin"), strict=True)
    return model.float().to(os.environ.get("GLINER_MOE_DEVICE", "cpu")).eval()


def _spans(text: str, labels: list[str], entities: Any) -> list[tuple[int, int, str]]:
    """Sorted, deduped (start, end, label) tuples, each checked against the text."""
    spans: set[tuple[int, int, str]] = set()
    for e in entities:
        start, end, label = int(e["start"]), int(e["end"]), e["label"]
        if label not in labels or not 0 <= start < end <= len(text) or text[start:end] != e["text"]:
            raise ValueError(f"malformed entity: {e!r}")
        spans.add((start, end, label))
    return sorted(spans)


def predict(model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """One NER item: {input, question: {"options": [entity types]}} -> spans."""
    if model_id != MODEL_ID:
        raise KeyError(f"unknown model_id: {model_id!r}")
    raw, question = payload.get("input"), payload.get("question") or {}
    text = raw.get("text") if isinstance(raw, dict) else raw
    labels = question.get("labels") or question.get("options")
    if question.get("type") in ("choice", "score", "noul") or not isinstance(labels, list):
        raise ValueError("this model answers entity questions only")
    if not isinstance(text, str) or not all(isinstance(label, str) for label in labels):
        raise ValueError("expected a text and a list of entity type names")
    with _LOCK:
        if not _ENGINE:
            _ENGINE.append(_load())
        found = _ENGINE[0].predict_entities(text, labels, threshold=THRESHOLD)
    return {"prediction": _spans(text, labels, found), "prob": None}
