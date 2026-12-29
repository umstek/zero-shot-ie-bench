"""GLiClass v4 — Knowledgator's instruction-following decision line.

Serves gliclass-v4-edge.local (440M). The v3 checkpoints live in the gliner
island; v4 weights only load on transformers 5, which this island has.

The call follows the model card's own System One server: the instructions go
in as the prompt, each option is shown as its description (its name when it
has none), and one softmax over the options picks the answer. fp32 on the
CPU and on a GPU (GLICLASS_DEVICE).
"""

from __future__ import annotations

import os
import threading
from typing import Any

from . import _systemone

REPO = "knowledgator/gliclass-v4-edge"
REVISION = "885af1af8a07edf4ed34df83ca0d995ed8201283"
MODEL_ID = "knowledgator/gliclass-v4-edge"
MAX_LENGTH = 16384  # the card's server limit
ENTRY: dict[str, Any] = {
    "model_id": MODEL_ID, "version": "gliclass-v4-edge@2026-10",
    "runtime": {"engine": "torch", "dtype": "fp32", "quant": None, "device": "cpu"}}

_ENGINE: list[Any] = []
_LOCK = threading.Lock()


def _load() -> Any:
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline  # noqa: PLC0415 — lazy
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    path = snapshot_download(REPO, revision=REVISION, ignore_patterns=["onnx/*"])
    return ZeroShotClassificationPipeline(
        GLiClassModel.from_pretrained(path).float().eval(), AutoTokenizer.from_pretrained(path),
        max_length=MAX_LENGTH, classification_type="single-label",
        device=os.environ.get("GLICLASS_DEVICE", "cpu"), progress_bar=False)


def predict(payload: dict[str, Any]) -> dict[str, Any]:
    """One choice item: {input, question} -> {prediction, prob}."""
    question = _systemone.normalize_question(payload.get("question"))
    if question["type"] != "choice":
        raise ValueError("GLiClass v4 is wired for choice questions only")
    text = _systemone.state_text(payload.get("input"))
    shown = {str(d or name): name for name, d in question["criteria"].items()}
    if len(shown) != len(question["criteria"]):
        raise ValueError("options must stay distinct once shown as descriptions")
    with _LOCK:
        if not _ENGINE:
            _ENGINE.append(_load())
        out = _ENGINE[0](text, list(shown), prompt=question["instructions"], threshold=0.0)[0]
    best = max(out, key=lambda row: row["score"])
    return {"prediction": shown[best["label"]], "prob": float(best["score"])}
