"""FrontiersMind Lumma-Fev decision models (0.15B / 0.6B / 4B / 9B),
loaded in-process via transformers AutoModel(trust_remote_code=True).

The model card documents native transformers loading:
    model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16)
    model.to(device)
    answers = model.decide(state=state, questions={"q": question})

Environment variables:
  - LUMMA_DEVICE (default "cpu"; set "cuda" on GPU hosts)
  - LUMMA_HOME (optional prefix directory for pre-downloaded snapshots)
"""

from __future__ import annotations

import os
import threading
from typing import Any

from . import _systemone

MODEL_IDS = {
    "frontiersmind/lumma-fev-0.1b": "FrontiersMind/Lumma-fev-0.1b",
    "frontiersmind/lumma-fev-0.6b": "FrontiersMind/Lumma-fev-0.6b",
    "frontiersmind/lumma-fev-4b": "FrontiersMind/Lumma-fev-4b",
    "frontiersmind/lumma-fev-9b": "FrontiersMind/Lumma-fev-9b",
}

CPU_RUNTIME = {"engine": "torch", "dtype": None, "quant": None, "device": "cpu"}
CUDA_RUNTIME = {"engine": "torch", "dtype": "bf16", "quant": None, "device": "cuda"}

ENTRIES: list[dict[str, Any]] = [
    {
        "model_id": model_id,
        "version": f"{model_id.split('/', 1)[1]}@unversioned",
        "runtime": dict(CUDA_RUNTIME if model_id.endswith("-9b") else CPU_RUNTIME),
    }
    for model_id in MODEL_IDS
]

_ENGINE: dict[str, Any] = {}
_LOCK = threading.Lock()


def _source(model_id: str) -> str:
    repo = MODEL_IDS[model_id]
    home = os.environ.get("LUMMA_HOME")
    if home:
        local = os.path.join(home, repo.split("/", 1)[1])
        if os.path.isdir(local):
            return local
    return repo


def _load(model_id: str) -> Any:
    import torch  # noqa: PLC0415 — lazy heavy import
    from transformers import AutoModel  # noqa: PLC0415

    device = os.environ.get("LUMMA_DEVICE", "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(_source(model_id), trust_remote_code=True, dtype=dtype)
    model = model.to(device)
    model.eval()
    return model


def predict(model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """One decision item: {input, question} -> {prediction, prob}."""
    if model_id not in MODEL_IDS:
        raise KeyError(f"unknown model_id: {model_id!r} (served: {sorted(MODEL_IDS)})")
    question = _systemone.normalize_question(payload.get("question"))
    state = _systemone.state_text(payload.get("input"))
    with _LOCK:
        model = _ENGINE.get(model_id)
        if model is None:
            model = _load(model_id)
            _ENGINE[model_id] = model
    out = model.decide(state=state, questions={"q": question})
    # model.decide may return {"q": ...} or {"answers": {"q": ...}}
    row = out["answers"]["q"] if isinstance(out, dict) and "answers" in out else out["q"]
    return _systemone.systemone_result(question["type"], row)
