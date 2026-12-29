"""Local cross-encoder rerankers used as classifiers.

The text is the query and each option is a document, written
"name: description" when a description is given: the same mapping as the
hosted rerank adapter (bench/src/providers/rerank.ts), so local and hosted
rerankers answer the same question. A reranker has no place for the
instruction sentence, so it never sees one. `prob` is the winner's share of
the softmax over the raw scores, not a calibrated probability.

BGE, GTE and mxbai load through sentence-transformers' CrossEncoder, which
reads each repo's own prompt and score settings. Nemotron follows its card:
one templated sequence per pair, left padding, fp32. Its modelling code ships
with the weights, so every revision is pinned. RERANKER_DEVICE picks the device.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Callable
from typing import Any

from . import _systemone

NEMOTRON = "nvidia/nemotron-rerank-1b-v2"
_CPU = {"engine": "torch", "dtype": None, "quant": None, "device": "cpu"}

# catalog model id -> (hub repo, pinned revision, catalog version id)
REPOS = {
    "baai/bge-reranker-v2-m3": (
        "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "bge-reranker-v2-m3@unversioned"),
    "alibaba-nlp/gte-rerank-modernbert-base": (
        "Alibaba-NLP/gte-reranker-modernbert-base", "f7481e6055501a30fb19d090657df9ec1f79ab2c",
        "gte-rerank-modernbert-base@unversioned"),
    "mixedbread-ai/mxbai-rerank-base-v2": (
        "mixedbread-ai/mxbai-rerank-base-v2", "3ea9d4dffa7d12a4f366be8e275c349de9fc9865",
        "mxbai-rerank-base-v2@unversioned"),
    "mixedbread-ai/mxbai-rerank-large-v2": (
        "mixedbread-ai/mxbai-rerank-large-v2", "ca7e1ee484c37c0ddd8d178a9a5c33cec575c5e6",
        "mxbai-rerank-large-v2@unversioned"),
    NEMOTRON: (
        "nvidia/llama-nemotron-rerank-1b-v2", "828765652b05bd439c9789d2a6d093db1caa1443",
        "llama-nemotron-rerank-1b-v2@unversioned"),
}
MODEL_IDS = tuple(REPOS)
ENTRIES: list[dict[str, Any]] = [
    {"model_id": model_id, "version": version,
     "runtime": {**_CPU, "dtype": "fp32"} if model_id == NEMOTRON else dict(_CPU)}
    for model_id, (_, _, version) in REPOS.items()
]

Scorer = Callable[[str, list[str]], list[float]]
_ENGINE: dict[str, Scorer] = {}
_LOCK = threading.Lock()


def _load(model_id: str) -> Scorer:
    repo, revision, _ = REPOS[model_id]
    device = os.environ.get("RERANKER_DEVICE", "cpu")
    if model_id == NEMOTRON:
        return _load_nemotron(repo, revision, device)
    import torch  # noqa: PLC0415 — the heavy stack, lazy
    from sentence_transformers import CrossEncoder  # noqa: PLC0415

    model = CrossEncoder(repo, revision=revision, device=device)

    def score(query: str, documents: list[str]) -> list[float]:
        # raw scores: a sigmoid would not change the order, only blur ties
        return model.predict([(query, d) for d in documents], activation_fn=torch.nn.Identity(),
                             show_progress_bar=False).tolist()

    return score


def _load_nemotron(repo: str, revision: str, device: str) -> Scorer:
    import torch  # noqa: PLC0415 — the heavy stack, lazy
    from transformers import (  # noqa: PLC0415
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    tokenizer: Any = AutoTokenizer.from_pretrained(
        repo, revision=revision, code_revision=revision, trust_remote_code=True,
        padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model: Any = AutoModelForSequenceClassification.from_pretrained(
        repo, revision=revision, code_revision=revision, trust_remote_code=True,
        dtype=torch.float32)
    model = model.to(device).eval()

    def score(query: str, documents: list[str]) -> list[float]:
        # the card's own template, spaces and line breaks included
        batch = tokenizer([f"question:{query} \n \n passage:{d}" for d in documents],
                          padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            return model(**batch).logits.float().view(-1).tolist()

    return score


def predict(model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """One choice question -> the option whose document ranks first."""
    if model_id not in REPOS:
        raise KeyError(f"unknown model_id: {model_id!r} (served: {sorted(REPOS)})")
    question = _systemone.normalize_question(payload.get("question"))
    if question["type"] != "choice":
        raise ValueError(f"{model_id} answers choice questions only, got {question['type']!r}")
    text = _systemone.state_text(payload.get("input"))
    criteria = question["criteria"]
    documents = [f"{name}: {about}" if about else name for name, about in criteria.items()]
    with _LOCK:
        if model_id not in _ENGINE:
            _ENGINE[model_id] = _load(model_id)
        scores = _ENGINE[model_id](text, documents)
    if len(scores) != len(documents) or not all(math.isfinite(s) for s in scores):
        raise ValueError(f"{model_id} returned unusable scores: {scores!r:.200}")
    best = max(range(len(scores)), key=scores.__getitem__)
    share = 1 / sum(math.exp(s - scores[best]) for s in scores)
    return {"prediction": list(criteria)[best], "prob": share}
