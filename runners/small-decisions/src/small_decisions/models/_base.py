"""Shared base for the island's engine modules.

Each engine module exposes the same surface the registry dispatches on:

    MODEL_ID / VERSION / RUNTIME    — the catalog deployment's identity
                                      (multi-size engines carry ENTRIES +
                                      MODEL_IDS instead, one entry per
                                      catalog model)
    available()                     — True when this process can actually
                                      load the weights (env-var homes +
                                      HF cache; no network, so tests
                                      skip on absence)
    predict(payload)                — one runner decision item: the
                                      payload {input, question} ->
                                      {prediction, prob}

Weights load lazily inside predict (first call pays the load); module
import is stdlib-only everywhere. Ported from the systemone-local island's
models/_base.py (runners never import each other) — the env-var homes are
the legacy engines' own (D1_HOME / DECISION2_HOME / D3_HOME / K2TYPE_HOME /
INTERN_DECISION_HOME / JULIA_HOME / OLLAYA_BASE_URL).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# runners/small-decisions <- runners <- <repo root>; this file sits in
# models/, so parents[3] is the island and parents[1] its parent dir.
ISLAND_DIR = Path(__file__).resolve().parents[3]
REPO_DIR = ISLAND_DIR.parents[1]

# The snapshots followed the K2-Type / Intern-Decision precedent onto C:\src
# because the repo's own D: drive is full (see the legacy clients'
# docstrings). Every location is env-overridable in the legacy style.
DEFAULT_HOME_BASE = r"C:\src"


def device_args(name: str) -> dict[str, str]:
    """load_engine kwargs from a <ENGINE>_DEVICE variable: fp32 on the CPU
    (the default), the checkpoints' own bf16 on a GPU."""
    device = os.environ.get(name, "cpu")
    return {"device": device, "dtype": "bfloat16" if device.startswith("cuda") else "float32"}


def env_home(name: str, default: Path | str) -> Path:
    """A snapshot location: the <NAME>_HOME env var or the given default."""
    return Path(os.environ.get(name) or default)


def hf_snapshot(repo_id: str) -> Path | None:
    """The newest local HF-cache snapshot of `repo_id`, or None when absent.

    Scans the hub cache the way huggingface_hub names it
    (models--<org>--<name>/snapshots/<sha>); never touches the network, so
    availability checks stay honest on a machine that never pulled the
    weights.
    """
    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get(
        "HUGGINGFACE_HUB_CACHE"
    ) or str(Path.home() / ".cache" / "huggingface" / "hub")
    base = Path(cache) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not base.is_dir():
        return None
    for snapshot in sorted(base.iterdir(), reverse=True):
        if snapshot.is_dir() and any(snapshot.iterdir()):
            return snapshot
    return None


def ner_labels(question: Any) -> list[str]:
    """The entity types of an NER question ({"options" or "labels": [...]} with
    a type other than the decision ones), or [] for any other question."""
    if not isinstance(question, dict) or question.get("type") in ("choice", "score", "noul", "bool"):
        return []
    labels = question.get("labels") or question.get("options")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        return []
    return list(labels)


def checked_spans(text: str, labels: list[str], entities: Any) -> list[tuple[int, int, str]]:
    """Sorted, deduped (start, end, label) tuples. An entity whose label was
    not asked for, or whose offsets do not slice out its own text, raises."""
    spans: set[tuple[int, int, str]] = set()
    for e in entities:
        start, end, label = int(e["start"]), int(e["end"]), e["label"]
        if label not in labels or not 0 <= start < end <= len(text) or text[start:end] != e["text"]:
            raise ValueError(f"malformed entity: {e!r}")
        spans.add((start, end, label))
    return sorted(spans)
