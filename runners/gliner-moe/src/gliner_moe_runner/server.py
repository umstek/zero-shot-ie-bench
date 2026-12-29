"""The gliner-moe runner app: POST /v1/ner, GET /info, GET /healthz."""

from __future__ import annotations

from runner_protocol import create_app

from .models import MODELS, predict

app = create_app(runner="gliner-moe", models=MODELS, predict=predict, tracks=["ner"])
