"""FastAPI app factory shared by every runner island.

One process serves the bench API and (optionally) the self-host Gradio UI:
`GET /healthz`, `GET /info`, `POST /v1/<track>` per docs/plan/02 §"Local
runners". `compute_ms` is measured inside the handler so HTTP overhead never
pollutes latency numbers.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import FastAPI, HTTPException

from .host import host_fingerprint
from .schema_models import RunnerInfo, TrackRequest, TrackResponse

PredictFn = Callable[[str, dict[str, Any]], Any]
"""predict(model_id, payload) -> result.

`payload` is the item's track-typed content: {"input", "question", "params",
...extras} (everything except `item_id`). The return value is either a dict
honouring the keys {"prediction", "prob", "error"} or a bare prediction value
(wrapped as {"prediction": <value>, "prob": None, "error": None}).
"""


def _gpu_allocations() -> int | None:
    """How many blocks torch has ever placed on a GPU here. None without a GPU."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return sum(
        torch.cuda.memory_stats(i).get("allocation.all.allocated", 0)
        for i in range(torch.cuda.device_count())
    )


class _DeviceWatch:
    """Which device one request ran on. Engines pick their own device from an
    environment variable, so the declared runtime cannot be trusted, and models
    share the process, so memory in use may belong to another model. A request
    that ran on the GPU placed new blocks there."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = 0
        self._started = 0

    @contextmanager
    def request(self) -> Iterator[Callable[[], str | None]]:
        """Yields a function giving the device, or None when another request
        overlapped and the blocks could be from either."""
        with self._lock:
            alone = self._running == 0
            self._running += 1
            self._started += 1
            mine = self._started
            before = _gpu_allocations() or 0

        def device() -> str | None:
            with self._lock:
                now = _gpu_allocations()
                if now is None or now == before:
                    return "cpu"
                return "cuda" if alone and self._started == mine else None

        try:
            yield device
        finally:
            with self._lock:
                self._running -= 1


def _served_runtime(runtime: Any, device: str | None) -> dict[str, Any] | None:
    """The declared runtime with the device in use. None when that is unknown:
    a proxy to another process, or requests that overlapped."""
    if not isinstance(runtime, dict) or runtime.get("engine") != "torch" or device is None:
        return None
    # A GPU engine may pick another precision than the declared CPU one.
    changed = {} if device == runtime.get("device") else {"dtype": None}
    return {**runtime, **changed, "device": device}


def create_app(
    *,
    runner: str,
    models: list[dict[str, Any]],
    predict: PredictFn,
    tracks: list[str] = ["decision", "classify", "ner"],
    ui: Any = None,
) -> FastAPI:
    """Build the runner FastAPI app.

    runner: island name reported on /info (e.g. "gliner").
    models: entries shaped {model_id, version, runtime} — validated eagerly
        against the generated RunnerInfo model so bad input fails at startup.
    predict: called once per item; see PredictFn. Exceptions are captured
        per item as {"error": ...} so one bad item cannot kill a run.
    tracks: which /v1/<track> routes accept requests (others 404).
    ui: optional gr.Blocks/gr.App — mounted at "/" via gr.mount_gradio_app.
        gradio is imported lazily; islands without a UI never pay for it.
    """
    info = RunnerInfo(runner=runner, protocol="v1", models=models, host=host_fingerprint())

    runtimes = {m["model_id"]: m.get("runtime") for m in models}
    watch = _DeviceWatch()

    app = FastAPI(title=f"runner:{runner}", version="1.0.0")

    @app.get("/healthz")
    def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/info")
    def get_info() -> RunnerInfo:
        return info

    @app.post("/v1/{track}")
    def run_track(track: str, request: TrackRequest) -> TrackResponse:
        if track not in tracks:
            raise HTTPException(status_code=404, detail=f"unknown track: {track!r}")
        with watch.request() as device:
            start = time.perf_counter()
            results: list[dict[str, Any]] = []
            for item in request.items:
                payload = {key: value for key, value in item.model_dump().items() if key != "item_id"}
                try:
                    out = predict(request.model_id, payload)
                except Exception as exc:  # noqa: BLE001 — per-item isolation by contract
                    results.append({"item_id": item.item_id, "prediction": None, "prob": None, "error": str(exc)})
                    continue
                if isinstance(out, dict):
                    prediction = out.get("prediction")
                    prob = out.get("prob")
                    error = out.get("error")
                    probs = out.get("probs")
                else:
                    prediction, prob, error, probs = out, None, None, None
                result = {"item_id": item.item_id, "prediction": prediction, "prob": prob, "error": error}
                results.append({**result, "probs": probs} if probs else result)
            compute_ms = (time.perf_counter() - start) * 1000.0
            # a request that only failed says nothing about where the model runs
            used = device() if any(r["error"] is None for r in results) else None
        served = _served_runtime(runtimes.get(request.model_id), used)
        extra = {"served_runtime": served} if served else {}
        return TrackResponse(
            model_id=request.model_id, results=results, compute_ms=compute_ms, usage=None, **extra
        )

    if ui is not None:
        import gradio  # type: ignore # noqa: PLC0415 — lazy, optional ([ui] extra)

        gradio.mount_gradio_app(app, ui, path="/")

    return app
