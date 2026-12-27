"""The media file of a decision item, in the form each engine takes.

Picture, sound and video suites carry one file per item as
input.media = {"type", "mime", "data": <base64>}. An item without media
answers None everywhere, so text items take exactly the path they always did.
Stdlib-only at import, like the rest of the island.
"""

from __future__ import annotations

import base64
import io
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def media_of(input_: Any, takes: tuple[str, ...]) -> tuple[str, bytes] | None:
    """(type, bytes) of the item's media, or None. An engine that does not take
    this type must fail the item: answering from the question alone is a guess."""
    media = input_.get("media") if isinstance(input_, dict) else None
    if not media:
        return None
    kind = media.get("type")
    if kind not in takes:
        raise ValueError(f"this model does not take {kind} input")
    if not media.get("data"):
        raise ValueError("media item without its bytes")
    return kind, base64.b64decode(media["data"], validate=True)


def pil_image(data: bytes) -> Any:
    from PIL import Image  # noqa: PLC0415 — heavy import, only for media

    return Image.open(io.BytesIO(data)).convert("RGB")


def wav_samples(data: bytes) -> Any:
    """16 kHz mono int16 samples; the suites store sound in exactly that form."""
    import numpy as np  # noqa: PLC0415

    with wave.open(io.BytesIO(data)) as w:
        shape = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        if shape != (16000, 1, 2):
            raise ValueError(f"expected 16 kHz mono 16-bit sound, got {shape}")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


@contextmanager
def media_file(data: bytes, suffix: str) -> Iterator[str]:
    """The bytes as a file that is gone afterwards, for engines that take paths."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"media{suffix}"
        path.write_bytes(data)
        yield str(path)
