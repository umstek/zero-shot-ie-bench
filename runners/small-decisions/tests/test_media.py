"""Media items reach each engine in its own form, and never as a silent text item."""

import base64
import io
import wave

import pytest
from small_decisions.models import _media, _systemone, d1, d3, intern_decision

QUESTION = {"type": "choice", "options": ["cat", "dog"], "instructions": "Which animal?"}
ANSWER = {"answers": {"q": {"type": "choice", "choice": "cat", "probabilities": {"cat": 0.9, "dog": 0.1}}}}


def item(kind: str, data: bytes) -> dict:
    media = {"type": kind, "mime": "x/y", "data": base64.b64encode(data).decode()}
    return {"input": {"text": None, "images": [], "media": media}, "question": dict(QUESTION)}


def png() -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (8, 6), "red").save(out, "PNG")
    return out.getvalue()


def wav(rate: int = 16000) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * 100)
    return out.getvalue()


class Fake:
    name = "fake"

    def __init__(self):
        self.calls = []

    def system_one(self, state, questions, **ride):
        if "videos" in ride:
            ride["bytes"] = open(ride["videos"][0], "rb").read()
        self.calls.append((state, questions, ride))
        return ANSWER

    def predict(self, state, questions=None, **ride):
        if questions is None:  # Intern-Decision takes one request
            state = {**state, "bytes": open(state["images"][0], "rb").read()}
        self.calls.append((state, questions, ride))
        return ANSWER


def test_decision3_takes_images_and_video(monkeypatch):
    fake = Fake()
    monkeypatch.setitem(d3._ENGINE, "edge", fake)
    assert d3.predict("vllm-sr/d3-edge", item("image", png()))["prediction"] == "cat"
    assert fake.calls[0][2]["images"][0].size == (8, 6)
    d3.predict("vllm-sr/d3-edge", item("video", b"clip"))
    assert fake.calls[1][2]["bytes"] == b"clip"
    with pytest.raises(ValueError, match="does not take audio"):
        d3.predict("vllm-sr/d3-edge", item("audio", wav()))


def test_d1_omni_takes_sound_and_d1_3b_does_not(monkeypatch):
    fake = Fake()
    monkeypatch.setitem(d1._ENGINE, "d1-omni-600m", fake)
    d1.predict("liquid/d1-omni-600m", item("audio", wav()))
    state, questions, ride = fake.calls[0]
    assert state is None and len(ride["audio"]) == 100
    assert questions["q"]["criteria"] == {"cat": "cat", "dog": "dog"}
    with pytest.raises(ValueError, match="does not take audio"):
        d1.predict("liquid/d1-3b", item("audio", wav()))
    with pytest.raises(ValueError, match="16 kHz"):
        d1.predict("liquid/d1-omni-600m", item("audio", wav(8000)))


def test_intern_takes_an_image_file(monkeypatch):
    fake = Fake()
    monkeypatch.setitem(intern_decision._ENGINE_KEYED, "0.8B", fake)
    intern_decision.predict("internlm/intern-decision-0.8b", item("image", png()))
    assert fake.calls[0][0]["bytes"] == png()


def test_media_without_bytes_fails():
    with pytest.raises(ValueError, match="bytes"):
        _media.media_of({"media": {"type": "image"}}, ("image",))
    assert _media.media_of({"text": "hi", "images": []}, ("image",)) is None
    with pytest.raises(ValueError):
        _systemone.state_text({"text": None})
