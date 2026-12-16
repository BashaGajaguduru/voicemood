import io
import json
import os
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from app import app  # noqa: E402
from predictor import load_audio, predict  # noqa: E402

SAMPLE_DIR = os.path.join(ROOT, "artifacts", "samples")
PARITY = json.load(open(os.path.join(ROOT, "artifacts", "parity.json")))


@pytest.fixture
def client():
    return app.test_client()


def upload(client, data, name):
    return client.post("/api/predict", data={"file": (io.BytesIO(data), name)})


def wav(audio):
    buf = io.BytesIO()
    sf.write(buf, audio, 16000, format="WAV")
    return buf.getvalue()


def test_health_and_index(client):
    assert client.get("/health").get_json() == {"status": "ok"}
    assert b"A00101238" in client.get("/").data


@pytest.mark.parametrize("p", PARITY, ids=lambda p: p["label"])
def test_parity_with_notebook(p):
    out = predict(load_audio(os.path.join(SAMPLE_DIR, p["file"])))
    np.testing.assert_allclose(list(out["probs"].values()), p["probs"], atol=3e-2)


def test_samples(client):
    samples = client.get("/api/samples").get_json()
    assert len(samples) == 8
    for s in samples:
        assert client.post("/api/predict", json={"sample": s["file"]}).status_code == 200


def test_unseen_upload(client):
    t = np.linspace(0, 2, 32000)
    assert upload(client, wav(0.3 * np.sin(2 * np.pi * 220 * t)), "tone.wav").status_code == 200


@pytest.mark.parametrize("data,name", [
    (b"hello", "a.txt"), (b"", "a.wav"), (b"not audio", "a.wav"),
    (wav(np.zeros(32000)), "silent.wav"), (wav(np.full(1000, 0.3)), "short.wav"),
], ids=["text", "empty", "corrupt", "silent", "short"])
def test_invalid(client, data, name):
    r = upload(client, data, name)
    assert r.status_code == 400 and r.get_json()["error"]


def test_no_input(client):
    assert client.post("/api/predict").status_code == 400


@pytest.mark.parametrize("name", ["tts_1.wav", "tts_2.wav", "tts_3.wav"])
def test_unseen_speech(client, name):
    with open(os.path.join(ROOT, "tests", "unseen", name), "rb") as f:
        assert upload(client, f.read(), name).status_code == 200


@pytest.mark.parametrize("p", PARITY, ids=lambda p: p["label"])
def test_volume_does_not_change_answer(p):
    audio = load_audio(os.path.join(SAMPLE_DIR, p["file"]))
    assert len({predict(audio * g)["label"] for g in (0.05, 1, 20)}) == 1
