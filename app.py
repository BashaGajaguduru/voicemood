"""Flask app: browser -> /api/predict -> predictor -> ONNX classifier. Recordings are never kept."""
import json
import os
import tempfile
import time

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from predictor import ART, ROOT, load_audio, match_level, predict

STATEMENT = ("A coursework demonstration trained on acted studio speech (RAVDESS). It guesses one of four "
             "labels from how a clip sounds and cannot tell how a person really feels. Do not use it for "
             "diagnosis, hiring, surveillance or any other decision about a person.")
EXTS = (".wav", ".mp3", ".flac", ".ogg")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def _json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


SAMPLES = {s["file"]: s for s in _json(os.path.join(ART, "samples.json"), [])}


def read_upload(f):
    ext = os.path.splitext(f.filename.lower())[1]
    if ext not in EXTS:
        raise ValueError("That is not a supported audio file. Choose WAV, MP3, FLAC or OGG.")
    data = f.read()
    if not data:
        raise ValueError("That file is empty. Choose a recording with sound in it.")
    with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            audio = load_audio(tmp.name)
        except Exception:
            raise ValueError("That file could not be read as audio. It may be corrupt.") from None
    if len(audio) < 8000:
        raise ValueError("That clip is shorter than half a second. Speak a full sentence.")
    if np.abs(audio).max() < 0.005:
        raise ValueError("That clip is silent. Check the microphone and try again.")
    return match_level(audio)


@app.get("/")
def index():
    return render_template("index.html", m=_json(os.path.join(ROOT, "metrics.json")))


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/api/samples")
def samples():
    return jsonify(list(SAMPLES.values()))


@app.get("/samples/<name>")
def sample_audio(name):
    return send_from_directory(os.path.join(ART, "samples"), name)


@app.post("/api/predict")
def api_predict():
    t0 = time.perf_counter()
    if "file" in request.files:
        try:
            audio = read_upload(request.files["file"])
        except ValueError as e:
            return jsonify(error=str(e)), 400
    else:
        s = SAMPLES.get(str((request.get_json(silent=True) or {}).get("sample")))
        if not s:
            return jsonify(error="Record your voice, choose a file, or pick a sample clip."), 400
        audio = load_audio(os.path.join(ART, "samples", s["file"]))
    out = predict(audio)
    return jsonify(**out, ms=round((time.perf_counter() - t0) * 1000), statement=STATEMENT)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="That file is larger than 10 MB. Choose a shorter recording."), 413


predict(np.random.default_rng(0).standard_normal(16000).astype(np.float32))  # warm up numba before a live demo

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
