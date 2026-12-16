"""Inference module: fine-tuned Wav2Vec 2.0 exported to ONNX, CPU only. Preprocessing matches the notebook."""
import json
import os

import librosa
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(ROOT, "artifacts")

with open(os.path.join(ART, "config.json")) as f:
    CFG = json.load(f)
SESSION = ort.InferenceSession(os.path.join(ART, "classifier.onnx"), providers=["CPUExecutionProvider"])


def load_audio(source):
    audio, _ = librosa.load(source, sr=CFG["sr"], mono=True)
    return audio


def predict(audio):
    # Trim silence, then normalise to zero mean and unit variance, which removes recording volume.
    audio, _ = librosa.effects.trim(audio, top_db=CFG["top_db"])
    audio = audio[:CFG["n_samples"]]
    audio = (audio - audio.mean()) / (audio.std() + 1e-9)
    audio = np.pad(audio, (0, CFG["n_samples"] - len(audio))).astype(np.float32)
    logits = SESSION.run(None, {"audio": audio[None]})[0][0]
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    i = int(p.argmax())
    return dict(label=CFG["classes"][i], confidence=float(p[i]),
                probs={c: float(v) for c, v in zip(CFG["classes"], p)})
