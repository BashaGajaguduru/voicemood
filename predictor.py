"""Inference module: MFCC features (same as the training notebook) + ONNX CNN, CPU only."""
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


def match_level(audio, target=0.001):
    """Bring a microphone or uploaded clip close to the very quiet, silence-framed RAVDESS recordings.

    Without this, ordinary laptop-level speech is far louder than anything in training and is called Angry.
    The target level was chosen by hand on the clips in tests/unseen.
    """
    speech, _ = librosa.effects.trim(audio, top_db=30)
    parts = librosa.effects.split(speech, top_db=30)
    voiced = np.concatenate([speech[a:b] for a, b in parts]) if len(parts) else speech
    speech = speech * (target / (np.sqrt((voiced ** 2).mean()) + 1e-12))
    rng = np.random.default_rng(0)

    def room(seconds):
        return rng.standard_normal(int(seconds * CFG["sr"])) * 5e-5

    return np.concatenate([room(0.5), speech, room(0.6)]).astype(np.float32)


def predict(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=CFG["sr"], n_mfcc=CFG["n_mfcc"])
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
    n = CFG["max_frames"]
    mfcc = np.pad(mfcc, ((0, 0), (0, max(0, n - mfcc.shape[1]))))[:, :n]
    logits = SESSION.run(None, {"mfcc": mfcc[None, None].astype(np.float32)})[0][0]
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    i = int(p.argmax())
    return dict(label=CFG["classes"][i], confidence=float(p[i]),
                probs={c: float(v) for c, v in zip(CFG["classes"], p)})
