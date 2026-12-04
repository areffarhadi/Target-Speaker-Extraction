"""Target picking for separation models: cosine similarity between each output and the enrollment.

Default embedder: AGIGO-ASV samresnet34 ONNX (set AGIGO_ASV_PATH to its checkout; accept threshold 0.45).
Without AGIGO-ASV, plug in any model with embed(wave_16k) -> L2-normalised vector via set_embedder().
"""
import os, sys
import numpy as np

THR = 0.45
_embed = None


def set_embedder(fn):
    global _embed
    _embed = fn


def _default():
    sys.path.insert(0, os.environ.get('AGIGO_ASV_PATH', os.path.expanduser('~/AGIGO-ASV')))
    from agigo_asv.backends import load_embedder
    E = load_embedder(backend='onnx', model='samresnet34', device=os.environ.get('SPK_DEVICE', 'cpu'))

    def f(x):
        x = np.clip(x / (np.abs(x).max() + 1e-9) * 0.9, -1, 1)
        return E.embed((x * 32767).astype(np.int16).tobytes(), 16000)
    return f


def pick(outs, enroll):
    global _embed
    if _embed is None: _embed = _default()
    e = _embed(enroll)
    scores = [float(np.dot(_embed(o), e)) if np.abs(o).max() > 1e-6 else -1.0 for o in outs]
    return int(np.argmax(scores)), scores
