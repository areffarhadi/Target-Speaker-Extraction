"""Inference for the four models (and the fine-tuned versions).

Examples
  # target-speaker extraction (enrollment required)
  python infer.py --model tfmap_causal  --mix mix.wav --enroll enroll.wav --out out/
  python infer.py --model tfmap_offline --mix mix.wav --enroll enroll.wav --out out/
  python infer.py --model ps4           --mix mix.wav --enroll enroll.wav --out out/
  python infer.py --model tse_ft --ckpt exp/s1_tse_bsrnn_causal/best.pt --mix mix.wav --enroll enroll.wav --out out/
  # separation (writes every output); with --enroll the output closest to the enrollment is also written as target.wav
  python infer.py --model mossformer2 --mix mix.wav [--enroll enroll.wav] --out out/
  python infer.py --model sep_s --ckpt exp/s1_sep_bsrnn_causal/best.pt --mix mix.wav [--enroll enroll.wav] --out out/

Inputs are converted to 16 kHz mono. Target picking for separation models uses a speaker-embedding model
(see tse/picker.py; any embedder with embed(wave) -> L2-normalised vector can be plugged in).
"""
import os, argparse
from math import gcd
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
from tse.models import LOADERS, NEEDS_ENROLL, NEEDS_CKPT, SR

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=list(LOADERS))
ap.add_argument('--mix', required=True)
ap.add_argument('--enroll')
ap.add_argument('--ckpt', help='checkpoint for tse_ft / sep_s')
ap.add_argument('--out', required=True)
ap.add_argument('--device', default='cuda')
a = ap.parse_args()


def load(p):
    x, sr = sf.read(p, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype('float32')
    return x


os.makedirs(a.out, exist_ok=True)
if a.model in NEEDS_ENROLL and not a.enroll: ap.error(f'--enroll is required for {a.model}')
if a.model in NEEDS_CKPT and not a.ckpt: ap.error(f'--ckpt is required for {a.model}')
run = LOADERS[a.model](a.ckpt, a.device) if a.model in NEEDS_CKPT else LOADERS[a.model](a.device)
mix = load(a.mix)
if a.model in NEEDS_ENROLL:
    y = run(mix, load(a.enroll))
    sf.write(os.path.join(a.out, 'target.wav'), y, SR)
else:
    outs = run(mix)
    names = ['spk1', 'spk2', 'noise'][:len(outs)]
    for n, o in zip(names, outs): sf.write(os.path.join(a.out, f'{n}.wav'), o, SR)
    if a.enroll:
        from tse.picker import pick
        i, scores = pick(outs[:2], load(a.enroll))
        sf.write(os.path.join(a.out, 'target.wav'), outs[i], SR)
        print('cosine to enrollment:', [round(s, 3) for s in scores], '-> target =', names[i])
print('written to', a.out)
