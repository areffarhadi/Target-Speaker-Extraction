"""On-the-fly mixture generator for S1 fine-tuning (16 kHz, no Arabic, test speakers / noises / RIRs held out).

Each sample (chunk of `seg` seconds):
  - 1 or 2 speakers (p_two), partial overlap (speaker 2 at a random offset / length), SIR U(-6, 6) dB
  - reverb with prob p_rev (simulated RIRs; targets = direct path + 50 ms early reflections, as in the test set)
  - noise with prob p_noise, SNR U(-5, 20) dB (MUSAN / FSD50K-dev / DNS / DEMAND / CHiME-3 bg / RIRS point-source noise)
  - mixture level U(-35, -15) dBFS rms
Languages are sampled with p(lang) ~ hours^0.3 (vox2 'xx' counted as one language).
Returns dict: mix (T), s1 (T), s2 (T), noise (T) = mix - s1 - s2 (noise + late reverb), enr (E), absent (0/1).
For mode 'tse' the target (s1) speaker comes from corpora with real speaker labels (LibriSpeech, VoxCeleb2,
TidyVoiceX train); the enrollment is a different utterance of that speaker. With prob p_absent the enrollment
is of a speaker not in the mixture (target = silence).
"""
import random
import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.signal import fftconvolve

SR = 16000
import os
M = os.environ.get('TSE_MANIFESTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'manifests')) + '/'
LABELED = {'librispeech', 'vox2', 'tvx', 'tvx2'}


def rms(x): return float(np.sqrt(np.mean(x ** 2) + 1e-12))


class Pool:
    def __init__(self):
        d = pd.read_csv(M + 'speech_train.tsv', sep='\t')
        d = d[d.dur >= 1.0].reset_index(drop=True)
        self.path = d.path.values; self.dur = d.dur.values.astype(np.float32)
        self.spk = d.speaker.values
        self.lang_rows = {l: np.flatnonzero(m) for l, m in ((l, (d.lang == l).values) for l in d.lang.unique())}
        H = d.groupby('lang').dur.sum() / 3600
        self.langs = list(H.index); w = H.values ** 0.3; self.lang_p = w / w.sum()
        lab = d.corpus.isin(LABELED).values
        g = d[lab].groupby('speaker').groups  # index labels = row positions in d (index was reset)
        self.spk_rows = {k: np.asarray(v) for k, v in g.items() if len(v) >= 2}  # labelled speakers, >= 2 utterances
        self.lab_lang_rows = {}
        spk_ok = d.speaker.isin(self.spk_rows.keys()).values
        for l in self.langs:
            r = np.flatnonzero(spk_ok & (d.lang == l).values)
            if len(r): self.lab_lang_rows[l] = r
        Hl = H[list(self.lab_lang_rows)]; wl = Hl.values ** 0.3
        self.lab_langs = list(Hl.index); self.lab_lang_p = wl / wl.sum()
        n = pd.read_csv(M + 'noise_train.tsv', sep='\t'); n = n[n.dur >= 0.5]
        self.npath = n.path.values; self.ndur = n.dur.values
        self.rir = pd.read_csv(M + 'rir_train.tsv', sep='\t').path.values


class MixGen(torch.utils.data.IterableDataset):
    def __init__(self, pool, mode='sep', seg=4.0, p_two=0.75, p_rev=0.5, p_noise=0.85, p_absent=0.1,
                 enr_len=(3.0, 6.0), seed=0):
        super().__init__()
        self.P, self.mode, self.n = pool, mode, int(seg * SR)
        self.p_two, self.p_rev, self.p_noise, self.p_absent = p_two, p_rev, p_noise, p_absent
        self.enr_len, self.seed = enr_len, seed

    # ---------- audio helpers ----------
    def read(self, path, dur, n):
        """random crop of up to n samples"""
        tot = int(dur * SR)
        if tot <= n:
            x, _ = sf.read(path, dtype='float32', always_2d=True)
        else:
            s = self.r.randint(0, tot - n)
            x, _ = sf.read(path, start=s, frames=n, dtype='float32', always_2d=True)
        return x[:, 0]

    def utt(self, row, n):
        x = self.read(self.P.path[row], self.P.dur[row], n)
        return x if rms(x) > 1e-4 else None

    def noise(self, n):
        out = np.zeros(0, 'float32')
        while len(out) < n:
            i = self.r.randrange(len(self.P.npath))
            x = self.read(self.P.npath[i], self.P.ndur[i], n - len(out))
            if rms(x) > 1e-5: out = np.concatenate([out, x])
        return out[:n]

    def rir_pair(self):
        h, _ = sf.read(self.P.rir[self.r.randrange(len(self.P.rir))], dtype='float32', always_2d=True)
        h = h[:, 0]; pk = int(np.argmax(np.abs(h)))
        h = h[max(0, pk - int(0.0025 * SR)):]; pk = min(pk, int(0.0025 * SR))
        h = h / (np.abs(h).max() + 1e-9)
        return h, h[:pk + int(0.05 * SR)]

    def place(self, x, n, full):
        """put x into an n-sample buffer; full=True -> starts at 0 or covers the chunk"""
        y = np.zeros(n, 'float32')
        if len(x) >= n: return x[:n].copy()
        off = 0 if full else self.r.randint(0, n - len(x))
        if full and self.r.random() < 0.5: off = self.r.randint(0, n - len(x))
        y[off:off + len(x)] = x
        return y

    def pick_row(self, lang=None, labelled=False):
        P = self.P
        if labelled:
            l = lang if lang in P.lab_lang_rows else P.lab_langs[self.nr.choice(len(P.lab_langs), p=P.lab_lang_p)]
            rows = P.lab_lang_rows[l]
        else:
            l = lang if lang is not None else P.langs[self.nr.choice(len(P.langs), p=P.lang_p)]
            rows = P.lang_rows[l]
        return int(rows[self.r.randrange(len(rows))]), l

    # ---------- one sample ----------
    def sample(self):
        P, n, r = self.P, self.n, self.r
        tse = self.mode == 'tse'
        two = r.random() < self.p_two
        while True:
            i1, l1 = self.pick_row(labelled=tse)
            x1 = self.utt(i1, n)
            if x1 is not None and len(x1) >= SR: break
        s1 = self.place(x1, n, full=True)
        s2 = np.zeros(n, 'float32')
        if two:
            while True:
                i2, _ = self.pick_row(lang=l1 if r.random() < 0.5 else None)
                if P.spk[i2] == P.spk[i1]: continue
                x2 = self.utt(i2, int(n * r.uniform(0.3, 1.0)))
                if x2 is not None: break
            s2 = self.place(x2, n, full=False)
        s1 = s1 / rms(s1[s1 != 0]) * 0.05
        if two: s2 = s2 / rms(s2[s2 != 0]) * 0.05 * 10 ** (-r.uniform(-6, 6) / 20)
        m1, m2 = s1, s2
        if r.random() < self.p_rev:
            h1, h1e = self.rir_pair(); h2, h2e = self.rir_pair()
            m1 = fftconvolve(s1, h1)[:n].astype('float32'); s1 = fftconvolve(s1, h1e)[:n].astype('float32')
            if two: m2 = fftconvolve(s2, h2)[:n].astype('float32'); s2 = fftconvolve(s2, h2e)[:n].astype('float32')
        speech = m1 + m2
        nz = np.zeros(n, 'float32')
        if r.random() < self.p_noise:
            nz = self.noise(n); nz = nz / rms(nz) * rms(speech[speech != 0]) * 10 ** (-r.uniform(-5, 20) / 20)
        mix = speech + nz
        g = 10 ** (r.uniform(-35, -15) / 20) / rms(mix); g = min(g, 0.95 / (np.abs(mix).max() + 1e-9))
        mix, s1, s2 = mix * g, s1 * g, s2 * g
        out = dict(mix=mix, s1=s1, s2=s2, noise=mix - s1 - s2, absent=0.0)
        if r.random() < 0.5 and two:  # random order for separation; for tse s1 stays the target
            if not tse: out['s1'], out['s2'] = s2, s1
        if tse:
            E = int(r.uniform(*self.enr_len) * SR)
            if r.random() < self.p_absent:  # enrollment of a speaker who is not in the mixture
                while True:
                    j, _ = self.pick_row(labelled=True)
                    if P.spk[j] not in (P.spk[i1], P.spk[i2] if two else None):
                        e = self.utt(j, E)
                        if e is not None: break
                out['s1'] = np.zeros(n, 'float32'); out['absent'] = 1.0
            else:
                rows = P.spk_rows[P.spk[i1]]
                while True:
                    j = int(rows[r.randrange(len(rows))])
                    if j == i1 and len(rows) > 1: continue
                    e = self.utt(j, E)
                    if e is not None: break
            e = e / (np.abs(e).max() + 1e-9) * r.uniform(0.3, 0.9)
            out['enr'] = e.astype('float32')
        return out

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        s = self.seed * 1000 + (wi.id if wi else 0) + random.randrange(1 << 20)
        self.r = random.Random(s); self.nr = np.random.default_rng(s)
        while True:
            try:
                yield self.sample()
            except Exception as ex:  # unreadable file etc.
                print('sample error', repr(ex)[:200], flush=True)


def collate(b):
    out = {k: torch.from_numpy(np.stack([x[k] for x in b])) for k in ('mix', 's1', 's2', 'noise')}
    out['absent'] = torch.tensor([x['absent'] for x in b])
    if 'enr' in b[0]:
        E = min(len(x['enr']) for x in b)  # crop enrollments to the shortest in the batch
        out['enr'] = torch.from_numpy(np.stack([x['enr'][:E] for x in b]))
    return out
